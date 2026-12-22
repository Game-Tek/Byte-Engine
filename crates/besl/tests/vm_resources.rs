use besl::sampler::Reduction;
use besl::vm::{
	ExecutableProgram, ExecutionConfig, Lane, Place, ResourceSlot, Sampler, Texture, Value, VmError,
};
use besl::{BindingTypes, Builtins, Node, Program, compile_to_besl};

const INTEGER_TEXTURES: &str = r#"
	masks_texels: sampler<{ filter: nearest, mip_filter: nearest }>;
	packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read }>;
	masks: descriptor<{ type: Texture3D<r16ui>, binding: 1, access: read, sampler: masks_texels }>;
"#;

fn compile_program(source: &str, program: Program) -> Result<ExecutableProgram, VmError> {
	let program = compile_to_besl(source, program).expect("Expected lexed program");
	ExecutableProgram::compile(&program)
}

fn compile(source: &str) -> ExecutableProgram {
	let builtins = Builtins::new();
	compile_program(source, Program::new(&builtins)).expect("Expected source to compile")
}

fn run_value_output(source: &str) -> Value {
	let executable = compile(source);
	let mut descriptors = executable.bindings();
	executable.run_main(&mut descriptors).expect("Expected execution to succeed");
	descriptors.output(0).expect("Expected output value")
}

fn pixel_lane(thread_id: [u32; 2]) -> Lane {
	Lane {
		thread_id,
		..Lane::default()
	}
}

fn add_member_buffer(
	program: &mut Program,
	name: &str,
	member_name: &str,
	type_name: &str,
	binding: u32,
	read: bool,
	write: bool,
) {
	let ty = program.get_child(program.root(), type_name).expect("Expected type");
	let member_ident = program.intern(member_name);
	let member = program.add(Node::member(member_ident, ty));
	let binding_ident = program.intern(name);
	program.add_to_root(Node::binding(
		binding_ident,
		BindingTypes::Buffer { members: vec![member] },
		binding,
		read,
		write,
	));
}

/// Runs `main_source` with `INTEGER_TEXTURES` bound: `packed` is a 2x2 texture (`[[1, 2], [3, 4]]`) with a 1x1 mip
/// (`9`) and border-zero sampling; `masks` is a 2x2x2 texture with `77` at `(1, 0, 1)` and `0` elsewhere.
fn run_with_integer_textures(main_source: &str) -> Value {
	let executable = compile(&format!("{INTEGER_TEXTURES}\n{main_source}"));

	let mut packed = Texture::new(2, 2).expect("Expected 2x2 texture");
	for (coord, value) in [([0, 0], 1), ([1, 0], 2), ([0, 1], 3), ([1, 1], 4)] {
		packed.write_u32(coord, value).expect("Expected texel write");
	}
	let mut mip = Texture::new(1, 1).expect("Expected 1x1 mip");
	mip.write_u32([0, 0], 9).expect("Expected mip write");
	packed.add_mip(mip);

	let mut masks = Texture::new_3d(2, 2, 2).expect("Expected 2x2x2 texture");
	for z in 0..2 {
		for y in 0..2 {
			for x in 0..2 {
				let value = if [x, y, z] == [1, 0, 1] { 77 } else { 0 };
				masks.write_u32_3d([x, y, z], value).expect("Expected 3D texel write");
			}
		}
	}

	let mut descriptors = executable.bindings();
	descriptors.bind_texture_with_sampler("packed", &mut packed, Sampler::nearest_border());
	descriptors.bind_texture("masks", &mut masks);
	executable.run_main(&mut descriptors).expect("Expected integer texture execution");
	descriptors.output(0).expect("Expected output value")
}

// --- Stage inputs & outputs ---

#[test]
fn structural_interface_returns_populate_builtin_slots() {
	let executable = compile(
		r#"
		main: fn () -> interface { position: vec4f, render_target_array_index: u32 } {
			let position: vec4f = vec4f(1.0, 2.0, 3.0, 1.0);
			let layer: u32 = 3;
			return { position, render_target_array_index: layer };
		}
		"#,
	);
	let mut descriptors = executable.bindings();
	executable.run_main(&mut descriptors).expect("Expected vertex execution");

	assert_eq!(descriptors.position(), Some([1.0, 2.0, 3.0, 1.0]));
	assert_eq!(descriptors.render_target_array_index(), Some(3));
}

#[test]
fn fragment_depth_output_is_separate_from_color_locations() {
	let executable = compile(
		r#"
		main: fn () -> output { depth: f32, color: vec4f } {
			return { depth: 0.25, color: vec4f(1.0, 0.0, 0.0, 1.0) };
		}
		"#,
	);
	let mut descriptors = executable.bindings();
	executable.run_main(&mut descriptors).expect("Expected depth fragment execution");

	assert_eq!(descriptors.fragment_depth(), Some(0.25));
	assert_eq!(descriptors.output(0), Some(Value::Vec4F([1.0, 0.0, 0.0, 1.0])));
}

#[test]
fn fragment_depth_output_must_be_f32() {
	let builtins = Builtins::new();
	let result = compile_to_besl(
		"main: fn () -> output { depth: u32 } { return { depth: 1 }; }",
		Program::new(&builtins),
	);
	assert!(result.is_err(), "A `u32` depth should fail to link.");
}

#[test]
fn stage_input_primitive_index_reads_builtin_slot() {
	let executable = compile(
		r#"
		main: fn (input: StageInput) -> output { value: u32 } {
			let value: u32 = input.primitive_index;
			return { value };
		}
		"#,
	);
	let mut descriptors = executable.bindings();
	descriptors.set_primitive_index(41);
	executable.run_main(&mut descriptors).expect("Expected execution");

	assert_eq!(descriptors.output(0), Some(Value::U32(41)));
}

#[test]
fn stage_input_pixel_reads_fragment_thread_id() {
	let executable = compile(
		r#"
		flatten: fn (pixel: vec2u) -> u32 {
			return pixel.y * 100 + pixel.x;
		}
		main: fn (input: StageInput) -> output { pixel: vec2u, index: u32 } {
			let pixel: vec2u = input.pixel;
			let index: u32 = flatten(input.pixel);
			return { pixel, index };
		}
		"#,
	);
	let mut descriptors = executable.bindings();
	executable
		.run_lane(&mut descriptors, &ExecutionConfig::default(), pixel_lane([7, 3]))
		.expect("Expected pixel fragment execution");

	assert_eq!(descriptors.output(0), Some(Value::Vec2U([7, 3])));
	assert_eq!(descriptors.output(1), Some(Value::U32(307)));
}

#[test]
fn stage_inputs_are_typed_and_optional() {
	let executable = compile(
		r#"
		main: fn (pipeline_input: interface { weight: f32 }) -> output { value: f32 } {
			return { value: pipeline_input.weight * 2.0 };
		}
		"#,
	);

	let mut descriptors = executable.bindings();
	descriptors.set_input(0, Value::F32(1.5));
	descriptors.set_input(7, Value::U32(9)); // Unused input location is ignored.
	executable.run_main(&mut descriptors).expect("Expected stage input execution");
	assert_eq!(descriptors.output(0), Some(Value::F32(3.0)));
	assert_eq!(descriptors.output(1), None);

	descriptors.set_input(0, Value::U32(1));
	assert_eq!(
		executable.run_main(&mut descriptors),
		Err(VmError::TypeMismatch {
			expected: "f32".to_string(),
			found: "u32".to_string(),
		})
	);

	assert_eq!(
		executable.run_main(&mut executable.bindings()),
		Err(VmError::MissingStageInput {
			input: "input 0".to_string(),
		})
	);
}

// --- Descriptor bindings & buffers ---

#[test]
fn descriptor_slot_zero_does_not_alias_push_constant() {
	let builtins = Builtins::new();
	let mut program = Program::new(&builtins);
	add_member_buffer(&mut program, "descriptor", "value", "f32", 0, true, false);
	let f32_type = program.get_child(program.root(), "f32").expect("Expected f32 type");
	let value_name = program.intern("value");
	let push_constant_value = program.add(Node::member(value_name, f32_type));
	program.add_to_root(Node::push_constant(vec![push_constant_value]));
	add_member_buffer(&mut program, "result", "value", "f32", 1, false, true);

	let executable = compile_program(
		"main: fn () -> void { result.value = descriptor.value + push_constant.value; }",
		program,
	)
	.expect("Expected descriptor and push constant layouts to coexist");

	let (descriptor_slot, result_slot) = (ResourceSlot::new(0), ResourceSlot::new(1));
	let mut descriptor = executable.buffer(descriptor_slot);
	let mut push_constant = executable.push_constant_buffer();
	let mut result = executable.buffer(result_slot);
	descriptor.write("value", Value::F32(2.0)).expect("Expected descriptor write");
	push_constant.write("value", Value::F32(3.0)).expect("Expected push constant write");

	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(descriptor_slot, &mut descriptor);
	descriptors.bind_push_constant(&mut push_constant);
	descriptors.bind_buffer(result_slot, &mut result);
	executable.run_main(&mut descriptors).expect("Expected isolated slot execution");

	assert_eq!(result.read("value"), Ok(Value::F32(5.0)));
}

#[test]
fn resources_bind_by_declared_shader_names() {
	let executable = compile(
		r#"
		Result: struct { color: vec4f, }
		textures: descriptor<{ type: Texture2D, binding: 0, access: read, count: 2 }>;
		result: descriptor<{ type: Result, binding: 1, access: write }>;
		main: fn () -> void {
			let index: u32 = 1;
			result.color = fetch(textures[index], vec2u(0, 0));
		}
		"#,
	);
	let mut texture = Texture::from_texels(1, 1, &[[0.25, 0.5, 0.75, 1.0]]);
	let mut result = executable.buffer("result");

	let mut descriptors = executable.bindings();
	// Only element 1 is read, so only it needs a texture.
	descriptors.bind_texture(("textures", 1), &mut texture);
	descriptors.bind_buffer("result", &mut result);
	executable.run_main(&mut descriptors).expect("Expected named descriptors to bind");

	assert_eq!(result.read_as("color"), Ok([0.25, 0.5, 0.75, 1.0]));
}

#[test]
#[should_panic(expected = "declares no descriptor named `results`")]
fn binding_unknown_descriptor_name_panics() {
	let executable = compile(
		r#"
		Result: struct { value: f32, }
		result: descriptor<{ type: Result, binding: 0, access: write }>;
		main: fn () -> void { result.value = 1.0; }
		"#,
	);
	let mut result = executable.buffer("result");
	executable.bindings().bind_buffer("results", &mut result);
}

#[test]
fn scalar_and_vector_runtime_buffers_read_write_and_bounds_check() {
	let executable = compile(
		r#"
		indices: descriptor<{ type: u16[], binding: 0, access: read }>;
		positions: descriptor<{ type: vec3f[], binding: 1, access: read }>;
		results: descriptor<{ type: u32[], binding: 2, access: write }>;
		main: fn () -> void {
			let position: vec3f = positions[u32(indices[1])];
			results[1] = u32(position.y);
		}
		"#,
	);
	let mut indices = executable.array_buffer(ResourceSlot::new(0), 2);
	let mut positions = executable.array_buffer(ResourceSlot::new(1), 3);
	let mut results = executable.array_buffer(ResourceSlot::new(2), 2);
	indices.write(1, Value::U16(2)).expect("Expected index write");
	positions.write(2, Value::Vec3F([1.0, 9.0, 3.0])).expect("Expected position write");
	// Packed vector elements keep the 12-byte CPU stride.
	assert_eq!(positions.bytes().len(), 3 * 12);

	let run = |indices: &mut _, positions: &mut _, results: &mut _| {
		let mut descriptors = executable.bindings();
		descriptors.bind_buffer(ResourceSlot::new(0), indices);
		descriptors.bind_buffer(ResourceSlot::new(1), positions);
		descriptors.bind_buffer(ResourceSlot::new(2), results);
		executable.run_main(&mut descriptors)
	};

	run(&mut indices, &mut positions, &mut results).expect("Expected runtime buffer execution");
	assert_eq!(results.read(1), Ok(Value::U32(9)));
	assert_eq!(
		results.read(2),
		Err(VmError::BufferArrayIndexOutOfBounds { index: 2, count: 2 })
	);

	indices.write(1, Value::U16(3)).unwrap();
	assert_eq!(
		run(&mut indices, &mut positions, &mut results),
		Err(VmError::BufferArrayIndexOutOfBounds { index: 3, count: 3 })
	);
}

#[test]
fn non_indexed_field_access_rejects_array_members() {
	// A second member keeps this a struct buffer; a lone array member lowers to an array buffer.
	let executable = compile(
		r#"
		Item: struct { value: u32 }
		Items: struct { items: Item[2], count: u32 }
		Result: struct { value: u32 }
		items: descriptor<{ type: Items, binding: 0, access: read }>;
		result: descriptor<{ type: Result, binding: 1, access: write }>;
		main: fn () -> void { result.value = items.items[1].value; }
		"#,
	);
	let mut items = executable.buffer("items");

	assert!(matches!(
		items.read(Place::from("items").member("value")),
		Err(VmError::UnsupportedBufferLayout { .. })
	));
	assert!(matches!(
		items.write(Place::from("items").member("value"), Value::U32(7)),
		Err(VmError::UnsupportedBufferLayout { .. })
	));

	items
		.write(Place::from("items").at(1).member("value"), Value::U32(7))
		.expect("Expected element write");
	assert_eq!(items.read(Place::from("items").at(1).member("value")), Ok(Value::U32(7)));
}

#[test]
fn nested_struct_array_fields_read_in_place_and_through_copies() {
	let executable = compile(
		r#"
		Item: struct { scale: f32, values: u32[3], }
		Items: struct { item: Item, }
		items: descriptor<{ type: Items, binding: 0, access: read }>;
		results: descriptor<{ type: u32[], binding: 1, access: write }>;
		main: fn () -> void {
			let i: u32 = 2;
			results[0] = items.item.values[i];
			let item: Item = items.item;
			results[1] = item.values[1];
		}
		"#,
	);
	let mut items = executable.buffer(ResourceSlot::new(0));
	for (index, value) in [5u32, 7, 9].into_iter().enumerate() {
		items
			.write(Place::from("item").member("values").at(index), Value::U32(value))
			.expect("Expected array field write");
	}
	let mut results = executable.array_buffer(ResourceSlot::new(1), 2);

	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut items);
	descriptors.bind_buffer(ResourceSlot::new(1), &mut results);
	executable.run_main(&mut descriptors).expect("Expected array field execution");

	assert_eq!(results.read(0), Ok(Value::U32(9)));
	assert_eq!(results.read(1), Ok(Value::U32(7)));
	assert_eq!(
		items.read(Place::from("item").member("values").at(3)),
		Err(VmError::BufferArrayIndexOutOfBounds { index: 3, count: 3 })
	);
}

#[test]
fn bindings_named_like_their_member_stay_rooted_after_store() {
	let executable = compile(
		r#"
		View: struct { near: f32, far: f32, }
		Views: struct { views: View[2], }
		views: descriptor<{ type: Views, binding: 0, access: read_write, memory: device }>;
		main: fn () -> void {
			let i: u32 = 1;
			views.views[i].near = views.views[0].near;
			views.views[i].far = views.views[0].far;
		}
		"#,
	);
	let views_slot = ResourceSlot::new(0);
	let mut views = executable.buffer(views_slot);
	views.write(Place::from(0).member("near"), Value::F32(0.5)).expect("Expected write");
	views.write(Place::from(0).member("far"), Value::F32(100.0)).expect("Expected write");

	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(views_slot, &mut views);
	executable.run_main(&mut descriptors).expect("Expected store execution");

	assert_eq!(views.read(Place::from(1).member("near")), Ok(Value::F32(0.5)));
	assert_eq!(views.read(Place::from(1).member("far")), Ok(Value::F32(100.0)));
	assert_eq!(views.read_as(Place::from("views").at(1).member("near")), Ok(0.5f32));
	assert_eq!(
		views.read(Place::from("near").at(1)),
		Err(VmError::BufferArrayIndexOutOfBounds { index: 1, count: 1 })
	);
}

#[test]
fn buffer_layout_rejects_overflowing_array_count() {
	let builtins = Builtins::new();
	let mut program = Program::new(&builtins);
	let u32_type = program.get_child(program.root(), "u32").unwrap();
	let values_name = program.intern("values");
	let values = program.add(Node::array(values_name, u32_type, usize::MAX));
	program.add_to_root(Node::binding(
		values_name,
		BindingTypes::Buffer { members: vec![values] },
		0,
		true,
		false,
	));
	add_member_buffer(&mut program, "result", "value", "u32", 1, false, true);

	assert!(matches!(
		compile_program("main: fn () -> void { result.value = values.values[0]; }", program),
		Err(VmError::UnsupportedBufferLayout { .. })
	));
}

#[test]
fn buffer_layout_rejects_resource_handle_members() {
	let builtins = Builtins::new();
	let mut program = Program::new(&builtins);
	add_member_buffer(&mut program, "invalid", "resource", "Texture2D", 0, true, false);
	add_member_buffer(&mut program, "result", "value", "u32", 1, false, true);

	assert!(matches!(
		compile_program("main: fn () -> void { result.value = invalid.resource; }", program),
		Err(VmError::UnsupportedBufferLayout { .. })
	));
}

// --- Textures, samplers & images ---

#[test]
fn runtime_buffer_index_selects_texture_array_layer_with_sampler() {
	let executable = compile(
		r#"
		Instance: struct { position: vec3f, sprite_id: u32 }
		sprites: descriptor<{ type: Texture2DArray, binding: 0, access: read }>;
		instances: descriptor<{ type: Instance[], binding: 1, access: read }>;
		main: fn () -> output { color: vec4f } {
			let color: vec4f = sample(sprites, vec2f(0.5, 0.5), instances[1].sprite_id);
			return { color };
		}
		"#,
	);
	let instances_slot = ResourceSlot::new(1);
	let mut instances = executable.array_buffer(instances_slot, 2);
	instances
		.write(Place::from(1).member("sprite_id"), Value::U32(1))
		.expect("Expected layer write");

	let mut sprites = Texture::new_3d(2, 2, 2).expect("Expected 2-layer texture array");
	for (coord, red) in [([0, 0, 1], 1.0), ([1, 0, 1], 3.0), ([0, 1, 1], 5.0), ([1, 1, 1], 7.0)] {
		sprites.write_3d(coord, [red, 0.0, 0.0, 1.0]).expect("Expected texel write");
	}

	let mut descriptors = executable.bindings();
	descriptors.bind_texture_with_sampler(ResourceSlot::new(0), &mut sprites, Sampler::new(Reduction::Max));
	descriptors.bind_buffer(instances_slot, &mut instances);
	executable.run_main(&mut descriptors).expect("Expected array layer sampling");

	assert_eq!(descriptors.output(0), Some(Value::Vec4F([7.0, 0.0, 0.0, 1.0])));
}

#[test]
fn texture_creation_rejects_overflowing_texel_counts() {
	for (width, height, depth) in [(u32::MAX, u32::MAX, u32::MAX), (u32::MAX, u32::MAX, 1)] {
		assert_eq!(
			Texture::new_3d(width, height, depth).expect_err("Expected texel count overflow"),
			VmError::TextureTexelCountOverflow { width, height, depth }
		);
	}
}

#[test]
fn integer_textures_sample_nearest_level() {
	let value = run_with_integer_textures(
		r#"
		main: fn () -> output { value: vec4f } {
			let level_zero: u32 = texture_lod(packed, vec2f(0.75, 0.25), 0.0).x;
			let still_level_zero: u32 = texture_lod(packed, vec2f(0.25, 0.75), 0.4).x;
			let level_one: u32 = texture_lod(packed, vec2f(0.75, 0.25), 0.6).x;
			let mask: u32 = texture_lod(masks, vec3f(0.75, 0.25, 0.75)).x;
			let value: vec4f = vec4f(f32(level_zero), f32(still_level_zero), f32(level_one), f32(mask));
			return { value };
		}
		"#,
	);
	assert_eq!(value, Value::Vec4F([2.0, 3.0, 9.0, 77.0]));
}

#[test]
fn integer_textures_fetch_gather_and_border_zero() {
	let value = run_with_integer_textures(
		r#"
		main: fn () -> output { value: vec4f } {
			let fetched: vec4u = fetch(packed, vec2u(0, 1));
			let quad: vec4u = gather(packed, vec2f(0.5, 0.5));
			let outside: u32 = texture_lod(packed, vec2f(1.5, 0.5), 0.0).x;
			let value: vec4f = vec4f(
				f32(fetched.x + fetched.y + fetched.z + fetched.w),
				f32(quad.x * 1000 + quad.y * 100 + quad.z * 10 + quad.w),
				f32(outside),
				f32(texture_lod(masks, vec3f(0.25, 0.25, 0.25)).x)
			);
			return { value };
		}
		"#,
	);
	assert_eq!(value, Value::Vec4F([3.0, 3421.0, 0.0, 0.0]));
}

#[test]
fn texture_access_rejects_cross_format_views() {
	let mut texture = Texture::new(1, 1).expect("Expected texture");
	texture.write_u32([0, 0], 7).expect("Expected integer write");
	assert_eq!(texture.fetch_u32([0, 0]), Ok(7));
	assert!(matches!(
		texture.fetch([0, 0]),
		Err(VmError::TextureFormatMismatch {
			expected: "float RGBA",
			found: "u32",
		})
	));

	texture.write([0, 0], [0.25, 0.5, 0.75, 1.0]).expect("Expected float write");
	assert_eq!(texture.fetch([0, 0]), Ok([0.25, 0.5, 0.75, 1.0]));
	assert!(matches!(
		texture.fetch_u32([0, 0]),
		Err(VmError::TextureFormatMismatch {
			expected: "u32",
			found: "float RGBA",
		})
	));
}

#[test]
fn input_attachments_load_texel_at_fragment_pixel() {
	let executable = compile(
		r#"
		albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0 }>;
		packed: descriptor<{ type: InputAttachment<r32ui>, binding: 1, access: read, attachment: 1 }>;
		shade: fn () -> vec4f { return load(albedo) * 2.0; }
		main: fn () -> output { color: vec4f, id: u32 } {
			let color: vec4f = shade();
			let id: u32 = load(packed).x;
			return { color, id };
		}
		"#,
	);

	let mut albedo = Texture::new(2, 2).expect("Expected 2x2 texture");
	let mut packed = Texture::new(2, 2).expect("Expected 2x2 texture");
	for (index, coord) in [[0, 0], [1, 0], [0, 1], [1, 1]].into_iter().enumerate() {
		let value = index as f32 * 0.125;
		albedo.write(coord, [value, value + 0.5, 0.25, 1.0]).expect("Expected write");
		packed.write_u32(coord, 100 + index as u32).expect("Expected integer write");
	}

	let mut descriptors = executable.bindings();
	descriptors.bind_texture("albedo", &mut albedo);
	descriptors.bind_texture("packed", &mut packed);
	executable
		.run_lane(&mut descriptors, &ExecutionConfig::default(), pixel_lane([0, 1]))
		.expect("Expected input attachment execution");

	assert_eq!(descriptors.output(0), Some(Value::Vec4F([0.5, 1.5, 0.5, 2.0])));
	assert_eq!(descriptors.output(1), Some(Value::U32(102)));
}

#[test]
fn storage_image_3d_reports_size_loads_and_writes() {
	let executable = compile(
		r#"
		cells: descriptor<{ type: StorageImage3D<rgba16f>, binding: 0, access: read_write }>;
		main: fn () -> void {
			let size: vec3u = image_size(cells);
			let last: vec3u = vec3u(size.x - 1, size.y - 1, size.z - 1);
			let old: vec4f = image_load(cells, vec3u(0, 1, 2));
			write(cells, last, vec4f(old.x + 1.0, f32(size.x), f32(size.y), f32(size.z)));
		}
		"#,
	);

	let mut cells = Texture::new_3d(2, 3, 4).expect("Expected 3D volume");
	cells.write_3d([0, 1, 2], [5.0, 0.0, 0.0, 0.0]).expect("Expected texel write");
	let mut descriptors = executable.bindings();
	descriptors.bind_image("cells", &mut cells);
	executable.run_main(&mut descriptors).expect("Expected volume execution");

	assert_eq!(cells.fetch_3d([1, 2, 3]), Ok([6.0, 2.0, 3.0, 4.0]));
}

// --- Locals, member/index stores & intrinsics ---

#[test]
fn locals_named_like_vector_components_keep_own_values() {
	let value = run_value_output(
		r#"
		main: fn () -> output { value: f32 } {
			let x: f32 = 10.0;
			let y: f32 = 20.0;
			let point: vec2f = vec2f(1.0, 2.0);
			let value: f32 = point.x + point.y + x + y;
			return { value };
		}
		"#,
	);
	assert_eq!(value, Value::F32(33.0));
}

#[test]
fn stores_to_local_members_change_only_target_member() {
	assert_eq!(
		run_value_output(
			r#"
			main: fn () -> output { value: vec2f } {
				let value: vec2f = vec2f(1.0, 2.0);
				value.x = 5.0;
				return { value };
			}
			"#,
		),
		Value::Vec2F([5.0, 2.0])
	);
	assert_eq!(
		run_value_output(
			r#"
			Probe: struct { weight: f32, position: vec3f, }
			main: fn () -> output { value: vec3f } {
				let probe: Probe = Probe(1.0, vec3f(2.0, 3.0, 4.0));
				probe.position.z = probe.weight + 8.0;
				probe.weight = 0.0;
				let value: vec3f = probe.position;
				return { value };
			}
			"#,
		),
		Value::Vec3F([2.0, 3.0, 9.0])
	);
	assert_eq!(
		run_value_output(
			r#"
			raise: fn (point: vec2f) -> vec2f {
				point.y = point.y + 1.0;
				return point;
			}
			main: fn () -> output { value: vec2f } {
				let value: vec2f = raise(vec2f(1.0, 2.0));
				return { value };
			}
			"#,
		),
		Value::Vec2F([1.0, 3.0])
	);
	assert_eq!(
		run_value_output(
			r#"
			main: fn () -> output { value: vec4f } {
				let basis: mat4f = mat4f(
					vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0),
					vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0)
				);
				basis.y.x = 6.0;
				let value: vec4f = basis.y;
				return { value };
			}
			"#,
		),
		Value::Vec4F([6.0, 1.0, 0.0, 0.0])
	);
}

#[test]
fn stores_to_indexed_local_elements_change_only_target_element() {
	assert_eq!(
		run_value_output(
			r#"
			main: fn () -> output { value: u32 } {
				let values: u32[3] = u32[3](1, 2, 3);
				let i: u32 = 1;
				values[i] = 20;
				values[i + 1] = values[0] + values[i];
				let value: u32 = values[0] + values[1] * 10 + values[2] * 1000;
				return { value };
			}
			"#,
		),
		Value::U32(1 + 20 * 10 + 21 * 1000)
	);
	assert_eq!(
		run_value_output(
			r#"
			main: fn () -> output { value: vec2f } {
				let points: vec2f[2] = vec2f[2](vec2f(1.0, 2.0), vec2f(3.0, 4.0));
				let i: u32 = 1;
				points[i].y = 9.0;
				let value: vec2f = points[i];
				return { value };
			}
			"#,
		),
		Value::Vec2F([3.0, 9.0])
	);
	assert_eq!(
		run_value_output(
			r#"
			main: fn () -> output { value: vec4f } {
				let basis: mat4f = mat4f(
					vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0),
					vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0)
				);
				let column: u32 = 2;
				basis[column] = vec4f(5.0, 6.0, 7.0, 8.0);
				let value: vec4f = basis[column];
				return { value };
			}
			"#,
		),
		Value::Vec4F([5.0, 6.0, 7.0, 8.0])
	);
}

#[test]
fn indexed_local_stores_reject_out_of_bounds() {
	let executable = compile(
		r#"
		main: fn () -> output { value: u32 } {
			let values: u32[2] = u32[2](1, 2);
			let i: u32 = 2;
			values[i] = 5;
			let value: u32 = values[0];
			return { value };
		}
		"#,
	);
	assert_eq!(
		executable.run_main(&mut executable.bindings()),
		Err(VmError::BufferArrayIndexOutOfBounds { index: 2, count: 2 })
	);
}

#[test]
fn call_results_expose_their_members() {
	assert_eq!(
		run_value_output(
			r#"
			main: fn () -> output { value: f32 } {
				let value: f32 = normalize(vec2f(3.0, 4.0)).x;
				return { value };
			}
			"#,
		),
		Value::F32(0.6)
	);
	assert_eq!(
		run_value_output(
			r#"
			Probe: struct { weight: f32, position: vec2f, }
			make: fn () -> Probe { return Probe(1.0, vec2f(2.0, 3.0)); }
			main: fn () -> output { value: f32 } {
				let value: f32 = make().position.y;
				return { value };
			}
			"#,
		),
		Value::F32(3.0)
	);
}

#[test]
fn bit_intrinsics_count_and_reinterpret_float_bits() {
	let value = run_value_output(
		r#"
		main: fn () -> output { value: vec4f } {
			let one: u32 = float_bits_to_uint(1.0);
			let packed: u32 = (one & ~1023) | 5;
			let value: vec4f = vec4f(
				f32(bit_count(one)),
				uint_bits_to_float(one),
				f32(bit_count(255)),
				f32(float_bits_to_uint(uint_bits_to_float(packed)) & 1023)
			);
			return { value };
		}
		"#,
	);
	assert_eq!(value, Value::Vec4F([7.0, 1.0, 8.0, 5.0]));
}
