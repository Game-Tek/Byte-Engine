use besl::sampler::Reduction;
use besl::vm::{
	Buffer, DescriptorBindings, ExecutableProgram, ResourceSlot, Sampler, Texture, Value, VmError, builtin_position_slot,
	builtin_primitive_index_slot, builtin_render_target_array_index_slot, output_slot,
};
use besl::{BindingTypes, Node, Program, compile_to_besl};

fn compile_program(source: &str, program: Program) -> Result<ExecutableProgram, VmError> {
	let program = compile_to_besl(source, program).expect("Expected lexed program");
	ExecutableProgram::compile(&program)
}

#[test]
fn structural_position_return_uses_the_builtin_position_slot_without_shadowing_its_local() {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(
		r#"
		main: fn () -> interface { position: vec4f } {
			let position: vec4f = vec4f(1.0, 2.0, 3.0, 1.0);
			return { position };
		}
		"#,
		besl::Program::new(&builtins),
	)
	.expect("Expected structural vertex source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected structural vertex source to compile");
	let mut position = Buffer::new(
		executable
			.builtin_position_layout()
			.expect("Expected VM position output")
			.clone(),
	);

	let mut descriptors = DescriptorBindings::new();
	descriptors.bind_buffer(builtin_position_slot(), &mut position);
	executable
		.run_main(&mut descriptors)
		.expect("Expected structural vertex execution");

	assert_eq!(
		position
			.read(besl::STRUCTURAL_POSITION_OUTPUT)
			.expect("Expected structural position value"),
		Value::Vec4F([1.0, 2.0, 3.0, 1.0])
	);
}

#[test]
fn structural_layer_return_uses_the_builtin_layer_slot() {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(
		r#"
		main: fn () -> interface { position: vec4f, render_target_array_index: u32 } {
			let layer: u32 = 3;
			return { position: vec4f(0.0, 0.0, 0.0, 1.0), render_target_array_index: layer };
		}
		"#,
		besl::Program::new(&builtins),
	)
	.expect("Expected layered vertex source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected layered vertex source to compile");
	let mut position = Buffer::new(
		executable
			.builtin_position_layout()
			.expect("Expected VM position output")
			.clone(),
	);
	let mut layer = Buffer::new(
		executable
			.builtin_render_target_array_index_layout()
			.expect("Expected VM layer output")
			.clone(),
	);

	{
		let mut descriptors = DescriptorBindings::new();
		descriptors.bind_buffer(builtin_position_slot(), &mut position);
		descriptors.bind_buffer(builtin_render_target_array_index_slot(), &mut layer);
		executable
			.run_main(&mut descriptors)
			.expect("Expected layered vertex execution");
	}

	assert_eq!(
		layer
			.read(besl::STRUCTURAL_RENDER_TARGET_ARRAY_INDEX_OUTPUT)
			.expect("Expected structural layer value"),
		Value::U32(3)
	);
}

#[test]
fn stage_input_primitive_index_reads_the_builtin_primitive_index_slot() {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(
		r#"
		main: fn (input: StageInput) -> output { value: u32 } {
			let value: u32 = input.primitive_index;
			return { value };
		}
		"#,
		besl::Program::new(&builtins),
	)
	.expect("Expected primitive index fragment source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected primitive index fragment source to compile");
	let mut primitive_index = Buffer::new(
		executable
			.builtin_primitive_index_layout()
			.expect("Expected VM primitive index input")
			.clone(),
	);
	primitive_index
		.write(besl::PRIMITIVE_INDEX_BUILTIN, Value::U32(41))
		.expect("Expected primitive index write");
	let mut output = Buffer::new(executable.output_layout(0).expect("Expected value output").clone());

	{
		let mut descriptors = DescriptorBindings::new();
		descriptors.bind_buffer(builtin_primitive_index_slot(), &mut primitive_index);
		descriptors.bind_buffer(output_slot(0), &mut output);
		executable
			.run_main(&mut descriptors)
			.expect("Expected primitive index fragment execution");
	}

	assert_eq!(
		output.read("_besl_output_value").expect("Expected output value"),
		Value::U32(41)
	);
}

#[test]
fn a_resource_numbered_like_the_push_constant_does_not_alias_it() {
	let builtins = besl::Builtins::new();
	let mut program = Program::new(&builtins);
	let f32_type = program.get_child(program.root(), "f32").expect("Expected f32 type");
	let value_name = program.intern("value");
	let descriptor_value = program.add(Node::member(value_name, f32_type));
	let descriptor_name = program.intern("descriptor");
	program.add_to_root(Node::binding(
		descriptor_name,
		BindingTypes::Buffer {
			members: vec![descriptor_value],
		},
		0,
		true,
		false,
	));
	let push_constant_value = program.add(Node::member(value_name, f32_type));
	program.add_to_root(Node::push_constant(vec![push_constant_value]));
	let result_value = program.add(Node::member(value_name, f32_type));
	let result_name = program.intern("result");
	program.add_to_root(Node::binding(
		result_name,
		BindingTypes::Buffer {
			members: vec![result_value],
		},
		1,
		false,
		true,
	));

	let executable = compile_program(
		r#"
		main: fn () -> void {
			result.value = descriptor.value + push_constant.value;
		}
		"#,
		program,
	)
	.expect("Expected descriptor and push constant layouts to coexist");

	let descriptor_slot = ResourceSlot::new(0);
	let result_slot = ResourceSlot::new(1);
	let mut descriptor = Buffer::new(
		executable
			.buffer_layout(descriptor_slot)
			.expect("Expected maximum descriptor layout")
			.clone(),
	);
	let mut push_constant = Buffer::new(
		executable
			.push_constant_layout()
			.expect("Expected push constant layout")
			.clone(),
	);
	let mut result = Buffer::new(executable.buffer_layout(result_slot).expect("Expected result layout").clone());
	descriptor.write("value", Value::F32(2.0)).expect("Expected descriptor write");
	push_constant
		.write("value", Value::F32(3.0))
		.expect("Expected push constant write");

	let mut descriptors = DescriptorBindings::new();
	descriptors.bind_buffer(descriptor_slot, &mut descriptor);
	descriptors.bind_push_constant(&mut push_constant);
	descriptors.bind_buffer(result_slot, &mut result);
	executable
		.run_main(&mut descriptors)
		.expect("Expected isolated slot execution");

	assert_eq!(result.read("value").expect("Expected result value"), Value::F32(5.0));
}

#[test]
fn resource_using_dynamic_handle_number_remains_a_real_resource() {
	let builtins = besl::Builtins::new();
	// The first dynamic handle takes register 0, the number of the first descriptor.
	let dynamic_resource_slot = 0;
	let texture_slot = ResourceSlot::new(dynamic_resource_slot);
	let result_slot = ResourceSlot::new(1);
	let mut program = Program::new(&builtins);
	let vec4f_type = program.get_child(program.root(), "vec4f").expect("Expected vec4f type");
	let source_name = program.intern("source");
	program.add_to_root(Node::binding(
		source_name,
		BindingTypes::CombinedImageSampler {
			format: String::new(),
			texels: None,
			sampler: None,
		},
		dynamic_resource_slot,
		true,
		false,
	));
	let color_name = program.intern("color");
	let color = program.add(Node::member(color_name, vec4f_type));
	let result_name = program.intern("result");
	program.add_to_root(Node::binding(
		result_name,
		BindingTypes::Buffer { members: vec![color] },
		1,
		false,
		true,
	));
	let executable = compile_program(
		r#"
		main: fn () -> void {
			result.color = fetch(source, vec2u(0, 0));
		}
		"#,
		program,
	)
	.expect("Expected real descriptor in the reserved numeric range");

	let mut texture = Texture::new(1, 1).expect("Expected texture");
	texture.write([0, 0], [0.25, 0.5, 0.75, 1.0]).expect("Expected texel write");
	let mut result = Buffer::new(executable.buffer_layout(result_slot).expect("Expected result layout").clone());
	let mut descriptors = DescriptorBindings::new();
	descriptors.bind_texture(texture_slot, &mut texture);
	descriptors.bind_buffer(result_slot, &mut result);
	executable
		.run_main(&mut descriptors)
		.expect("Expected real descriptor lookup");

	assert_eq!(
		result.read("color").expect("Expected sampled color"),
		Value::Vec4F([0.25, 0.5, 0.75, 1.0])
	);
}

#[test]
fn runtime_buffer_index_selects_an_array_texture_layer_with_the_bound_sampler() {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(
		r#"
		Instance: struct { position: vec3f, sprite_id: u32 }
		sprites: descriptor<{ type: Texture2DArray, binding: 0, access: read }>;
		instances: descriptor<{ type: Instance[], binding: 1, access: read }>;
		main: fn () -> output { color: vec4f } {
			let color: vec4f = sample(sprites[instances[1].sprite_id], vec2f(0.5, 0.5));
			return { color };
		}
		"#,
		besl::Program::new(&builtins),
	)
	.expect("Expected runtime buffer and layered texture source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected runtime buffer and layered texture compilation");

	let instances_slot = ResourceSlot::new(1);
	let mut instances = Buffer::new_array(
		executable
			.buffer_layout(instances_slot)
			.expect("Expected runtime buffer element layout")
			.clone(),
		2,
	)
	.expect("Expected two runtime buffer elements");
	instances
		.write_array_member(1, "sprite_id", Value::U32(1))
		.expect("Expected layer selection write");

	let mut sprites = Texture::new_3d(2, 2, 2).expect("Expected two texture-array layers");
	for (coord, red) in [([0, 0, 1], 1.0), ([1, 0, 1], 3.0), ([0, 1, 1], 5.0), ([1, 1, 1], 7.0)] {
		sprites
			.write_3d(coord, [red, 0.0, 0.0, 1.0])
			.expect("Expected layered texel write");
	}
	let mut output = Buffer::new(executable.output_layout(0).expect("Expected color output").clone());
	let mut descriptors = DescriptorBindings::new();
	descriptors.bind_texture_with_sampler(ResourceSlot::new(0), &mut sprites, Sampler::new(Reduction::Max));
	descriptors.bind_buffer(instances_slot, &mut instances);
	descriptors.bind_buffer(output_slot(0), &mut output);
	executable
		.run_main(&mut descriptors)
		.expect("Expected runtime array layer sampling");

	assert_eq!(
		output.read("_besl_output_color").expect("Expected sampled color"),
		Value::Vec4F([7.0, 0.0, 0.0, 1.0])
	);
}

#[test]
fn scalar_and_vector_runtime_buffers_read_and_write_whole_elements() {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(
		r#"
		indices: descriptor<{ type: u16[], binding: 0, access: read }>;
		positions: descriptor<{ type: vec3f[], binding: 1, access: read }>;
		results: descriptor<{ type: u32[], binding: 2, access: write }>;
		main: fn () -> void {
			let position: vec3f = positions[u32(indices[1])];
			results[1] = u32(position.y);
		}
		"#,
		besl::Program::new(&builtins),
	)
	.expect("Expected scalar runtime buffer source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected scalar runtime buffer compilation");
	let array = |slot: u32, count: usize| {
		Buffer::new_array(
			executable
				.buffer_layout(ResourceSlot::new(slot))
				.expect("Expected runtime buffer layout")
				.clone(),
			count,
		)
		.expect("Expected runtime buffer storage")
	};
	let mut indices = array(0, 2);
	let mut positions = array(1, 3);
	let mut results = array(2, 2);
	indices.write_array_element(1, Value::U16(2)).expect("Expected index write");
	positions
		.write_array_element(2, Value::Vec3F([1.0, 9.0, 3.0]))
		.expect("Expected position write");
	// Packed vector elements keep the 12-byte CPU stride instead of a 16-byte aligned one.
	assert_eq!(positions.bytes().len(), 3 * 12);

	{
		let mut descriptors = DescriptorBindings::new();
		descriptors.bind_buffer(ResourceSlot::new(0), &mut indices);
		descriptors.bind_buffer(ResourceSlot::new(1), &mut positions);
		descriptors.bind_buffer(ResourceSlot::new(2), &mut results);
		executable
			.run_main(&mut descriptors)
			.expect("Expected scalar runtime buffer execution");
	}

	assert_eq!(results.read_array_element(1), Ok(Value::U32(9)));
	assert_eq!(
		results.read_array_element(2),
		Err(VmError::BufferArrayIndexOutOfBounds { index: 2, count: 2 })
	);
}

#[test]
fn runtime_buffer_bounds_follow_the_bound_byte_length() {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(
		r#"
		Instance: struct { sprite_id: u32 }
		instances: descriptor<{ type: Instance[], binding: 0, access: read }>;
		main: fn () -> output { value: u32 } {
			let value: u32 = instances[2].sprite_id;
			return { value };
		}
		"#,
		besl::Program::new(&builtins),
	)
	.expect("Expected runtime buffer source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected runtime buffer compilation");
	let instances_slot = ResourceSlot::new(0);
	let mut instances = Buffer::new_array(
		executable
			.buffer_layout(instances_slot)
			.expect("Expected runtime buffer layout")
			.clone(),
		2,
	)
	.expect("Expected two runtime buffer elements");
	let mut output = Buffer::new(executable.output_layout(0).expect("Expected value output").clone());
	let error = {
		let mut descriptors = DescriptorBindings::new();
		descriptors.bind_buffer(instances_slot, &mut instances);
		descriptors.bind_buffer(output_slot(0), &mut output);
		executable
			.run_main(&mut descriptors)
			.expect_err("Expected bound byte-length validation")
	};

	assert_eq!(error, VmError::BufferArrayIndexOutOfBounds { index: 2, count: 2 });
}

#[test]
fn non_indexed_field_access_rejects_array_members() {
	let builtins = besl::Builtins::new();
	let mut program = Program::new(&builtins);
	let u32_type = program.get_child(program.root(), "u32").expect("Expected u32 type");
	let value_name = program.intern("value");
	let item_value = program.add(Node::member(value_name, u32_type));
	let item_struct_name = program.intern("Item");
	let item_type = program.add_to_root(Node::r#struct(item_struct_name, vec![item_value]));
	let items_name = program.intern("items");
	let items = program.add(Node::array(items_name, item_type, 2));
	let count_name = program.intern("count");
	let count = program.add(Node::member(count_name, u32_type));
	program.add_to_root(Node::binding(
		items_name,
		// A second member keeps this a struct buffer; a lone array member is lowered to an array buffer.
		BindingTypes::Buffer {
			members: vec![items, count],
		},
		0,
		true,
		false,
	));
	let result_value = program.add(Node::member(value_name, u32_type));
	let result_name = program.intern("result");
	program.add_to_root(Node::binding(
		result_name,
		BindingTypes::Buffer {
			members: vec![result_value],
		},
		1,
		false,
		true,
	));
	let executable = compile_program(
		r#"
		main: fn () -> void {
			result.value = items.items[1].value;
		}
		"#,
		program,
	)
	.expect("Expected array-of-struct layout");
	let mut items = Buffer::new(
		executable
			.buffer_layout(ResourceSlot::new(0))
			.expect("Expected items layout")
			.clone(),
	);

	assert!(matches!(
		items.read_field("items", "value"),
		Err(VmError::UnsupportedBufferLayout { .. })
	));
	assert!(matches!(
		items.write_field("items", "value", Value::U32(7)),
		Err(VmError::UnsupportedBufferLayout { .. })
	));

	items
		.write_indexed_field("items", 1, "value", Value::U32(7))
		.expect("Expected explicit array element write");

	assert_eq!(
		items
			.read_indexed_field("items", 1, "value")
			.expect("Expected explicit array element read"),
		Value::U32(7)
	);
}

#[test]
fn texture_creation_rejects_overflowing_texel_counts() {
	let error = Texture::new_3d(u32::MAX, u32::MAX, u32::MAX).expect_err("Expected texel count overflow");

	assert_eq!(
		error,
		VmError::TextureTexelCountOverflow {
			width: u32::MAX,
			height: u32::MAX,
			depth: u32::MAX,
		}
	);
	assert_eq!(
		error.to_string(),
		format!(
			"Texture dimensions {0}x{0}x{0} are too large. The most likely cause is that their texel count exceeds addressable CPU memory.",
			u32::MAX
		)
	);
	assert_eq!(
		Texture::new_3d(u32::MAX, u32::MAX, 1).expect_err("Expected allocation capacity overflow"),
		VmError::TextureTexelCountOverflow {
			width: u32::MAX,
			height: u32::MAX,
			depth: 1,
		}
	);
}

/// Runs `source`, whose `main` returns `value`, with a 2x2 integer texture and its 1x1 mip at binding 0 and a 2x2x2
/// integer texture at binding 1, and returns `value`.
///
/// The 2D texture holds 1 and 2 in its first row and 3 and 4 in its second, and 9 in its mip; a read off its edges
/// returns zero. The 3D texture holds 77 at texel (1, 0, 1) and zero elsewhere.
fn run_with_integer_textures(source: &str) -> Value {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(source, besl::Program::new(&builtins)).expect("Expected integer texture source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected integer texture source to compile");

	let mut packed = Texture::new(2, 2).expect("Expected a 2x2 texture");
	for (coord, value) in [([0, 0], 1), ([1, 0], 2), ([0, 1], 3), ([1, 1], 4)] {
		packed.write_u32(coord, value).expect("Expected an integer texel write");
	}
	let mut mip = Texture::new(1, 1).expect("Expected a 1x1 mip");
	mip.write_u32([0, 0], 9).expect("Expected an integer mip write");
	packed.add_mip(mip);
	let mut masks = Texture::new_3d(2, 2, 2).expect("Expected a 2x2x2 texture");
	for z in 0..2 {
		for y in 0..2 {
			for x in 0..2 {
				let value = if [x, y, z] == [1, 0, 1] { 77 } else { 0 };
				masks.write_u32_3d([x, y, z], value).expect("Expected an integer texel write");
			}
		}
	}

	let mut output = Buffer::new(executable.output_layout(0).expect("Expected value output").clone());
	let mut descriptors = DescriptorBindings::new();
	descriptors.bind_texture_with_sampler(ResourceSlot::new(0), &mut packed, Sampler::nearest_border());
	descriptors.bind_texture(ResourceSlot::new(1), &mut masks);
	descriptors.bind_buffer(output_slot(0), &mut output);
	executable
		.run_main(&mut descriptors)
		.expect("Expected integer texture source to execute");
	output.read("_besl_output_value").expect("Expected output value")
}

const INTEGER_TEXTURES: &str = r#"
	masks_texels: sampler<{ filter: nearest, mip_filter: nearest }>;
	packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read }>;
	masks: descriptor<{ type: Texture3D<r16ui>, binding: 1, access: read, sampler: masks_texels }>;
"#;

#[test]
fn integer_textures_return_the_texel_under_a_coordinate_in_the_nearest_level() {
	let value = run_with_integer_textures(&format!(
		r#"{INTEGER_TEXTURES}
		main: fn () -> output {{ value: vec4f }} {{
			let level_zero: u32 = texture_lod(packed, vec2f(0.75, 0.25), 0.0).x;
			// Level 0.4 is nearer level 0, and level 0.6 nearer level 1.
			let still_level_zero: u32 = texture_lod(packed, vec2f(0.25, 0.75), 0.4).x;
			let level_one: u32 = texture_lod(packed, vec2f(0.75, 0.25), 0.6).x;
			let mask: u32 = texture_lod(masks, vec3f(0.75, 0.25, 0.75)).x;
			let value: vec4f = vec4f(f32(level_zero), f32(still_level_zero), f32(level_one), f32(mask));
			return {{ value }};
		}}"#
	));

	assert_eq!(value, Value::Vec4F([2.0, 3.0, 9.0, 77.0]));
}

#[test]
fn integer_textures_fetch_gather_and_read_zero_past_a_border() {
	let value = run_with_integer_textures(&format!(
		r#"{INTEGER_TEXTURES}
		main: fn () -> output {{ value: vec4f }} {{
			let fetched: vec4u = fetch(packed, vec2u(0, 1));
			let quad: vec4u = gather(packed, vec2f(0.5, 0.5));
			let outside: u32 = texture_lod(packed, vec2f(1.5, 0.5), 0.0).x;
			// A read holds its texel in x and zero in the other channels.
			let value: vec4f = vec4f(
				f32(fetched.x + fetched.y + fetched.z + fetched.w),
				f32(quad.x * 1000 + quad.y * 100 + quad.z * 10 + quad.w),
				f32(outside),
				f32(texture_lod(masks, vec3f(0.25, 0.25, 0.25)).x)
			);
			return {{ value }};
		}}"#
	));

	// Gather orders the quad second row first, left then right, then the first row, right then left.
	assert_eq!(value, Value::Vec4F([3.0, 3421.0, 0.0, 0.0]));
}

#[test]
fn bit_intrinsics_count_bits_and_keep_float_bits_unchanged() {
	let value = run_value_output(
		r#"
		main: fn () -> output { value: vec4f } {
			// 1.0 is 0x3F800000: seven set bits, and its low ten bits are free to hold other data.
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

#[test]
fn texture_access_rejects_stale_cross_format_views() {
	let mut texture = Texture::new(1, 1).expect("Expected texture");
	texture.write_u32([0, 0], 7).expect("Expected integer write");

	assert_eq!(texture.fetch_u32([0, 0]).expect("Expected integer fetch"), Value::U32(7));
	assert!(matches!(
		texture.fetch([0, 0]),
		Err(VmError::TextureFormatMismatch {
			expected: "float RGBA",
			found: "u32",
		})
	));

	texture
		.write([0, 0], [0.25, 0.5, 0.75, 1.0])
		.expect("Expected float write to replace the texel format");

	assert_eq!(
		texture.fetch([0, 0]).expect("Expected float fetch"),
		Value::Vec4F([0.25, 0.5, 0.75, 1.0])
	);
	assert!(matches!(
		texture.fetch_u32([0, 0]),
		Err(VmError::TextureFormatMismatch {
			expected: "u32",
			found: "float RGBA",
		})
	));
}

#[test]
fn nested_array_fields_are_rejected_during_layout_compilation() {
	let builtins = besl::Builtins::new();
	let mut program = Program::new(&builtins);
	let u32_type = program.get_child(program.root(), "u32").expect("Expected u32 type");
	let values_name = program.intern("values");
	let values = program.add(Node::array(values_name, u32_type, 2));
	let item_struct_name = program.intern("Item");
	let item_type = program.add_to_root(Node::r#struct(item_struct_name, vec![values]));
	let item_name = program.intern("item");
	let item = program.add(Node::member(item_name, item_type));
	let items_name = program.intern("items");
	program.add_to_root(Node::binding(
		items_name,
		BindingTypes::Buffer { members: vec![item] },
		0,
		true,
		false,
	));
	let value_name = program.intern("value");
	let result_value = program.add(Node::member(value_name, u32_type));
	let result_name = program.intern("result");
	program.add_to_root(Node::binding(
		result_name,
		BindingTypes::Buffer {
			members: vec![result_value],
		},
		1,
		false,
		true,
	));

	let error = match compile_program(
		r#"
		main: fn () -> void {
			result.value = items.item.values[0];
		}
		"#,
		program,
	) {
		Ok(_) => panic!("Expected nested array field rejection"),
		Err(error) => error,
	};

	assert_eq!(
		error,
		VmError::UnsupportedBufferLayout {
			message: "Struct field `values` cannot be an array".to_string(),
		}
	);
}

#[test]
fn buffer_layout_rejects_overflowing_arrays() {
	let builtins = besl::Builtins::new();
	let mut program = Program::new(&builtins);
	let u32_type = program.get_child(program.root(), "u32").expect("Expected u32 type");
	let values_name = program.intern("values");
	let values = program.add(Node::array(values_name, u32_type, usize::MAX));
	program.add_to_root(Node::binding(
		values_name,
		BindingTypes::Buffer { members: vec![values] },
		0,
		true,
		false,
	));
	let value_name = program.intern("value");
	let result_value = program.add(Node::member(value_name, u32_type));
	let result_name = program.intern("result");
	program.add_to_root(Node::binding(
		result_name,
		BindingTypes::Buffer {
			members: vec![result_value],
		},
		1,
		false,
		true,
	));

	let error = compile_error(
		r#"
		main: fn () -> void {
			result.value = values.values[0];
		}
		"#,
		program,
	);

	assert_eq!(
		error,
		VmError::UnsupportedBufferLayout {
			message: "Buffer array exceeds addressable CPU memory. The most likely cause is that its fixed element count is too large."
				.to_string(),
		}
	);
}

#[test]
fn buffer_layout_rejects_resource_handle_members() {
	let builtins = besl::Builtins::new();
	let mut program = Program::new(&builtins);
	let u32_type = program.get_child(program.root(), "u32").expect("Expected u32 type");
	let texture_type = program.get_child(program.root(), "Texture2D").expect("Expected texture type");
	let resource_name = program.intern("resource");
	let resource = program.add(Node::member(resource_name, texture_type));
	let invalid_name = program.intern("invalid");
	program.add_to_root(Node::binding(
		invalid_name,
		BindingTypes::Buffer { members: vec![resource] },
		0,
		true,
		false,
	));
	let value_name = program.intern("value");
	let result_value = program.add(Node::member(value_name, u32_type));
	let result_name = program.intern("result");
	program.add_to_root(Node::binding(
		result_name,
		BindingTypes::Buffer {
			members: vec![result_value],
		},
		1,
		false,
		true,
	));

	let error = compile_error(
		r#"
		main: fn () -> void {
			result.value = invalid.resource;
		}
		"#,
		program,
	);

	assert_eq!(
		error,
		VmError::UnsupportedBufferLayout {
			message: "Buffer member `resource` cannot contain resource handles".to_string(),
		}
	);
}

fn compile_error(source: &str, program: Program) -> VmError {
	match compile_program(source, program) {
		Ok(_) => panic!("Expected VM compilation to fail"),
		Err(error) => error,
	}
}

#[test]
fn bindings_named_like_their_member_stay_rooted_after_a_store() {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(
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
		besl::Program::new(&builtins),
	)
	.expect("Expected a binding named like its member to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected stores through a member-named binding to compile");
	let views_slot = ResourceSlot::new(0);
	let mut views = Buffer::new(executable.buffer_layout(views_slot).expect("Expected views layout").clone());
	views
		.write_array_member(0, "near", Value::F32(0.5))
		.expect("Expected near plane write");
	views
		.write_array_member(0, "far", Value::F32(100.0))
		.expect("Expected far plane write");

	let mut descriptors = DescriptorBindings::new();
	descriptors.bind_buffer(views_slot, &mut views);
	executable
		.run_main(&mut descriptors)
		.expect("Expected stores through a member-named binding to execute");

	assert_eq!(
		views.read_array_member(1, "near").expect("Expected near plane"),
		Value::F32(0.5)
	);
	assert_eq!(
		views.read_array_member(1, "far").expect("Expected far plane"),
		Value::F32(100.0)
	);
}

/// Runs a program whose `main` returns one `value` output and returns that value.
fn run_value_output(source: &str) -> Value {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(source, besl::Program::new(&builtins)).expect("Expected value-output source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected value-output source to compile");
	let mut output = Buffer::new(executable.output_layout(0).expect("Expected value output").clone());

	let mut descriptors = DescriptorBindings::new();
	descriptors.bind_buffer(output_slot(0), &mut output);
	executable
		.run_main(&mut descriptors)
		.expect("Expected value-output source to execute");

	output.read("_besl_output_value").expect("Expected output value")
}

#[test]
fn locals_named_like_vector_components_keep_their_own_values() {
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
fn stores_to_local_members_change_only_that_member() {
	let vector = run_value_output(
		r#"
		main: fn () -> output { value: vec2f } {
			let value: vec2f = vec2f(1.0, 2.0);
			value.x = 5.0;
			return { value };
		}
		"#,
	);
	let nested = run_value_output(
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
	);
	let parameter = run_value_output(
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
	);

	let matrix = run_value_output(
		r#"
		main: fn () -> output { value: vec4f } {
			let basis: mat4f = mat4f(
				vec4f(1.0, 0.0, 0.0, 0.0),
				vec4f(0.0, 1.0, 0.0, 0.0),
				vec4f(0.0, 0.0, 1.0, 0.0),
				vec4f(0.0, 0.0, 0.0, 1.0)
			);
			basis.y.x = 6.0;
			let value: vec4f = basis.y;
			return { value };
		}
		"#,
	);

	assert_eq!(vector, Value::Vec2F([5.0, 2.0]));
	assert_eq!(matrix, Value::Vec4F([6.0, 1.0, 0.0, 0.0]));
	assert_eq!(nested, Value::Vec3F([2.0, 3.0, 9.0]));
	assert_eq!(parameter, Value::Vec2F([1.0, 3.0]));
}

#[test]
fn stores_to_indexed_local_elements_change_only_that_element() {
	let array = run_value_output(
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
	);
	let nested = run_value_output(
		r#"
		main: fn () -> output { value: vec2f } {
			let points: vec2f[2] = vec2f[2](vec2f(1.0, 2.0), vec2f(3.0, 4.0));
			let i: u32 = 1;
			points[i].y = 9.0;
			let value: vec2f = points[i];
			return { value };
		}
		"#,
	);
	let matrix = run_value_output(
		r#"
		main: fn () -> output { value: vec4f } {
			let basis: mat4f = mat4f(
				vec4f(1.0, 0.0, 0.0, 0.0),
				vec4f(0.0, 1.0, 0.0, 0.0),
				vec4f(0.0, 0.0, 1.0, 0.0),
				vec4f(0.0, 0.0, 0.0, 1.0)
			);
			let column: u32 = 2;
			basis[column] = vec4f(5.0, 6.0, 7.0, 8.0);
			let value: vec4f = basis[column];
			return { value };
		}
		"#,
	);

	assert_eq!(array, Value::U32(1 + 20 * 10 + 21 * 1000));
	assert_eq!(nested, Value::Vec2F([3.0, 9.0]));
	assert_eq!(matrix, Value::Vec4F([5.0, 6.0, 7.0, 8.0]));
}

#[test]
fn indexed_local_stores_evaluate_each_index_once_before_the_value() {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(
		r#"
		Counter: struct { count: atomicu32, }
		counter: descriptor<{ type: Counter, binding: 0, access: read_write }>;
		main: fn () -> output { value: vec2f } {
			let points: vec2f[2] = vec2f[2](vec2f(1.0, 2.0), vec2f(3.0, 4.0));
			points[atomic_add(counter.count, 1)].y = f32(atomic_add(counter.count, 1));
			let value: vec2f = points[1];
			return { value };
		}
		"#,
		besl::Program::new(&builtins),
	)
	.expect("Expected side-effecting index source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected side-effecting index source to compile");
	let counter_slot = ResourceSlot::new(0);
	let mut counter = Buffer::new(
		executable
			.buffer_layout(counter_slot)
			.expect("Expected counter layout")
			.clone(),
	);
	counter.write("count", Value::U32(1)).expect("Expected counter write");
	let mut output = Buffer::new(executable.output_layout(0).expect("Expected value output").clone());
	let mut descriptors = DescriptorBindings::new();
	descriptors.bind_buffer(counter_slot, &mut counter);
	descriptors.bind_buffer(output_slot(0), &mut output);
	executable
		.run_main(&mut descriptors)
		.expect("Expected side-effecting index source to execute");

	assert_eq!(
		output.read("_besl_output_value").expect("Expected output value"),
		Value::Vec2F([3.0, 2.0])
	);
	assert_eq!(counter.read("count").expect("Expected counter"), Value::U32(3));
}

#[test]
fn indexed_local_stores_reject_out_of_bounds_indices() {
	let builtins = besl::Builtins::new();
	let program = compile_to_besl(
		r#"
		main: fn () -> output { value: u32 } {
			let values: u32[2] = u32[2](1, 2);
			let i: u32 = 2;
			values[i] = 5;
			let value: u32 = values[0];
			return { value };
		}
		"#,
		besl::Program::new(&builtins),
	)
	.expect("Expected indexed local store source to link");
	let executable = ExecutableProgram::compile(&program).expect("Expected indexed local store source to compile");
	let mut output = Buffer::new(executable.output_layout(0).expect("Expected value output").clone());
	let mut descriptors = DescriptorBindings::new();
	descriptors.bind_buffer(output_slot(0), &mut output);

	assert_eq!(
		executable.run_main(&mut descriptors),
		Err(VmError::BufferArrayIndexOutOfBounds { index: 2, count: 2 })
	);
}

#[test]
fn call_results_expose_their_members() {
	let intrinsic = run_value_output(
		r#"
		main: fn () -> output { value: f32 } {
			let value: f32 = normalize(vec2f(3.0, 4.0)).x;
			return { value };
		}
		"#,
	);
	let function = run_value_output(
		r#"
		Probe: struct { weight: f32, position: vec2f, }
		make: fn () -> Probe { return Probe(1.0, vec2f(2.0, 3.0)); }
		main: fn () -> output { value: f32 } {
			let value: f32 = make().position.y;
			return { value };
		}
		"#,
	);

	assert_eq!(intrinsic, Value::F32(0.6));
	assert_eq!(function, Value::F32(3.0));
}
