//! Tests of texture reads, samplers, and storage images.

use super::*;

/// Verifies that texture reads through a combined texture and sampler filter, reduce, and clamp like a GPU sampler,
/// and that the downsample intrinsics reduce the same way whatever sampler the application binds.
#[test]
fn combined_texture_reads_use_the_bound_sampler() {
	let builtins = crate::Builtins::new();
	// Each case reads the 2x2 `texels`, in row order, through `sampler` into the first `vec4f` of `buff`.
	let ramp = [
		[1.0, 0.0, 0.0, 1.0],
		[7.0, 0.0, 0.0, 1.0],
		[3.0, 0.0, 0.0, 1.0],
		[5.0, 0.0, 0.0, 1.0],
	];
	let channels = [
		[0.0, 8.0, 2.0, 1.0],
		[2.0, 6.0, 4.0, 1.0],
		[6.0, 4.0, 8.0, 1.0],
		[8.0, 2.0, 6.0, 1.0],
	];
	let lod = "texture_lod(texture_sampler, vec2f(0.5, 0.5), 0.0)";
	let cases = [
		(
			"fetch(texture_sampler, vec2u(1, 0))",
			ramp,
			Sampler::default(),
			[7.0, 0.0, 0.0, 1.0],
		),
		(
			"sample(texture_sampler, vec2f(0.5, 0.5)) * 2.0",
			ramp,
			Sampler::default(),
			[8.0, 0.0, 0.0, 2.0],
		),
		(lod, channels, Sampler::new(Reduction::Average), [4.0, 5.0, 5.0, 1.0]),
		(lod, channels, Sampler::new(Reduction::Min), [0.0, 2.0, 2.0, 1.0]),
		(lod, channels, Sampler::new(Reduction::Max), [8.0, 8.0, 8.0, 1.0]),
		// Both coordinates select texel (1, 0): the first lies inside it and the second clamps to it from outside the
		// image. A linear sampler would blend texels instead.
		(
			"vec4f(texture_lod(texture_sampler, vec2f(0.74, 0.26), 0.0).x, texture_lod(texture_sampler, vec2f(1.5, -0.5), 0.0).x, 0.0, 0.0)",
			ramp,
			Sampler::nearest(),
			[7.0, 7.0, 0.0, 0.0],
		),
		(
			"vec4f(downsample_min(texture_sampler, vec2f(0.5, 0.5), 0.0), downsample_max(texture_sampler, vec2f(0.5, 0.5), 0.0), 0.0, 0.0)",
			ramp,
			Sampler::new(Reduction::Average),
			[1.0, 7.0, 0.0, 0.0],
		),
	];
	for (expression, texels, sampler, expected) in cases {
		let mut program = buffer_root(&builtins, "buff", 1, &[("value", "vec4f")]);
		let name = program.intern("texture_sampler");
		let r#type = BindingTypes::CombinedImageSampler {
			format: String::new(),
			texels: None,
			sampler: None,
		};
		program.add_to_root(Node::binding(name, r#type, 0, true, false));
		let executable = compile_test_program(&format!("main: fn () -> void {{ buff.value = {expression}; }}"), program);
		let mut texture = Texture::new(2, 2).expect("Expected texture allocation");
		write_texture(
			&mut texture,
			&[[0, 0], [1, 0], [0, 1], [1, 1]].into_iter().zip(texels).collect::<Vec<_>>(),
		);
		let mut buffer = executable.buffer(ResourceSlot::new(1));
		let mut descriptors = executable.bindings();
		descriptors.bind_texture_with_sampler(ResourceSlot::new(0), &mut texture, sampler);
		descriptors.bind_buffer(ResourceSlot::new(1), &mut buffer);
		executable.run_main(&mut descriptors).expect("Expected execution to succeed");

		assert_eq!(read_f32s(&buffer, 4), expected, "{expression} with {sampler:?}");
	}
}

#[test]
fn declared_samplers_replace_the_sampler_the_application_binds() {
	let builtins = crate::Builtins::new();
	let script = r#"
	farthest: sampler<{ mip_filter: nearest, reduction: min }>;
	nearest_texel: sampler<{ filter: nearest }>;
	reduced: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: farthest }>;
	point: descriptor<{ type: Texture2D, binding: 1, access: read, sampler: nearest_texel }>;
	main: fn () -> void {
		buff.minimum = texture_lod(reduced, vec2f(0.5, 0.5), 0.0).x;
		buff.texel = texture_lod(point, vec2f(0.75, 0.25), 0.0).x;
	}
	"#;
	let program = buffer_root(&builtins, "buff", 2, &[("minimum", "f32"), ("texel", "f32")]);
	let executable = compile_test_program(script, program);
	let buffer_slot = ResourceSlot::new(2);
	let texels = [
		([0, 0], [1.0, 0.0, 0.0, 1.0]),
		([1, 0], [7.0, 0.0, 0.0, 1.0]),
		([0, 1], [3.0, 0.0, 0.0, 1.0]),
		([1, 1], [5.0, 0.0, 0.0, 1.0]),
	];
	let mut reduced = Texture::new(2, 2).expect("Expected texture allocation");
	let mut point = Texture::new(2, 2).expect("Expected texture allocation");
	write_texture(&mut reduced, &texels);
	write_texture(&mut point, &texels);
	let mut buffer = executable.buffer(buffer_slot);
	let mut descriptors = executable.bindings();
	// The bound samplers would average both reads; the declared ones take the minimum and the texel under the coordinate.
	descriptors.bind_texture_with_sampler(ResourceSlot::new(0), &mut reduced, Sampler::new(Reduction::Average));
	descriptors.bind_texture_with_sampler(ResourceSlot::new(1), &mut point, Sampler::new(Reduction::Average));
	descriptors.bind_buffer(buffer_slot, &mut buffer);
	executable
		.run_main(&mut descriptors)
		.expect("Expected execution through declared samplers to succeed");

	assert_eq!(read_f32s(&buffer, 2), vec![1.0, 7.0]);
}

#[test]
fn declared_sampler_addresses_resolve_coordinates_outside_the_image() {
	let builtins = crate::Builtins::new();
	let script = r#"
	clamped: sampler<{ filter: nearest, address: clamp }>;
	repeated: sampler<{ filter: nearest, address: repeat }>;
	mirrored: sampler<{ filter: nearest, address: mirror }>;
	clamp_texture: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: clamped }>;
	repeat_texture: descriptor<{ type: Texture2D, binding: 1, access: read, sampler: repeated }>;
	mirror_texture: descriptor<{ type: Texture2D, binding: 2, access: read, sampler: mirrored }>;
	main: fn () -> void {
		buff.clamp = texture_lod(clamp_texture, vec2f(1.125, 0.5), 0.0).x;
		buff.repeat = texture_lod(repeat_texture, vec2f(1.125, 0.5), 0.0).x;
		buff.mirror = texture_lod(mirror_texture, vec2f(1.125, 0.5), 0.0).x;
		buff.mirror_below = texture_lod(mirror_texture, vec2f(-0.375, 0.5), 0.0).x;
	}
	"#;
	let program = buffer_root(
		&builtins,
		"buff",
		3,
		&[
			("clamp", "f32"),
			("repeat", "f32"),
			("mirror", "f32"),
			("mirror_below", "f32"),
		],
	);
	let executable = compile_test_program(script, program);
	let buffer_slot = ResourceSlot::new(3);
	// One row of four texels, numbered by their column.
	let texels = [0, 1, 2, 3].map(|x| ([x, 0], [x as f32, 0.0, 0.0, 1.0]));
	let mut textures = [0; 3].map(|_| Texture::new(4, 1).expect("Expected texture allocation"));
	for texture in &mut textures {
		write_texture(texture, &texels);
	}
	let mut buffer = executable.buffer(buffer_slot);
	let mut descriptors = executable.bindings();
	for (slot, texture) in textures.iter_mut().enumerate() {
		descriptors.bind_texture_with_sampler(ResourceSlot::new(slot as u32), texture, Sampler::nearest());
	}
	descriptors.bind_buffer(buffer_slot, &mut buffer);
	executable
		.run_main(&mut descriptors)
		.expect("Expected addressed reads to succeed");

	// 1.125 lies half a texel past the right edge, in texel 4. Clamp reads the edge texel 3, repeat wraps to texel 0,
	// and mirror reflects to texel 3. -0.375 lies in texel -2, which mirror reflects to texel 1.
	assert_eq!(read_f32s(&buffer, 4), vec![3.0, 0.0, 3.0, 1.0]);
}

#[test]
fn gather_returns_the_texel_quad_in_platform_order() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		let quad: vec4f = gather(texture_sampler, vec2f(0.5, 0.5));
		let layer_quad: vec4f = gather(array_sampler, vec2f(0.5, 0.5), 1);
		buff.x = quad.x;
		buff.y = quad.y;
		buff.z = quad.z;
		buff.w = quad.w;
		buff.layer_x = layer_quad.x;
	}
	"#;
	let mut program = buffer_root(
		&builtins,
		"buff",
		2,
		&[("x", "f32"), ("y", "f32"), ("z", "f32"), ("w", "f32"), ("layer_x", "f32")],
	);
	let texture_sampler_name = program.intern("texture_sampler");
	program.add_to_root(Node::binding(
		texture_sampler_name,
		BindingTypes::CombinedImageSampler {
			format: String::new(),
			texels: None,
			sampler: None,
		},
		1,
		true,
		false,
	));
	let array_sampler_name = program.intern("array_sampler");
	program.add_to_root(Node::binding(
		array_sampler_name,
		BindingTypes::CombinedImageSampler {
			format: "ArrayTexture2D".to_string(),
			texels: None,
			sampler: None,
		},
		0,
		true,
		false,
	));
	let executable = compile_test_program(script, program);
	let mut texture = Texture::new(2, 2).expect("Expected texture allocation");
	write_texture(
		&mut texture,
		&[
			([0, 0], [1.0, 0.0, 0.0, 1.0]),
			([1, 0], [7.0, 0.0, 0.0, 1.0]),
			([0, 1], [3.0, 0.0, 0.0, 1.0]),
			([1, 1], [5.0, 0.0, 0.0, 1.0]),
		],
	);
	let mut array = Texture::new_3d(2, 2, 2).expect("Expected array texture allocation");
	array
		.write_3d([0, 1, 1], [9.0, 0.0, 0.0, 1.0])
		.expect("Expected array texel write");
	let mut buffer = executable.buffer(ResourceSlot::new(2));
	let mut descriptors = executable.bindings();
	descriptors.bind_texture(ResourceSlot::new(1), &mut texture);
	descriptors.bind_texture(ResourceSlot::new(0), &mut array);
	descriptors.bind_buffer(ResourceSlot::new(2), &mut buffer);
	executable
		.run_main(&mut descriptors)
		.expect("Expected gather execution to succeed");

	// The quad around the center: x and y from the second row, left then right, z and w from the first, right then
	// left; the array layer reads its own texels.
	assert_eq!(read_f32s(&buffer, 5), vec![3.0, 5.0, 7.0, 1.0, 9.0]);
}

#[test]
fn image_atomics_keep_the_maximum_and_return_the_previous_texel() {
	let builtins = crate::Builtins::new();
	let script = r#"
	depths: descriptor<{ type: StorageImage<r32ui>, binding: 0, access: read_write }>;
	main: fn () -> void {
		let first: u32 = image_atomic_max(depths, vec2u(0, 0), 5);
		let second: u32 = image_atomic_max(depths, vec2u(0, 0), 3);
		image_atomic_max(depths, vec2u(1, 0), first);
		image_atomic_or(depths, vec2u(2, 0), second);
		write_u32(depths, vec2u(3, 0), second + 1);
	}
	"#;

	let executable = compile_test_program(script, crate::Program::new(&builtins));
	let mut depths = Texture::new(4, 1).expect("Expected texture allocation");
	for (x, value) in [(0, 4), (1, 0), (2, 8), (3, 0)] {
		depths.write_u32([x, 0], value).expect("Expected texel write");
	}
	let mut descriptors = executable.bindings();
	descriptors.bind_image(ResourceSlot::new(0), &mut depths);
	executable.run_main(&mut descriptors).expect("Expected execution to succeed");

	// The texel keeps the largest value, a smaller one leaves it, and each atomic returns the texel it replaced.
	let texel = |x| depths.fetch_u32([x, 0]).expect("Expected texel fetch");
	assert_eq!(texel(0), 5);
	assert_eq!(texel(1), 4);
	assert_eq!(texel(2), 8 | 5);
	assert_eq!(texel(3), 6);
}

#[test]
fn executable_program_writes_through_an_indexed_storage_image_array() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		let index: u32 = 2;
		write(images[index], vec2u(0, 0), vec4f(0.25, 0.5, 0.75, 1.0));
	}
	"#;

	let mut program = Program::new(&builtins);
	let images_name = program.intern("images");
	program.add_to_root(Node::binding_array(
		images_name,
		BindingTypes::Image {
			format: Some("rgba8".to_string()),
			layered: false,
		},
		0,
		false,
		true,
		3,
	));

	let executable = compile_test_program(script, program);

	let mut images = [
		Texture::new(1, 1).expect("Expected texture allocation"),
		Texture::new(1, 1).expect("Expected texture allocation"),
		Texture::new(1, 1).expect("Expected texture allocation"),
	];

	let mut descriptors = executable.bindings();
	for (element, image) in images.iter_mut().enumerate() {
		descriptors.bind_image(ResourceSlot::new(0 + element as u32), image);
	}
	executable.run_main(&mut descriptors).expect("Expected execution to succeed");

	assert_eq!(images[2].fetch([0, 0]).expect("Expected image fetch"), [0.25, 0.5, 0.75, 1.0]);
	assert_ne!(images[0].fetch([0, 0]).expect("Expected image fetch"), [0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn thread_layer_reads_the_invocation_third_grid_coordinate() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		write(images[thread_layer()], vec2u(0, 0), vec4f(0.25, 0.5, 0.75, 1.0));
	}
	"#;

	let mut program = Program::new(&builtins);
	let images_name = program.intern("images");
	program.add_to_root(Node::binding_array(
		images_name,
		BindingTypes::Image {
			format: Some("rgba8".to_string()),
			layered: false,
		},
		0,
		false,
		true,
		2,
	));
	let executable = compile_test_program(script, program);
	let mut images = [
		Texture::new(1, 1).expect("Expected texture allocation"),
		Texture::new(1, 1).expect("Expected texture allocation"),
	];
	let mut descriptors = executable.bindings();
	for (element, image) in images.iter_mut().enumerate() {
		descriptors.bind_image(ResourceSlot::new(element as u32), image);
	}
	executable
		.run_lane(
			&mut descriptors,
			&ExecutionConfig::default(),
			Lane {
				thread_layer: 1,
				..Lane::default()
			},
		)
		.expect("Expected execution to succeed");

	assert_eq!(images[1].fetch([0, 0]).expect("Expected image fetch"), [0.25, 0.5, 0.75, 1.0]);
	assert_ne!(images[0].fetch([0, 0]).expect("Expected image fetch"), [0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn executable_program_writes_a_pixel_to_a_bound_image() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		write(image, vec2u(1, 0), vec4f(0.25, 0.5, 0.75, 1.0));
	}
	"#;

	let mut program = Program::new(&builtins);
	let image_name = program.intern("image");
	program.add_to_root(Node::binding(
		image_name,
		BindingTypes::Image {
			format: Some("rgba8".to_string()),
			layered: false,
		},
		0,
		false,
		true,
	));

	let executable = compile_test_program(script, program);

	let image_slot = ResourceSlot::new(0);
	let mut image = Texture::new(2, 2).expect("Expected texture allocation");

	let mut descriptors = executable.bindings();
	descriptors.bind_image(image_slot, &mut image);
	executable.run_main(&mut descriptors).expect("Expected execution to succeed");

	assert_eq!(image.fetch([1, 0]).expect("Expected image fetch"), [0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn texture_descriptor_handles_flow_through_function_parameters() {
	let builtins = crate::Builtins::new();
	let script = r#"
	read_source: fn (source: Texture2D) -> vec4f {
		return fetch(source, vec2u(0, 0));
	}
	main: fn () -> void {
		result.color = read_source(source_texture);
	}
	"#;
	let mut program = buffer_root(&builtins, "result", 1, &[("color", "vec4f")]);
	let source_texture_name = program.intern("source_texture");
	program.add_to_root(Node::binding(
		source_texture_name,
		BindingTypes::CombinedImageSampler {
			format: String::new(),
			texels: None,
			sampler: None,
		},
		0,
		true,
		false,
	));
	let executable = compile_test_program(script, program);
	let mut texture = Texture::new(1, 1).expect("Expected texture");
	texture.write([0, 0], [0.25, 0.5, 0.75, 1.0]).expect("Expected texel write");
	let mut result = executable.buffer(ResourceSlot::new(1));
	let mut descriptors = executable.bindings();
	descriptors.bind_texture(ResourceSlot::new(0), &mut texture);
	descriptors.bind_buffer(ResourceSlot::new(1), &mut result);
	executable
		.run_main(&mut descriptors)
		.expect("Expected descriptor-handle execution");

	assert_eq!(
		result.read("color").expect("Expected color"),
		Value::Vec4F([0.25, 0.5, 0.75, 1.0])
	);
}

#[test]
fn parsed_texture_descriptor_arrays_select_runtime_resources() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(TEXTURE_DESCRIPTOR_ARRAY_SHADER, crate::Program::new(&builtins));
	let colors = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.5], [0.0, 0.0, 1.0, 0.25]];
	let mut textures = colors.map(|color| {
		let mut texture = Texture::new(1, 1).expect("Expected texture allocation");
		texture.write([0, 0], color).expect("Expected texel write");
		texture
	});
	for index in [2, 0, 1] {
		let mut descriptors = executable.bindings();
		// Inactive array elements need no host texture for this invocation.
		descriptors.bind_texture(ResourceSlot::new(index), &mut textures[index as usize]);
		descriptors.set_input(0, Value::U32(index));
		descriptors.set_input(1, Value::Vec2F([0.5, 0.5]));
		executable
			.run_main(&mut descriptors)
			.expect("Expected indexed texture sampling");
		assert_eq!(descriptors.output(0), Some(Value::Vec4F(colors[index as usize])));
	}
}

#[test]
fn texture_descriptor_array_indices_stay_inside_the_declared_range() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(TEXTURE_DESCRIPTOR_ARRAY_SHADER, crate::Program::new(&builtins));
	let mut adjacent_texture = Texture::new(1, 1).expect("Expected texture allocation");
	let mut descriptors = executable.bindings();
	// A bound resource after the array must remain inaccessible through its index.
	descriptors.bind_texture(ResourceSlot::new(3), &mut adjacent_texture);
	descriptors.set_input(0, Value::U32(3));
	descriptors.set_input(1, Value::Vec2F([0.5, 0.5]));
	assert_eq!(
		executable.run_main(&mut descriptors),
		Err(VmError::DescriptorArrayIndexOutOfBounds {
			slot: ResourceSlot::new(0),
			index: 3,
			count: 3
		})
	);
}
