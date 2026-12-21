//! Tests of texture reads, samplers, and storage images.

use super::*;

const RAMP_2X2: [[f32; 4]; 4] = [
	[1.0, 0.0, 0.0, 1.0],
	[7.0, 0.0, 0.0, 1.0],
	[3.0, 0.0, 0.0, 1.0],
	[5.0, 0.0, 0.0, 1.0],
];

fn texture_2x2(texels: [[f32; 4]; 4]) -> Texture {
	let mut texture = Texture::new(2, 2).unwrap();
	let entries: Vec<_> = [[0, 0], [1, 0], [0, 1], [1, 1]].into_iter().zip(texels).collect();
	write_texture(&mut texture, &entries);
	texture
}

fn add_sampler_binding(program: &mut Program<'_>, name: &str, format: &str, slot: u32) {
	let name = program.intern(name);
	program.add_to_root(Node::binding(
		name,
		BindingTypes::CombinedImageSampler {
			format: format.to_string(),
			texels: None,
			sampler: None,
		},
		slot,
		true,
		false,
	));
}

#[test]
fn combined_texture_reads_use_the_bound_sampler() {
	let builtins = Builtins::new();
	let channels = [
		[0.0, 8.0, 2.0, 1.0],
		[2.0, 6.0, 4.0, 1.0],
		[6.0, 4.0, 8.0, 1.0],
		[8.0, 2.0, 6.0, 1.0],
	];
	let lod = "texture_lod(texture_sampler, vec2f(0.5, 0.5), 0.0)";
	for (expr, texels, sampler, expected) in [
		("fetch(texture_sampler, vec2u(1, 0))", RAMP_2X2, Sampler::default(), [7.0, 0.0, 0.0, 1.0]),
		("sample(texture_sampler, vec2f(0.5, 0.5)) * 2.0", RAMP_2X2, Sampler::default(), [8.0, 0.0, 0.0, 2.0]),
		(lod, channels, Sampler::new(Reduction::Average), [4.0, 5.0, 5.0, 1.0]),
		(lod, channels, Sampler::new(Reduction::Min), [0.0, 2.0, 2.0, 1.0]),
		(lod, channels, Sampler::new(Reduction::Max), [8.0, 8.0, 8.0, 1.0]),
		("vec4f(texture_lod(texture_sampler, vec2f(0.74, 0.26), 0.0).x, texture_lod(texture_sampler, vec2f(1.5, -0.5), 0.0).x, 0.0, 0.0)", RAMP_2X2, Sampler::nearest(), [7.0, 7.0, 0.0, 0.0]),
		("vec4f(downsample_min(texture_sampler, vec2f(0.5, 0.5), 0.0), downsample_max(texture_sampler, vec2f(0.5, 0.5), 0.0), 0.0, 0.0)", RAMP_2X2, Sampler::new(Reduction::Average), [1.0, 7.0, 0.0, 0.0]),
	] {
		let mut program = buffer_root(&builtins, "buff", 1, &[("value", "vec4f")]);
		add_sampler_binding(&mut program, "texture_sampler", "", 0);
		let executable = compile_test_program(&format!("main: fn () -> void {{ buff.value = {expr}; }}"), program);
		let mut texture = texture_2x2(texels);
		let mut buffer = executable.buffer(ResourceSlot::new(1));
		let mut descriptors = executable.bindings();
		descriptors.bind_texture_with_sampler(ResourceSlot::new(0), &mut texture, sampler);
		descriptors.bind_buffer(ResourceSlot::new(1), &mut buffer);
		executable.run_main(&mut descriptors).unwrap();
		assert_eq!(read_f32s(&buffer, 4), expected, "{expr} with {sampler:?}");
	}
}

#[test]
fn declared_samplers_replace_the_sampler_the_application_binds() {
	let builtins = Builtins::new();
	let script = r#"
	farthest: sampler<{ mip_filter: nearest, reduction: min }>;
	nearest_texel: sampler<{ filter: nearest }>;
	reduced: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: farthest }>;
	point: descriptor<{ type: Texture2D, binding: 1, access: read, sampler: nearest_texel }>;
	main: fn () -> void {
		buff.minimum = texture_lod(reduced, vec2f(0.5, 0.5), 0.0).x;
		buff.texel = texture_lod(point, vec2f(0.75, 0.25), 0.0).x;
	}"#;
	let executable = compile_test_program(script, buffer_root(&builtins, "buff", 2, &[("minimum", "f32"), ("texel", "f32")]));
	let (mut reduced, mut point) = (texture_2x2(RAMP_2X2), texture_2x2(RAMP_2X2));
	let mut buffer = executable.buffer(ResourceSlot::new(2));
	let mut descriptors = executable.bindings();
	descriptors.bind_texture_with_sampler(ResourceSlot::new(0), &mut reduced, Sampler::new(Reduction::Average));
	descriptors.bind_texture_with_sampler(ResourceSlot::new(1), &mut point, Sampler::new(Reduction::Average));
	descriptors.bind_buffer(ResourceSlot::new(2), &mut buffer);
	executable.run_main(&mut descriptors).unwrap();
	assert_eq!(read_f32s(&buffer, 2), vec![1.0, 7.0]);
}

#[test]
fn declared_sampler_addresses_resolve_coordinates_outside_the_image() {
	let builtins = Builtins::new();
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
	}"#;
	let program = buffer_root(&builtins, "buff", 3, &[("clamp", "f32"), ("repeat", "f32"), ("mirror", "f32"), ("mirror_below", "f32")]);
	let executable = compile_test_program(script, program);
	let texels = [0, 1, 2, 3].map(|x| ([x, 0], [x as f32, 0.0, 0.0, 1.0]));
	let mut textures = [0; 3].map(|_| {
		let mut t = Texture::new(4, 1).unwrap();
		write_texture(&mut t, &texels);
		t
	});
	let mut buffer = executable.buffer(ResourceSlot::new(3));
	let mut descriptors = executable.bindings();
	for (slot, texture) in textures.iter_mut().enumerate() {
		descriptors.bind_texture_with_sampler(ResourceSlot::new(slot as u32), texture, Sampler::nearest());
	}
	descriptors.bind_buffer(ResourceSlot::new(3), &mut buffer);
	executable.run_main(&mut descriptors).unwrap();
	assert_eq!(read_f32s(&buffer, 4), vec![3.0, 0.0, 3.0, 1.0]);
}

#[test]
fn gather_returns_the_texel_quad_in_platform_order() {
	let builtins = Builtins::new();
	let script = r#"
	main: fn () -> void {
		let quad: vec4f = gather(texture_sampler, vec2f(0.5, 0.5));
		let layer_quad: vec4f = gather(array_sampler, vec2f(0.5, 0.5), 1);
		buff.x = quad.x; buff.y = quad.y; buff.z = quad.z; buff.w = quad.w;
		buff.layer_x = layer_quad.x;
	}"#;
	let mut program = buffer_root(&builtins, "buff", 2, &[("x", "f32"), ("y", "f32"), ("z", "f32"), ("w", "f32"), ("layer_x", "f32")]);
	add_sampler_binding(&mut program, "texture_sampler", "", 1);
	add_sampler_binding(&mut program, "array_sampler", "ArrayTexture2D", 0);
	let executable = compile_test_program(script, program);

	let mut texture = texture_2x2(RAMP_2X2);
	let mut array = Texture::new_3d(2, 2, 2).unwrap();
	array.write_3d([0, 1, 1], [9.0, 0.0, 0.0, 1.0]).unwrap();
	let mut buffer = executable.buffer(ResourceSlot::new(2));
	let mut descriptors = executable.bindings();
	descriptors.bind_texture(ResourceSlot::new(1), &mut texture);
	descriptors.bind_texture(ResourceSlot::new(0), &mut array);
	descriptors.bind_buffer(ResourceSlot::new(2), &mut buffer);
	executable.run_main(&mut descriptors).unwrap();
	assert_eq!(read_f32s(&buffer, 5), vec![3.0, 5.0, 7.0, 1.0, 9.0]);
}

#[test]
fn image_atomics_keep_the_maximum_and_return_the_previous_texel() {
	let executable = compile_source(
		r#"
		depths: descriptor<{ type: StorageImage<r32ui>, binding: 0, access: read_write }>;
		main: fn () -> void {
			let first: u32 = image_atomic_max(depths, vec2u(0, 0), 5);
			let second: u32 = image_atomic_max(depths, vec2u(0, 0), 3);
			image_atomic_max(depths, vec2u(1, 0), first);
			image_atomic_or(depths, vec2u(2, 0), second);
			write_u32(depths, vec2u(3, 0), second + 1);
		}"#,
	);
	let mut depths = Texture::new(4, 1).unwrap();
	for (x, value) in [(0, 4), (1, 0), (2, 8), (3, 0)] {
		depths.write_u32([x, 0], value).unwrap();
	}
	let mut descriptors = executable.bindings();
	descriptors.bind_image(ResourceSlot::new(0), &mut depths);
	executable.run_main(&mut descriptors).unwrap();
	assert_eq!([0, 1, 2, 3].map(|x| depths.fetch_u32([x, 0]).unwrap()), [5, 4, 8 | 5, 6]);
}

#[test]
fn thread_layer_reads_the_invocation_third_grid_coordinate() {
	let builtins = Builtins::new();
	let mut program = Program::new(&builtins);
	let images_name = program.intern("images");
	program.add_to_root(Node::binding_array(
		images_name,
		BindingTypes::Image { format: Some("rgba8".to_string()), shape: crate::ImageShape::Flat },
		0, false, true, 2,
	));
	let executable = compile_test_program(
		"main: fn () -> void { write(images[thread_layer()], vec2u(0, 0), vec4f(0.25, 0.5, 0.75, 1.0)); }",
		program,
	);
	let mut images = [Texture::new(1, 1).unwrap(), Texture::new(1, 1).unwrap()];
	let mut descriptors = executable.bindings();
	for (i, image) in images.iter_mut().enumerate() {
		descriptors.bind_image(ResourceSlot::new(i as u32), image);
	}
	executable
		.run_lane(&mut descriptors, &ExecutionConfig::default(), Lane { thread_layer: 1, ..Lane::default() })
		.unwrap();
	assert_eq!(images[1].fetch([0, 0]).unwrap(), [0.25, 0.5, 0.75, 1.0]);
	assert_ne!(images[0].fetch([0, 0]).unwrap(), [0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn texture_descriptor_handles_flow_through_function_parameters() {
	let builtins = Builtins::new();
	let mut program = buffer_root(&builtins, "result", 1, &[("color", "vec4f")]);
	add_sampler_binding(&mut program, "source_texture", "", 0);
	let executable = compile_test_program(
		"read_source: fn (source: Texture2D) -> vec4f { return fetch(source, vec2u(0, 0)); } main: fn () -> void { result.color = read_source(source_texture); }",
		program,
	);
	let mut texture = Texture::new(1, 1).unwrap();
	texture.write([0, 0], [0.25, 0.5, 0.75, 1.0]).unwrap();
	let mut result = executable.buffer(ResourceSlot::new(1));
	let mut descriptors = executable.bindings();
	descriptors.bind_texture(ResourceSlot::new(0), &mut texture);
	descriptors.bind_buffer(ResourceSlot::new(1), &mut result);
	executable.run_main(&mut descriptors).unwrap();
	assert_eq!(result.read("color"), Ok(Value::Vec4F([0.25, 0.5, 0.75, 1.0])));
}

#[test]
fn parsed_texture_descriptor_arrays_select_runtime_resources() {
	let executable = compile_source(
		r#"
		textures: descriptor<{ type: Texture2D, binding: 0, access: read, count: 3 }>;
		main: fn (pipeline_input: interface { index: u32, uv: vec2f }) -> output { color: vec4f } {
			return { color: sample(textures[pipeline_input.index], pipeline_input.uv) };
		}"#,
	);
	let colors = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.5], [0.0, 0.0, 1.0, 0.25]];
	let mut textures = colors.map(|color| {
		let mut t = Texture::new(1, 1).unwrap();
		t.write([0, 0], color).unwrap();
		t
	});
	for index in [2, 0, 1] {
		let mut descriptors = executable.bindings();
		descriptors.bind_texture(ResourceSlot::new(index), &mut textures[index as usize]);
		descriptors.set_input(0, Value::U32(index));
		descriptors.set_input(1, Value::Vec2F([0.5, 0.5]));
		executable.run_main(&mut descriptors).unwrap();
		assert_eq!(descriptors.output(0), Some(Value::Vec4F(colors[index as usize])));
	}

	let mut adjacent = Texture::new(1, 1).unwrap();
	let mut descriptors = executable.bindings();
	descriptors.bind_texture(ResourceSlot::new(3), &mut adjacent);
	descriptors.set_input(0, Value::U32(3));
	descriptors.set_input(1, Value::Vec2F([0.5, 0.5]));
	assert_eq!(
		executable.run_main(&mut descriptors),
		Err(VmError::DescriptorArrayIndexOutOfBounds { slot: ResourceSlot::new(0), index: 3, count: 3 })
	);
}

#[test]
fn sample_reads_a_layer_of_a_texture_array_descriptor_element() {
	let executable = compile_source(
		r#"
		textures: descriptor<{ type: Texture2DArray, binding: 0, access: read, count: 2 }>;
		main: fn (pipeline_input: interface { index: u32, layer: u32, uv: vec2f }) -> output { color: vec4f } {
			return { color: sample(textures[pipeline_input.index], pipeline_input.uv, pipeline_input.layer) };
		}"#,
	);
	let colors = [
		[[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
		[[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.5]],
	];
	let mut textures = colors.map(|layers| {
		let mut t = Texture::new_3d(1, 1, 2).unwrap();
		for (layer, color) in layers.into_iter().enumerate() {
			t.write_3d([0, 0, layer as u32], color).unwrap();
		}
		t
	});
	for (index, layer) in [(1, 1), (0, 1), (1, 0), (0, 0)] {
		let mut descriptors = executable.bindings();
		descriptors.bind_texture(ResourceSlot::new(index), &mut textures[index as usize]);
		descriptors.set_input(0, Value::U32(index));
		descriptors.set_input(1, Value::U32(layer));
		descriptors.set_input(2, Value::Vec2F([0.5, 0.5]));
		executable.run_main(&mut descriptors).unwrap();
		assert_eq!(descriptors.output(0), Some(Value::Vec4F(colors[index as usize][layer as usize])));
	}
}
