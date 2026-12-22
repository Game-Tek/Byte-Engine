//! BESL analysis and lowering into executable VM instructions.

mod ast;
mod attachments;
mod bools;
mod entry;
mod layers;
mod lowering;
mod when;
mod resolution;
mod samplers;

pub use ast::{
	BindingNode, BindingTypes, Builtins, ConditionalNode, ElseBranch, Expressions, FixedArray, FunctionNode, ImageShape,
	IntrinsicCallNode, LayerNode, MAX_DESCRIPTOR_SETS, MAX_INPUT_ATTACHMENTS, Name, Node, NodeId, NodeMap, NodeSet, Nodes,
	Placement, Program, UnsignedTexels, WhenArm, WhenNode,
};
pub(crate) use ast::{FLOAT_INPUT_ATTACHMENT, UNSIGNED_INPUT_ATTACHMENT, STORAGE_IMAGE_3D, UNSIGNED_TEXTURE_2D, UNSIGNED_TEXTURE_3D};
pub use layers::place_descriptors;
pub use resolution::infer_expression_type;
pub use samplers::{binding_sampler, binding_texels};

pub use crate::LexError;
pub(crate) use crate::parser::UNARY_PRECEDENCE;
pub use crate::parser::{BufferMemoryClass, Operators, UnaryOperators};

/// Links a parsed program under the root of `program`, which supplies the built-in registry from [`Program::new`] and
/// any declarations the host added that the source may reference.
pub(crate) fn lex_with_root<'b>(mut program: Program<'b>, mut node: crate::parser::Node) -> Result<Program<'b>, LexError> {
	crate::signatures::expand_signatures(&mut node)?;
	crate::modules::order_root_modules(&mut node)?;
	node.sort();

	let root = program.root();

	let crate::parser::Nodes::Scope { name, .. } = &node.node else {
		return Err(LexError::invalid(
			"Invalid program root: the parsed node is not a scope. The most likely cause is that the node passed to the lexer is not the root that besl::parse returns.",
		));
	};
	assert_eq!(*name, "root");

	crate::modules::check_unique_names(&node)?;
	let crate::parser::Nodes::Scope { children, .. } = &mut node.node else {
		unreachable!("The program root was checked to be a scope above");
	};

	// Each declaration links against the ones before it, so it can only use the declarations before it.
	let mut lexer = lowering::Lexer::new(&mut program, root);
	for index in 0..children.len() {
		if let crate::parser::Nodes::Sampler { name, state } = children[index].node() {
			lexer.declare_sampler(name, *state);
			continue;
		}
		for declaration in entry::normalize_entry(lexer.program_mut(), &mut children[index], &root)? {
			lexer.program_mut().add_to_root(declaration);
		}
		let child = lexer
			.lex(&children[index])
			.map_err(|error| resolution::explain_declaration_order(error, &children[index..]))?;
		lexer.program_mut()[root].add_child(child);
	}
	drop(lexer);

	// Backends and the VM never see a layer parameter: they read the layers' members as plain declarations.
	layers::record_entry_layers(&mut program, &root)?;
	layers::place_descriptors(&mut program)?;
	layers::erase_layer_parameters(&mut program, &root);

	// Backends and the VM never see a `bool` member: they read the bytes that hold it.
	bools::pack_bool_members(&mut program, &root)?;

	Ok(program)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn link<'a>(builtins: &'a Builtins, source: &str) -> Result<Program<'a>, crate::CompilationError> {
		crate::compile_to_besl(source, Program::new(builtins))
	}

	fn lex<'a>(builtins: &'a Builtins, source: &str) -> Program<'a> {
		link(builtins, source).unwrap_or_else(|error| panic!("`{source}` should link: {error:?}"))
	}

	fn link_error(source: &str) -> String {
		let builtins = Builtins::new();
		match link(&builtins, source).expect_err("invalid source should fail while linking") {
			crate::CompilationError::Lex(LexError::Invalid { message }) => message,
			error => panic!("Expected a detailed linker error, found {error:?}"),
		}
	}

	fn root_child<'a>(program: &'a Program, name: &str) -> &'a Nodes {
		let id = program
			.get_child(program.root(), name)
			.unwrap_or_else(|| panic!("expected root child `{name}`"));
		program[id].node()
	}

	fn main_statements<'a>(program: &'a Program<'_>) -> &'a [NodeId] {
		let main = program.get_main().expect("expected main");
		match program[main].node() {
			Nodes::Function(function) => &function.statements,
			_ => panic!("expected main function"),
		}
	}

	fn io_field<'a>(program: &'a Program, name: &str) -> (Option<&'a str>, u8, bool) {
		match root_child(program, name) {
			Nodes::Input {
				format,
				location,
				per_primitive,
				..
			} => (program.name(*format), *location, *per_primitive),
			Nodes::Output { format, location, .. } => (program.name(*format), *location, false),
			_ => panic!("expected stage I/O `{name}`"),
		}
	}

	fn assert_fails(source: &str, expected: &[&str]) {
		let builtins = Builtins::new();
		let error = format!("{:?}", link(&builtins, source).expect_err(&format!("`{source}` should not link")));
		for part in expected {
			assert!(error.contains(part), "`{source}` failed without `{part}`: {error}");
		}
	}

	fn assert_invalid_with_doc(cases: &[(&str, &str)], doc: &str) {
		for (source, expected) in cases {
			let message = link_error(source);
			assert!(message.contains(expected), "`{source}` should fail with `{expected}`, got `{message}`");
			assert!(message.contains(doc), "`{message}` should link `{doc}`");
		}
	}

	#[cfg(target_pointer_width = "64")]
	#[test]
	#[should_panic(expected = "resource array exceeds u32::MAX elements")]
	fn binding_array_rejects_count_larger_than_flat_metadata() {
		let builtins = Builtins::new();
		let mut program = Program::new(&builtins);
		let name = program.intern("textures");
		Node::binding_array(
			name,
			BindingTypes::CombinedImageSampler { format: String::new(), texels: None, sampler: None },
			0, true, false, (u32::MAX as usize) + 1,
		);
	}

	#[test]
	fn sample_takes_a_layer_of_a_texture_array_descriptor_element() {
		let builtins = Builtins::new();
		let program = lex(&builtins, r#"
			SpriteTextures: layer { sprite_textures: descriptor<{ type: Texture2DArray, binding: 0, access: read, count: 1024 }>; }
			main: fn (pipeline_input: interface { texture_index: u32, layer: u32, uv: vec2f }, sprite_textures: SpriteTextures) -> void {
				let color: vec4f = sample(sprite_textures.sprite_textures[pipeline_input.texture_index], pipeline_input.uv, pipeline_input.layer);
				color;
			}
		"#);
		let Nodes::Expression(Expressions::Operator { right, .. }) = program[main_statements(&program)[0]].node() else {
			panic!("expected color assignment");
		};
		let Nodes::Expression(Expressions::IntrinsicCall(call)) = program[right].node() else {
			panic!("expected sample call");
		};
		let Nodes::Intrinsic { name, elements, .. } = program[call.intrinsic].node() else {
			panic!("expected intrinsic");
		};
		let params = elements.iter().filter(|e| matches!(program[*e].node(), Nodes::Parameter { .. })).count();
		assert_eq!((program.text(*name), params, call.arguments.len()), ("sample", 3, 3));
	}

	#[test]
	fn source_descriptors_lower_to_existing_flat_binding_types() {
		let builtins = Builtins::new();
		let program = lex(&builtins, r#"
			Data: struct { value: u32, weight: f32, }
			data: descriptor<{ type: Data, binding: 0, access: read_write, memory: device }>;
			texture: descriptor<{ type: Texture2D, binding: 1, access: read }>;
			texture_array: descriptor<{ type: Texture2DArray, binding: 2, access: read, count: 16 }>;
			volume: descriptor<{ type: Texture3D, binding: 3, access: read }>;
			result: descriptor<{ type: StorageImage<rgba16f>, binding: 4, access: write }>;
			unformatted_result: descriptor<{ type: StorageImage, binding: 5, access: write }>;
			main: fn () -> void { data.value = data.value; }
		"#);

		assert!(matches!(
			root_child(&program, "data"),
			Nodes::Binding(b) if b.slot == 0 && b.read && b.write && b.memory_class == BufferMemoryClass::Device && b.count.is_none()
				&& matches!(&b.r#type, BindingTypes::Buffer { members } if members.iter().map(|m| program.name(*m)).collect::<Vec<_>>() == [Some("value"), Some("weight")])
		));
		assert!(matches!(
			root_child(&program, "texture"),
			Nodes::Binding(b) if b.slot == 1 && b.read && !b.write
				&& matches!(&b.r#type, BindingTypes::CombinedImageSampler { format, .. } if format.is_empty())
		));
		assert!(matches!(
			root_child(&program, "texture_array"),
			Nodes::Binding(b) if b.slot == 2 && b.count.is_some_and(|c| c.get() == 16)
				&& matches!(&b.r#type, BindingTypes::CombinedImageSampler { format, .. } if format == "ArrayTexture2D")
		));
		assert!(matches!(
			root_child(&program, "volume"),
			Nodes::Binding(b) if matches!(&b.r#type, BindingTypes::CombinedImageSampler { format, .. } if format == "Texture3D")
		));
		assert!(matches!(
			root_child(&program, "result"),
			Nodes::Binding(b) if b.slot == 4 && !b.read && b.write
				&& matches!(&b.r#type, BindingTypes::Image { format, shape: crate::ImageShape::Flat } if format.as_deref() == Some("rgba16f"))
		));
		assert!(matches!(
			root_child(&program, "unformatted_result"),
			Nodes::Binding(b) if b.slot == 5 && !b.read && b.write
				&& matches!(&b.r#type, BindingTypes::Image { format: None, shape: crate::ImageShape::Flat })
		));
	}

	#[test]
	fn structural_sprite_entry_points_lower_to_the_flat_semantic_abi() {
		let builtins = Builtins::new();
		let vertex = lex(&builtins, r#"
			main: fn (input: StageInput) -> interface { uv: vec2f, instance_index: u32 } {
				let uv: vec2f = vec2f(1.0 - f32(input.vertex_index & 1), f32(input.vertex_index >> 1));
				return { uv, instance_index: input.instance_index };
			}
		"#);
		let fragment = lex(&builtins, r#"
			Instance: struct { position: vec3f, sprite_id: u32, }
			sprites: descriptor<{ type: Texture2DArray, binding: 0, access: read }>;
			instances: descriptor<{ type: Instance[], binding: 1, access: read }>;
			main: fn (input: StageInput, pipeline_input: interface { instance_index: u32, uv: vec2f }) -> output { color: vec4f } {
				let instance: Instance = instances[pipeline_input.instance_index];
				let color: vec4f = sample(sprites, pipeline_input.uv, instance.sprite_id);
				return { color };
			}
		"#);

		for program in [&vertex, &fragment] {
			assert_eq!(io_field(program, "_besl_interface_instance_index").1, 0);
			assert_eq!(io_field(program, "_besl_interface_uv").1, 1);
		}
		assert!(matches!(
			root_child(&fragment, "instances"),
			Nodes::Binding(b) if matches!(b.r#type, BindingTypes::BufferArray { element, .. } if fragment.name(element) == Some("Instance"))
		));
		assert_eq!(io_field(&fragment, "_besl_output_color").1, 0);
	}

	#[test]
	fn primitive_interface_fields_lower_to_per_primitive_inputs() {
		let builtins = Builtins::new();
		let fragment = lex(&builtins, r#"
			main: fn (pipeline_input: interface { uv: vec2f, instance_index: primitive<u32> }) -> output { color: vec4f } {
				return { color: vec4f(pipeline_input.uv.x, f32(pipeline_input.instance_index), 0.0, 1.0) };
			}
		"#);
		assert_eq!(io_field(&fragment, "_besl_interface_instance_index"), (Some("u32"), 0, true));
		assert_eq!(io_field(&fragment, "_besl_interface_uv"), (Some("vec2f"), 1, false));
	}

	#[test]
	fn render_target_array_index_lowers_to_a_layer_output_that_takes_no_varying_location() {
		let builtins = Builtins::new();
		let vertex = lex(&builtins, r#"
			main: fn (input: StageInput) -> interface { position: vec4f, render_target_array_index: u32, uv: vec2f } {
				let layer: u32 = input.instance_index;
				return { position: vec4f(0.0, 0.0, 0.0, 1.0), render_target_array_index: layer, uv: vec2f(0.0, 1.0) };
			}
		"#);
		let fragment = lex(&builtins, r#"
			main: fn (pipeline_input: interface { uv: vec2f }) -> output { color: vec4f } {
				return { color: vec4f(pipeline_input.uv.x, pipeline_input.uv.y, 0.0, 1.0) };
			}
		"#);

		assert_eq!(io_field(&vertex, crate::STRUCTURAL_RENDER_TARGET_ARRAY_INDEX_OUTPUT).0, Some("u32"));
		assert_eq!(io_field(&vertex, "_besl_interface_uv"), (Some("vec2f"), 0, false));
		assert_eq!(io_field(&fragment, "_besl_interface_uv"), (Some("vec2f"), 0, false));
	}

	#[test]
	fn storage_image_arrays_are_one_layered_image() {
		let builtins = Builtins::new();
		let program = lex(&builtins, "faces: descriptor<{ type: StorageImageArray<rgba16f>, binding: 0, access: write }>; main: fn (input: StageInput) -> void { write(faces[input.thread_layer], input.thread_id, vec4f(1.0, 1.0, 1.0, 1.0)); }");
		assert!(matches!(
			root_child(&program, "faces"),
			Nodes::Binding(b) if b.count.is_none()
				&& matches!(&b.r#type, BindingTypes::Image { format, shape: crate::ImageShape::Layered } if format.as_deref() == Some("rgba16f"))
		));
	}

	/// Verifies a `StorageImage3D` is one volume image whose intrinsics take a `vec3u` texel.
	#[test]
	fn storage_image_3d_is_a_volume_addressed_by_three_coordinates() {
		let builtins = Builtins::new();
		let program = lex(&builtins, "cells: descriptor<{ type: StorageImage3D<rgba16f>, binding: 0, access: read_write }>; main: fn (input: StageInput) -> void { let size: vec3u = image_size(cells); let cell: vec3u = vec3u(input.thread_id.x, input.thread_id.y, input.thread_layer); let old: vec4f = image_load(cells, cell); write(cells, cell, old); }");
		assert!(matches!(
			root_child(&program, "cells"),
			Nodes::Binding(b) if b.count.is_none()
				&& matches!(&b.r#type, BindingTypes::Image { format, shape: crate::ImageShape::Volume } if format.as_deref() == Some("rgba16f"))
		));
	}

	#[test]
	fn texture_descriptors_take_the_state_of_the_sampler_they_name() {
		let builtins = Builtins::new();
		let program = lex(&builtins, r#"
			farthest_depth: sampler<{ filter: linear, mip_filter: nearest, reduction: min }>;
			pyramid: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: farthest_depth }>;
			layers: descriptor<{ type: Texture2DArray, binding: 1, access: read, sampler: farthest_depth }>;
			albedo: descriptor<{ type: Texture2D, binding: 2, access: read }>;
			main: fn () -> void {
				let depth: f32 = texture_lod(pyramid, vec2f(0.5, 0.5), 1.0).x;
				let layer_depth: f32 = downsample_min(pyramid, vec2f(0.5, 0.5), 0.0);
				let color: vec4f = sample(albedo, vec2f(0.5, 0.5));
				depth; layer_depth; color;
			}
		"#);
		let sampler = |name: &str| match root_child(&program, name) {
			Nodes::Binding(b) => match &b.r#type {
				BindingTypes::CombinedImageSampler { sampler, .. } => *sampler,
				_ => panic!("expected texture binding {name}"),
			},
			_ => panic!("expected texture binding {name}"),
		};
		let expected = crate::SamplerState {
			mip_filter: crate::sampler::Filter::Nearest,
			reduction: crate::sampler::Reduction::Min,
			..Default::default()
		};
		assert_eq!(sampler("pyramid"), Some(expected));
		assert_eq!(sampler("layers"), Some(expected));
		assert_eq!(sampler("albedo"), None);
		assert!(program.get_child(program.root(), "farthest_depth").is_none());
	}

	#[test]
	fn integer_texture_descriptors_carry_their_texel_format() {
		let builtins = Builtins::new();
		let program = lex(&builtins, r#"
			masks_texels: sampler<{ filter: nearest, mip_filter: nearest }>;
			packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read }>;
			masks: descriptor<{ type: Texture3D<r16ui>, binding: 1, access: read, sampler: masks_texels }>;
			bytes: descriptor<{ type: Texture2D<r8ui>, binding: 2, access: read }>;
			albedo: descriptor<{ type: Texture2D, binding: 3, access: read }>;
			main: fn () -> void {
				let texel: vec4u = texture_lod(packed, vec2f(0.5, 0.5), 1.0);
				let mask: vec4u = texture_lod(masks, vec3f(0.5, 0.5, 0.5));
				let quad: vec4u = gather(bytes, vec2f(0.5, 0.5));
				let first: vec4u = fetch(packed, vec2u(0, 0));
				let color: vec4f = texture_lod(albedo, vec2f(0.5, 0.5), 1.0);
				texel; mask; quad; first; color;
			}
		"#);
		let texture = |name: &str| match root_child(&program, name) {
			Nodes::Binding(b) => match &b.r#type {
				BindingTypes::CombinedImageSampler { format, texels, .. } => (format.as_str(), *texels),
				_ => panic!("expected texture binding {name}"),
			},
			_ => panic!("expected texture binding {name}"),
		};
		assert_eq!(texture("packed"), ("", Some(UnsignedTexels::R32)));
		assert_eq!(texture("masks"), ("Texture3D", Some(UnsignedTexels::R16)));
		assert_eq!(texture("bytes"), ("", Some(UnsignedTexels::R8)));
		assert_eq!(texture("albedo"), ("", None));
	}

	#[test]
	fn integer_textures_reject_filtered_reads_and_float_formats() {
		assert_invalid_with_doc(
			&[
				("colors: descriptor<{ type: Texture2D<rgba16f>, binding: 0, access: read }>; main: fn () -> void {}", "Texture2D<rgba16f> isn't an integer texture format"),
				("blended: sampler<{ filter: linear, mip_filter: nearest }>; packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read, sampler: blended }>; main: fn () -> void {}", "is an integer texture, but its sampler `blended` filters or reduces"),
				("levels: sampler<{ filter: nearest }>; packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read, sampler: levels }>; main: fn () -> void {}", "is an integer texture, but its sampler `levels` filters or reduces"),
				("packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read }>; main: fn () -> void { sample(packed, vec2f(0.5, 0.5)); }", "`sample` can't read an integer texture"),
				("packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read }>; main: fn () -> void { texture_lod(packed, vec2f(0.5, 0.5)); }", "`texture_lod` can't read an integer texture"),
				("packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read }>; main: fn () -> void { downsample_max(packed, vec2f(0.5, 0.5), 0.0); }", "`downsample_max` can't read an integer texture"),
				("packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read }>; read: fn (texture: Texture2D) -> vec4f { return fetch(texture, vec2u(0, 0)); } main: fn () -> void { read(packed); }", "Function `read` takes an integer texture"),
			],
			"reference/besl/interface#integer-textures",
		);
	}

	#[test]
	fn input_attachment_descriptors_carry_their_attachment_and_texels() {
		let builtins = Builtins::new();
		let program = lex(&builtins, r#"
			albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0 }>;
			packed_normal: descriptor<{ type: InputAttachment<r32ui>, binding: 1, access: read, attachment: 3 }>;
			main: fn () -> void { let color: vec4f = load(albedo); let normal: vec4u = load(packed_normal); color; normal; }
		"#);
		let attachment = |name: &str| match root_child(&program, name) {
			Nodes::Binding(b) => b.r#type.clone(),
			_ => panic!("expected input attachment binding {name}"),
		};
		assert_eq!(attachment("albedo"), BindingTypes::InputAttachment { texels: None, attachment: 0 });
		assert_eq!(attachment("packed_normal"), BindingTypes::InputAttachment { texels: Some(UnsignedTexels::R32), attachment: 3 });
	}

	#[test]
	fn input_attachments_reject_invalid_declarations_and_reads() {
		assert_invalid_with_doc(
			&[
				("albedo: descriptor<{ type: InputAttachment, binding: 0, access: read }>; main: fn () -> void {}", "Input attachment descriptor is missing `attachment`"),
				("albedo: descriptor<{ type: Texture2D, binding: 0, access: read, attachment: 0 }>; main: fn () -> void {}", "Descriptor `albedo` declares `attachment`, but it isn't an input attachment"),
				("albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 8 }>; main: fn () -> void {}", "Input attachment index 8 is out of range"),
				("albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0 }>; normal: descriptor<{ type: InputAttachment<r32ui>, binding: 1, access: read, attachment: 0 }>; main: fn () -> void { load(albedo); load(normal); }", "Input attachments `albedo` and `normal` both read attachment 0"),
				("albedo: descriptor<{ type: InputAttachment, binding: 0, access: read_write, attachment: 0 }>; main: fn () -> void {}", "Input attachment `albedo` declares write access"),
				("albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0, count: 2 }>; main: fn () -> void {}", "Input attachment `albedo` declares a `count`"),
				("albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0, memory: device }>; main: fn () -> void {}", "Input attachment `albedo` declares a `memory` class"),
				("texels: sampler<{ filter: nearest, mip_filter: nearest }>; albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0, sampler: texels }>; main: fn () -> void {}", "Input attachment `albedo` declares a `sampler`"),
				("albedo: descriptor<{ type: InputAttachment<rgba16f>, binding: 0, access: read, attachment: 0 }>; main: fn () -> void {}", "InputAttachment<rgba16f> isn't an input attachment format"),
				("albedo: descriptor<{ type: Texture2D, binding: 0, access: read }>; main: fn () -> void { load(albedo); }", "`load` reads a resource that isn't an input attachment"),
			],
			"reference/besl/interface#input-attachments",
		);
	}

	#[test]
	fn source_task_storage_and_stage_interfaces_link_without_injected_rust_nodes() {
		let builtins = Builtins::new();
		let program = lex(&builtins, r#"
			instance_index: input<u32, 0>;
			primitive_index: output<u32, 1>;
			visible_meshlets: task_payload<u32, 32>;
			visible_count: workgroup<atomicu32>;
			scratch: workgroup<f32, 64>;
			main: fn () -> void {
				let position: u32 = thread_position();
				visible_meshlets[thread_idx()] = position;
				atomic_store(visible_count, position);
				workgroup_barrier();
				set_task_mesh_output_count(atomic_load(visible_count));
				primitive_index = instance_index;
			}
		"#);
		let payload = root_child(&program, "visible_meshlets");
		assert!(matches!(payload, Nodes::TaskPayload { count, format, .. } if count.get() == 32 && program.name(*format) == Some("u32")));
		assert!(payload.is_indexable(&program));
		assert!(matches!(root_child(&program, "visible_count"), Nodes::Workgroup { format, .. } if program.name(*format) == Some("atomicu32")));
		let scratch = root_child(&program, "scratch");
		assert!(matches!(scratch, Nodes::Workgroup { format, count: Some(c), .. } if c.get() == 64 && program.name(*format) == Some("f32")));
		assert!(scratch.is_indexable(&program));
		assert!(program.get_main().is_some());
	}

	#[test]
	fn recursive_function_calls_link_to_their_function() {
		let builtins = Builtins::new();
		let program = lex(&builtins, "count: fn (n: u32) -> u32 { return count(n); }");
		let count = program.get_child(program.root(), "count").expect("count");
		let Nodes::Function(function) = program[count].node() else { panic!("expected fn") };
		let Nodes::Expression(Expressions::Return { value: Some(value) }) = program[function.statements[0]].node() else { panic!("expected return") };
		let Nodes::Expression(Expressions::FunctionCall { function, .. }) = program[value].node() else { panic!("expected call") };
		assert_eq!(*function, count);
	}

	#[test]
	fn declarations_use_only_the_declarations_before_them() {
		let builtins = Builtins::new();
		let link_all = |declarations: &[&str]| link(&builtins, &declarations.join("\n"));
		let data = "Data: struct { count: u32, }\ndata: descriptor<{ type: Data, binding: 0, access: read }>;";
		let cases = [
			("caller: fn () -> f32 { return helper(); }", "helper: fn () -> f32 { return 1.0; }", "`caller` uses `helper`, which is declared after it."),
			("scaled: fn () -> f32 { return SCALE * 2.0; }", "SCALE: const f32 = 0.5;", "`scaled` uses `SCALE`, which is declared after it."),
			("Light: struct { falloff: Falloff, }", "Falloff: struct { radius: f32, }", "`Light` uses `Falloff`, which is declared after it."),
			("lights: descriptor<{ type: Light[], binding: 0, access: read }>;", "Light: struct { radius: f32, }", "`lights` uses `Light`, which is declared after it."),
			("total: fn () -> u32 { return data.count; }", data, "`total` uses `data`, which is declared after it."),
			("index: fn () -> u32 { return push_constant.index; }", "push_constant: push_constant { index: u32 }", "`index` uses `push_constant`, which is declared after it."),
		];
		for (user, used, expected) in cases {
			link_all(&[used, user]).unwrap_or_else(|e| panic!("`{user}` should link after `{used}`: {e:?}"));
			assert!(link_error(&[user, used].join("\n")).starts_with(expected));
		}
		let (caller, helper, _) = cases[0];
		assert!(link_error(&[caller, helper].join("\n")).contains("Move `helper` above `caller`."));
		link_all(&["main: fn () -> f32 { return caller(); }", helper, caller]).expect("`main` should use later declarations");
		assert!(matches!(link_all(&[caller]), Err(crate::CompilationError::Lex(LexError::UndeclaredName { name })) if name == "helper"));
		assert!(matches!(link_all(&["make: fn () -> helper {}", helper]), Err(crate::CompilationError::Lex(LexError::ReferenceToUndefinedType { type_name })) if type_name == "helper"));
		assert!(link_error(&[data, "total: fn () -> u32 { return data.helper; }", helper].join("\n")).starts_with("`helper` isn't a member of `data`."));
	}

	fn assert_lowered_array_reference(program: &Program, node: NodeId, binding: &str, alias: &str, count: usize) {
		let Nodes::Expression(Expressions::Member { name, source }) = program[node].node() else {
			panic!("expected binding reference");
		};
		assert_eq!(program.text(*name), binding);
		assert!(matches!(
			program[source].node(),
			Nodes::Binding(b) if matches!(&b.r#type, BindingTypes::BufferArray { fixed: Some(fixed), .. } if fixed.count.get() == count && fixed.alias == alias)
		));
	}

	#[test]
	fn lex_same_named_buffer_members_resolve_to_lowered_arrays() {
		let builtins = Builtins::new();
		let mut program = Program::new(&builtins);
		let u32_type = program.get_child(program.root(), "u32").expect("u32");
		let material_index = program.intern("material_index");
		let material_index = program.add(Node::member(material_index, u32_type));
		let mesh_name = program.intern("Mesh");
		let mesh = program.add_to_root(Node::r#struct(mesh_name, vec![material_index]));
		for (name, elem, slot, write) in [("meshes", mesh, 0, false), ("pixel_mapping", u32_type, 1, true)] {
			let sym = program.intern(name);
			let arr = program.add(Node::array(sym, elem, 4));
			program.add_to_root(Node::binding(sym, BindingTypes::Buffer { members: vec![arr] }, slot, true, write));
		}

		let program = crate::compile_to_besl(
			"main: fn () -> void { let material_index: u32 = meshes.meshes[0].material_index; let mapped: u32 = pixel_mapping.pixel_mapping[1]; }",
			program,
		)
		.expect("lex");
		let statements = main_statements(&program);
		let rhs = |index: usize| match program[statements[index]].node() {
			Nodes::Expression(Expressions::Operator { right, .. }) => *right,
			_ => panic!("expected assignment"),
		};
		let Nodes::Expression(Expressions::Accessor { left: indexed_meshes, right: member }) = program[rhs(0)].node() else {
			panic!("expected member accessor");
		};
		assert!(matches!(
			program[member].node(),
			Nodes::Expression(Expressions::Member { name, source })
			if program.text(*name) == "material_index"
				&& matches!(program[source].node(), Nodes::Member { name, count: None, .. } if program.text(*name) == "material_index")
		));
		let Nodes::Expression(Expressions::Accessor { left, .. }) = program[indexed_meshes].node() else { panic!("expected index") };
		assert_lowered_array_reference(&program, *left, "meshes", "meshes", 4);
		let Nodes::Expression(Expressions::Accessor { left, .. }) = program[rhs(1)].node() else { panic!("expected index") };
		assert_lowered_array_reference(&program, *left, "pixel_mapping", "pixel_mapping", 4);
	}

	#[test]
	fn lex_local_named_like_its_field_resolves_access_to_the_field() {
		let builtins = Builtins::new();
		let program = lex(&builtins, r#"
			Transform: struct { model: mat4f, }
			transforms: descriptor<{ type: Transform[], binding: 0, access: read }>;
			main: fn () -> void { let model: Transform = transforms[0]; model.model[0]; }
		"#);
		let Nodes::Expression(Expressions::Accessor { left, .. }) = program[main_statements(&program)[1]].node() else { panic!("expected index") };
		let Nodes::Expression(Expressions::Accessor { right, .. }) = program[left].node() else { panic!("expected field") };
		let Nodes::Expression(Expressions::Member { source, .. }) = program[right].node() else { panic!("expected member") };
		assert!(matches!(program[source].node(), Nodes::Member { name, .. } if program.text(*name) == "model"));
	}

	#[test]
	fn when_resolves_unreachable_patterns() {
		let builtins = Builtins::new();
		let program = lex(&builtins,
			"main: fn () -> void { let n: u32 = 0; when n { 0 | 1 => n = 1, 1 | 2 => n = 2, 0 => n = 3, 3 | _ => n = 4, 4 => n = 5 } }",
		);
		let Nodes::When(when) = program[main_statements(&program)[1]].node() else {
			panic!("expected when");
		};
		assert_eq!(program.name(when.r#type), Some("u32"));
		let labels: Vec<&[i64]> = when.arms.iter().map(|arm| arm.values.as_slice()).collect();
		assert_eq!(labels, [&[0, 1][..], &[2]]);
		assert_eq!(when.default.len(), 1);
	}

	#[test]
	fn get_main_returns_the_entry_point_function() {
		let builtins = Builtins::new();
		let program = lex(&builtins, "Config: struct { main: u32, }\nmain: fn () -> void { }");
		let main = program.get_main().expect("main function should be found");
		assert!(matches!(program[main].node(), Nodes::Function(f) if program.text(f.name) == "main"));
		assert!(lex(&builtins, "Config: struct { main: u32, }").get_main().is_none());
	}

	const ATOMICS: [&str; 11] = [
		"atomic_store", "atomic_load", "atomic_exchange", "atomic_compare_exchange",
		"atomic_add", "atomic_sub", "atomic_min", "atomic_max", "atomic_and", "atomic_or", "atomic_xor",
	];
	const RUNTIME_ARRAY_HANDLES: [&str; 8] = [
		"void", "bool", "Texture2D", "Texture2DArray", "Texture3D", "TextureCube", "TextureCubeArray", "StorageImage",
	];
	const RUNTIME_ARRAY_ELEMENTS: [&str; 8] = ["u8", "u16", "u32", "i32", "f16", "f32", "vec2u16", "vec3f"];

	fn atomic_statement(name: &str, target: &str) -> String {
		match name {
			"atomic_load" => format!("{name}({target});"),
			"atomic_compare_exchange" => format!("{name}({target}, 1, 2);"),
			_ => format!("{name}({target}, 1);"),
		}
	}

	fn atomic_counter_source(access: &str, statement: &str) -> String {
		format!(
			"Counters: struct {{ value: atomicu32, }} counters: descriptor<{{ type: Counters, binding: 0, access: {access} }}>; main: fn () -> void {{ {statement} }}"
		)
	}

	fn runtime_array_source(element_type: &str) -> String {
		format!(
			"values: descriptor<{{ type: {element_type}[], binding: 0, access: read }}>; main: fn () -> void {{ let value: {element_type} = values[0]; value; }}"
		)
	}

	#[test]
	fn sources_that_break_a_linking_rule_are_rejected() {
		const ATOMIC_DOCS: &str = "/docs/reference/besl/intrinsics#buffer-and-workgroup-atomics";
		const BOOL_DOCS: &str = "reference/besl/language#bool-members";
		const NEXT: &str = "next: fn () -> u32 { return 0; }";
		const PYRAMID: &str = "pyramid: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: farthest_depth }>;";
		let sampler_program = |declarations: &str, read: &str| {
			format!("farthest_depth: sampler<{{ mip_filter: nearest, reduction: min }}>;\n{declarations}\nmain: fn () -> void {{ let value: f32 = {read}; value; }}")
		};

		let static_cases: &[(&str, &[&str])] = &[
			// Buffers need a member to lay out.
			("result: descriptor<{ type: u32, binding: 0, access: read_write }>; main: fn () -> void {}", &["Buffer descriptor type `u32` has no members", "Declare `u32[]`", "reference/besl/interface#descriptors"]),
			("Empty: struct {} result: descriptor<{ type: Empty, binding: 0, access: read }>; main: fn () -> void {}", &["Buffer descriptor type `Empty` has no members"]),
			// Structural entry points.
			("main: fn () -> output { color: vec4f, depth: f32 } { let color: vec4f = vec4f(1.0, 1.0, 1.0, 1.0); return { color }; }", &["every declared field"]),
			("main: fn (input: interface { position: vec4f }) -> output { color: vec4f } { return { color: input.position }; }", &["cannot be an interface parameter"]),
			("main: fn (input: interface { render_target_array_index: u32 }) -> output { color: vec4f } { return { color: vec4f(f32(input.render_target_array_index), 0.0, 0.0, 1.0) }; }", &["cannot be an interface parameter"]),
			("main: fn () -> interface { position: vec4f, render_target_array_index: f32 } { return { position: vec4f(0.0, 0.0, 0.0, 1.0), render_target_array_index: 1.0 }; }", &["every backend reads as a `u32`"]),
			("main: fn () -> interface { position: vec4f, instance_index: primitive<u32> } { return { position: vec4f(0.0, 0.0, 0.0, 1.0), instance_index: 0 }; }", &["`primitive<T>` marks a fragment input"]),
			// Layered images and sampled texture indexing.
			("faces: descriptor<{ type: StorageImageArray<rgba16f>, binding: 0, access: write, count: 6 }>; main: fn () -> void { faces; }", &["declares a count"]),
			("cells: descriptor<{ type: StorageImage3D<rgba16f>, binding: 0, access: write, count: 2 }>; main: fn () -> void { cells; }", &["StorageImage3D descriptor `cells` declares a count"]),
			("faces: descriptor<{ type: StorageImageArray<rgba16f>, binding: 0, access: write }>; main: fn (input: StageInput) -> void { let layer: i32 = 1; write(faces[layer], input.thread_id, vec4f(1.0, 1.0, 1.0, 1.0)); }", &["layer index must be u32"]),
			("sprites: descriptor<{ type: Texture2DArray, binding: 0, access: read }>; main: fn () -> void { let layer: u32 = 1; let color: vec4f = sample(sprites[layer], vec2f(0.0, 0.0)); color; }", &["Sampled texture can't be indexed", "sample(texture, uv, layer)"]),
			("sprites: descriptor<{ type: Texture2DArray, binding: 0, access: read, count: 4 }>; main: fn () -> void { let index: u32 = 1; let layer: u32 = 2; let color: vec4f = sample(sprites[index][layer], vec2f(0.0, 0.0)); color; }", &["Sampled texture can't be indexed", "sample(texture, uv, layer)"]),
			// Buffers and samplers.
			("Counters: struct { values: u32[8], } counters: descriptor<{ type: Counters, binding: 0, access: write, memory: constant }>; main: fn () -> void { counters.values[0] = 1; }", &["uses constant memory"]),
			("pyramid: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: late }>;\nlate: sampler<{}>;\nmain: fn () -> void {}", &["isn't declared before it"]),
			("blended: sampler<{ reduction: max }>;\npyramid: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: blended }>;\nmain: fn () -> void {}", &["blends levels"]),
			("wrapped: sampler<{ mip_filter: nearest, reduction: min, address: repeat }>;\npyramid: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: wrapped }>;\nmain: fn () -> void {}", &["doesn't clamp coordinates"]),
			("pixelated: sampler<{ filter: nearest, anisotropy: 16 }>;\npyramid: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: pixelated }>;\nmain: fn () -> void {}", &["filters anisotropically but doesn't filter linearly"]),
			// Atomic targets must be addressable storage.
			("counter: workgroup<atomicu32>; main: fn () -> void { let copied: atomicu32 = counter; atomic_load(copied); }", &["must come directly from a buffer or workgroup", ATOMIC_DOCS]),
			("counter: workgroup<atomicu32>; copy: fn () -> atomicu32 { return counter; } main: fn () -> void { atomic_load(copy()); }", &["must come directly from a buffer or workgroup", ATOMIC_DOCS]),
			// Types, structs, non-values, calls, and bare-name scoping.
			("data: descriptor<{ type: Missing, binding: 0, access: read }>;", &[r#"ReferenceToUndefinedType { type_name: "Missing" }"#]),
			("Foo: struct {\n\tbar: NonExistantType\n}", &[r#"ReferenceToUndefinedType { type_name: "NonExistantType" }"#]),
			("main: fn () -> NonExistantType {}", &[r#"ReferenceToUndefinedType { type_name: "NonExistantType" }"#]),
			("main: fn () -> root {}", &[r#"ReferenceToUndefinedType { type_name: "root" }"#]),
			("main: fn () -> main {}", &[r#"ReferenceToUndefinedType { type_name: "main" }"#]),
			("Light: struct { next: Light }", &["Invalid {"]),
			("Light: struct { next: Light[2] }", &["Invalid {"]),
			("Hit: struct { value: u32 }", &["built-in type"]),
			("vec3f: struct { value: u32 }", &["built-in type"]),
			("main: fn () -> void { normalize(vec3f(main)); }", &["Invalid {"]),
			("main: fn () -> void { let x: f32 = root; }", &["Invalid {"]),
			("noise: mod { SEED: const f32 = 1.0; } main: fn () -> void { let x: f32 = noise; }", &["Invalid {"]),
			("function: fn () -> void {}\nmain: fn () -> void { function(vec3f(1.0, 1.0, 1.0), vec3f(0.0, 0.0, 0.0)); }", &["FunctionCallParametersDoNotMatchFunctionParameters"]),
			("main: fn () -> void { set_mesh_primitive_render_target_array_index(0, 1.0); }", &["FunctionCallParametersDoNotMatchFunctionParameters"]),
			("texture_sampler: descriptor<{ type: Texture2D, binding: 0, access: read }>; main: fn () -> void { let color: vec4f = sample(texture_sampler); }", &["FunctionCallParametersDoNotMatchFunctionParameters"]),
			("main: fn () -> void { x = 1; }", &["UndeclaredName"]),
			("Light: struct { intensity: f32, } main: fn () -> void { intensity = 1.0; }", &["UndeclaredName"]),
			("Data: struct { count: u32, } data: descriptor<{ type: Data, binding: 0, access: read }>; main: fn () -> void { count; }", &["UndeclaredName"]),
			("push_constant: push_constant { count: u32 } main: fn () -> void { count; }", &["UndeclaredName"]),
			("helper: fn () -> void { let hidden: f32 = 1.0; } main: fn () -> void { hidden; }", &["UndeclaredName"]),
			("helper: fn (hidden: f32) -> void { } main: fn () -> void { hidden; }", &["UndeclaredName"]),
			// Statement blocks, `when` placement, and bool members.
			("main: fn () -> void { let x: u32 = 1; when true { true => { x } false => {} } }", &[]),
			("get: fn () -> u32 { let x: u32 = 1; x } main: fn () -> void {}", &[]),
			("one: fn () -> u32 { return 1; } get: fn () -> u32 { one() } main: fn () -> void {}", &[]),
			("main: fn () -> void { let x: u32 = 1; when x { 0 => x, _ => {} } }", &[]),
			("main: fn () -> void { for (let i: u32 = 0; i < when i { _ => 2 }; i = i + 1) {} }", &[]),
			("main: fn () -> void { for (let i: u32 = 0; i < 2; i = i + when true { true => { let one: u32 = 1; one } false => { 2 } }) {} }", &[]),
			("LIMIT: const u32 = u32(when 1 { _ => 2 }); main: fn () -> void {}", &[]),
			("Flags: struct { values: bool[4] } main: fn () -> void {}", &["member `values` is a `bool` array", BOOL_DOCS]),
			("Flags: struct { _besl_bits0: u8, ready: bool } main: fn () -> void {}", &["declares `_besl_bits0`", BOOL_DOCS]),
			("Flags: struct { ready: bool } flags: descriptor<{ type: Flags, binding: 0, access: write }>; main: fn () -> void { flags.ready = true; }", &["which is write-only", BOOL_DOCS]),
		];
		for (source, expected) in static_cases {
			assert_fails(source, expected);
		}
		for (source, expected) in [
			(sampler_program("pyramid: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: nearest_occluder }>;", "0.0"), &["isn't declared before it"][..]),
			(sampler_program("Data: struct { value: f32, }\ndata: descriptor<{ type: Data, binding: 0, access: read, sampler: farthest_depth }>;", "data.value"), &["only texture descriptors take a sampler"]),
			(sampler_program("cube: descriptor<{ type: TextureCube, binding: 0, access: read, sampler: farthest_depth }>;", "0.0"), &["isn't 2D"]),
			(format!("farthest_depth: sampler<{{ mip_filter: nearest, reduction: min }}>;\n{PYRAMID}\nread: fn (texture: Texture2D) -> f32 {{ return texture_lod(texture, vec2f(0.5, 0.5), 0.0).x; }}\nmain: fn () -> void {{ let value: f32 = read(pyramid); value; }}"), &["Function `read` takes a texture whose sampler reduces"]),
			(sampler_program(PYRAMID, "sample(pyramid, vec2f(0.5, 0.5)).x"), &["`sample` reads a texture whose sampler reduces"]),
			(sampler_program(PYRAMID, "downsample_max(pyramid, vec2f(0.5, 0.5), 0.0)"), &["`downsample_max` reads a texture whose sampler reduces with `min`"]),
			(format!("Flags: struct {{ ready: bool }} flags: descriptor<{{ type: Flags[], binding: 0, access: read_write }}>; {NEXT} main: fn () -> void {{ flags[next()].ready = true; }}"), &["written through a place that calls `next`", BOOL_DOCS]),
			(format!("Bytes: struct {{ value: u8 }} bytes: descriptor<{{ type: Bytes[], binding: 0, access: read_write }}>; {NEXT} main: fn () -> void {{ bytes[next()].value = u8(1); }}"), &["written through a place that calls `next`", BOOL_DOCS]),
		] {
			assert_fails(&source, expected);
		}
		for return_type in ["vec4f[16]", "u32[5]", "vec2u[2]"] {
			assert_fails(
				&format!("make: fn (values: {return_type}) -> {return_type} {{ return values; }} main: fn () -> void {{}}"),
				&["can't return an array", "/docs/reference/besl/language#pass-and-return-arrays"],
			);
		}
		for resource_type in RUNTIME_ARRAY_HANDLES {
			assert_fails(&runtime_array_source(resource_type), &[]);
		}
		for operation in ATOMICS {
			assert_fails(
				&format!("apply: fn (value: atomicu32) -> void {{ {} }} main: fn () -> void {{}}", atomic_statement(operation, "value")),
				&["must come directly from a buffer or workgroup", operation],
			);
			let statement = atomic_statement(operation, "counters.value");
			if operation == "atomic_store" {
				assert_fails(&atomic_counter_source("read", &statement), &["requires a writable buffer", ATOMIC_DOCS]);
			} else {
				for access in ["read", "write"] {
					assert_fails(&atomic_counter_source(access, &statement), &["requires a read-write buffer", ATOMIC_DOCS]);
				}
			}
		}
		for block in [
			"",
			"when true { true => { let leaked: u32 = 1; } false => {} }",
			"when true { true => {} false => { let leaked: u32 = 1; } }",
			"when true { true => {} false => when true { true => { let leaked: u32 = 1; } false => {} } }",
			"when 1 { 0 => { let leaked: u32 = 1; } _ => {} }",
			"when 1 { 0 => {} _ => { let leaked: u32 = 1; } }",
			"for (let leaked: u32 = 0; leaked < 1; leaked = leaked + 1) {}",
			"for (let i: u32 = 0; i < 1; i = i + 1) { let leaked: u32 = 1; }",
			"let x: u32 = when true { true => { let leaked: u32 = 1; leaked } false => 2 };",
			"let x: u32 = when 1 { 0 => { let leaked: u32 = 1; leaked } _ => 2 };",
		] {
			assert_fails(&format!("main: fn () -> void {{ {block} leaked = 2; }}"), &[]);
		}
		for statement in [
			"break;",
			"when true { true => { continue; } false => {} }",
			"when true { _ => {} false => break }",
			"when 1 { 0 => {} _ => { when 2 { _ => continue } } }",
			"let x: u32 = when true { true => { break; } false => 1 };",
			"let x: u32 = when 1 { 0 => { continue; } _ => 1 };",
			"let x: u32 = when true { true => 1 };",
			"when true { true => {} }",
			"let x: u32 = when true { true => { 1; } false => 2 };",
			"let x: u32 = when 1 { 0 => {} _ => 2 };",
			"let x: u32 = when true { true => { return; } false => { return; } };",
		] {
			assert_fails(&format!("main: fn () -> void {{ {statement} }}"), &[]);
		}
		for (scrutinee, arms) in [
			("0", "0 => {} 1 => {}"),
			("0", ""),
			("true", "true => {}"),
			("0", "true => {} _ => {}"),
			("0", "-1 => {} _ => {}"),
			("0", "1.0 => {} _ => {}"),
			("u16(0)", "65536 => {} _ => {}"),
			("1.0", "_ => {}"),
		] {
			assert_fails(&format!("main: fn () -> void {{ when {scrutinee} {{ {arms} }} }}"), &[]);
		}
	}

	#[test]
	fn sources_within_the_linking_rules_link() {
		let builtins = Builtins::new();
		for source in [
			"main: fn (input: StageInput) -> output { id: u32 } { return { id: input.primitive_index }; }",
			"shade: fn (pixel: vec2u) -> u32 { return pixel.x + pixel.y; } main: fn (input: StageInput) -> output { id: u32 } { let pixel: vec2u = input.pixel; return { id: shade(pixel) }; }",
			"pass: fn (values: vec4f[16]) -> u32[4] { return u32[4](1, 2, 3, 4); } main: fn () -> void {}",
			"main: fn () -> void { let x: u32 = 1; when true { true => { x = 2 } false => {} } }",
			"main: fn () -> void { let x: u32 = 1; when x { 0 => x = 2, _ => {} } }",
			"get: fn () -> u32 { let x: u32 = 1; when true { true => { return x } false => {} } return 0; } main: fn () -> void {}",
			"main: fn () -> void { for (let i: u32 = 0; i < when true { true => { 2 } false => { 3 } }; i = i + 1) {} }",
			"main: fn (pipeline_input: interface { uv: vec2f }) -> output { color: vec4f } { return { color: when pipeline_input.uv.x > 0.5 { true => { let red: f32 = pipeline_input.uv.y; vec4f(red, 0.0, 0.0, 1.0) } false => { vec4f(pipeline_input.uv.x, 0.0, 0.0, 1.0) } } }; }",
			"main: fn () -> void { let model: mat4x3f = mat4x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, 0.0)); let transformed: vec3f = normalize(model * vec4f(1.0, 2.0, 3.0, 1.0)); let scaled: vec3f = normalize(2.0 * transformed); }",
			"NormalDelta: struct { value: vec3f, valid: bool } Flags: struct { ready: bool, done: bool } flags: descriptor<{ type: Flags[], binding: 0, access: read_write }>; make: fn (valid: bool) -> NormalDelta { return NormalDelta(vec3f(0.0, 0.0, 0.0), valid); } main: fn () -> void { let index: u32 = 1; let delta: NormalDelta = make(true); flags[index].ready = delta.valid; flags[index + 1].done = !flags[index].ready; }",
		] {
			lex(&builtins, source);
		}
		for body in ["when i { _ => {} 1 => break }", "let x: u32 = when i == 0 { true => { continue; } false => i };"] {
			lex(&builtins, &format!("main: fn () -> void {{ for (let i: u32 = 0; i < 1; i = i + 1) {{ {body} }} }}"));
		}
		for (scrutinee, arms) in [("true", "true => {} false => {}"), ("u16(0)", "65535 => {} _ => {}"), ("0 < 1", "false => {} _ => {}")] {
			lex(&builtins, &format!("main: fn () -> void {{ when {scrutinee} {{ {arms} }} }}"));
		}
		for element in RUNTIME_ARRAY_ELEMENTS {
			lex(&builtins, &runtime_array_source(element));
		}
		for operation in ATOMICS {
			let statement = atomic_statement(operation, "counters.value");
			lex(&builtins, &atomic_counter_source("read_write", &statement));
			if operation == "atomic_store" {
				lex(&builtins, &atomic_counter_source("write", &statement));
			}
		}
	}

	#[test]
	fn intrinsic_calls_select_the_overload_of_their_argument_types() {
		let builtins = Builtins::new();
		let program = lex(&builtins, r#"
			shared_depth: workgroup<f32, 4>;
			WEIGHTS: const f32[2] = f32[2](0.25, 0.75);
			main: fn () -> void {
				let index: u32 = 1;
				let shared_maximum: f32 = max(shared_depth[index], shared_depth[index + 1]);
				let constant_minimum: f32 = min(WEIGHTS[index], WEIGHTS[0]);
				let maximum: vec3f = max(vec3f(1.0, 2.0, 3.0), vec3f(4.0, 5.0, 6.0));
				let clamped: vec3f = clamp(vec3f(1.5, 0.5, 0.0), vec3f(0.0, 0.0, 0.0), vec3f(1.0, 1.0, 1.0));
			}
		"#);
		let expected = [("max", "f32"), ("min", "f32"), ("max", "vec3f"), ("clamp", "vec3f")];
		for (statement, (expected_name, expected_type)) in main_statements(&program)[1..].iter().zip(expected) {
			let Nodes::Expression(Expressions::Operator { right, .. }) = program[statement].node() else { panic!("expected assignment") };
			let Nodes::Expression(Expressions::IntrinsicCall(call)) = program[right].node() else { panic!("expected intrinsic call") };
			let Nodes::Intrinsic { name, r#return, .. } = program[call.intrinsic].node() else { panic!("expected intrinsic") };
			assert_eq!((program.text(*name), program.name(*r#return)), (expected_name, Some(expected_type)));
		}
	}

	fn link_value(r#type: &str, value: &str) -> Result<(), crate::CompilationError> {
		let builtins = Builtins::new();
		link(&builtins, &format!("main: fn () -> void {{ let x: {type} = {value}; }}", type = r#type)).map(drop)
	}

	#[test]
	fn expressions_nested_past_the_limit_return_an_error() {
		for (r#type, value) in [("i32", format!("{}1", "-".repeat(100))), ("u32", vec!["1"; 70].join(" + "))] {
			let error = link_value(r#type, &value).expect_err("over-nested expression should fail");
			assert!(
				matches!(&error, crate::CompilationError::Lex(LexError::Invalid { message }) if message.starts_with("Expression is nested too deeply.")),
				"{error:?}"
			);
		}
	}

	#[test]
	fn bool_member_writes_through_nested_intrinsic_calls_link() {
		let builtins = Builtins::new();
		let index = format!("{}1.0{}", "max(".repeat(30), ", 1.0)".repeat(30));
		assert!(link(&builtins, &format!(
			"Flags: struct {{ ready: bool }} flags: descriptor<{{ type: Flags[], binding: 0, access: read_write }}>; main: fn () -> void {{ flags[u32({index})].ready = true; }}"
		)).is_ok());
	}

	#[test]
	fn expressions_nested_under_the_limit_link() {
		for (r#type, value) in [
			("i32", format!("{}1", "-".repeat(60))),
			("f32", format!("{}1.0{}", "max(".repeat(60), ", 1.0)".repeat(60))),
		] {
			assert!(link_value(r#type, &value).is_ok(), "expected `{value}` to link");
		}
	}
}
