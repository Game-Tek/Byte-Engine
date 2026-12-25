//! Parses BESL tokens into syntax nodes that preserve the source structure.
//!
//! Use [`crate::parse`] as the entry point. The parser records cross-references by name.
//! The [`crate::lexer`] module resolves those names later.

mod expressions;
mod iterator;
mod operators;
mod tree;

#[cfg(test)]
use expressions::*;
pub(crate) use expressions::{
	MAX_ARRAY_DIMENSIONS, MAX_ARRAY_LENGTH, MODULES_DOCS_PATH, ROOT_MODULES, check_module_declarations,
	descriptor_accepts_format, parse,
};
pub(crate) use operators::UNARY_PRECEDENCE;
pub use operators::{Operators, UnaryOperators};
pub use tree::{
	BindingResource, BufferMemoryClass, Expressions, WhenArm, WhenPattern, Node, Nodes, ParsingFailReasons,
	RecordField, RecordRole, SignaturePart, TypeField, TypeName,
};
#[cfg(test)]
mod tests {
	use super::*;
	use crate::Operators;
	use crate::sampler::{Address, Anisotropy, Filter, Reduction, SamplerState};
	use crate::tokenizer::tokenize;

	fn assert_rejects(sources: &[&str]) {
		for source in sources {
			assert!(parse(&tokenize(source)).is_err(), "expected rejection: {source}");
		}
	}

	fn assigned_value(source: &'static str) -> Node<'static> {
		let tokens: &'static [&'static str] = Box::leak(tokenize(source).into_boxed_slice());
		let node = parse(tokens).expect("parse");
		let Nodes::Function { statements, .. } = &node["main"].node else {
			panic!("expected main function");
		};
		let Nodes::Expression(Expressions::Operator { operator: Operators::Assignment, right, .. }) = &statements[0].node else {
			panic!("expected assignment");
		};
		(**right).clone()
	}

	#[test]
	#[should_panic(expected = "Invalid binding array count")]
	fn binding_array_rejects_zero_elements() {
		Node::binding_array("textures", Node::combined_image_sampler(), 0, true, false, 0);
	}

	#[test]
	fn parse_stage_interface_and_task_storage_declarations() {
		let root = parse(&tokenize(
			r#"
				instance_index: input<u32, 0>;
				primitive_index: output<u32, 1>;
				meshlet_indices: output<u32, 2, 126>;
				uvs: vertex_output<vec2f, 3, 64>;
				visible_meshlets: task_payload<u32, 32>;
				visible_count: workgroup<atomicu32>;
				scratch: workgroup<f32, 64>;
			"#,
		))
		.unwrap();

		assert!(matches!(root["instance_index"].node(), Nodes::Input { format: "u32", location: 0, .. }));
		assert!(matches!(root["primitive_index"].node(), Nodes::Output { format: "u32", location: 1, count: None, .. }));
		assert!(matches!(root["meshlet_indices"].node(), Nodes::Output { format: "u32", location: 2, count: Some(c), per_vertex: false, .. } if c.get() == 126));
		assert!(matches!(root["uvs"].node(), Nodes::Output { format: "vec2f", location: 3, count: Some(c), per_vertex: true, .. } if c.get() == 64));
		assert!(matches!(root["visible_meshlets"].node(), Nodes::TaskPayload { format: "u32", count, .. } if count.get() == 32));
		assert!(matches!(root["visible_count"].node(), Nodes::Workgroup { format: "atomicu32", .. }));
		assert!(matches!(root["scratch"].node(), Nodes::Workgroup { format: "f32", count: Some(c), .. } if c.get() == 64));
	}

	#[test]
	fn workgroup_array_rejects_zero_elements() {
		assert_rejects(&["scratch: workgroup<f32, 0>;"]);
	}

	#[test]
	fn stage_interface_declarations_reject_invalid_locations_and_counts() {
		assert_rejects(&[
			"value: input<u32, 256>;",
			"value: output<u32, 0, 0>;",
			"value: vertex_output<u32, 0, 0>;",
			"value: vertex_output<u32, 0>;",
			"value: task_payload<u32, 0>;",
			"value: workgroup<u32>",
		]);
	}

	#[test]
	fn parse_resource_descriptors_with_named_properties() {
		let root = parse(&tokenize(
			r#"
				source: descriptor<{ access: read, type: Texture2D, binding: 3, }>;
				result: descriptor<{ type: StorageImage<rgba16f>, binding: 7, access: write, count: 4 }>;
				unformatted_result: descriptor<{ type: StorageImage, binding: 8, access: write }>;
				data: descriptor<{ type: Data, binding: 11, access: read_write }>;
				textures: descriptor<{ type: Texture2DArray, binding: 20, access: read, count: 16 }>;
			"#,
		))
		.unwrap();

		assert!(matches!(root["source"].node(), Nodes::Descriptor { resource_type: "Texture2D", slot: 3, read: true, write: false, count: None, runtime_array: false, .. }));
		assert!(matches!(root["result"].node(), Nodes::Descriptor { format: Some("rgba16f"), slot: 7, read: false, write: true, count: Some(c), .. } if c.get() == 4));
		assert!(matches!(root["unformatted_result"].node(), Nodes::Descriptor { format: None, slot: 8, .. }));
		assert!(matches!(root["data"].node(), Nodes::Descriptor { resource_type: "Data", slot: 11, read: true, write: true, .. }));
		assert!(matches!(root["textures"].node(), Nodes::Descriptor { resource_type: "Texture2DArray", slot: 20, count: Some(c), .. } if c.get() == 16));
	}

	#[test]
	fn runtime_array_descriptor_rejects_fixed_element_or_resource_counts() {
		assert_rejects(&[
			"instances: descriptor<{ type: Instance[4], binding: 1, access: read }>;",
			"instances: descriptor<{ type: Instance[], binding: 1, access: read, count: 4 }>;",
			"instances: descriptor<{ type: Instance[], binding: 1, access: read, memory: device, count: 4 }>;",
		]);
	}

	#[test]
	fn parse_source_push_constant_block() {
		let root = parse(&tokenize(
			"push_constant: push_constant { source_vertex_base: u32, destination_vertex_base: u32, vertex_count: u32, }",
		))
		.unwrap();
		let Nodes::Scope { children, .. } = root.node() else { panic!("expected root scope") };
		assert!(matches!(children.as_slice(), [Node { node: Nodes::PushConstant { members }, .. }] if members.len() == 3));
	}

	#[test]
	fn descriptor_rejects_invalid_properties() {
		assert_rejects(&[
			"texture: descriptor<{ type: Texture2D, binding: 0, access: execute }>;",
			"textures: descriptor<{ type: Texture2D, binding: 0, access: read, count: 0 }>;",
			"texture: descriptor<{ binding: 0, access: read }>;",
			"texture: descriptor<{ type: Texture2D, access: read }>;",
			"texture: descriptor<{ type: Texture2D, binding: 0 }>;",
			"texture: descriptor<{ type: Texture2D, binding: first, access: read }>;",
			"texture: descriptor<{ type: Texture2D, binding: 0, access: read, count: many }>;",
			"texture: descriptor<{ type: Texture2D, binding: 0, access: read, memory: shared }>;",
			"texture: descriptor<{ type: Texture2D, type: Texture3D, binding: 0, access: read }>;",
			"texture: descriptor<{ type: Texture2D, binding: 0, binding: 1, access: read }>;",
			"texture: descriptor<{ type: Texture2D, binding: 0, access: read, access: write }>;",
			"texture: descriptor<{ type: Texture2D, binding: 0, access: read, memory: device, memory: constant }>;",
			"texture: descriptor<{ type: Texture2D, binding: 0, access: read, count: 1, count: 2 }>;",
			"texture: descriptor<{ type: Texture2D, binding: 0, access: read, group: 1 }>;",
			"texture: descriptor<{ type: Texture2D; binding: 0; access: read }>;",
		]);
	}

	#[test]
	fn sampler_declarations_parse_their_state_and_descriptors_name_them() {
		let root = parse(&tokenize(
			r#"
				farthest_depth: sampler<{ reduction: min, mip_filter: nearest, }>;
				tiled: sampler<{ filter: nearest, mip_filter: linear, reduction: average, address: repeat }>;
				grazing: sampler<{ address: repeat, anisotropy: 16 }>;
				defaults: sampler<{}>;
				pyramid: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: farthest_depth }>;
			"#,
		))
		.unwrap();

		let state = |name: &str| match root[name].node() {
			Nodes::Sampler { state, .. } => *state,
			_ => panic!("expected sampler {name}"),
		};
		assert_eq!(state("farthest_depth"), SamplerState { filter: Filter::Linear, mip_filter: Filter::Nearest, reduction: Reduction::Min, address: Address::Clamp, anisotropy: Anisotropy::Off });
		assert_eq!(state("tiled"), SamplerState { filter: Filter::Nearest, mip_filter: Filter::Linear, reduction: Reduction::Average, address: Address::Repeat, anisotropy: Anisotropy::Off });
		assert_eq!(state("grazing"), SamplerState { address: Address::Repeat, anisotropy: Anisotropy::X16, ..SamplerState::default() });
		assert_eq!(state("defaults"), SamplerState::default());
		assert!(matches!(root["pyramid"].node(), Nodes::Descriptor { sampler: Some("farthest_depth"), .. }));
	}

	#[test]
	fn sampler_rejects_invalid_properties() {
		assert_rejects(&[
			"pyramid: sampler<{ filter: bilinear }>;",
			"pyramid: sampler<{ mip_filter: cubic }>;",
			"pyramid: sampler<{ reduction: median }>;",
			"pyramid: sampler<{ address: border }>;",
			"pyramid: sampler<{ anisotropy: 3 }>;",
			"pyramid: sampler<{ anisotropy: 16, anisotropy: 16 }>;",
			"pyramid: sampler<{ lod_bias: 1 }>;",
			"pyramid: sampler<{ filter: linear, filter: nearest }>;",
			"pyramid: sampler<{ filter: linear; reduction: min }>;",
			"pyramid: sampler<{ filter: }>;",
			"pyramid: sampler { filter: linear };",
			"texture: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: }>;",
			"texture: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: a, sampler: b }>;",
		]);
	}

	#[test]
	fn descriptor_rejects_formats_on_resources_that_take_none() {
		assert_rejects(&[
			"texture: descriptor<{ type: TextureCube<r32ui>, binding: 0, access: read }>;",
			"texture: descriptor<{ type: Texture2DArray<r32ui>, binding: 0, access: read }>;",
			"data: descriptor<{ type: Data<rgba16f>, binding: 0, access: read }>;",
		]);
	}

	#[test]
	fn parse_structural_entry_types_and_record_values() {
		let root = parse(&tokenize(
			"main: fn (input: StageInput, pipeline_input: interface { uv: vec2f, }) -> output { color: vec4f, } { return { color, }; }",
		))
		.unwrap();
		let Nodes::Function { params, return_type, statements, .. } = root["main"].node() else { panic!("expected main") };
		assert!(matches!(params[1].node(), Nodes::Parameter { r#type: TypeName::Record { role: RecordRole::Interface, fields }, .. } if fields.len() == 1 && fields[0].name == "uv"));
		assert!(matches!(return_type, TypeName::Record { role: RecordRole::Output, fields } if fields.len() == 1 && fields[0].name == "color"));
		assert!(matches!(
			statements[0].node(),
			Nodes::Expression(Expressions::Return { value: Some(v) })
				if matches!(v.node(), Nodes::Expression(Expressions::RecordLiteral { fields }) if fields.len() == 1 && fields[0].name == "color")
		));
	}

	#[test]
	fn record_and_struct_fields_require_comma_separators() {
		assert_rejects(&[
			"main: fn (input: interface { uv: vec2f; }) -> void {}",
			"main: fn () -> output { color: vec4f; } { return { color: vec4f(1.0); }; }",
			"Instance: struct { position: vec3f; }",
			"Instance: struct { position: vec3f sprite_id: u32 }",
		]);
	}

	#[test]
	fn call_arguments_require_comma_separators() {
		for source in ["main: fn () -> void { f(a b); }", "main: fn () -> void { f(,); }"] {
			assert!(matches!(parse(&tokenize(source)), Err(ParsingFailReasons::BadSyntax { .. })), "{source}");
		}
	}

	#[test]
	fn index_expressions_with_out_of_range_indices_parse() {
		assert!(parse(&tokenize("main: fn () -> void { let a: u32 = items[4294967296]; }")).is_ok());
	}

	#[test]
	fn deeply_nested_unclosed_calls_return_a_syntax_error() {
		let source = format!("main: fn () -> void {{ {}x; }}", "f(".repeat(64));
		assert!(matches!(parse(&tokenize(&source)), Err(ParsingFailReasons::BadSyntax { .. })));
	}

	#[test]
	fn deeply_nested_unclosed_loops_return_an_error() {
		let source = format!("main: fn () -> void {{ {}", "for (i = when c { true => { x = 0; ".repeat(64));
		assert!(parse(&tokenize(&source)).is_err());
	}

	#[test]
	fn syntax_nested_past_the_limit_returns_an_error() {
		for source in [
			format!("main: fn () -> void {{ let x: i32 = {}1; }}", "-".repeat(760)),
			format!("main: fn () -> void {{ let x: u32 = {}; }}", vec!["1"; 1000].join(" + ")),
			format!("main: fn () -> void {{ {}{} }}", "when true { true => { ".repeat(3000), "} false => {} } ".repeat(3000)),
			format!("main: fn () -> void {{ let x: u32 = {}1{}; }}", "(".repeat(3000), ")".repeat(3000)),
			format!("main: fn () -> void {{ let x: u32 = {}1{}; }}", "when 0 { 0 => ".repeat(3000), ", _ => 1 }".repeat(3000)),
			format!("{}x: const u32 = 1;{}", "m: mod { ".repeat(3000), " }".repeat(3000)),
		] {
			assert!(matches!(parse(&tokenize(&source)), Err(ParsingFailReasons::NestedTooDeeply { .. })));
		}
	}

	#[test]
	fn deeply_nested_block_and_arm_values_parse() {
		let depth = 32;
		for value in [
			format!("{}b{}", "a + when c { true => { ".repeat(depth), " } false => { b } }".repeat(depth)),
			format!("{}b{}", "when n { 0 => a + ".repeat(depth), ", _ => b }".repeat(depth)),
		] {
			assert!(parse(&tokenize(&format!("main: fn () -> void {{ x = {value}; }}"))).is_ok());
		}
	}

	#[test]
	fn test_parse_struct_and_function() {
		let source = "Light: struct { position: vec3f, color: vec3f }\n#[vertex]\nmain: fn () -> void { let position: vec4f = vec4(0.0, 0.0, 0.0, 1.0); gl_Position = position; }";
		let node = parse(&tokenize(source)).unwrap();
		assert!(matches!(node.node, Nodes::Scope { .. }));

		let Nodes::Struct { name: "Light", fields } = &node["Light"].node else { panic!("expected struct") };
		assert!(matches!(
			fields.as_slice(),
			[p, c] if matches!(&p.node, Nodes::Member { name: "position", r#type: "vec3f", count: None })
				&& matches!(&c.node, Nodes::Member { name: "color", r#type: "vec3f", count: None })
		));

		let Nodes::Function { name: "main", params, return_type, statements, .. } = &node["main"].node else { panic!("expected main") };
		assert_eq!((params.len(), return_type, statements.len()), (0, &TypeName::Named("void"), 2));

		let Nodes::Expression(Expressions::Operator { operator: Operators::Assignment, left, right }) = &statements[0].node else { panic!("expected assignment") };
		assert!(matches!(&left.node, Nodes::Expression(Expressions::VariableDeclaration { name, r#type: TypeName::Named("vec4f") }) if name == "position"));
		let Nodes::Expression(Expressions::Call { name: TypeName::Named("vec4"), parameters }) = &right.node else { panic!("expected call") };
		assert_eq!(parameters.len(), 4);
		assert!(matches!(&parameters[0].node, Nodes::Expression(Expressions::Literal { value }) if value == "0.0"));
	}

	#[test]
	fn parse_when_rejects_malformed_arms() {
		assert_rejects(&[
			"main: fn () -> void { when n { 0 => break 1 => break } }",
			"main: fn () -> void { when n { x => break, } }",
			"main: fn () -> void { when n { 0 if n => break, } }",
			"main: fn () -> void { when n { 0 break, } }",
		]);
	}

	#[test]
	fn test_parse_const_with_expression() {
		let node = parse(&tokenize("TAU: const f32 = 3.14 * 2.0;")).unwrap();
		let Nodes::Const { name: "TAU", r#type: TypeName::Named("f32"), value } = &node["TAU"].node else { panic!("expected const") };
		assert!(matches!(&value.node, Nodes::Expression(Expressions::Operator { operator: Operators::Multiply, .. })));
	}

	#[test]
	fn parse_nested_array_type_without_flattening() {
		let tokens = tokenize("f32 [ 3 ] [ 4 ]");
		let mut tokens = iterator::Tokens::new(&tokens);
		let base = tokens.next().unwrap();
		let (type_name, mut rest) = parse_type_name(tokens, base).unwrap();
		assert_eq!(
			type_name,
			TypeName::Array {
				element: Box::new(TypeName::Array { element: Box::new(TypeName::Named("f32")), count: 3 }),
				count: 4,
			}
		);
		assert!(rest.next().is_none());
	}

	#[test]
	fn parse_bitwise_expression() {
		let value = assigned_value("main: fn () -> void { let packed: u32 = 1 << 8 | 2 ^ 3 & 255; }");
		let Nodes::Expression(Expressions::Operator { operator: Operators::BitwiseOr, left, right }) = &value.node else { panic!("expected |") };
		assert!(matches!(left.node, Nodes::Expression(Expressions::Operator { operator: Operators::ShiftLeft, .. })));
		let Nodes::Expression(Expressions::Operator { operator: Operators::BitwiseXor, right, .. }) = &right.node else { panic!("expected ^") };
		assert!(matches!(right.node, Nodes::Expression(Expressions::Operator { operator: Operators::BitwiseAnd, .. })));
	}

	#[test]
	fn prefix_operators_bind_tighter_than_binary_operators_and_looser_than_member_access() {
		for (source, binary, prefix) in [
			("main: fn () -> void { x = -a * b; }", Operators::Multiply, crate::UnaryOperators::Negate),
			("main: fn () -> void { x = !a && b; }", Operators::LogicalAnd, crate::UnaryOperators::LogicalNot),
			("main: fn () -> void { x = ~a & b; }", Operators::BitwiseAnd, crate::UnaryOperators::BitwiseNot),
		] {
			let value = assigned_value(source);
			let Nodes::Expression(Expressions::Operator { operator, left, .. }) = &value.node else { panic!("{source}") };
			assert_eq!(*operator, binary, "{source}");
			assert!(matches!(left.node, Nodes::Expression(Expressions::Unary { operator, .. }) if operator == prefix), "{source}");
		}

		let value = assigned_value("main: fn () -> void { x = a - -b; }");
		assert!(matches!(&value.node, Nodes::Expression(Expressions::Operator { operator: Operators::Minus, right, .. }) if matches!(right.node, Nodes::Expression(Expressions::Unary { .. }))));

		let value = assigned_value("main: fn () -> void { x = -a.b; }");
		assert!(matches!(&value.node, Nodes::Expression(Expressions::Unary { operand, .. }) if matches!(operand.node, Nodes::Expression(Expressions::Accessor { .. }))));

		let value = assigned_value("main: fn () -> void { x = - -a; }");
		assert!(matches!(&value.node, Nodes::Expression(Expressions::Unary { operand, .. }) if matches!(operand.node, Nodes::Expression(Expressions::Unary { .. }))));
	}

	#[test]
	fn when_values_bind_like_parenthesized_operands() {
		let value = assigned_value("main: fn () -> void { x = a + when c { true => { b } false => { d } } * 2; }");
		let Nodes::Expression(Expressions::Operator { operator: Operators::Plus, right, .. }) = &value.node else { panic!("expected +") };
		let Nodes::Expression(Expressions::Operator { operator: Operators::Multiply, left, .. }) = &right.node else { panic!("expected *") };
		let Nodes::When { arms, .. } = &left.node else { panic!("expected when") };
		assert!(arms.iter().all(|arm| matches!(arm.statements[..], [Node { node: Nodes::Expression(Expressions::Yield { .. }) }])));

		let value = assigned_value("main: fn () -> void { x = when n { 0 => a, _ => b }.y; }");
		assert!(matches!(&value.node, Nodes::Expression(Expressions::Accessor { left, .. }) if matches!(left.node, Nodes::When { .. })));

		let value = assigned_value("main: fn () -> void { x = -when c { true => { a } false => { b } }; }");
		assert!(matches!(&value.node, Nodes::Expression(Expressions::Unary { operand, .. }) if matches!(operand.node, Nodes::When { .. })));
	}

	#[test]
	fn block_values_are_final_expressions_without_a_semicolon() {
		let value = assigned_value("main: fn () -> void { x = when n { 0 => 1.0, 1 => return y, _ => { let t: f32 = y; t * 2.0 } }; }");
		let Nodes::When { arms, .. } = &value.node else { panic!("expected when") };
		let is_yield = |n: &Node| matches!(n.node, Nodes::Expression(Expressions::Yield { .. }));
		assert!(matches!(&arms[0].statements[..], [v] if is_yield(v)));
		assert!(matches!(&arms[1].statements[..], [Node { node: Nodes::Expression(Expressions::Return { value: Some(_) }) }]));
		assert!(matches!(&arms[2].statements[..], [_, v] if is_yield(v)));

		let value = assigned_value("main: fn () -> void { x = when c { true => { return y } false => { y } }; }");
		let Nodes::When { arms, .. } = &value.node else { panic!("expected when") };
		assert!(matches!(arms[0].statements[..], [Node { node: Nodes::Expression(Expressions::Return { value: Some(_) }) }]));
	}

	#[test]
	fn parse_grouping_parentheses() {
		let node = parse(&tokenize("main: fn () -> void { foo((a + b) * 3); }")).unwrap();
		assert!(matches!(&node["main"].node, Nodes::Function { .. }));
	}

	#[test]
	fn truncated_function_returns_an_error() {
		assert!(matches!(parse(&tokenize("main: fn () -> void {")), Err(ParsingFailReasons::BadSyntax { .. })));
	}
}
