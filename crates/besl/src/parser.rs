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
pub(crate) use expressions::{MODULES_DOCS_PATH, ROOT_MODULES, check_module_declarations, parse};
pub(crate) use operators::UNARY_PRECEDENCE;
pub use operators::{Operators, UnaryOperators};
pub use tree::{
	BindingResource, BufferMemoryClass, ElseBranch, Expressions, MatchArm, MatchPattern, Node, Nodes, ParsingFailReasons,
	RecordField, RecordRole, SignaturePart, TypeField, TypeName,
};
#[cfg(test)]
mod tests {
	use super::*;
	use crate::Operators;
	use crate::sampler::{Address, Anisotropy, Filter, Reduction, SamplerState};
	use crate::tokenizer::tokenize;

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
		.expect("stage-interface source should parse");

		assert!(matches!(
			root["instance_index"].node(),
			Nodes::Input {
				format: "u32",
				location: 0,
				..
			}
		));
		assert!(matches!(
			root["primitive_index"].node(),
			Nodes::Output {
				format: "u32",
				location: 1,
				count: None,
				..
			}
		));
		assert!(matches!(
			root["meshlet_indices"].node(),
			Nodes::Output {
				format: "u32",
				location: 2,
				count: Some(count),
				per_vertex: false,
				..
			} if count.get() == 126
		));
		assert!(matches!(
			root["uvs"].node(),
			Nodes::Output {
				format: "vec2f",
				location: 3,
				count: Some(count),
				per_vertex: true,
				..
			} if count.get() == 64
		));
		assert!(matches!(
			root["visible_meshlets"].node(),
			Nodes::TaskPayload {
				format: "u32",
				count,
				..
			} if count.get() == 32
		));
		assert!(matches!(
			root["visible_count"].node(),
			Nodes::Workgroup { format: "atomicu32", .. }
		));
		assert!(matches!(
			root["scratch"].node(),
			Nodes::Workgroup {
				format: "f32",
				count: Some(count),
				..
			} if count.get() == 64
		));
	}

	#[test]
	fn workgroup_array_rejects_zero_elements() {
		parse(&tokenize("scratch: workgroup<f32, 0>;")).expect_err("zero-length workgroup array should fail");
	}

	#[test]
	fn stage_interface_declarations_reject_invalid_locations_and_counts() {
		for source in [
			"value: input<u32, 256>;",
			"value: output<u32, 0, 0>;",
			"value: vertex_output<u32, 0, 0>;",
			"value: vertex_output<u32, 0>;",
			"value: task_payload<u32, 0>;",
			"value: workgroup<u32>",
		] {
			assert!(parse(&tokenize(source)).is_err(), "expected `{source}` to be rejected");
		}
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
		.expect("descriptor source should parse");

		let Nodes::Descriptor {
			resource_type,
			slot,
			read,
			write,
			count,
			..
		} = root["source"].node()
		else {
			panic!("expected source descriptor");
		};

		assert_eq!(*resource_type, "Texture2D");
		assert_eq!(*slot, 3);
		assert!(*read);
		assert!(!*write);
		assert_eq!(*count, None);
		assert!(!matches!(
			root["source"].node(),
			Nodes::Descriptor { runtime_array: true, .. }
		));
		assert!(matches!(
			root["result"].node(),
			Nodes::Descriptor {
				format: Some("rgba16f"),
				slot: 7,
				read: false,
				write: true,
				count: Some(count),
				..
			} if count.get() == 4
		));
		assert!(matches!(
			root["unformatted_result"].node(),
			Nodes::Descriptor {
				format: None,
				slot: 8,
				..
			}
		));
		assert!(matches!(
			root["data"].node(),
			Nodes::Descriptor {
				resource_type: "Data",
				slot: 11,
				read: true,
				write: true,
				..
			}
		));
		assert!(matches!(
			root["textures"].node(),
			Nodes::Descriptor { resource_type: "Texture2DArray", slot: 20, count: Some(count), .. }
				if count.get() == 16
		));
	}

	#[test]
	fn runtime_array_descriptor_rejects_fixed_element_or_resource_counts() {
		for source in [
			"instances: descriptor<{ type: Instance[4], binding: 1, access: read }>;",
			"instances: descriptor<{ type: Instance[], binding: 1, access: read, count: 4 }>;",
			"instances: descriptor<{ type: Instance[], binding: 1, access: read, memory: device, count: 4 }>;",
		] {
			assert!(
				parse(&tokenize(source)).is_err(),
				"invalid runtime-array descriptor should be rejected: {source}"
			);
		}
	}

	#[test]
	fn parse_source_push_constant_block() {
		let root = parse(&tokenize(
			r#"
				push_constant: push_constant {
					source_vertex_base: u32,
					destination_vertex_base: u32,
					vertex_count: u32,
				}
			"#,
		))
		.expect("push-constant source should parse");
		let Nodes::Scope { children, .. } = root.node() else {
			panic!("expected root scope");
		};

		assert!(matches!(
			children.as_slice(),
			[Node {
				node: Nodes::PushConstant { members },
				..
			}] if members.len() == 3
		));
	}

	#[test]
	fn descriptor_rejects_invalid_properties() {
		for source in [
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
		] {
			assert!(
				parse(&tokenize(source)).is_err(),
				"malformed descriptor should be rejected: {source}"
			);
		}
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
		.expect("sampler source should parse");

		let state = |name: &str| match root[name].node() {
			Nodes::Sampler { state, .. } => *state,
			_ => panic!("expected sampler {name}"),
		};
		assert_eq!(
			state("farthest_depth"),
			SamplerState {
				filter: Filter::Linear,
				mip_filter: Filter::Nearest,
				reduction: Reduction::Min,
				address: Address::Clamp,
				anisotropy: Anisotropy::Off,
			}
		);
		assert_eq!(
			state("tiled"),
			SamplerState {
				filter: Filter::Nearest,
				mip_filter: Filter::Linear,
				reduction: Reduction::Average,
				address: Address::Repeat,
				anisotropy: Anisotropy::Off,
			}
		);
		assert_eq!(
			state("grazing"),
			SamplerState {
				address: Address::Repeat,
				anisotropy: Anisotropy::X16,
				..SamplerState::default()
			}
		);
		assert_eq!(state("defaults"), SamplerState::default());
		assert!(matches!(
			root["pyramid"].node(),
			Nodes::Descriptor {
				sampler: Some("farthest_depth"),
				..
			}
		));
	}

	#[test]
	fn sampler_rejects_invalid_properties() {
		for source in [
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
		] {
			assert!(
				parse(&tokenize(source)).is_err(),
				"malformed sampler should be rejected: {source}"
			);
		}
	}

	#[test]
	fn descriptor_rejects_formats_on_resources_that_take_none() {
		// A storage image takes any format, and a 2D or 3D texture an integer one, which the lexer checks.
		for source in [
			"texture: descriptor<{ type: TextureCube<r32ui>, binding: 0, access: read }>;",
			"texture: descriptor<{ type: Texture2DArray<r32ui>, binding: 0, access: read }>;",
			"data: descriptor<{ type: Data<rgba16f>, binding: 0, access: read }>;",
		] {
			assert!(
				parse(&tokenize(source)).is_err(),
				"a format on a resource that takes none should be rejected: {source}"
			);
		}
	}

	#[test]
	fn parse_structural_entry_types_and_record_values() {
		let root = parse(&tokenize(
			"main: fn (input: StageInput, pipeline_input: interface { uv: vec2f, }) -> output { color: vec4f, } { return { color, }; }",
		))
		.expect("trailing-comma record source should parse");
		let Nodes::Function {
			params,
			return_type,
			statements,
			..
		} = root["main"].node()
		else {
			panic!("expected main function");
		};

		assert!(matches!(
			params[1].node(),
			Nodes::Parameter {
				r#type: TypeName::Record {
					role: RecordRole::Interface,
					fields,
				},
				..
			} if fields.len() == 1 && fields[0].name == "uv"
		));
		assert!(matches!(
			return_type,
			TypeName::Record {
				role: RecordRole::Output,
				fields,
			} if fields.len() == 1 && fields[0].name == "color"
		));
		assert!(matches!(
			statements[0].node(),
			Nodes::Expression(Expressions::Return { value: Some(value) })
				if matches!(value.node(), Nodes::Expression(Expressions::RecordLiteral { fields }) if fields.len() == 1 && fields[0].name == "color")
		));
	}

	#[test]
	fn record_and_struct_fields_require_comma_separators() {
		for source in [
			"main: fn (input: interface { uv: vec2f; }) -> void {}",
			"main: fn () -> output { color: vec4f; } { return { color: vec4f(1.0); }; }",
			"Instance: struct { position: vec3f; }",
			"Instance: struct { position: vec3f sprite_id: u32 }",
		] {
			assert!(
				parse(&tokenize(source)).is_err(),
				"non-comma field separators should be rejected: {source}"
			);
		}
	}

	#[test]
	fn call_arguments_require_comma_separators() {
		for source in ["main: fn () -> void { f(a b); }", "main: fn () -> void { f(,); }"] {
			assert!(
				matches!(parse(&tokenize(source)), Err(ParsingFailReasons::BadSyntax { .. })),
				"call arguments without comma separators should be rejected: {source}"
			);
		}
	}

	#[test]
	fn index_expressions_with_out_of_range_indices_parse() {
		// The call parser reads `items[4294967296]` as a possible array type name before it sees that no `(` follows.
		// That speculative read must not stop the variable parser from accepting the index expression.
		let source = "main: fn () -> void { let a: u32 = items[4294967296]; }";

		assert!(parse(&tokenize(source)).is_ok());
	}

	#[test]
	fn deeply_nested_unclosed_calls_return_a_syntax_error() {
		// Each unclosed call used to be retried as a variable followed by a grouped expression, which doubled the work
		// per nesting level. This depth would never finish under that behavior.
		let source = format!("main: fn () -> void {{ {}x; }}", "f(".repeat(64));

		assert!(matches!(parse(&tokenize(&source)), Err(ParsingFailReasons::BadSyntax { .. })));
	}

	#[test]
	fn deeply_nested_unclosed_loops_return_an_error() {
		// A statement must read its tokens once. Retrying a failed loop as a call and then as a value multiplied the work
		// per nesting level, so this depth would never finish.
		let source = format!("main: fn () -> void {{ {}", "for (i = if (c) { x = 0; ".repeat(64));

		assert!(parse(&tokenize(&source)).is_err());
	}

	#[test]
	fn syntax_nested_past_the_limit_returns_an_error() {
		// Parsing recurses once per nesting level, so these depths used to overflow the stack.
		let sources = [
			format!("main: fn () -> void {{ let x: i32 = {}1; }}", "-".repeat(760)),
			format!("main: fn () -> void {{ let x: u32 = {}; }}", vec!["1"; 1000].join(" + ")),
			format!("main: fn () -> void {{ {}{} }}", "if (true) { ".repeat(3000), "} ".repeat(3000)),
			format!("main: fn () -> void {{ let x: u32 = {}1{}; }}", "(".repeat(3000), ")".repeat(3000)),
			format!("main: fn () -> void {{ let x: u32 = {}1{}; }}", "match 0 { 0 => ".repeat(3000), ", _ => 1 }".repeat(3000)),
			format!("{}x: const u32 = 1;{}", "m: mod { ".repeat(3000), " }".repeat(3000)),
		];

		for source in sources {
			assert!(matches!(
				parse(&tokenize(&source)),
				Err(ParsingFailReasons::NestedTooDeeply { .. })
			));
		}
	}

	#[test]
	fn deeply_nested_block_and_arm_values_parse() {
		// Block and match arm values that start with a name are read once, not once as a statement and again as a value.
		let depth = 32;
		let if_values = format!("{}b{}", "a + if (c) { ".repeat(depth), " } else { b }".repeat(depth));
		let match_values = format!("{}b{}", "match n { 0 => a + ".repeat(depth), ", _ => b }".repeat(depth));

		for value in [if_values, match_values] {
			let source = format!("main: fn () -> void {{ x = {value}; }}");
			assert!(parse(&tokenize(&source)).is_ok(), "expected `{source}` to parse");
		}
	}

	#[test]
	fn test_parse_struct_and_function() {
		let source = "
Light: struct {
	position: vec3f,
	color: vec3f
}

#[vertex]
main: fn () -> void {
	let position: vec4f = vec4(0.0, 0.0, 0.0, 1.0);
	gl_Position = position;
}";

		let node = parse(&tokenize(source)).expect("Failed to parse");
		assert!(matches!(node.node, Nodes::Scope { .. }), "Not root node");

		let Nodes::Struct { name: "Light", fields } = &node["Light"].node else {
			panic!("Not a struct");
		};
		assert!(matches!(
			fields.as_slice(),
			[position, color]
				if matches!(&position.node, Nodes::Member { name: "position", r#type } if r#type == "vec3f")
					&& matches!(&color.node, Nodes::Member { name: "color", r#type } if r#type == "vec3f")
		));

		let Nodes::Function {
			name: "main",
			params,
			return_type,
			statements,
			..
		} = &node["main"].node
		else {
			panic!("Not a function");
		};
		assert_eq!(params.len(), 0);
		assert_eq!(*return_type, TypeName::Named("void"));
		assert_eq!(statements.len(), 2);

		let Nodes::Expression(Expressions::Operator {
			operator: Operators::Assignment,
			left,
			right,
		}) = &statements[0].node
		else {
			panic!("Not an assignment");
		};
		assert!(matches!(
			&left.node,
			Nodes::Expression(Expressions::VariableDeclaration { name, r#type: TypeName::Named("vec4f") }) if name == "position"
		));
		let Nodes::Expression(Expressions::Call {
			name: TypeName::Named("vec4"),
			parameters,
		}) = &right.node
		else {
			panic!("Not a function call");
		};
		assert_eq!(parameters.len(), 4);
		assert!(matches!(&parameters[0].node, Nodes::Expression(Expressions::Literal { value }) if value == "0.0"));
	}

	#[test]
	fn parse_match_rejects_malformed_arms() {
		for source in [
			"main: fn () -> void { match n { 0 => break 1 => break } }",
			"main: fn () -> void { match n { x => break, } }",
			"main: fn () -> void { match n { 0 if n => break, } }",
			"main: fn () -> void { match n { 0 break, } }",
		] {
			assert!(parse(&tokenize(source)).is_err(), "`{source}` should not parse");
		}
	}

	#[test]
	fn test_parse_const_with_expression() {
		let source = "
TAU: const f32 = 3.14 * 2.0;
";

		let node = parse(&tokenize(source)).expect("Failed to parse");

		let Nodes::Const {
			name: "TAU",
			r#type: TypeName::Named("f32"),
			value,
		} = &node["TAU"].node
		else {
			panic!("Expected a const node");
		};
		assert!(
			matches!(
				&value.node,
				Nodes::Expression(Expressions::Operator {
					operator: Operators::Multiply,
					..
				})
			),
			"Expected an operator expression, got: {:?}",
			value.node
		);
	}

	#[test]
	fn parse_nested_array_type_without_flattening() {
		let tokens = tokenize("f32 [ 3 ] [ 4 ]");
		let mut tokens = iterator::Tokens::new(&tokens);
		let base_type = tokens.next().expect("Expected a base type");
		let (type_name, mut iterator) = parse_type_name(tokens, base_type).expect("Failed to parse type");

		assert_eq!(
			type_name,
			TypeName::Array {
				element: Box::new(TypeName::Array {
					element: Box::new(TypeName::Named("f32")),
					count: 3,
				}),
				count: 4,
			}
		);
		assert!(iterator.next().is_none());
	}

	#[test]
	fn parse_bitwise_expression() {
		let source = "
main: fn () -> void {
	let packed: u32 = 1 << 8 | 2 ^ 3 & 255;
}";

		let node = parse(&tokenize(source)).expect("Failed to parse");

		let main_node = &node["main"];
		let Nodes::Function { statements, .. } = &main_node.node else {
			panic!("Expected main function");
		};

		let Nodes::Expression(Expressions::Operator { operator, right, .. }) = &statements[0].node else {
			panic!("Expected assignment expression");
		};

		assert_eq!(*operator, Operators::Assignment);

		let Nodes::Expression(Expressions::Operator { operator, left, right }) = &right.node else {
			panic!("Expected bitwise or expression");
		};

		assert_eq!(*operator, Operators::BitwiseOr);
		assert!(matches!(
			left.node,
			Nodes::Expression(Expressions::Operator { operator, .. }) if operator == Operators::ShiftLeft
		));

		// XOR binds tighter than OR and looser than AND.
		let Nodes::Expression(Expressions::Operator { operator, right, .. }) = &right.node else {
			panic!("Expected bitwise xor expression");
		};

		assert_eq!(*operator, Operators::BitwiseXor);
		assert!(matches!(
			right.node,
			Nodes::Expression(Expressions::Operator { operator, .. }) if operator == Operators::BitwiseAnd
		));
	}

	/// Returns the right side of the assignment that `source`'s `main` holds as its only statement.
	fn assigned_value(source: &'static str) -> Node<'static> {
		// The tokens outlive the parsed node, which borrows them, so the test leaks them.
		let tokens: &'static [&'static str] = Box::leak(tokenize(source).into_boxed_slice());
		let node = parse(tokens).expect("Failed to parse");
		let Nodes::Function { statements, .. } = &node["main"].node else {
			panic!("Expected main function");
		};
		let Nodes::Expression(Expressions::Operator {
			operator: Operators::Assignment,
			right,
			..
		}) = &statements[0].node
		else {
			panic!("Expected an assignment");
		};
		(**right).clone()
	}

	#[test]
	fn prefix_operators_bind_tighter_than_binary_operators_and_looser_than_member_access() {
		// `-a * b` is `(-a) * b`.
		let value = assigned_value("main: fn () -> void { x = -a * b; }");
		let Nodes::Expression(Expressions::Operator {
			operator: Operators::Multiply,
			left,
			..
		}) = &value.node
		else {
			panic!("Expected a product, found {value:?}");
		};
		assert!(matches!(
			left.node,
			Nodes::Expression(Expressions::Unary {
				operator: crate::UnaryOperators::Negate,
				..
			})
		));

		// `!a && b` is `(!a) && b`, and `~a & b` is `(~a) & b`.
		for (source, operator, prefix) in [
			(
				"main: fn () -> void { x = !a && b; }",
				Operators::LogicalAnd,
				crate::UnaryOperators::LogicalNot,
			),
			(
				"main: fn () -> void { x = ~a & b; }",
				Operators::BitwiseAnd,
				crate::UnaryOperators::BitwiseNot,
			),
		] {
			let value = assigned_value(source);
			let Nodes::Expression(Expressions::Operator {
				operator: found, left, ..
			}) = &value.node
			else {
				panic!("Expected a binary operator for {source}");
			};
			assert_eq!(*found, operator, "{source}");
			assert!(
				matches!(left.node, Nodes::Expression(Expressions::Unary { operator: found, .. }) if found == prefix),
				"{source}"
			);
		}
		// `a - -b` subtracts a negation.
		let value = assigned_value("main: fn () -> void { x = a - -b; }");
		let Nodes::Expression(Expressions::Operator {
			operator: Operators::Minus,
			right,
			..
		}) = &value.node
		else {
			panic!("Expected a difference, found {value:?}");
		};
		assert!(matches!(right.node, Nodes::Expression(Expressions::Unary { .. })));

		// `-a.b` negates the member, and `- -a` nests two negations.
		let value = assigned_value("main: fn () -> void { x = -a.b; }");
		let Nodes::Expression(Expressions::Unary { operand, .. }) = &value.node else {
			panic!("Expected a negation, found {value:?}");
		};
		assert!(matches!(operand.node, Nodes::Expression(Expressions::Accessor { .. })));
		let value = assigned_value("main: fn () -> void { x = - -a; }");
		let Nodes::Expression(Expressions::Unary { operand, .. }) = &value.node else {
			panic!("Expected a negation, found {value:?}");
		};
		assert!(matches!(operand.node, Nodes::Expression(Expressions::Unary { .. })));
	}

	/// An `if` or `match` value is one whole operand, like a parenthesized expression.
	#[test]
	fn if_and_match_values_bind_like_parenthesized_operands() {
		// `a + if (c) { b } else { d } * 2` is `a + ((if …) * 2)`.
		let value = assigned_value("main: fn () -> void { x = a + if (c) { b } else { d } * 2; }");
		let Nodes::Expression(Expressions::Operator {
			operator: Operators::Plus,
			right,
			..
		}) = &value.node
		else {
			panic!("Expected a sum, found {value:?}");
		};
		let Nodes::Expression(Expressions::Operator {
			operator: Operators::Multiply,
			left,
			..
		}) = &right.node
		else {
			panic!("Expected a product, found {right:?}");
		};
		let Nodes::Conditional {
			statements, else_branch, ..
		} = &left.node
		else {
			panic!("Expected an `if` value, found {left:?}");
		};
		assert!(matches!(
			statements[..],
			[Node {
				node: Nodes::Expression(Expressions::Yield { .. })
			}]
		));
		assert!(matches!(else_branch, Some(ElseBranch::Block(statements)) if statements.len() == 1));

		// A member access applies to the whole `match`, and a prefix operator to the whole `if`.
		let value = assigned_value("main: fn () -> void { x = match n { 0 => a, _ => b }.y; }");
		let Nodes::Expression(Expressions::Accessor { left, .. }) = &value.node else {
			panic!("Expected a member access, found {value:?}");
		};
		assert!(matches!(left.node, Nodes::Match { .. }));
		let value = assigned_value("main: fn () -> void { x = -if (c) { a } else { b }; }");
		let Nodes::Expression(Expressions::Unary { operand, .. }) = &value.node else {
			panic!("Expected a negation, found {value:?}");
		};
		assert!(matches!(operand.node, Nodes::Conditional { .. }));
	}

	/// A block's last expression without `;` is its value, while control flow stays a statement.
	#[test]
	fn block_values_are_final_expressions_without_a_semicolon() {
		let value = assigned_value(
			"main: fn () -> void { x = match n { 0 => 1.0, 1 => return y, _ => { let t: f32 = y; t * 2.0 } }; }",
		);
		let Nodes::Match { arms, .. } = &value.node else {
			panic!("Expected a match, found {value:?}");
		};
		let is_yield = |node: &Node| matches!(node.node, Nodes::Expression(Expressions::Yield { .. }));
		assert!(matches!(&arms[0].statements[..], [value] if is_yield(value)));
		assert!(matches!(
			&arms[1].statements[..],
			[Node {
				node: Nodes::Expression(Expressions::Return { value: Some(_) })
			}]
		));
		assert!(matches!(&arms[2].statements[..], [_, value] if is_yield(value)));

		let value = assigned_value("main: fn () -> void { x = if (c) { return y } else { y }; }");
		let Nodes::Conditional { statements, .. } = &value.node else {
			panic!("Expected an `if` value, found {value:?}");
		};
		assert!(matches!(
			statements[..],
			[Node {
				node: Nodes::Expression(Expressions::Return { value: Some(_) })
			}]
		));
	}

	#[test]
	fn parse_grouping_parentheses() {
		// Minimal repro: grouping parentheses inside a function call
		let source = r#"
main: fn () -> void {
	foo((a + b) * 3);
}
"#;
		let node = parse(&tokenize(source)).expect("Failed to parse");
		let func = &node["main"];

		assert!(matches!(&func.node, Nodes::Function { .. }));
	}

	#[test]
	fn truncated_function_returns_an_error() {
		assert!(matches!(
			parse(&tokenize("main: fn () -> void {")),
			Err(ParsingFailReasons::BadSyntax { .. })
		));
	}
}
