//! Checks the graph rules and the JSON form of BEMX.

use super::json::{self, ParseError};
use super::{BinaryOperator, GraphBuilder, GraphError, Node, Surface, Type, Value};
use crate::formats::bemx::Expected;

#[test]
fn a_float_operand_applies_to_every_component_of_the_other() {
	let mut builder = GraphBuilder::new();
	let colour = builder.constant(Value::Vector3([1.0, 0.5, 0.25]));
	let half = builder.constant(Value::Float(0.5));

	let scaled = builder
		.add(Node::Binary {
			operator: BinaryOperator::Multiply,
			left: half,
			right: colour,
		})
		.expect("a float times a vector is a vector");

	assert_eq!(builder.r#type(scaled), Some(Type::Vector3));
}

#[test]
fn connections_of_different_widths_are_rejected() {
	let mut builder = GraphBuilder::new();
	let colour = builder.constant(Value::Vector3([1.0; 3]));
	let opaque = builder.constant(Value::Vector4([1.0; 4]));

	let error = builder
		.add(Node::Binary {
			operator: BinaryOperator::Add,
			left: colour,
			right: opaque,
		})
		.expect_err("a vector3 plus a vector4 has no type");

	assert!(matches!(
		error,
		GraphError::TypeMismatch {
			input: "in2",
			expected: Expected::TypeOrFloat(Type::Vector3),
			found: Type::Vector4,
			..
		}
	));
}

#[test]
fn a_surface_takes_inputs_of_its_declared_types_only() {
	let mut builder = GraphBuilder::new();
	let roughness = builder.constant(Value::Vector2([0.5, 0.5]));

	let error = builder
		.add(Node::Surface(Surface {
			roughness: Some(roughness),
			..Surface::default()
		}))
		.expect_err("roughness is a float");

	assert!(matches!(error, GraphError::TypeMismatch { input: "roughness", .. }));
}

#[test]
fn nodes_cannot_read_the_surface_or_nodes_added_after_them() {
	let mut builder = GraphBuilder::new();
	let surface = builder
		.add(Node::Surface(Surface::default()))
		.expect("an empty surface is valid");

	assert!(matches!(
		builder.add(Node::Magnitude { value: surface }),
		Err(GraphError::ReadsSurface { .. })
	));

	let later = super::NodeId::from_index(10);

	assert!(matches!(
		builder.add(Node::Magnitude { value: later }),
		Err(GraphError::UnknownInput { .. })
	));
}

#[test]
fn a_graph_finishes_with_a_surface() {
	let mut builder = GraphBuilder::new();
	let constant = builder.constant(Value::Float(1.0));

	assert!(matches!(builder.finish(constant), Err(GraphError::NotASurface { .. })));
}

#[test]
fn json_nodes_resolve_in_any_order_with_inline_constants_and_defaults() {
	let graph = json::parse(
		r#"{
			// The surface comes first and reads nodes written after it.
			nodes: [
				{ name: "surface", node: "surface", base_color: "tinted", roughness: 0.25 },
				{ name: "tinted", node: "multiply", in1: "albedo" },
				{ name: "albedo", node: "image", texture: "floor_texture", type: "color3" },
			],
		}"#,
	)
	.expect("graph should parse");

	let surface = graph.surface();
	let tinted = surface.base_color.expect("the base colour is written");

	assert_eq!(graph.r#type(tinted), Some(Type::Vector3));
	assert!(matches!(
		graph.node(tinted),
		Node::Binary { operator: BinaryOperator::Multiply, right, .. } if *graph.node(*right) == Node::Constant(Value::Float(1.0))
	));
	assert_eq!(
		surface.roughness.map(|roughness| graph.node(roughness)),
		Some(&Node::Constant(Value::Float(0.25)))
	);

	assert!(
		graph
			.nodes()
			.iter()
			.any(|node| matches!(node, Node::Image { texture, .. } if texture == "floor_texture"))
	);
}

#[test]
fn json_mistakes_name_the_node_they_are_in() {
	let parse = |nodes: &str| json::parse(&format!("{{ nodes: [{nodes}] }}")).expect_err("graph should not parse");

	assert_eq!(
		parse(r#"{ name: "surface", node: "surface", base_colour: 1.0 }"#),
		ParseError::UnknownField {
			node: Some("surface".to_string()),
			field: "base_colour".to_string(),
		}
	);
	assert_eq!(
		parse(r#"{ name: "x", node: "noise3d" }, { name: "surface", node: "surface" }"#),
		ParseError::UnknownKind {
			node: "x".to_string(),
			kind: "noise3d".to_string(),
		}
	);
	assert_eq!(
		parse(r#"{ name: "surface", node: "surface", roughness: "gloss" }"#),
		ParseError::UnknownReference {
			node: Some("surface".to_string()),
			field: "roughness".to_string(),
			reference: "gloss".to_string(),
		}
	);
	assert_eq!(
		parse(
			r#"{ name: "a", node: "sin", in: "b" }, { name: "b", node: "cos", in: "a" }, { name: "surface", node: "surface" }"#
		),
		ParseError::Cycle { node: "a".to_string() }
	);
	assert_eq!(
		parse(r#"{ name: "a", node: "position" }, { name: "a", node: "normal" }, { name: "surface", node: "surface" }"#),
		ParseError::DuplicateName { node: "a".to_string() }
	);
	assert_eq!(
		parse(r#"{ name: "pick", node: "switch", in1: 1.0, in3: 2.0 }, { name: "surface", node: "surface" }"#),
		ParseError::InvalidField {
			node: Some("pick".to_string()),
			field: "in3".to_string(),
			expected: "an input that follows every lower-numbered input",
		}
	);
	assert!(matches!(
		parse(r#"{ name: "surface", node: "surface", metalness: [1.0, 0.0] }"#),
		ParseError::Graph { node, error: GraphError::TypeMismatch { input: "metalness", .. } } if node == "surface"
	));
	for steps in ["minsteps: 0", "minsteps: 9, maxsteps: 8", "maxsteps: 257"] {
		assert!(
			matches!(
				parse(&format!(
					r#"{{ name: "relief", node: "parallax", texture: "height", {steps} }}, {{ name: "surface", node: "surface" }}"#
				)),
				ParseError::Graph { node, error: GraphError::InvalidSteps { .. } } if node == "relief"
			),
			"{steps}"
		);
	}
}

/// Verifies `transformnormal` reads the one pair of spaces the reference lists, written or left out.
#[test]
fn a_normal_transform_goes_from_object_space_to_world_space_only() {
	let parse = |fields: &str| {
		json::parse(&format!(
			r#"{{ nodes: [{{ name: "turned", node: "transformnormal", in: [0.0, 1.0, 0.0]{fields} }}, {{ name: "surface", node: "surface", normal: "turned" }}] }}"#
		))
	};

	for fields in ["", r#", fromspace: "object", tospace: "world""#] {
		let graph = parse(fields).expect("The graph should parse.");
		let normal = graph.surface().normal.expect("The surface reads the node.");
		assert!(matches!(graph.node(normal), Node::TransformNormal { .. }), "{fields}");
	}
	for fields in [r#", fromspace: "world""#, r#", tospace: "tangent""#, r#", fromspace: "model", tospace: "world""#] {
		assert!(parse(fields).is_err(), "{fields} should not parse");
	}
}

#[test]
fn json_documents_pick_their_surface() {
	assert_eq!(
		json::parse(r#"{ nodes: [{ name: "p", node: "position" }] }"#),
		Err(ParseError::MissingSurface)
	);
	assert_eq!(
		json::parse(r#"{ nodes: [{ name: "a", node: "surface" }, { name: "b", node: "surface" }] }"#),
		Err(ParseError::AmbiguousSurface)
	);

	let graph = json::parse(
		r#"{ surface: "b", nodes: [{ name: "a", node: "surface", roughness: 0.1 }, { name: "b", node: "surface" }] }"#,
	)
	.expect("a named surface resolves the choice");

	assert_eq!(graph.surface().roughness, None);
}

/// A graph is translucent when its surface sets `translucency`, whatever the input computes, and not otherwise.
#[test]
fn a_surface_that_sets_translucency_makes_a_translucent_graph() {
	let leaf = json::parse(
		r#"{ nodes: [
			{ name: "albedo", node: "image", texture: "base_color", type: "vector3" },
			{ name: "surface", node: "surface", base_color: "albedo", translucency: [0.0, 0.0, 0.0] },
		] }"#,
	)
	.expect("a surface with translucency should parse");
	assert!(leaf.is_translucent());

	let stone = json::parse(r#"{ nodes: [{ name: "surface", node: "surface", roughness: 0.9 }] }"#)
		.expect("a surface without translucency should parse");
	assert!(!stone.is_translucent());

	// `translucency` is a colour, as `base_color` is.
	json::parse(r#"{ nodes: [{ name: "surface", node: "surface", translucency: 0.5 }] }"#)
		.expect_err("a float translucency should not parse");
}

/// A graph scatters when its surface sets `subsurface_radius`, a colour of mean free paths, and `thickness` makes it
/// translucent only together with that radius and without `translucency`.
#[test]
fn subsurface_inputs_make_subsurface_and_translucent_graphs() {
	let skin = json::parse(
		r#"{ nodes: [
			{ name: "radius", node: "parameter", parameter: "radius", type: "vector3" },
			{ name: "surface", node: "surface", subsurface_radius: "radius" },
		] }"#,
	)
	.expect("a surface with a subsurface radius should parse");
	assert!(skin.is_subsurface());
	assert!(!skin.is_translucent());

	let ear = json::parse(
		r#"{ nodes: [{ name: "surface", node: "surface", subsurface_radius: [0.004, 0.0014, 0.0007], thickness: 0.01 }] }"#,
	)
	.expect("a subsurface surface with a thickness should parse");
	assert!(ear.is_subsurface());
	assert!(ear.is_translucent());

	let stone = json::parse(r#"{ nodes: [{ name: "surface", node: "surface", roughness: 0.9 }] }"#)
		.expect("a surface without subsurface inputs should parse");
	assert!(!stone.is_subsurface());

	// The radius is a colour, as `translucency` is.
	json::parse(r#"{ nodes: [{ name: "surface", node: "surface", subsurface_radius: 0.004 }] }"#)
		.expect_err("a float subsurface radius should not parse");
	let lone = json::parse(r#"{ nodes: [{ name: "surface", node: "surface", thickness: 0.01 }] }"#)
		.expect_err("a thickness without a subsurface radius should not parse");
	assert!(lone.to_string().contains("subsurface_radius"), "{lone}");
	json::parse(
		r#"{ nodes: [{ name: "surface", node: "surface", subsurface_radius: [0.004, 0.0014, 0.0007], thickness: 0.01, translucency: [0.5, 0.5, 0.5] }] }"#,
	)
	.expect_err("a thickness together with a translucency should not parse");
}

/// A graph displaces when its surface sets `displacement`, a world-space offset, so only a `vector3` connects to it.
#[test]
fn displacement_makes_a_displacing_graph() {
	let sway = json::parse(
		r#"{ nodes: [
			{ name: "normal", node: "normal" },
			{ name: "lift", node: "multiply", in1: "normal", in2: 0.1 },
			{ name: "surface", node: "surface", displacement: "lift" },
		] }"#,
	)
	.expect("a surface with a displacement should parse");
	assert!(sway.displaces());

	let stone = json::parse(r#"{ nodes: [{ name: "surface", node: "surface", roughness: 0.9 }] }"#)
		.expect("a surface without a displacement should parse");
	assert!(!stone.displaces());

	let along_normal = json::parse(r#"{ nodes: [{ name: "surface", node: "surface", displacement: 0.1 }] }"#)
		.expect_err("a float displacement should not parse");
	assert!(along_normal.to_string().contains("'displacement'"), "{along_normal}");
}

#[test]
fn json_error_messages_name_the_node_and_the_likely_cause() {
	let error = json::parse(r#"{ nodes: [{ name: "surface", node: "surface", metalness: [1.0, 0.0] }] }"#)
		.expect_err("graph should not parse");
	let message = error.to_string();

	assert!(message.contains("'surface'"), "{message}");
	assert!(message.contains("The most likely cause"), "{message}");
}

#[test]
fn written_text_reads_back_as_the_same_graph_with_names_first() {
	let source = r#"{
		// A comment, which a document doesn't keep.
		nodes: [
			{ type: "color3", texture: "color", node: "image", name: "base_color" },
			{ in2: [1.0, 0.9, 0.8], name: "tinted", node: "multiply", in1: "base_color" },
			{ name: "surface", node: "surface", roughness: 0.5, base_color: "tinted" },
		],
	}"#;
	let document = crate::asset::parse_json(source).unwrap();

	let written = json::write(&document);

	assert_eq!(crate::asset::parse_json(&written).unwrap(), document);
	assert_eq!(json::parse(&written).unwrap(), json::parse(source).unwrap());
	assert!(
		written.contains(r#"{ name: "tinted", node: "multiply", in1: "base_color", in2: [1.0, 0.9, 0.8] }"#),
		"{written}"
	);
}

#[test]
fn every_kind_accepts_the_fields_its_table_lists_and_no_other() {
	for kind in super::kinds::KINDS {
		// A graph needs one surface, so a surface under test is that one.
		let surface = if kind.produces {
			r#", { name: "surface", node: "surface" }"#
		} else {
			""
		};
		let node = |extra: &str| format!(r#"{{ nodes: [{{ name: "node", node: "{}"{extra} }}{surface}] }}"#, kind.name);
		// Other errors, such as a missing required input, are fine here: the fields themselves are accepted.
		for field in kind
			.inputs
			.iter()
			.map(|input| input.name)
			.chain(kind.settings.iter().map(|setting| setting.name))
		{
			let result = json::parse(&node(&format!(r#", {field}: 1"#)));
			assert!(
				!matches!(result, Err(ParseError::UnknownField { .. })),
				"{} rejects its own field {field}",
				kind.name
			);
		}
		assert!(
			matches!(json::parse(&node(r#", unlisted: 1"#)), Err(ParseError::UnknownField { .. })),
			"{} accepts a field its table doesn't list",
			kind.name
		);
	}
}

#[test]
fn an_input_left_out_reads_its_tables_default() {
	use super::kinds::{InputDefault, KINDS};

	// A constant every required input can read, and a setting value every kind takes.
	let mut compared = 0;
	for kind in KINDS.iter().filter(|kind| kind.produces) {
		let required = kind
			.inputs
			.iter()
			.filter(|input| input.default == InputDefault::Required)
			.map(|input| format!(", {}: [0.5, 0.5, 0.5]", input.name))
			.chain(kind.settings.iter().filter(|setting| setting.required).map(|setting| {
				let value = match setting.kind {
					super::kinds::SettingKind::Type => r#""vector3""#,
					super::kinds::SettingKind::Channels => r#""xyz""#,
					super::kinds::SettingKind::Value => "[0.5, 0.5, 0.5]",
					_ => r#""name""#,
				};
				format!(", {}: {value}", setting.name)
			}))
			.collect::<String>();
		for input in kind.inputs {
			let InputDefault::Value(default) = input.default else {
				continue;
			};
			let graph = |extra: &str| {
				json::parse(&format!(
					r#"{{ nodes: [{{ name: "node", node: "{}"{required}{extra} }}, {{ name: "surface", node: "surface" }}] }}"#,
					kind.name
				))
			};
			let written = default.iter().map(f32::to_string).collect::<Vec<_>>().join(", ");
			let written = if default.len() == 1 { written } else { format!("[{written}]") };
			// A node whose types don't fit these stand-in inputs is checked by its own tests instead.
			let (Ok(omitted), Ok(explicit)) = (graph(""), graph(&format!(", {}: {written}", input.name))) else {
				continue;
			};
			assert_eq!(omitted, explicit, "{}'s {} default", kind.name, input.name);
			compared += 1;
		}
	}
	assert!(compared > 20, "only {compared} defaults were compared");
}

/// A `geompropvalue` names a property of its material's domain and carries the type it declares.
#[test]
fn a_geometric_property_reads_the_named_property_as_its_type() {
	let graph = json::parse(
		r#"{ nodes: [
			{ name: "size", node: "geompropvalue", geomprop: "size", type: "vector2" },
			{ name: "width", node: "extract", in: "size", index: 0 },
			{ name: "surface", node: "surface", opacity: "width" },
		] }"#,
	)
	.expect("a graph reading a geometric property should parse");

	let size = graph
		.nodes()
		.iter()
		.position(|node| matches!(node, Node::GeometricProperty { name, r#type: Type::Vector2 } if name == "size"));
	assert!(size.is_some(), "The graph should hold the `size` property node.");
}

#[test]
fn a_geometric_property_without_a_name_is_rejected() {
	json::parse(r#"{ nodes: [{ name: "p", node: "geompropvalue", type: "float" }, { name: "surface", node: "surface" }] }"#)
		.expect_err("a geometric property needs a `geomprop`");
}

/// A graph being edited: two images of different widths, the surface, and a multiply missing both its inputs.
const EDITED: &str = r#"{
	nodes: [
		{ name: "albedo", node: "image", texture: "albedo_texture", type: "vector3" },
		{ name: "rough", node: "image", texture: "rough_texture", type: "float" },
		{ name: "surface", node: "surface" },
		{ name: "broken", node: "multiply" },
	],
}"#;

#[test]
fn a_connection_fits_when_the_source_has_a_type_the_input_takes() {
	let document = crate::asset::parse_json(EDITED).unwrap();
	assert_eq!(json::fits(&document, "rough", "surface", "roughness"), Some(true));
	assert_eq!(json::fits(&document, "albedo", "surface", "roughness"), Some(false));
	assert_eq!(json::fits(&document, "albedo", "surface", "base_color"), Some(true));
	// The multiply's other missing input doesn't hide the answer.
	assert_eq!(json::fits(&document, "albedo", "broken", "in1"), Some(true));
	// A node reading itself makes a loop, which typing can't judge.
	assert_eq!(json::fits(&document, "albedo", "albedo", "texcoord"), None);
}

#[test]
fn every_node_that_reads_has_its_type_while_others_are_broken() {
	let document = crate::asset::parse_json(EDITED).unwrap();
	assert_eq!(json::types(&document), [Some(Type::Vector3), Some(Type::Float), None, None]);
}

/// A field node produces a `vector4`, reads at a `vector3` position only, and needs a name. Its graph lists each field
/// it reads once, in the order the nodes first name them.
#[test]
fn a_graph_lists_the_fields_it_reads_once_each_in_first_use_order() {
	let graph = json::parse(
		r#"{ nodes: [
			{ name: "ground", node: "position" },
			{ name: "wind", node: "field", field: "wind" },
			{ name: "flow", node: "field", field: "flow", position: "ground" },
			{ name: "gust", node: "field", field: "wind", position: [0.0, 4.0, 0.0] },
			{ name: "surface", node: "surface" },
		] }"#,
	)
	.expect("field nodes should parse");
	assert_eq!(graph.fields().collect::<Vec<_>>(), ["wind", "flow"]);

	let mut builder = GraphBuilder::new();
	let wind = builder
		.add(Node::Field {
			name: "wind".to_string(),
			position: None,
		})
		.expect("a field at the shaded point");
	assert_eq!(builder.r#type(wind), Some(Type::Vector4));

	let screen = builder.constant(Value::Vector2([0.5, 0.5]));
	let error = builder
		.add(Node::Field {
			name: "wind".to_string(),
			position: Some(screen),
		})
		.expect_err("a field is read at a world position");
	assert!(matches!(error, GraphError::TypeMismatch { input: "position", .. }));

	let error = builder
		.add(Node::Field {
			name: String::new(),
			position: None,
		})
		.expect_err("a field needs a name");
	assert!(matches!(error, GraphError::UnnamedParameter { .. }));

	let stone = json::parse(r#"{ nodes: [{ name: "surface", node: "surface", roughness: 0.9 }] }"#).expect("a plain surface");
	assert_eq!(stone.fields().count(), 0);
}

#[test]
fn deep_reverse_ordered_bemx_graph_parses_iteratively_without_stack_overflow() {
	const CHAIN_LEN: usize = 8_000;
	let mut nodes = Vec::with_capacity(CHAIN_LEN + 2);
	nodes.push(serde_json::json!({
		"name": "surface",
		"node": "surface",
		"roughness": "n0"
	}));
	for i in 0..CHAIN_LEN {
		nodes.push(serde_json::json!({
			"name": format!("n{i}"),
			"node": "add",
			"in1": format!("n{}", i + 1),
			"in2": 0.0
		}));
	}
	nodes.push(serde_json::json!({
		"name": format!("n{CHAIN_LEN}"),
		"node": "constant",
		"value": 0.5
	}));

	let document = serde_json::json!({ "nodes": nodes });
	let graph = json::read(&document).expect("8,000-node reverse chain should parse without stack overflow");
	assert!(graph.surface().roughness.is_some());

	let types = json::types(&document);
	assert_eq!(types.len(), CHAIN_LEN + 2);
	assert_eq!(types[0], None);
	assert_eq!(types[1], Some(Type::Float));
	assert_eq!(types[CHAIN_LEN + 1], Some(Type::Float));
}
