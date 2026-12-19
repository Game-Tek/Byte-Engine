use std::fmt::Write as _;

use super::*;
use crate::parser;

pub(super) const INTEGER_TEXTURES_DOCS_PATH: &str = "reference/besl/interface#integer-textures";

const DECLARATION_ORDER_DOCS_PATH: &str = "reference/besl/language#declaration-order";
const DESCRIPTORS_DOCS_PATH: &str = "reference/besl/interface#descriptors";
pub(super) const MODULES_DOCS_PATH: &str = "reference/besl/language#modules";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DescendantSearch {
	Any,
	NonIntrinsic,
}

/// Resolves a node reference by searching the current lexical scope chain.
///
/// A function in the chain is one the lookup runs inside, so its parameters are visible. Its earlier locals are visible
/// too: the lexer pushes each statement onto the chain after the function, so the chain searches them before it
/// reaches the function. Functions reached while searching an enclosing scope keep theirs private. See
/// [`find_descendant`].
///
/// A path such as `noise::hash` resolves through [`resolve_path`].
pub(super) fn get_reference(program: &Program, chain: &[NodeId], name: &str) -> Option<NodeId> {
	// Most names hold no `:`, and the character test needs no substring searcher, so it runs first.
	if name.contains(':') && name.contains("::") {
		return resolve_path(program, chain, name);
	}

	// A name that no node carries resolves to nothing, so the search below compares interned names only.
	find_reference(program, chain, program.find_name(name)?)
}

/// Resolves the bare name `name` through the lexical scope chain, as [`get_reference`] describes.
fn find_reference(program: &Program, chain: &[NodeId], name: Name) -> Option<NodeId> {
	// Each level searches its own subtree. The root's built-ins, which every lookup that reaches the root would scan,
	// answer from a shared index instead (see `Program::builtins_named`); the program's own declarations are scanned.
	for node in chain.iter().rev() {
		let reference = match program[node].node() {
			Nodes::Intrinsic { .. } => find_descendant(program, node, name, DescendantSearch::Any),
			Nodes::Function {
				name: function_name,
				params,
				..
			} => (*function_name == name)
				.then_some(*node)
				.or_else(|| find_named_child(program, params, name)),
			_ => find_descendant(program, node, name, DescendantSearch::NonIntrinsic),
		};

		if let Some(c) = reference {
			return Some(c);
		}
	}

	None
}

/// Resolves a path such as `lighting::brdf::ggx` to the declaration it names.
///
/// The first segment is `crate` (the root), `self` (the innermost module of `chain`), one or more `super` (each one
/// module further out), or a name visible from `chain`, usually a module. Each later segment names a declaration of
/// the module before it.
pub(super) fn resolve_path(program: &Program, chain: &[NodeId], path: &str) -> Option<NodeId> {
	// A path from the asset root starts at the module from the asset root that its start names.
	if let Some(rest) = path.strip_prefix("::") {
		return resolve_root_path(program, chain, rest);
	}

	let mut segments = path.split("::").peekable();
	// The modules that enclose the lookup, innermost first. The root is the last one.
	let mut modules = chain
		.iter()
		.rev()
		.filter(|node| matches!(program[*node].node(), Nodes::Scope { .. }));

	let mut current = match segments.next()? {
		"crate" => *chain.first()?,
		"self" => *modules.next()?,
		"super" => {
			modules.next()?;
			while segments.next_if_eq(&"super").is_some() {
				modules.next()?;
			}
			*modules.next()?
		}
		name => get_reference(program, chain, name)?,
	};

	for segment in segments {
		let next = match program[current].node() {
			Nodes::Scope { children, .. } => find_named_child(program, children, program.find_name(segment)?)?,
			_ => return None,
		};
		current = next;
	}

	Some(current)
}

/// Returns the scope chain of the module at `path`, a list of module names from the program root, as code inside that
/// module sees it: the root first, then each module down to it. `chain` is the chain of the code asking, which holds
/// the scope of the modules from the asset root while those link.
pub(super) fn module_chain(program: &Program, chain: &[NodeId], path: &[&str]) -> Option<Vec<NodeId>> {
	let mut modules = vec![*chain.first()?];
	for segment in path {
		let segment = program.find_name(segment)?;
		let current = *modules.last()?;
		let next = match program[current].node() {
			Nodes::Scope { children, .. } => find_named_child(program, children, segment),
			_ => None,
		}
		// A scope that is still linking is on `chain`, not yet in its parent.
		.or_else(|| chain.iter().find(|node| program[*node].get_name() == Some(segment)).cloned())?;
		modules.push(next);
	}
	Some(modules)
}

/// Resolves `path`, a path from the asset root without its leading `::`, among the modules from the asset root that
/// the program holds in its `::` scope. The module is the one whose name starts the path; the rest names a declaration
/// in it.
fn resolve_root_path(program: &Program, chain: &[NodeId], path: &str) -> Option<NodeId> {
	// No node is named `::` until a module from the asset root links, so there is nothing to resolve before that.
	let root_modules = program.find_name("::")?;
	// While those modules link, their scope is on the chain and not yet in the program root.
	let modules = chain
		.iter()
		.find(|node| program[*node].get_name() == Some(root_modules))
		.cloned()
		.or_else(|| match program[chain.first()?].node() {
			Nodes::Scope { children, .. } => find_named_child(program, children, root_modules),
			_ => None,
		})?;
	let (mut current, rest) = match program[modules].node() {
		Nodes::Scope { children, .. } => children.iter().find_map(|module| {
			let module_ref = &program[module];
			let name = program.text(module_ref.get_name()?);
			let rest = match path.strip_prefix(name)? {
				"" => "",
				rest => rest.strip_prefix("::")?,
			};
			Some((*module, rest.to_string()))
		})?,
		_ => return None,
	};
	for segment in rest.split("::").filter(|segment| !segment.is_empty()) {
		let next = match program[current].node() {
			Nodes::Scope { children, .. } => find_named_child(program, children, program.find_name(segment)?)?,
			_ => return None,
		};
		current = next;
	}
	Some(current)
}

/// Finds `name` among the declarations of one scope, as code inside the scope sees them: the scope's own declarations
/// first, then the names its `use` declarations bring in, explicit ones before `*` ones.
///
/// A nested module is a namespace, so the search never looks inside one. Code reaches its declarations through a path
/// or a `use`.
fn find_in_scope(program: &Program, children: &[NodeId], name: Name) -> Option<NodeId> {
	find_named_child(program, children, name)
		.or_else(|| children.iter().find_map(|child| imported(program, child, name, false)))
		.or_else(|| children.iter().find_map(|child| imported(program, child, name, true)))
		.or_else(|| {
			children
				.iter()
				.filter(|child| !matches!(program[*child].node(), Nodes::Scope { .. }))
				.find_map(|child| find_descendant(program, child, name, DescendantSearch::NonIntrinsic))
		})
}

/// Returns the declaration `name` that the `use` declaration `node` brings into its scope. `glob` selects whether
/// `use module::*;` declarations or explicit ones answer.
fn imported(program: &Program, node: &NodeId, name: Name, glob: bool) -> Option<NodeId> {
	let node = &program[node];
	let Nodes::Use { name: alias, target } = node.node() else {
		return None;
	};

	match alias {
		Some(alias) if !glob => (*alias == name).then_some(*target),
		None if glob => match program[target].node() {
			Nodes::Scope { children, .. } => find_named_child(program, children, name),
			_ => None,
		},
		_ => None,
	}
}

/// Resolves a type name to its struct declaration.
///
/// Only struct nodes declare types. Accepting any named node would let a type name such as `root` or a function's own
/// name point back at an ancestor, which forms an `Rc` cycle that is never freed.
pub(super) fn resolve_type(program: &mut Program, chain: &[NodeId], type_name: &str) -> Result<NodeId, LexError> {
	let existing = get_reference(program, chain, type_name);
	if let Some(existing) = existing.filter(|node| matches!(program[node].node(), Nodes::Struct { .. })) {
		return Ok(existing);
	}

	if type_name.contains('[') {
		let mut parts = type_name.split(['[', ']']);
		let element_type_name = parts.next().ok_or_else(|| LexError::invalid("No type name"))?;
		let count = parts
			.next()
			.ok_or_else(|| LexError::invalid("No count"))?
			.parse::<usize>()
			.map_err(|_| LexError::invalid("Invalid count"))?;

		let element_type = parser::TypeName::Named(element_type_name);
		return resolve_array_type(program, chain, &element_type, count);
	}

	Err(LexError::ReferenceToUndefinedType {
		type_name: type_name.to_string(),
	})
}

/// Resolves a source descriptor's resource type into the existing semantic binding representation.
pub(super) fn resolve_descriptor_type(
	program: &mut Program,
	chain: &[NodeId],
	resource_type: &str,
	format: Option<&str>,
	runtime_array: bool,
	attachment: Option<u32>,
) -> Result<BindingTypes, LexError> {
	if runtime_array {
		if format.is_some() {
			return Err(LexError::invalid(
				"Runtime buffer arrays cannot declare an image format. The most likely cause is that [] was attached to a formatted storage image.",
			));
		}
		let element = resolve_type(program, chain, resource_type)?;
		// Records (user structs and built-in vectors) have fields; numeric scalars are field-less built-ins that still
		// have a byte representation. Empty structs, `bool`, `void`, and resource handles have none.
		let storable = match program[element].node() {
			Nodes::Struct { fields, .. } if !fields.is_empty() => true,
			Nodes::Struct { name, .. } => super::ast::STORABLE_SCALAR_TYPES.contains(&program.text(*name)),
			_ => false,
		};
		if !storable {
			return Err(LexError::invalid(format!(
				"Runtime buffer element `{resource_type}` has no storable buffer representation. The most likely cause is that [] was attached to a boolean, empty, or resource-handle type."
			)));
		}
		return Ok(BindingTypes::BufferArray { element, fixed: None });
	}

	if resource_type == "InputAttachment" {
		return super::attachments::resolve_input_attachment(format, attachment);
	}

	if format.is_some() && !matches!(
		resource_type,
		"StorageImage" | "StorageImageArray" | "StorageImage3D" | "Texture2D" | "Texture3D"
	) {
		return Err(LexError::invalid(format!(
			"Resource type {resource_type} cannot declare a texel format. The most likely cause is that a format was attached to a descriptor that isn't a StorageImage, StorageImageArray, StorageImage3D, Texture2D, Texture3D, or InputAttachment. Remove the format."
		)));
	}

	// A sampled texture takes a format only to hold unsigned integer texels; without one its texels are floats.
	let texels = match (resource_type, format) {
		("Texture2D" | "Texture3D", Some(format)) => Some(UnsignedTexels::from_token(format).ok_or_else(|| {
			LexError::invalid(format!(
				"{resource_type}<{format}> isn't an integer texture format. The most likely cause is a floating-point or misspelled format on a sampled texture, which takes a format only for unsigned integer texels. Use `r8ui`, `r16ui`, or `r32ui`, or remove the format. See {}.",
				crate::online_docs_url(INTEGER_TEXTURES_DOCS_PATH)
			))
		})?),
		_ => None,
	};
	let texture = |format: &str| {
		Ok(BindingTypes::CombinedImageSampler {
			format: format.to_string(),
			texels,
			sampler: None,
		})
	};

	match resource_type {
		"Texture2D" => texture(""),
		"Texture2DArray" => texture("ArrayTexture2D"),
		"Texture3D" => texture("Texture3D"),
		"TextureCube" => texture("TextureCube"),
		"TextureCubeArray" => texture("TextureCubeArray"),
		"StorageImage" => Ok(BindingTypes::Image {
			format: format.map(str::to_string),
			shape: crate::ImageShape::Flat,
		}),
		"StorageImageArray" => Ok(BindingTypes::Image {
			format: format.map(str::to_string),
			shape: crate::ImageShape::Layered,
		}),
		"StorageImage3D" => Ok(BindingTypes::Image {
			format: format.map(str::to_string),
			shape: crate::ImageShape::Volume,
		}),
		"AccelerationStructure" => Ok(BindingTypes::AccelerationStructure),
		struct_name => {
			let r#struct = resolve_type(program, chain, struct_name)?;
			let members = match program[r#struct].node() {
				// A scalar built-in is a field-less struct, and so is an empty struct: neither gives a buffer a member
				// that backends can lay out, read, or write.
				Nodes::Struct { fields, .. } if fields.is_empty() => {
					return Err(LexError::invalid(format!(
						"Buffer descriptor type `{struct_name}` has no members. The most likely cause is a scalar, such as `u32`, or an empty struct used as a buffer's type. Declare `{struct_name}[]` and use element 0, or give the struct a member. See {}.",
						crate::online_docs_url(DESCRIPTORS_DOCS_PATH)
					)));
				}
				Nodes::Struct { fields, .. } => fields.clone(),
				_ => {
					return Err(LexError::ReferenceToUndefinedType {
						type_name: struct_name.to_string(),
					});
				}
			};
			Ok(BindingTypes::Buffer { members })
		}
	}
}

/// Resolves a structural array type and creates its semantic indexed members.
pub(super) fn resolve_array_type(
	program: &mut Program,
	chain: &[NodeId],
	element_type_name: &parser::TypeName,
	count: usize,
) -> Result<NodeId, LexError> {
	let mut array_name = String::new();
	append_type_name(&mut array_name, element_type_name);
	let _ = write!(array_name, "[{count}]");
	if let Some(existing) = get_reference(program, chain, &array_name) {
		return Ok(existing);
	}

	let element_type = resolve_type_name(program, chain, element_type_name)?;
	let fields = (0..count)
		.map(|index| {
			let name = program.intern(&format!("value_{index}"));
			program.add(Node::member(name, element_type))
		})
		.collect();
	let name = program.intern(&array_name);
	Ok(program.add(Node::new(Nodes::Struct {
		name,
		template: Some(element_type),
		fields,
	})))
}

/// Appends a structural parser type's canonical spelling to an owned name.
pub(super) fn append_type_name(name: &mut String, type_name: &parser::TypeName) {
	match type_name {
		parser::TypeName::Named(type_name) => name.push_str(type_name),
		parser::TypeName::Array { element, count } => {
			append_type_name(name, element);
			let _ = write!(name, "[{count}]");
		}
		parser::TypeName::Record { role, .. } => {
			let _ = write!(name, "{role}");
		}
		parser::TypeName::Bailing(value) => {
			append_type_name(name, value);
			name.push_str(" | ()");
		}
	}
}

/// Resolves a parser type without flattening its array structure into source text.
pub(super) fn resolve_type_name(
	program: &mut Program,
	chain: &[NodeId],
	type_name: &parser::TypeName,
) -> Result<NodeId, LexError> {
	match type_name {
		parser::TypeName::Named(type_name) => resolve_type(program, chain, type_name),
		parser::TypeName::Array { element, count } => {
			let count = usize::try_from(*count).map_err(|_| LexError::invalid("Invalid count"))?;
			resolve_array_type(program, chain, element, count)
		}
		parser::TypeName::Record { role, .. } => Err(LexError::invalid(format!(
			"Anonymous {role} types are valid only on main. The most likely cause is that a structural stage type was used as an ordinary value type."
		))),
		parser::TypeName::Bailing(value) => Err(LexError::invalid(format!(
			"`{value} | ()` isn't a value type. The most likely cause is a bailing type outside a function's return type, the only place `| ()` is valid."
		))),
	}
}

/// Resolves a bare name through the lexical scope chain.
pub(super) fn resolve_member(program: &Program, chain: &[NodeId], name: &str) -> Result<NodeId, LexError> {
	get_reference(program, chain, name).ok_or_else(|| LexError::UndeclaredName { name: name.to_string() })
}

/// Resolves the name after `.` in `left.name` to a member of `left`'s type.
///
/// Member names form their own namespace, so a local, binding, or field named `name` elsewhere in scope never
/// shadows the member.
pub(super) fn resolve_accessed_member(program: &Program, left: &NodeId, name: &str) -> Result<NodeId, LexError> {
	// A member its owner lacks is a misspelling, never a declaration that comes too late, so it reports its own error
	// rather than an undeclared name, which `explain_declaration_order` would match against later declarations.
	let missing = |owner: Option<&str>| {
		LexError::invalid(match owner {
			Some(owner) => format!(
				"`{name}` isn't a member of `{owner}`. The most likely cause is a misspelled member name. Use one of the members of `{owner}`."
			),
			None => format!(
				"Member `{name}` is read from a value without members. The most likely cause is `.{name}` after a texture, an image, or another resource that holds no members. Read members only from structs, buffer descriptors, and the `push_constant` block."
			),
		})
	};

	let owner = |node: &Node| node.get_name().map(|owner| program.text(owner));
	// A name no node carries is no member of anything, so the searches below compare interned names only.
	let find_member = |members: &[NodeId]| {
		program
			.find_name(name)
			.and_then(|name| find_named_child(program, members, name))
	};

	// Buffer bindings and push constants declare their members on themselves rather than on a value type.
	if let Some(source) = expression_source(program, left) {
		let source = &program[source];
		match source.node() {
			Nodes::Binding {
				r#type: BindingTypes::Buffer { members },
				..
			}
			| Nodes::PushConstant { members } => {
				return find_member(members).ok_or_else(|| missing(owner(source)));
			}
			_ => {}
		}
	}

	let r#type = infer_expression_type(program, left).ok_or_else(|| missing(None))?;
	let r#type = &program[r#type];
	match r#type.node() {
		Nodes::Struct { fields, .. } => find_member(fields).ok_or_else(|| missing(owner(r#type))),
		_ => Err(missing(owner(r#type))),
	}
}

pub(super) fn find_descendant(program: &Program, node: &NodeId, child_name: Name, mode: DescendantSearch) -> Option<NodeId> {
	let prefer_descendants_before_self = mode == DescendantSearch::NonIntrinsic
		&& matches!(
			program[node].node(),
			Nodes::PushConstant { .. }
				| Nodes::Member { .. }
				| Nodes::Parameter { .. }
				| Nodes::Input { .. }
				| Nodes::Output { .. }
				| Nodes::TaskPayload { .. }
				| Nodes::Workgroup { .. }
				| Nodes::Expression(Expressions::Member { .. })
		);

	if !prefer_descendants_before_self && program[node].get_name() == Some(child_name) {
		return Some(*node);
	}

	let result = match program[node].node() {
		// Lexical lookup sees only declared names. Struct fields, a value's type members, and resource members are
		// reached through `value.member` (see `resolve_accessed_member`), and a function's parameters and locals are
		// private to it.
		Nodes::Struct { .. }
		| Nodes::Member { .. }
		| Nodes::Parameter { .. }
		| Nodes::Function { .. }
		| Nodes::PushConstant { .. }
		| Nodes::Binding { .. }
			if mode == DescendantSearch::NonIntrinsic =>
		{
			None
		}
		// The root's built-ins can only be found by their own name, so the root asks the built-in index before it
		// scans the program's own declarations.
		Nodes::Scope { .. } if mode == DescendantSearch::NonIntrinsic && *node == program.root() => program
			.builtins_named(child_name)
			.first()
			.copied()
			.or_else(|| find_in_scope(program, program.root_declarations(), child_name)),
		Nodes::Scope { children, .. } if mode == DescendantSearch::NonIntrinsic => find_in_scope(program, children, child_name),
		Nodes::Scope { children, .. } | Nodes::Struct { fields: children, .. } | Nodes::PushConstant { members: children } => {
			find_in_children(program, children, child_name, mode == DescendantSearch::NonIntrinsic, mode)
		}
		Nodes::Intrinsic { elements, .. } => {
			if mode == DescendantSearch::Any {
				find_in_children(program, elements, child_name, false, mode)
			} else {
				None
			}
		}
		Nodes::Member { r#type, .. } | Nodes::Parameter { r#type, .. } => find_descendant(program, r#type, child_name, mode),
		Nodes::Function { params, statements, .. } => find_in_function(program, params, statements, child_name, mode),
		// Control-flow statements own their block scopes, so later statements never see declarations inside them.
		Nodes::Conditional { .. } | Nodes::When { .. } | Nodes::ForLoop { .. } => None,
		Nodes::Expression(expression) => find_in_expression(program, expression, child_name, mode),
		Nodes::Binding {
			r#type: BindingTypes::Buffer { members },
			..
		} => find_in_descendants(program, members, child_name, mode),
		Nodes::Binding {
			r#type: BindingTypes::BufferArray { element, .. },
			..
		} => find_descendant(program, element, child_name, mode),
		Nodes::Input { format, .. }
		| Nodes::Output { format, .. }
		| Nodes::TaskPayload { format, .. }
		| Nodes::Workgroup { format, .. } => find_descendant(program, format, child_name, mode),
		_ => None,
	};

	result.or_else(|| {
		if prefer_descendants_before_self && program[node].get_name() == Some(child_name) {
			Some(*node)
		} else {
			None
		}
	})
}

pub(super) fn find_in_children(
	program: &Program,
	children: &[NodeId],
	child_name: Name,
	prefer_direct_children: bool,
	mode: DescendantSearch,
) -> Option<NodeId> {
	if prefer_direct_children {
		find_named_child(program, children, child_name).or_else(|| find_in_descendants(program, children, child_name, mode))
	} else {
		find_in_descendants(program, children, child_name, mode)
	}
}

pub(super) fn find_named_child(program: &Program, children: &[NodeId], child_name: Name) -> Option<NodeId> {
	children
		.iter()
		.find(|child| program[*child].get_name() == Some(child_name))
		.cloned()
}

pub(super) fn find_in_descendants(
	program: &Program,
	children: &[NodeId],
	child_name: Name,
	mode: DescendantSearch,
) -> Option<NodeId> {
	children
		.iter()
		.find_map(|child| find_descendant(program, child, child_name, mode))
}

pub(super) fn find_in_function(
	program: &Program,
	params: &[NodeId],
	statements: &[NodeId],
	child_name: Name,
	mode: DescendantSearch,
) -> Option<NodeId> {
	find_named_child(program, params, child_name).or_else(|| {
		statements
			.iter()
			.find_map(|statement| find_in_function_statement(program, statement, child_name, mode))
	})
}

pub(super) fn find_in_function_statement(
	program: &Program,
	statement: &NodeId,
	child_name: Name,
	mode: DescendantSearch,
) -> Option<NodeId> {
	match program[statement].node() {
		Nodes::Expression(expression) => find_in_function_expression(program, statement, expression, child_name, mode),
		_ => None,
	}
}

pub(super) fn find_in_function_expression(
	program: &Program,
	statement: &NodeId,
	expression: &Expressions,
	child_name: Name,
	mode: DescendantSearch,
) -> Option<NodeId> {
	match mode {
		DescendantSearch::Any => {
			match expression {
				Expressions::Operator { left, right, .. } => find_descendant(program, left, child_name, mode)
					.or_else(|| find_descendant(program, right, child_name, mode)),
				Expressions::Unary { operand, .. } => find_descendant(program, operand, child_name, mode),
				Expressions::Ternary {
					condition,
					if_true,
					if_false,
				} => find_descendant(program, condition, child_name, mode)
					.or_else(|| find_descendant(program, if_true, child_name, mode))
					.or_else(|| find_descendant(program, if_false, child_name, mode)),
				Expressions::VariableDeclaration { name, .. } if *name == child_name => Some(*statement),
				Expressions::Accessor { left, right } => find_descendant(program, left, child_name, mode)
					.or_else(|| find_descendant(program, right, child_name, mode)),
				Expressions::Return { value } => value
					.as_ref()
					.and_then(|value| find_descendant(program, value, child_name, mode)),
				_ => None,
			}
		}
		DescendantSearch::NonIntrinsic => match expression {
			Expressions::VariableDeclaration { name, .. } if *name == child_name => Some(*statement),
			Expressions::Operator { left, .. } if is_declaration(program, left) => {
				find_descendant(program, left, child_name, mode)
			}
			_ => None,
		},
	}
}

/// Reports whether an assignment's left side declares a local, the only kind of statement that adds a name to scope.
fn is_declaration(program: &Program, left: &NodeId) -> bool {
	matches!(
		program[left].node(),
		Nodes::Expression(Expressions::VariableDeclaration { .. })
	)
}

pub(super) fn find_in_expression(
	program: &Program,
	expression: &Expressions,
	child_name: Name,
	mode: DescendantSearch,
) -> Option<NodeId> {
	match expression {
		// Only assignment declarations on the left enter the surrounding lexical scope. A store such as
		// `views.views[i] = …` declares nothing, so its accesses must not shadow later names.
		Expressions::Operator { left, .. } if mode == DescendantSearch::NonIntrinsic => is_declaration(program, left)
			.then(|| find_descendant(program, left, child_name, mode))
			.flatten(),
		Expressions::Operator { left, right, .. } => {
			find_descendant(program, left, child_name, mode).or_else(|| find_descendant(program, right, child_name, mode))
		}
		// Neither a prefix operator nor a ternary declares a name, so only a search of every descendant enters them.
		Expressions::Unary { operand, .. } if mode == DescendantSearch::Any => {
			find_descendant(program, operand, child_name, mode)
		}
		Expressions::Ternary {
			condition,
			if_true,
			if_false,
		} if mode == DescendantSearch::Any => find_descendant(program, condition, child_name, mode)
			.or_else(|| find_descendant(program, if_true, child_name, mode))
			.or_else(|| find_descendant(program, if_false, child_name, mode)),
		Expressions::Member { source, .. } => find_descendant(program, source, child_name, mode),
		Expressions::Expression { elements } => find_in_descendants(program, elements, child_name, mode),
		// A local exposes only its own name to the scope. Its type's fields belong to `local.field` accesses.
		Expressions::VariableDeclaration { r#type, .. } if mode == DescendantSearch::Any => {
			find_descendant(program, r#type, child_name, mode)
		}
		Expressions::Accessor { left, right } => {
			find_descendant(program, right, child_name, mode).or_else(|| find_descendant(program, left, child_name, mode))
		}
		Expressions::IntrinsicCall { intrinsic, .. } => {
			let intrinsic = &program[intrinsic];
			if let Nodes::Intrinsic { r#return, .. } = intrinsic.node() {
				find_descendant(program, r#return, child_name, mode)
			} else {
				None
			}
		}
		Expressions::Return { value } => value
			.as_ref()
			.and_then(|value| find_descendant(program, value, child_name, mode)),
		_ => None,
	}
}

/// The `IntrinsicInstantiation` struct keeps one intrinsic expansion separate from its caller's scope.
struct IntrinsicInstantiation {
	arguments: NodeMap<NodeId>,
	locals: NodeMap<IntrinsicLocal>,
}

/// The `IntrinsicLocal` struct preserves one renamed intrinsic-local declaration and its emitted name.
#[derive(Clone)]
struct IntrinsicLocal {
	declaration: NodeId,
	name: Name,
}

/// Instantiates an intrinsic body with its call arguments and fresh local declaration names.
pub(super) fn build_intrinsic(
	program: &mut Program,
	elements: &[NodeId],
	parameters: &[NodeId],
	expansion_id: usize,
) -> Result<Vec<NodeId>, LexError> {
	// Split the declaration into its parameters and its body before the expansion adds nodes to the program.
	let (declared_parameters, body): (Vec<NodeId>, Vec<NodeId>) = elements
		.iter()
		.partition(|element| matches!(program[*element].node(), Nodes::Parameter { .. }));
	if declared_parameters.len() != parameters.len() {
		return Err(LexError::FunctionCallParametersDoNotMatchFunctionParameters);
	}

	if body.is_empty() {
		return Ok(parameters.to_vec());
	}

	let mut locals = Vec::new();
	for element in &body {
		collect_intrinsic_local_declarations(program, element, &mut locals);
	}

	let mut local_replacements = NodeMap::with_capacity_and_hasher(locals.len(), Default::default());
	for declaration in locals {
		let (name, r#type) = match program[declaration].node() {
			Nodes::Expression(Expressions::VariableDeclaration { name, r#type }) => (*name, *r#type),
			_ => unreachable!("Intrinsic local collection must return variable declarations"),
		};
		let name = format!("_besl_intrinsic_{expansion_id}_{}", program.text(name));
		let name = program.intern(&name);
		let replacement = program.add(Node::expression(Expressions::VariableDeclaration { name, r#type }));
		local_replacements.insert(
			declaration,
			IntrinsicLocal {
				declaration: replacement,
				name,
			},
		);
	}

	let instantiation = IntrinsicInstantiation {
		arguments: declared_parameters.iter().copied().zip(parameters.iter().cloned()).collect(),
		locals: local_replacements,
	};

	Ok(body
		.into_iter()
		.map(|element| instantiate_intrinsic_node(program, &element, &instantiation))
		.collect())
}

pub(super) fn intrinsic_matches_parameters(program: &Program, intrinsic: &NodeId, parameters: &[NodeId]) -> bool {
	let intrinsic = &program[intrinsic];
	let Nodes::Intrinsic { elements, .. } = intrinsic.node() else {
		return false;
	};

	// Walk the parameter types twice, to check the arity before any type, without collecting them.
	let expected_parameters = || {
		elements.iter().filter_map(|element| match program[element].node() {
			Nodes::Parameter { r#type, .. } => Some(*r#type),
			_ => None,
		})
	};
	expected_parameters().count() == parameters.len()
		&& expected_parameters()
			.zip(parameters)
			.all(|(expected, parameter)| expression_matches_type(program, parameter, &expected))
}

pub(super) fn expression_matches_type(program: &Program, expression: &NodeId, expected_type: &NodeId) -> bool {
	infer_expression_type(program, expression)
		.map(|actual_type| program[actual_type].get_name() == program[expected_type].get_name())
		// Resource bindings do not expose a value type until backend lowering. Their
		// arity still selects the correct overload, and known value arguments remain checked.
		.unwrap_or(true)
}

/// Returns the type node of the value `expression` produces, or `None` when linking cannot know it, such as for a
/// resource binding.
///
/// Overload resolution uses it to pick an intrinsic, and shader backends use it to choose type-dependent spellings,
/// such as a matrix product. It accepts linked expressions and the declarations they reference. Built-in types of
/// literals and comparisons are the program's built-ins, which [`Program::new`] declares, so compare the result by
/// [`Node::get_name`] rather than by node id.
pub fn infer_expression_type(program: &Program, expression: &NodeId) -> Option<NodeId> {
	match program[expression].node() {
		Nodes::Expression(Expressions::Expression { elements }) if elements.len() == 1 => {
			infer_expression_type(program, &elements[0])
		}
		Nodes::Expression(Expressions::Literal { value }) => infer_literal_type(program, value),
		Nodes::Expression(Expressions::VariableDeclaration { r#type, .. }) => Some(*r#type),
		Nodes::Expression(Expressions::Member { source, .. }) => infer_member_type(program, source),
		Nodes::Expression(Expressions::Accessor { left, right }) => {
			if let Some(element) = runtime_buffer_array_element(program, left) {
				Some(element)
			} else if is_layered_image_reference(program, left) {
				// The binding stores its native image shape rather than a linked handle type. Leaving this layer view
				// unknown keeps overload matching permissive without allocating a second built-in registry.
				None
			} else if matches!(program[left].node(), Nodes::Workgroup { .. } | Nodes::TaskPayload { .. }) {
				infer_member_type(program, left)
			} else if is_index(program, right) {
				indexed_element_type(program, left)
			} else {
				infer_expression_type(program, right)
			}
		}
		Nodes::Expression(Expressions::FunctionCall { function, .. }) => infer_callable_return_type(program, function),
		Nodes::Expression(Expressions::IntrinsicCall { intrinsic, .. }) => infer_callable_return_type(program, intrinsic),
		Nodes::Expression(Expressions::Operator { operator, left, right }) => {
			infer_operator_result_type(program, operator, left, right)
		}
		Nodes::Expression(Expressions::Unary {
			operator: UnaryOperators::LogicalNot,
			..
		}) => builtin_type(program, "bool"),
		// Negation and bitwise not keep their operand's type.
		Nodes::Expression(Expressions::Unary { operand, .. }) => infer_expression_type(program, operand),
		// Both branches of a ternary have the same type; a branch that linking cannot type defers to the other one.
		Nodes::Expression(Expressions::Ternary { if_true, if_false, .. }) => {
			infer_expression_type(program, if_true).or_else(|| infer_expression_type(program, if_false))
		}
		// A declaration read in place, such as the workgroup array under an index, has its declared type.
		Nodes::Member { .. }
		| Nodes::Parameter { .. }
		| Nodes::Input { .. }
		| Nodes::Output { .. }
		| Nodes::TaskPayload { .. }
		| Nodes::Workgroup { .. }
		| Nodes::Specialization { .. }
		| Nodes::Const { .. } => infer_member_type(program, expression),
		_ => None,
	}
}

/// Returns the runtime-array element type selected by an indexed binding expression.
fn runtime_buffer_array_element(program: &Program, expression: &NodeId) -> Option<NodeId> {
	let source = expression_source(program, expression)?;
	let borrowed = &program[source];
	match borrowed.node() {
		Nodes::Binding {
			r#type: BindingTypes::BufferArray { element, .. },
			..
		} => Some(*element),
		_ => None,
	}
}

/// Reports whether indexing this expression selects one layer of a `StorageImageArray`.
pub(super) fn is_layered_image_reference(program: &Program, expression: &NodeId) -> bool {
	expression_source(program, expression).is_some_and(|source| {
		matches!(
			program[source].node(),
			Nodes::Binding {
				r#type: BindingTypes::Image { shape: crate::ImageShape::Layered, .. },
				..
			}
		)
	})
}

/// Reports whether `expression` names one sampled texture: a texture binding, or one element of a texture descriptor
/// array, as `textures[index]` selects.
///
/// The lexer rejects an index on such a texture. A sampled texture reads a layer through an intrinsic's `layer`
/// argument, so a descriptor array spends its brackets on the element alone.
pub(super) fn is_sampled_texture(program: &Program, expression: &NodeId) -> bool {
	let is_texture_binding = |expression: &NodeId, array: bool| {
		expression_source(program, expression).is_some_and(|source| {
			matches!(
				program[source].node(),
				Nodes::Binding { r#type: BindingTypes::CombinedImageSampler { .. }, count, .. } if count.is_some() == array
			)
		})
	};
	match program[expression].node() {
		Nodes::Expression(Expressions::Accessor { left, right }) if is_index(program, right) => is_texture_binding(left, true),
		Nodes::Expression(Expressions::Expression { elements }) if elements.len() == 1 => {
			is_sampled_texture(program, &elements[0])
		}
		_ => is_texture_binding(expression, false),
	}
}

/// Peels member wrappers and named accesses to the declaration that supplies their value.
fn expression_source(program: &Program, expression: &NodeId) -> Option<NodeId> {
	let borrowed = &program[expression];
	match borrowed.node() {
		Nodes::Binding { .. } => Some(*expression),
		Nodes::Expression(Expressions::Member { source, .. }) => Some(*source),
		Nodes::Expression(Expressions::Accessor { right, .. }) if !is_index(program, right) => {
			expression_source(program, right)
		}
		Nodes::Expression(Expressions::Expression { elements }) if elements.len() == 1 => {
			expression_source(program, &elements[0])
		}
		_ => None,
	}
}

/// Infers arithmetic results so overload selection sees the value produced by an expression, not merely its left operand.
pub(super) fn infer_operator_result_type(
	program: &Program,
	operator: &Operators,
	left: &NodeId,
	right: &NodeId,
) -> Option<NodeId> {
	if *operator == Operators::Assignment {
		return infer_expression_type(program, left);
	}
	if matches!(
		operator,
		Operators::Equality
			| Operators::LessThan
			| Operators::Inequality
			| Operators::GreaterThan
			| Operators::LessThanOrEqual
			| Operators::GreaterThanOrEqual
			| Operators::LogicalAnd
			| Operators::LogicalOr
	) {
		return builtin_type(program, "bool");
	}

	let left_type = infer_expression_type(program, left);
	let right_type = infer_expression_type(program, right);
	// Decide from the type names whether the right operand's type is the result.
	let right_first = {
		let left_name = left_type.and_then(|r#type| program.name(r#type));
		let right_name = right_type.and_then(|r#type| program.name(r#type));
		if *operator == Operators::Multiply {
			match (left_name, right_name) {
				(Some("mat4x3f"), Some("vec4f")) => return builtin_type(program, "vec3f"),
				(Some("mat4f"), Some("vec4f")) => return builtin_type(program, "vec4f"),
				_ => {}
			}
		}
		// An `f32` operand takes the other operand's type, so `f32 * vec3f` is a `vec3f`.
		left_name != right_name && left_name == Some("f32")
	};

	if right_first {
		right_type.or(left_type)
	} else {
		left_type.or(right_type)
	}
}

pub(super) fn infer_literal_type(program: &Program, value: &str) -> Option<NodeId> {
	if matches!(value, "true" | "false") {
		builtin_type(program, "bool")
	} else if value.contains(['.', 'e', 'E']) {
		builtin_type(program, "f32")
	} else {
		builtin_type(program, "u32")
	}
}

/// Returns the built-in type named `name`, never a declaration of the program that shares its name.
///
/// Every program interns the built-ins' names, so finding the name costs one hash lookup, as the built-in index did
/// when it was keyed by text.
pub(super) fn builtin_type(program: &Program, name: &str) -> Option<NodeId> {
	program
		.find_name(name)
		.and_then(|name| program.builtins_named(name).first().copied())
}

pub(super) fn infer_member_type(program: &Program, source: &NodeId) -> Option<NodeId> {
	match program[source].node() {
		Nodes::Member { r#type, .. }
		| Nodes::Parameter { r#type, .. }
		| Nodes::Input { format: r#type, .. }
		| Nodes::Output { format: r#type, .. }
		| Nodes::TaskPayload { format: r#type, .. }
		| Nodes::Workgroup { format: r#type, .. }
		| Nodes::Specialization { r#type, .. }
		| Nodes::Const { r#type, .. } => Some(*r#type),
		Nodes::Expression(Expressions::VariableDeclaration { r#type, .. }) => Some(*r#type),
		// An integer texture is the one resource whose type overload resolution needs: its reads return unsigned
		// integers, so they take the overloads of the unsigned texture types. Other resources stay untyped.
		Nodes::Binding {
			r#type: BindingTypes::CombinedImageSampler {
				format, texels: Some(_), ..
			},
			count: None,
			..
		} => builtin_type(
			program,
			if format == "Texture3D" {
				UNSIGNED_TEXTURE_3D
			} else {
				UNSIGNED_TEXTURE_2D
			},
		),
		// A 3D storage image has a known type, so its intrinsics select the overloads that take a `vec3u` coordinate.
		Nodes::Binding {
			r#type: BindingTypes::Image {
				shape: crate::ImageShape::Volume,
				..
			},
			count: None,
			..
		} => builtin_type(program, STORAGE_IMAGE_3D),
		// An input attachment has a known type too, so `load` selects the overload of its texel kind.
		Nodes::Binding {
			r#type: BindingTypes::InputAttachment { texels, .. },
			..
		} => builtin_type(
			program,
			if texels.is_some() {
				UNSIGNED_INPUT_ATTACHMENT
			} else {
				FLOAT_INPUT_ATTACHMENT
			},
		),
		Nodes::Expression(Expressions::Member { source, name }) => {
			let parent_type = infer_member_type(program, source)?;
			find_named_member_type(program, &parent_type, *name)
		}
		Nodes::Expression(Expressions::Accessor { left, right }) => {
			if matches!(program[left].node(), Nodes::Workgroup { .. } | Nodes::TaskPayload { .. }) {
				infer_member_type(program, left)
			} else if is_index(program, right) {
				indexed_element_type(program, left)
			} else {
				infer_expression_type(program, right)
			}
		}
		_ => None,
	}
}

/// Reports whether the right side of an accessor is a bracketed index rather than a member name.
pub(super) fn is_index(program: &Program, right: &NodeId) -> bool {
	matches!(program[right].node(), Nodes::Expression(Expressions::Expression { .. }))
}

/// Returns the element type that indexing `indexed` selects, or `None` when it is unknown.
///
/// The index expression's own type says nothing about the element, so overload selection must not use it.
fn indexed_element_type(program: &Program, indexed: &NodeId) -> Option<NodeId> {
	let source = expression_source(program, indexed).unwrap_or(*indexed);
	let indexed_type = match program[source].node() {
		Nodes::Workgroup { format, count, .. } | Nodes::Output { format, count, .. } if count.is_some() => {
			return Some(*format);
		}
		Nodes::Member {
			r#type, count: Some(_), ..
		} => return Some(*r#type),
		Nodes::TaskPayload { format, .. } => return Some(*format),
		_ => infer_member_type(program, &source)?,
	};
	// Array types are structs whose template is the element type. Matrices index their columns and vectors their
	// components, and both declare those as same-typed fields.
	match program[indexed_type].node() {
		Nodes::Struct {
			template: Some(element), ..
		} => Some(*element),
		Nodes::Struct { name, fields, .. }
			if program.text(*name).starts_with("vec") || program.text(*name).starts_with("mat") =>
		{
			fields.first().and_then(|field| infer_member_type(program, field))
		}
		_ => None,
	}
}

pub(super) fn find_named_member_type(program: &Program, parent_type: &NodeId, member_name: Name) -> Option<NodeId> {
	match program[parent_type].node() {
		Nodes::Struct { fields, .. } => fields.iter().find_map(|field| match program[field].node() {
			Nodes::Member { name, r#type, .. } if *name == member_name => Some(*r#type),
			_ => None,
		}),
		_ => None,
	}
}

pub(super) fn infer_callable_return_type(program: &Program, callable: &NodeId) -> Option<NodeId> {
	match program[callable].node() {
		Nodes::Function { return_type, .. } => Some(*return_type),
		Nodes::Struct { .. } => Some(*callable),
		Nodes::Intrinsic { r#return, .. } => Some(*r#return),
		_ => None,
	}
}

pub(super) fn resolve_call_target(
	program: &mut Program,
	chain: &[NodeId],
	name: &parser::TypeName,
	parameters: &[NodeId],
) -> Result<NodeId, LexError> {
	let parser::TypeName::Named(name) = name else {
		return resolve_type_name(program, chain, name);
	};

	// A path names one module's declaration, so overloads resolve among that module's declarations only.
	if let Some((module, function)) = name.rsplit_once("::") {
		let undeclared = || LexError::UndeclaredName { name: name.to_string() };
		let module = resolve_path(program, chain, module).ok_or_else(undeclared)?;
		let candidate = match (program[module].node(), program.find_name(function)) {
			(Nodes::Scope { children, .. }, Some(function)) => children
				.iter()
				.find_map(|child| call_candidate(program, child, function, parameters)),
			_ => None,
		};
		return candidate
			.or_else(|| resolve_path(program, chain, name))
			.ok_or_else(undeclared);
	}

	// A name no node carries has no candidate; the fallback below reports it as undeclared.
	if let Some(interned) = program.find_name(name) {
		for node in chain.iter().rev() {
			if let Some(candidate) = resolve_call_target_in_node(program, node, interned, parameters) {
				return Ok(candidate);
			}
		}
	}

	// Calls may name an intrinsic or a type constructor, so this fallback accepts any declaration, not only types.
	let r#type = resolve_member(program, chain, name)?;
	let mismatched_intrinsic_with_known_types = matches!(program[r#type].node(), Nodes::Intrinsic { .. })
		&& parameters
			.iter()
			.all(|parameter| expression_has_reliable_type(program, parameter));
	// Resource expressions do not always expose a value type during linking, so keep the established fallback only when
	// overload matching lacked enough information. Fully known intrinsic arguments must match their declared types.
	if mismatched_intrinsic_with_known_types {
		return Err(LexError::FunctionCallParametersDoNotMatchFunctionParameters);
	}
	Ok(r#type)
}

/// Reports a use of a declaration that comes after its user, which fails to link as an undeclared name or an undefined
/// type because each declaration can only use the declarations before it.
///
/// `declarations` starts with the declaration whose linking failed with `error` and goes on with the declarations
/// after it in the same scope. When one of those declares the undeclared name, or is a struct named as the undefined
/// type, the result names both declarations and says how to fix the order. Every other error passes through unchanged.
/// Scopes call this only after a failure, so linking a valid program never pays for it.
pub(super) fn explain_declaration_order(error: LexError, declarations: &[parser::Node]) -> LexError {
	let (name, struct_only) = match &error {
		LexError::UndeclaredName { name } => (name, false),
		LexError::ReferenceToUndefinedType { type_name } => (type_name, true),
		_ => return error,
	};
	let [user, later @ ..] = declarations else {
		return error;
	};
	let Some(user) = user.name() else {
		return error;
	};
	// A type can only name a struct, while a bare name or a call can name any declaration.
	let used = later.iter().find_map(|declaration| find_declaration(declaration, name));
	if !used.is_some_and(|used| !struct_only || matches!(used.node(), parser::Nodes::Struct { .. })) {
		return error;
	}
	LexError::invalid(format!(
		"`{user}` uses `{name}`, which is declared after it. The most likely cause is that `{name}` is written below `{user}`, but a declaration can only use the declarations before it. Move `{name}` above `{user}`. See {}.",
		crate::online_docs_url(DECLARATION_ORDER_DOCS_PATH)
	))
}

/// Returns `declaration` when it occupies `name` in its scope, where a lookup by name would find it. A module is a
/// namespace, so the declarations inside one never occupy a name of the scope that holds it.
fn find_declaration<'d, 'a>(declaration: &'d parser::Node<'a>, name: &str) -> Option<&'d parser::Node<'a>> {
	(declaration.name() == Some(name)).then_some(declaration)
}

/// Reports whether overload resolution can trust the expression's linked value type.
pub(super) fn expression_has_reliable_type(program: &Program, expression: &NodeId) -> bool {
	match program[expression].node() {
		Nodes::Expression(Expressions::Expression { elements }) if elements.len() == 1 => {
			expression_has_reliable_type(program, &elements[0])
		}
		Nodes::Expression(
			Expressions::Literal { .. }
			| Expressions::VariableDeclaration { .. }
			| Expressions::FunctionCall { .. }
			| Expressions::IntrinsicCall { .. },
		) => true,
		Nodes::Expression(Expressions::Member { source, .. }) => !matches!(
			program[source].node(),
			Nodes::Binding { .. } | Nodes::Input { .. } | Nodes::Output { .. }
		),
		Nodes::Expression(Expressions::Operator { left, right, .. }) => {
			expression_has_reliable_type(program, left) && expression_has_reliable_type(program, right)
		}
		Nodes::Expression(Expressions::Unary {
			operator: UnaryOperators::LogicalNot,
			..
		}) => true,
		Nodes::Expression(Expressions::Unary { operand, .. }) => expression_has_reliable_type(program, operand),
		Nodes::Expression(Expressions::Ternary { if_true, if_false, .. }) => {
			expression_has_reliable_type(program, if_true) && expression_has_reliable_type(program, if_false)
		}
		_ => false,
	}
}

pub(super) fn resolve_call_target_in_node(
	program: &Program,
	node: &NodeId,
	name: Name,
	parameters: &[NodeId],
) -> Option<NodeId> {
	// A built-in is a candidate only by its own name, and holds no declaration a call could reach, so the root asks the
	// built-in index before it scans the program's own declarations.
	if *node == program.root() {
		let builtin = program
			.builtins_named(name)
			.iter()
			.find_map(|child| call_candidate(program, child, name, parameters));
		if builtin.is_some() {
			return builtin;
		}
	}
	let children = match program[node].node() {
		Nodes::Scope { .. } if *node == program.root() => program.root_declarations(),
		Nodes::Scope { children, .. } | Nodes::Struct { fields: children, .. } | Nodes::PushConstant { members: children } => {
			children
		}
		_ => return None,
	};
	children.iter().find_map(|child| {
		call_candidate(program, child, name, parameters).or_else(|| match program[child].node() {
			// A module is a namespace: calls reach its functions through a path or a `use`.
			Nodes::Scope { .. } => None,
			Nodes::Use { .. } => imported(program, child, name, false)
				.and_then(|target| call_candidate(program, &target, name, parameters))
				.or_else(|| imported_call_candidate(program, child, name, parameters)),
			_ => resolve_call_target_in_node(program, child, name, parameters),
		})
	})
}

/// Returns `node` when it is a declaration named `name` that a call with `parameters` can target: an intrinsic whose
/// parameters match, or a function or struct constructor with as many parameters.
fn call_candidate(program: &Program, node: &NodeId, name: Name, parameters: &[NodeId]) -> Option<NodeId> {
	let matches = match program[node].node() {
		Nodes::Intrinsic {
			name: candidate_name, ..
		} => *candidate_name == name && intrinsic_matches_parameters(program, node, parameters),
		Nodes::Function {
			name: candidate_name,
			params,
			..
		} => *candidate_name == name && params.len() == parameters.len(),
		Nodes::Struct {
			name: candidate_name,
			fields,
			..
		} => *candidate_name == name && fields.len() == parameters.len(),
		_ => false,
	};
	matches.then_some(*node)
}

/// Returns the call target among the declarations of the module a `use module::*;` declaration, `node`, brings in.
fn imported_call_candidate(program: &Program, node: &NodeId, name: Name, parameters: &[NodeId]) -> Option<NodeId> {
	let Nodes::Use { name: None, target } = program[node].node() else {
		return None;
	};
	match program[target].node() {
		Nodes::Scope { children, .. } => children
			.iter()
			.find_map(|child| call_candidate(program, child, name, parameters)),
		_ => None,
	}
}

/// Collects local declarations that must be renamed before an intrinsic body is inlined.
fn collect_intrinsic_local_declarations(program: &Program, node: &NodeId, declarations: &mut Vec<NodeId>) {
	match program[node].node() {
		Nodes::Expression(Expressions::VariableDeclaration { .. }) => declarations.push(*node),
		Nodes::Scope { children, .. } => {
			for child in children {
				collect_intrinsic_local_declarations(program, child, declarations);
			}
		}
		// Functions and constants are declarations the body refers to, not part of it.
		Nodes::Function { .. } | Nodes::Const { .. } => {}
		other => {
			for child in other.children() {
				collect_intrinsic_local_declarations(program, child, declarations);
			}
		}
	}
}

/// Instantiates every statement of a control-flow block. See [`instantiate_intrinsic_node`].
fn instantiate_intrinsic_block(
	program: &mut Program,
	statements: &[NodeId],
	instantiation: &IntrinsicInstantiation,
) -> Vec<NodeId> {
	statements
		.iter()
		.map(|statement| instantiate_intrinsic_node(program, statement, instantiation))
		.collect()
}

/// Clones one structured intrinsic-body node while preserving links to caller and outer-scope nodes.
fn instantiate_intrinsic_node(program: &mut Program, node: &NodeId, instantiation: &IntrinsicInstantiation) -> NodeId {
	let argument = {
		let node = &program[node];
		match node.node() {
			Nodes::Expression(Expressions::Member { source, .. }) => instantiation.arguments.get(source).cloned(),
			_ => None,
		}
	};
	if let Some(argument) = argument {
		return argument;
	}
	if let Some(local) = instantiation.locals.get(node) {
		return local.declaration;
	}

	// Copy the node's links, so the expansion can add nodes to the program while it walks them.
	let node = program[node].node().clone();
	let instantiated = match &node {
		Nodes::Scope { name, children } => {
			let mut scope = Node::scope(*name);
			for child in children {
				scope.add_child(instantiate_intrinsic_node(program, child, instantiation));
			}
			scope
		}
		Nodes::Expression(expression) => Node::expression(instantiate_intrinsic_expression(program, expression, instantiation)),
		Nodes::Conditional {
			condition,
			statements,
			else_branch,
		} => {
			let condition = instantiate_intrinsic_node(program, condition, instantiation);
			let statements = instantiate_intrinsic_block(program, statements, instantiation);
			let else_branch = else_branch.as_ref().map(|else_branch| match else_branch {
				ElseBranch::Block(statements) => {
					ElseBranch::Block(instantiate_intrinsic_block(program, statements, instantiation))
				}
				ElseBranch::If(conditional) => ElseBranch::If(instantiate_intrinsic_node(program, conditional, instantiation)),
			});
			Node::conditional(condition, statements, else_branch)
		}
		Nodes::When {
			scrutinee,
			r#type,
			arms,
			default,
		} => {
			let scrutinee = instantiate_intrinsic_node(program, scrutinee, instantiation);
			let arms = arms
				.iter()
				.map(|arm| WhenArm {
					values: arm.values.clone(),
					statements: instantiate_intrinsic_block(program, &arm.statements, instantiation),
				})
				.collect();
			let default = instantiate_intrinsic_block(program, default, instantiation);
			Node::when(scrutinee, *r#type, arms, default)
		}
		Nodes::ForLoop {
			initializer,
			condition,
			update,
			statements,
		} => {
			let initializer = instantiate_intrinsic_node(program, initializer, instantiation);
			let condition = instantiate_intrinsic_node(program, condition, instantiation);
			let update = instantiate_intrinsic_node(program, update, instantiation);
			let statements = instantiate_intrinsic_block(program, statements, instantiation);
			Node::for_loop(initializer, condition, update, statements)
		}
		// Definition nodes and outer-scope references remain shared. Only structured body nodes can contain
		// implementation-local values that need a fresh declaration per intrinsic call.
		_ => Node::new(node),
	};
	program.add(instantiated)
}

/// Clones one intrinsic-body expression and substitutes linked parameters and locals by identity.
fn instantiate_intrinsic_expression(
	program: &mut Program,
	expression: &Expressions,
	instantiation: &IntrinsicInstantiation,
) -> Expressions {
	match expression {
		Expressions::Operator { operator, left, right } => Expressions::Operator {
			operator: *operator,
			left: instantiate_intrinsic_node(program, left, instantiation),
			right: instantiate_intrinsic_node(program, right, instantiation),
		},
		Expressions::Unary { operator, operand } => Expressions::Unary {
			operator: *operator,
			operand: instantiate_intrinsic_node(program, operand, instantiation),
		},
		Expressions::Ternary {
			condition,
			if_true,
			if_false,
		} => Expressions::Ternary {
			condition: instantiate_intrinsic_node(program, condition, instantiation),
			if_true: instantiate_intrinsic_node(program, if_true, instantiation),
			if_false: instantiate_intrinsic_node(program, if_false, instantiation),
		},
		Expressions::FunctionCall { function, parameters } => Expressions::FunctionCall {
			function: *function,
			parameters: parameters
				.iter()
				.map(|parameter| instantiate_intrinsic_node(program, parameter, instantiation))
				.collect(),
		},
		Expressions::IntrinsicCall {
			intrinsic,
			arguments,
			elements,
		} => Expressions::IntrinsicCall {
			intrinsic: *intrinsic,
			arguments: arguments
				.iter()
				.map(|argument| instantiate_intrinsic_node(program, argument, instantiation))
				.collect(),
			elements: elements
				.iter()
				.map(|element| instantiate_intrinsic_node(program, element, instantiation))
				.collect(),
		},
		Expressions::Expression { elements } => Expressions::Expression {
			elements: elements
				.iter()
				.map(|element| instantiate_intrinsic_node(program, element, instantiation))
				.collect(),
		},
		Expressions::Macro { name, body } => Expressions::Macro {
			name: name.clone(),
			body: instantiate_intrinsic_node(program, body, instantiation),
		},
		Expressions::Member { source, name } => {
			if let Some(local) = instantiation.locals.get(source) {
				Expressions::Member {
					source: local.declaration,
					name: local.name,
				}
			} else {
				Expressions::Member {
					source: *source,
					name: *name,
				}
			}
		}
		Expressions::VariableDeclaration { name, r#type } => Expressions::VariableDeclaration {
			name: *name,
			r#type: *r#type,
		},
		Expressions::Literal { value } => Expressions::Literal { value: value.clone() },
		Expressions::Return { value } => Expressions::Return {
			value: value
				.as_ref()
				.map(|value| instantiate_intrinsic_node(program, value, instantiation)),
		},
		Expressions::Continue => Expressions::Continue,
		Expressions::Break => Expressions::Break,
		Expressions::Bail { return_type } => Expressions::Bail {
			return_type: *return_type,
		},
		Expressions::Accessor { left, right } => Expressions::Accessor {
			left: instantiate_intrinsic_node(program, left, instantiation),
			right: instantiate_intrinsic_node(program, right, instantiation),
		},
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn parameter(program: &mut Program, name: &str, r#type: NodeId) -> NodeId {
		let name = program.intern(name);
		program.add(Node::new(Nodes::Parameter { name, r#type }))
	}

	fn member(program: &mut Program, name: &str, source: NodeId) -> NodeId {
		let name = program.intern(name);
		program.add(Node::expression(Expressions::Member { name, source }))
	}

	fn literal(program: &mut Program, value: &str) -> NodeId {
		program.add(Node::expression(Expressions::Literal {
			value: value.to_string(),
		}))
	}

	#[test]
	fn intrinsic_expansion_substitutes_each_parameter_by_identity() {
		let builtins = crate::Builtins::new();
		let mut program = Program::new(&builtins);
		let f32_type = program
			.get_child(program.root(), "f32")
			.expect("The standard BESL scope defines f32");
		let left = parameter(&mut program, "left", f32_type);
		let right = parameter(&mut program, "right", f32_type);
		let left_reference = member(&mut program, "left", left);
		let right_reference = member(&mut program, "left", left);
		let body = program.add(Node::expression(Expressions::Operator {
			operator: Operators::Plus,
			left: left_reference,
			right: right_reference,
		}));
		let first_argument = literal(&mut program, "1.0");
		let second_argument = literal(&mut program, "2.0");

		let expanded = build_intrinsic(&mut program, &[left, right, body], &[first_argument, second_argument], 0)
			.expect("The intrinsic arguments match its declaration");
		let Nodes::Expression(Expressions::Operator { left, right, .. }) = program[expanded[0]].node() else {
			panic!("Expected an expanded operator expression");
		};

		assert_eq!(left, &first_argument);
		assert_eq!(right, &first_argument);
	}

	#[test]
	fn intrinsic_expansion_mangles_template_locals_per_call() {
		let builtins = crate::Builtins::new();
		let mut program = Program::new(&builtins);
		let f32_type = program
			.get_child(program.root(), "f32")
			.expect("The standard BESL scope defines f32");
		let value = parameter(&mut program, "value", f32_type);
		let temporary = program.intern("temporary");
		let template_local = program.add(Node::expression(Expressions::VariableDeclaration {
			name: temporary,
			r#type: f32_type,
		}));
		let value_reference = member(&mut program, "value", value);
		let assignment = program.add(Node::expression(Expressions::Operator {
			operator: Operators::Assignment,
			left: template_local,
			right: value_reference,
		}));
		let local_reference = member(&mut program, "temporary", template_local);
		let body = program.add(Node::expression(Expressions::Expression {
			elements: vec![assignment, local_reference],
		}));
		let definition = [value, body];

		let first_value = literal(&mut program, "1.0");
		let first =
			build_intrinsic(&mut program, &definition, &[first_value], 0).expect("The first intrinsic call should expand");
		let second_value = literal(&mut program, "2.0");
		let second =
			build_intrinsic(&mut program, &definition, &[second_value], 1).expect("The second intrinsic call should expand");
		let (first_name, first_declaration, first_reference_source) = expanded_local(&program, first[0]);
		let (second_name, ..) = expanded_local(&program, second[0]);

		assert!(first_name.starts_with("_besl_intrinsic_"));
		assert_ne!(first_name, "temporary");
		assert_ne!(first_name, second_name);
		assert_eq!(first_declaration, first_reference_source);
	}

	fn expanded_local(program: &Program, body: NodeId) -> (String, NodeId, NodeId) {
		let Nodes::Expression(Expressions::Expression { elements }) = program[body].node() else {
			panic!("Expected the expanded intrinsic body");
		};
		let Nodes::Expression(Expressions::Operator { left, .. }) = program[elements[0]].node() else {
			panic!("Expected the expanded intrinsic local assignment");
		};
		let Nodes::Expression(Expressions::VariableDeclaration { name, .. }) = program[left].node() else {
			panic!("Expected a local declaration");
		};
		let Nodes::Expression(Expressions::Member { source, .. }) = program[elements[1]].node() else {
			panic!("Expected a reference to the expanded intrinsic local");
		};

		(program.text(*name).to_string(), *left, *source)
	}
}
