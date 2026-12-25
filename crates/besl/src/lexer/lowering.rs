use super::resolution::*;
use super::*;
use crate::parser;

mod ray_tracing;
mod yielding;

const ATOMIC_INTRINSICS_DOCS_PATH: &str = "reference/besl/intrinsics#buffer-and-workgroup-atomics";
const ARRAY_DOCS_PATH: &str = "reference/besl/language#pass-and-return-arrays";
const STRUCTS_DOCS_PATH: &str = "reference/besl/language#structs";
/// The deepest chain of nested nodes linking accepts. Linking recurses once per level with frames of about 18 KiB in
/// an unoptimized build, so a 2 MiB thread stack overflows near 110 levels. The engine's own shaders nest at most 12.
const MAX_NESTING_DEPTH: usize = 64;

#[derive(Clone, Copy)]
enum AtomicAccessRequirement {
	Write,
	ReadWrite,
}

#[derive(Clone, Copy)]
enum AtomicTargetRoot {
	Binding { read: bool, write: bool },
	Workgroup,
}

/// Returns the access policy shared by every portable buffer and workgroup atomic intrinsic.
fn atomic_access_requirement(name: &str) -> Option<AtomicAccessRequirement> {
	match name {
		"atomic_store" => Some(AtomicAccessRequirement::Write),
		"atomic_load"
		| "atomic_exchange"
		| "atomic_compare_exchange"
		| "atomic_add"
		| "atomic_sub"
		| "atomic_min"
		| "atomic_max"
		| "atomic_and"
		| "atomic_or"
		| "atomic_xor" => Some(AtomicAccessRequirement::ReadWrite),
		_ => None,
	}
}

/// Peels indexing and member access without accepting a copied atomic value as addressable storage.
fn atomic_target_root(program: &Program, target: &NodeId) -> Option<AtomicTargetRoot> {
	let next = {
		let target = &program[target];
		match target.node() {
			Nodes::Binding(binding) => {
				return Some(AtomicTargetRoot::Binding {
					read: binding.read,
					write: binding.write,
				});
			}
			Nodes::Workgroup { .. } => return Some(AtomicTargetRoot::Workgroup),
			Nodes::Expression(Expressions::Member { source, .. }) => *source,
			Nodes::Expression(Expressions::Accessor { left, .. }) => *left,
			Nodes::Expression(Expressions::Expression { elements }) if elements.len() == 1 => elements[0],
			_ => return None,
		}
	};

	atomic_target_root(program, &next)
}

/// Rejects atomic calls that cannot preserve portable address-space and access semantics.
fn validate_atomic_target(
	program: &Program,
	name: &str,
	target: &NodeId,
	requirement: AtomicAccessRequirement,
) -> Result<(), LexError> {
	let Some(root) = atomic_target_root(program, target) else {
		return Err(LexError::invalid(format!(
			"Atomic target must come directly from a buffer or workgroup. The most likely cause is that `{name}` received a local value, function parameter, or function result. See {docs}.",
			docs = crate::online_docs_url(ATOMIC_INTRINSICS_DOCS_PATH)
		)));
	};

	match (root, requirement) {
		(AtomicTargetRoot::Binding { write: false, .. }, AtomicAccessRequirement::Write) => Err(LexError::invalid(format!(
			"Atomic store requires a writable buffer. The most likely cause is that the descriptor used by `{name}` does not include write access. See {docs}.",
			docs = crate::online_docs_url(ATOMIC_INTRINSICS_DOCS_PATH)
		))),
		(AtomicTargetRoot::Binding { read, write }, AtomicAccessRequirement::ReadWrite) if !(read && write) => {
			Err(LexError::invalid(format!(
				"Atomic operation requires a read-write buffer. The most likely cause is that the descriptor used by `{name}` does not use `read_write` access. See {docs}.",
				docs = crate::online_docs_url(ATOMIC_INTRINSICS_DOCS_PATH)
			)))
		}
		_ => Ok(()),
	}
}

/// Reports whether `name` is the wrapper member of the lowered fixed-array binding that `left` references.
fn is_fixed_array_alias(program: &Program, left: &NodeId, name: &str) -> bool {
	let left = &program[left];
	let Nodes::Expression(Expressions::Member { source, .. }) = left.node() else {
		return false;
	};
	matches!(
		program[source].node(),
		Nodes::Binding(binding)
			if matches!(&binding.r#type, BindingTypes::BufferArray { fixed: Some(fixed), .. } if fixed.alias == name)
	)
}

/// Links the function parameter `name` of type `r#type`, whose type names a declaration visible from `types`.
///
/// Only a parameter can take a layer, so only here does a layer name resolve as a type.
fn lex_parameter(program: &mut Program, types: &[NodeId], name: &str, r#type: &parser::TypeName) -> Result<NodeId, LexError> {
	let r#type = match r#type {
		parser::TypeName::Named(type_name) => match get_reference(program, types, type_name) {
			Some(layer) if matches!(program[layer].node(), Nodes::Layer(_)) => layer,
			_ => resolve_type_name(program, types, r#type)?,
		},
		_ => resolve_type_name(program, types, r#type)?,
	};
	let name = program.intern(name);
	Ok(program.add(Node::new(Nodes::Parameter { name, r#type })))
}

/// Selects the memory class of a binding from its declared `constant` or `device` class, the same way for bindings
/// declared in source and bindings built by engine code. Buffers default to device memory. Other resources have no
/// buffer memory, so they reject a declared class.
fn binding_memory_class(
	name: &str,
	r#type: &BindingTypes,
	declared: Option<BufferMemoryClass>,
	write: bool,
) -> Result<BufferMemoryClass, LexError> {
	let is_buffer = matches!(r#type, BindingTypes::Buffer { .. } | BindingTypes::BufferArray { .. });
	let memory_class = match (is_buffer, declared) {
		(true, declared) => declared.unwrap_or(BufferMemoryClass::Device),
		(false, None) => BufferMemoryClass::Constant,
		(false, Some(_)) => {
			return Err(LexError::invalid(format!(
				"Descriptor {name} declares a buffer memory class for a non-buffer resource. The most likely cause is that constant or device was attached to an image, texture, or acceleration structure descriptor."
			)));
		}
	};
	if write && is_buffer && memory_class == BufferMemoryClass::Constant {
		return Err(LexError::invalid(format!(
			"Writable buffer descriptor {name} uses constant memory. The most likely cause is that a writable buffer needs the device memory class."
		)));
	}
	Ok(memory_class)
}

/// The `Lexer` struct carries the state that linking one program threads through every parsed node: the lexical
/// scope chain that name lookups search, the statements that `when` values hoist in front of the statement
/// being linked, and the counter that keeps generated locals unique.
///
/// Create it with [`Lexer::new`] over the program root, then call [`Lexer::lex`] for each top-level declaration.
pub(super) struct Lexer<'p, 'b> {
	/// The program being linked, which owns every node the lexer creates.
	program: &'p mut Program<'b>,
	/// The enclosing declarations and earlier statements visible to the node being lexed, innermost last.
	scopes: Vec<NodeId>,
	/// Statements that must run before the statement being lexed, in order. `None` where nothing can run first: outside
	/// function bodies, and in a `for` condition or update, which run on every iteration. See [`yielding`].
	hoisted: Option<Vec<NodeId>>,
	/// How many `for` loops enclose the node being lexed, so `break` and `continue` outside one are rejected.
	loop_depth: usize,
	/// How many [`Lexer::lex`] calls enclose the node being lexed. Linking recurses once per nested node, so this
	/// bounds the stack it uses. See [`MAX_NESTING_DEPTH`].
	nesting_depth: usize,
	/// Numbers inlined intrinsic locals and hoisted temporaries.
	next_generated_id: usize,
	/// The `invoke` intrinsic instantiated for the program's payload type, once a call to `invoke` has been linked. See
	/// [`Lexer::lex_invoke`].
	invoke: Option<NodeId>,
	/// The samplers declared so far, in source order, which later texture descriptors can name. See
	/// [`Lexer::declare_sampler`].
	samplers: Vec<(String, crate::SamplerState)>,
	/// Whether the call being lexed is under `?`. The call clears it before lexing its arguments.
	propagating: bool,
}

impl<'p, 'b> Lexer<'p, 'b> {
	/// Returns the program being linked, to add or change nodes.
	pub(super) fn program_mut(&mut self) -> &mut Program<'b> {
		self.program
	}

	/// Starts linking declarations into `program` whose names resolve against `root`.
	pub(super) fn new(program: &'p mut Program<'b>, root: NodeId) -> Self {
		Self {
			program,
			scopes: vec![root],
			hoisted: None,
			loop_depth: 0,
			nesting_depth: 0,
			next_generated_id: 0,
			invoke: None,
			samplers: Vec::new(),
			propagating: false,
		}
	}

	/// Records a top-level `sampler` declaration so the texture descriptors after it can name it. A sampler is no
	/// node of its own: it becomes part of every binding that names it.
	pub(super) fn declare_sampler(&mut self, name: &str, state: crate::SamplerState) {
		self.samplers.push((name.to_string(), state));
	}

	/// Returns a new number for a generated local name.
	fn generated_id(&mut self) -> usize {
		let id = self.next_generated_id;
		self.next_generated_id = id
			.checked_add(1)
			.expect("Generated local count overflowed. The most likely cause is an invalid shader with too many intrinsic calls or `when` values.");
		id
	}

	/// Runs `f` with `parent` as the innermost scope, then restores the scope chain, even when `f` fails.
	fn in_scope<R>(&mut self, parent: &NodeId, f: impl FnOnce(&mut Self) -> R) -> R {
		let length = self.scopes.len();
		self.scopes.push(*parent);
		let result = f(self);
		self.scopes.truncate(length);
		result
	}

	/// Lexes the statements of a block in order. Each statement can see the current scope and the statements before
	/// it, and none of them stays visible after the block. Statements hoisted by `when` values come right
	/// before the statement that uses them.
	fn lex_block(&mut self, statements: &[parser::Node]) -> Result<Vec<NodeId>, LexError> {
		let length = self.scopes.len();
		let mut block = Vec::with_capacity(statements.len());
		let result = statements.iter().try_for_each(|statement| {
			let statement = self.lex_statement(statement, &mut block)?;
			self.scopes.push(statement);
			Ok(())
		});
		self.scopes.truncate(length);
		result.map(|()| block)
	}

	/// Lexes one statement into `out`, after the statements its `when` values hoisted, and returns the statement so
	/// the caller can make its declarations visible to later statements.
	fn lex_statement(&mut self, statement: &parser::Node, out: &mut Vec<NodeId>) -> Result<NodeId, LexError> {
		let enclosing = self.hoisted.replace(Vec::new());
		let lexed = match &statement.node {
			parser::Nodes::When { scrutinee, arms } => self.lex_when_statement(scrutinee, arms),
			parser::Nodes::Expression(parser::Expressions::Yield { value }) => self.lex_final_statement(value),
			_ => self.lex(statement),
		};
		let hoisted = std::mem::replace(&mut self.hoisted, enclosing).unwrap_or_default();
		let lexed = lexed?;
		out.extend(hoisted);
		out.push(lexed);
		Ok(lexed)
	}

	/// Lexes a `when` statement. Each arm gets its own scope, so declarations in one arm are not visible in the others.
	///
	/// A `when` on a `bool` becomes a [`Nodes::Conditional`], so backends write `if`/`else` instead of a `switch` on the
	/// widened value, and the VM jumps on it directly. An empty `false` arm leaves out the `else`, and a `false` arm that
	/// holds only another such branch becomes an `else if` link.
	fn lex_when_statement(&mut self, scrutinee: &parser::Node, arms: &[parser::WhenArm]) -> Result<NodeId, LexError> {
		self.nested(|lexer| {
			let (scrutinee, r#type, domain, arms) = lexer.lex_when_parts(scrutinee, arms, Self::lex_block)?;
			let (arms, default) = when::normalize_arms(domain, arms)?;
			let (if_true, if_false) = match when::bool_branches(domain, arms, default) {
				Ok(branches) => branches,
				Err((arms, default)) => {
					return Ok(lexer.program.add(Node::when(scrutinee, r#type, when::when_arms(arms), default)));
				}
			};
			let else_branch = match if_false.as_slice() {
				[] => None,
				[link] if matches!(lexer.program[*link].node(), Nodes::Conditional(_)) => Some(ElseBranch::If(*link)),
				_ => Some(ElseBranch::Block(if_false)),
			};
			Ok(lexer.program.add(Node::conditional(scrutinee, if_true, else_branch)))
		})
	}

	/// Lexes a `when`'s scrutinee, then each arm's body with `lex_arm`, and returns them with the scrutinee's type and
	/// value domain. Every arm is lexed, even an unreachable one, so its errors surface as they do in Rust.
	#[allow(clippy::type_complexity)]
	fn lex_when_parts<T>(
		&mut self,
		scrutinee: &parser::Node,
		arms: &[parser::WhenArm],
		mut lex_arm: impl FnMut(&mut Self, &[parser::Node]) -> Result<T, LexError>,
	) -> Result<(NodeId, NodeId, when::WhenDomain, Vec<(Vec<Option<i64>>, T)>), LexError> {
		let scrutinee = self.lex(scrutinee)?;
		let r#type = infer_expression_type(self.program, &scrutinee);
		let domain = when::WhenDomain::of(self.program, r#type.as_ref())?;
		let arms = arms
			.iter()
			.map(|arm| {
				let values = arm.patterns.iter().map(|pattern| domain.pattern_value(pattern));
				let body = lex_arm(self, &arm.statements)?;
				Ok((values.collect::<Result<_, _>>()?, body))
			})
			.collect::<Result<_, LexError>>()?;
		let r#type = r#type.expect("A `when` domain always comes from a known type");
		Ok((scrutinee, r#type, domain, arms))
	}

	/// Lexes the children of `this` in its scope and appends each one to it as it is linked, so each child sees only the
	/// children before it.
	fn lex_children(&mut self, this: &NodeId, children: &[parser::Node]) -> Result<(), LexError> {
		self.in_scope(this, |lexer| {
			for (index, child) in children.iter().enumerate() {
				// A module's sampler, like a top-level one, becomes part of the bindings that name it.
				if let parser::Nodes::Sampler { name, state } = child.node() {
					lexer.declare_sampler(name, *state);
					continue;
				}
				let child = lexer
					.lex(child)
					.map_err(|error| explain_declaration_order(error, &children[index..]))?;
				lexer.program[this].add_child(child);
			}
			Ok(())
		})
	}

	/// Links the layer `name`. Its descriptors become bindings in the layout named by the layer's path, so they form one
	/// descriptor set, and its push constant block and tile targets link as they do at the top level.
	fn lex_layer(&mut self, name: &str, members: &[(&str, parser::Node)]) -> Result<NodeId, LexError> {
		let path = super::layers::layer_path(self.program, &self.scopes, name);
		let mut push_constant = None;
		let members = members
			.iter()
			.map(|(member, node)| {
				let member_node = self.lex(node)?;
				match self.program[member_node].node_mut() {
					Nodes::Binding(binding) => binding.layout = Some(path.clone()),
					Nodes::PushConstant { .. } => push_constant = Some(member.to_string()),
					_ => {}
				}
				Ok(member_node)
			})
			.collect::<Result<Vec<_>, LexError>>()?;

		let name = self.program.intern(name);
		Ok(self.program.add(Node::new(Nodes::Layer(Box::new(LayerNode {
			name,
			path,
			members,
			push_constant,
			entry: None,
		})))))
	}

	/// Links `use path;`, or `use path::*;` when `glob` is set, against the declarations before it.
	fn lex_use(&mut self, path: &str, glob: bool) -> Result<NodeId, LexError> {
		let target = get_reference(self.program, &self.scopes, path).ok_or_else(|| {
			LexError::invalid(format!(
				"`use {path}` names no declaration. The most likely cause is a misspelled path, or a `use` written before the module or declaration it names. Check the path, and declare the module above the `use`. See {}.",
				crate::online_docs_url(super::resolution::MODULES_DOCS_PATH)
			))
		})?;

		if glob {
			if !matches!(self.program[target].node(), Nodes::Scope { .. }) {
				return Err(LexError::invalid(format!(
					"`use {path}::*` brings in the declarations of `{path}`, which isn't a module. The most likely cause is a path that names a struct, constant, or function. Drop `::*` to bring in `{path}` itself."
				)));
			}
			return Ok(self.program.add(Node::r#use(None, &target)));
		}

		let name = self.program.intern(path.rsplit("::").next().unwrap_or(path));
		Ok(self.program.add(Node::r#use(Some(name), &target)))
	}

	/// Runs `f` one nesting level deeper, rejecting programs nested deeper than [`MAX_NESTING_DEPTH`].
	pub(super) fn nested<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R, LexError>) -> Result<R, LexError> {
		if self.nesting_depth >= MAX_NESTING_DEPTH {
			return Err(LexError::invalid(format!(
				"Expression is nested too deeply. The most likely cause is a generated or malformed expression with more than {MAX_NESTING_DEPTH} levels of nesting. Split it into several `let` statements."
			)));
		}
		self.nesting_depth += 1;
		let result = f(self);
		self.nesting_depth -= 1;
		result
	}

	/// Links one parsed node and its subtree against the current scope chain.
	///
	/// Every nested node goes through this call, so it rejects programs nested deeper than [`MAX_NESTING_DEPTH`]
	/// before linking them would overflow the stack.
	pub(super) fn lex(&mut self, parser_node: &parser::Node) -> Result<NodeId, LexError> {
		self.nested(|lexer| lexer.lex_node(parser_node))
	}

	/// Links one parsed node and its subtree. Only [`Lexer::lex`] calls it, so the nesting depth stays bounded.
	// This exhaustive parser-to-lexer boundary keeps each source node variant's lowering beside the others.
	#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
	fn lex_node(&mut self, parser_node: &parser::Node) -> Result<NodeId, LexError> {
		let node = match &parser_node.node {
			parser::Nodes::Scope { name, children } => {
				if *name == "root" {
					return Err(LexError::invalid(
						"Module name `root` is reserved. The most likely cause is an inner scope named `root`, which collides with the program root. Rename the module.",
					));
				}

				let name = self.program.intern(name);
				let this: NodeId = self.program.add(Node::scope(name));
				self.lex_children(&this, children)?;
				this
			}
			parser::Nodes::FileModule { name } => return Err(crate::modules::unattached_module(name)),
			parser::Nodes::Layer { name, members } => self.lex_layer(name, members)?,
			parser::Nodes::Signature { name, .. } => {
				let name = self.program.intern(name);
				self.program.add(Node::new(Nodes::Signature { name }))
			}
			// `crate::signatures::expand_signatures` turns every implementation into a function before linking.
			parser::Nodes::Implementation { name, .. } => {
				unreachable!("Function `{name}` still implements a signature after signatures were expanded")
			}
			parser::Nodes::Use { path, glob } => self.lex_use(path, *glob)?,
			parser::Nodes::Struct { name, fields } => {
				// Every use of a built-in type's name resolves to the built-in, so a struct that takes one would be
				// declared and never used.
				if builtin_type(self.program, name)
					.is_some_and(|builtin| matches!(self.program[builtin].node(), Nodes::Struct { .. }))
				{
					return Err(LexError::invalid(format!(
						"Struct `{name}` has the name of a built-in type. The most likely cause is a struct declared with a name that BESL already gives a type, such as `Hit` or `vec3f`. Rename the struct, or delete it and use the built-in type. See {}.",
						crate::online_docs_url(STRUCTS_DOCS_PATH)
					)));
				}
				if let Some(existing) = self.program.find_name(name).and_then(|interned| {
					let scope = *self.scopes.last()?;
					let children = if scope == self.program.root() {
						self.program.root_declarations()
					} else {
						match self.program[scope].node() {
							Nodes::Scope { children, .. } => children.as_slice(),
							_ => &[],
						}
					};
					find_named_child(self.program, children, interned)
				}) && matches!(self.program[existing].node(), Nodes::Struct { .. })
				{
					return Err(LexError::invalid(format!(
						"Struct `{name}` is already declared in this scope. The most likely cause is a duplicate struct declaration with the same name. Rename or remove the duplicate struct. See {}.",
						crate::online_docs_url(STRUCTS_DOCS_PATH)
					)));
				}

				// Lex the fields before the struct joins the scope chain. A field typed as its own struct would
				// otherwise hold a strong reference back to the struct, an `Rc` cycle that is never freed.
				let fields = fields
					.iter()
					.map(|field| {
						self.lex(field).map_err(|error| match error {
							LexError::ReferenceToUndefinedType { type_name } if type_name == *name => LexError::invalid(format!(
								"Struct `{name}` contains itself. The most likely cause is a field whose type is `{name}`, which would make the struct infinitely large."
							)),
							error => error,
						})
					})
					.collect::<Result<Vec<_>, _>>()?;
				let name = self.program.intern(name);
				self.program.add(Node::r#struct(name, fields))
			}
			parser::Nodes::Specialization { name, r#type, id } => {
				let r#type = resolve_type(self.program, &self.scopes, r#type)?;
				let name = self.program.intern(name);
				self.program.add(Node::specialization(name, r#type, *id))
			}
			parser::Nodes::Member { name, r#type, count } => {
				let r#type = resolve_type(self.program, &self.scopes, r#type)?;
				let name = self.program.intern(name);
				match count {
					Some(count) => self.program.add(Node::array(name, r#type, count.get() as usize)),
					None => self.program.add(Node::member(name, r#type)),
				}
			}
			parser::Nodes::Parameter { name, r#type } => lex_parameter(self.program, &self.scopes, name, r#type)?,
			parser::Nodes::Input { name, format, location } => {
				let r#type = resolve_type(self.program, &self.scopes, format)?;
				let name = self.program.intern(name);
				self.program.add(Node::input(name, r#type, *location))
			}
			parser::Nodes::Output {
				name,
				format,
				location,
				count,
				per_vertex,
			} => {
				let r#type = resolve_type(self.program, &self.scopes, format)?;
				let name = self.program.intern(name);
				self.program
					.add(Node::output_array(name, r#type, *location, *count, *per_vertex))
			}
			parser::Nodes::TaskPayload { name, format, count } => {
				let r#type = resolve_type(self.program, &self.scopes, format)?;
				let name = self.program.intern(name);
				self.program.add(Node::task_payload(name, r#type, *count))
			}
			parser::Nodes::Workgroup { name, format, count } => {
				let r#type = resolve_type(self.program, &self.scopes, format)?;
				let name = self.program.intern(name);
				self.program.add(Node::workgroup(name, r#type, *count))
			}
			parser::Nodes::Function {
				name,
				return_type,
				statements,
				params,
				types,
			} => {
				// `T | ()` returns a `T`. The `| ()` only lets the function bail out, which `bails` records.
				let (return_type, bails) = match return_type {
					parser::TypeName::Bailing(value) => (value.as_ref(), true),
					return_type => (return_type, false),
				};
				validate_return_type(name, return_type)?;
				// A function that implements another module's signature names that module's types.
				let types = match types {
					Some(path) => module_chain(self.program, &self.scopes, path).ok_or_else(|| {
						LexError::invalid(format!(
							"Function `{name}` implements a signature whose module `{}` isn't linked. The most likely cause is a signature declared in a module after the function. Declare the module above the function.",
							path.join("::")
						))
					})?,
					None => self.scopes.clone(),
				};
				let t = resolve_type_name(self.program, &types, return_type)?;

				let interned = self.program.intern(name);
				let this: NodeId = self.program.add(Node::new(Nodes::Function(Box::new(FunctionNode {
					name: interned,
					params: Vec::new(),
					return_type: t,
					statements: Vec::new(),
					bails,
				}))));

				self.in_scope(&this, |lexer| {
					for param in params {
						let param = match param.node() {
							parser::Nodes::Parameter { name, r#type } => lex_parameter(lexer.program, &types, name, r#type)?,
							_ => lexer.lex(param)?,
						};
						let Nodes::Function(function) = lexer.program[this].node_mut() else {
							unreachable!("The node was built as a function above");
						};
						function.params.push(param);
					}

					let statements = lexer.lex_block(statements)?;
					lexer.program[this].add_children(statements);
					Ok::<_, LexError>(())
				})?;
				ray_tracing::validate_entry_payload(self.program, &this)?;

				this
			}
			// Statements reach `lex_statement`, so a `when` here is an operand that yields a value.
			parser::Nodes::When { .. } => {
				return self.lex_branch_value(parser_node, None, false);
			}
			parser::Nodes::ForLoop {
				initializer,
				condition,
				update,
				statements,
			} => {
				let initializer = self.lex(initializer)?;
				// The loop variable is visible to the condition, the update, and the body, but not after the loop. The
				// condition and update run on every iteration, so nothing can be hoisted in front of them.
				let enclosing = self.hoisted.take();
				let header = self.in_scope(&initializer, |lexer| {
					Ok::<_, LexError>((lexer.lex(condition)?, lexer.lex(update)?))
				});
				self.hoisted = enclosing;
				let (condition, update) = header?;

				self.loop_depth += 1;
				let statements = self.in_scope(&initializer, |lexer| lexer.lex_block(statements));
				self.loop_depth -= 1;

				self.program.add(Node::for_loop(initializer, condition, update, statements?))
			}
			parser::Nodes::PushConstant { members } => {
				let this: NodeId = self.program.add(Node::push_constant(vec![]));

				self.in_scope(&this, |lexer| {
					for member in members
						.iter()
						.filter(|member| matches!(member.node, parser::Nodes::Member { .. }))
					{
						let member = lexer.lex(member)?;
						lexer.program[this].add_child(member);
					}
					Ok::<_, LexError>(())
				})?;

				this
			}
			parser::Nodes::Binding {
				name,
				r#type,
				slot,
				read,
				write,
				memory_class,
				count,
			} => {
				let r#type = match r#type {
					parser::BindingResource::Buffer { members } => BindingTypes::Buffer {
						members: members
							.iter()
							.map(|member| self.lex(member))
							.collect::<Result<Vec<NodeId>, LexError>>()?,
					},
					parser::BindingResource::Image { format } => BindingTypes::Image {
						format: Some(format.to_string()),
						shape: crate::ImageShape::Flat,
					},
					parser::BindingResource::CombinedImageSampler { format } => BindingTypes::CombinedImageSampler {
						format: format.to_string(),
						texels: None,
						sampler: None,
					},
				};
				let memory_class = binding_memory_class(name, &r#type, *memory_class, *write)?;
				let name = self.program.intern(name);
				self.program.add(Node::binding_in_memory(
					name,
					r#type,
					*slot,
					*read,
					*write,
					memory_class,
					*count,
				))
			}
			parser::Nodes::Descriptor {
				name,
				resource_type,
				format,
				runtime_array,
				slot,
				read,
				write,
				memory_class,
				count,
				sampler,
				attachment,
			} => {
				let r#type = resolve_descriptor_type(
					self.program,
					&self.scopes,
					resource_type,
					*format,
					*runtime_array,
					*attachment,
				)?;
				// Checked before the sampler and memory class, whose own messages don't explain an input attachment.
				super::attachments::validate_descriptor(
					&r#type,
					&super::attachments::DescriptorProperties {
						name,
						attachment: *attachment,
						read: *read,
						write: *write,
						has_count: count.is_some(),
						has_memory_class: memory_class.is_some(),
						sampler: *sampler,
					},
				)?;
				let r#type = super::samplers::attach_sampler(name, r#type, *sampler, &self.samplers)?;
				let memory_class = binding_memory_class(name, &r#type, *memory_class, *write)?;
				if r#type == BindingTypes::AccelerationStructure {
					ray_tracing::validate_acceleration_structure_descriptor(name, *write, *count)?;
				}
				// A layered image's index selects a layer, so an array of them would leave `name[i]` ambiguous.
				if matches!(r#type, BindingTypes::Image { shape: crate::ImageShape::Layered, .. }) && count.is_some_and(|count| count.get() > 1) {
					return Err(LexError::invalid(format!(
						"StorageImageArray descriptor `{name}` declares a count. The most likely cause is a per-layer array of images written as a layered image. Remove `count`: `{name}[layer]` already selects a layer of the one image."
					)));
				}
				// The image intrinsics pick their `vec3u` overloads from one volume's type, which an element of an array
				// doesn't carry.
				if matches!(r#type, BindingTypes::Image { shape: crate::ImageShape::Volume, .. }) && count.is_some_and(|count| count.get() > 1) {
					return Err(LexError::invalid(format!(
						"StorageImage3D descriptor `{name}` declares a count. The most likely cause is several volumes written as one descriptor array, which only 2D storage images form. Declare one descriptor for each volume."
					)));
				}

				let name = self.program.intern(name);
				self.program.add(Node::binding_in_memory(
					name,
					r#type,
					*slot,
					*read,
					*write,
					memory_class,
					*count,
				))
			}
			// The program root and modules record samplers before lexing their declarations, so one reaches here only from
			// a function or block.
			parser::Nodes::Sampler { name, .. } => {
				return Err(LexError::invalid(format!(
					"Sampler `{name}` is declared inside a function. The most likely cause is a sampler declared in a function or block. Declare it at the top level of the shader or of a module."
				)));
			}
			parser::Nodes::Expression(expression) => {
				let this = match expression {
					parser::Expressions::Return { value } => {
						let expected = self.enclosing_return_type();
						Node::expression(Expressions::Return {
							value: value.as_deref().map(|value| self.lex_value(value, expected)).transpose()?,
						})
					}
					parser::Expressions::Continue | parser::Expressions::Break if self.loop_depth == 0 => {
						return Err(LexError::invalid(
							"`break` or `continue` outside a loop. The most likely cause is a `break` or `continue` in a function body, branch, or `when` arm without an enclosing `for` loop.",
						));
					}
					parser::Expressions::Continue => Node::expression(Expressions::Continue),
					parser::Expressions::Break => Node::expression(Expressions::Break),
					parser::Expressions::Bail => {
						let Some(return_type) = self.enclosing_bailing_return_type() else {
							return Err(LexError::invalid(
								"`return ();` in a function that can't bail out. The most likely cause is a return type without `| ()`; write `-> T | ()` to let the function bail out of the fragment.",
							));
						};
						Node::expression(Expressions::Bail { return_type })
					}
					parser::Expressions::Propagate { call } => {
						if self.enclosing_bailing_return_type().is_none() {
							return Err(LexError::invalid(
								"`?` in a function that can't bail out. The most likely cause is a caller whose return type lacks `| ()`; write `-> T | ()` so the caller can pass the bail-out on.",
							));
						}
						// The call itself checks that its function bails, and it is the value: the bail-out leaves through
						// the platform's discard, so `?` adds no node.
						self.propagating = true;
						let call = self.lex(call);
						self.propagating = false;
						return call;
					}
					parser::Expressions::Accessor { left, right } => {
						// Backends tell indexing from member access by the base's declared type, which a `?:` doesn't
						// have, so a `when` base becomes a local.
						let mut left = match yielding::branch_operand(left) {
							Some(branch) => self.lex_branch_value(branch, None, true)?,
							None => self.lex(left)?,
						};
						// A layer value's member is the member itself, which backends read by its own name.
						if let parser::Nodes::Expression(parser::Expressions::Member { name }) = &right.node
							&& let Some(layer) = super::layers::layer_of(self.program, &left)
						{
							return super::layers::member_access(self.program, &layer, name);
						}
						// `binding.alias` on a lowered fixed array names the binding's own elements, so drop the hop.
						if let parser::Nodes::Expression(parser::Expressions::Member { name }) = &right.node
							&& is_fixed_array_alias(self.program, &left, name)
						{
							return Ok(left);
						}

						// A name after `.` lives in the member namespace of the left side's type, so a local,
						// binding, or field with the same name elsewhere in scope never shadows it.
						// An index after `[` is an ordinary expression in the enclosing scope.
						let right = match &right.node {
							parser::Nodes::Expression(parser::Expressions::Member { name }) => {
								let source = resolve_accessed_member(self.program, &left, name)?;
								let name = self.program.intern(name);
								self.program.add(Node::expression(Expressions::Member { source, name }))
							}
							_ => {
								let mut at = self.hoisted_len();
								let right = self.lex(right)?;
								if self.hoisted_len() > at {
									left = self.capture_base(left, &mut at)?;
								}
								right
							}
						};
						if super::resolution::is_layered_image_reference(self.program, &left)
							&& !super::resolution::infer_expression_type(self.program, &right)
								.is_some_and(|r#type| self.program.name(r#type) == Some("u32"))
						{
							return Err(LexError::invalid(
								"StorageImageArray layer index must be u32. The most likely cause is that the indexed expression has another numeric type.",
							));
						}
						// A sampled texture takes its layer as an intrinsic argument, so it has no dimension to index.
						if super::resolution::is_index(self.program, &right) && super::resolution::is_sampled_texture(self.program, &left) {
							return Err(LexError::invalid(
								"Sampled texture can't be indexed. The most likely cause is a layer selected as `texture[layer]`; pass the layer to the intrinsic instead, as in `sample(texture, uv, layer)`.",
							));
						}

						Node::expression(Expressions::Accessor { left, right })
					}
					parser::Expressions::Member { name } => {
						let source = resolve_member(self.program, &self.scopes, name)?;
						// Functions and scopes are not values. Naming one from inside it would also hold a strong reference
						// to an ancestor, an `Rc` cycle that is never freed.
						match self.program[source].node() {
							Nodes::Function(_) => {
								return Err(LexError::invalid(format!(
									"Function `{name}` can't be used as a value. The most likely cause is a missing `()` after the function name."
								)));
							}
							Nodes::Scope { .. } => {
								return Err(LexError::invalid(format!(
									"Scope `{name}` can't be used as a value. The most likely cause is a module or `root` named on its own. Name a declaration inside it instead, such as `{name}::VALUE`."
								)));
							}
							_ => {}
						}
						// A path such as `noise::SEED` names the declaration `SEED`, which backends emit by its own name.
						let name = self.program.intern(name.rsplit("::").next().unwrap_or(name));
						Node::expression(Expressions::Member { source, name })
					}
					parser::Expressions::Literal { value } => {
						let value = self.program.intern(value);
						Node::expression(Expressions::Literal { value })
					}
					parser::Expressions::RecordLiteral { .. } => {
						return Err(LexError::invalid(
							"Record literals are valid only as structural main return values. The most likely cause is that a record value escaped entry-point normalization.",
						));
					}
					parser::Expressions::Expression(elements) => Node::expression(Expressions::Expression {
						elements: elements
							.iter()
							.map(|element| self.lex(element))
							.collect::<Result<Vec<NodeId>, LexError>>()?,
					}),
					parser::Expressions::Call { name, parameters } => {
						// Only this call is under the `?`, not the calls in its arguments.
						let propagates = std::mem::take(&mut self.propagating);
						let parameters = self.lex_arguments(name, parameters)?;
						// `invoke` takes and returns the program's payload type, so it has no registered signature.
						if matches!(name, parser::TypeName::Named(name) if *name == ray_tracing::INVOKE_INTRINSIC) {
							validate_propagation(&ray_tracing::INVOKE_INTRINSIC, false, propagates)?;
							let invoke = self.lex_invoke(parameters)?;
							return Ok(self.program.add(invoke));
						}
						let function = resolve_call_target(self.program, &self.scopes, name, &parameters)?;
						let bails = matches!(self.program[function].node(), Nodes::Function(f) if f.bails);
						validate_propagation(name, bails, propagates)?;
						match self.program[function].node() {
							Nodes::Function(f) => {
								if f.params.len() != parameters.len() {
									return Err(LexError::FunctionCallParametersDoNotMatchFunctionParameters);
								}
								let name = self.program.text(f.name);
								for parameter in &parameters {
									super::samplers::validate_function_argument(self.program, name, parameter)?;
									super::attachments::validate_function_argument(self.program, name, parameter)?;
								}
								Node::expression(Expressions::FunctionCall { function, parameters })
							}
							Nodes::Struct { fields: params, .. } => {
								if params.len() != parameters.len() {
									return Err(LexError::FunctionCallParametersDoNotMatchFunctionParameters);
								}
								Node::expression(Expressions::FunctionCall { function, parameters })
							}
							Nodes::Intrinsic { name, elements, .. } => {
								// The checks below match the intrinsic's name against several literals, so they read its text.
								let name = self.program.text(*name);
								if let Some(requirement) = atomic_access_requirement(name)
									&& let Some(target) = parameters.first()
								{
									validate_atomic_target(self.program, name, target, requirement)?;
								}
								if let Some(texture) = parameters.first() {
									super::samplers::validate_sampled_read(self.program, name, texture)?;
									super::samplers::validate_integer_read(self.program, name, elements, texture)?;
									super::attachments::validate_load(self.program, name, texture)?;
								}
								// Bodiless intrinsics (all built-ins) carry only parameter declarations, so validate arity
								// directly without cloning `elements` or partitioning them into temporary vectors.
								let has_body = elements
									.iter()
									.any(|element| !matches!(self.program[*element].node(), Nodes::Parameter { .. }));
								let elements = if !has_body {
									if elements.len() != parameters.len() {
										return Err(LexError::FunctionCallParametersDoNotMatchFunctionParameters);
									}
									parameters.clone()
								} else {
									// Copy the declaration's elements, so the expansion can add nodes to the program while it
									// reads them.
									let elements = elements.clone();
									let expansion_id = self.generated_id();
									build_intrinsic(self.program, &elements, &parameters, expansion_id)?
								};
								Node::expression(Expressions::intrinsic_call(function, parameters, elements))
							}
							_ => {
								return Err(LexError::invalid(
									"Encountered parsing error while evaluating function call. Expected Function | Struct | Intrinsic, but found other.",
								));
							}
						}
					}
					parser::Expressions::Operator { operator, left, right } => {
						let mut left = self.lex(left)?;
						let mut at = self.hoisted_len();
						let right = match operator {
							// The value knows its type from the target, as in a typed `let`.
							Operators::Assignment => self.lex_value(right, infer_expression_type(self.program, &left))?,
							Operators::LogicalAnd | Operators::LogicalOr => {
								// The right side runs only when the left one doesn't decide the result, so statements it
								// hoists go under a guard instead of in front of the statement.
								let enclosing = self.hoisted.as_ref().map(|_| Vec::new());
								let enclosing = std::mem::replace(&mut self.hoisted, enclosing);
								let right = self.lex(right);
								let guarded = std::mem::replace(&mut self.hoisted, enclosing);
								let right = right?;
								if let Some(guarded) = guarded.filter(|guarded| !guarded.is_empty()) {
									return self.short_circuit(*operator, left, guarded, right);
								}
								right
							}
							_ => self.lex(right)?,
						};
						// The left side ran before the statements the right side hoisted. An assignment's target keeps its
						// storage, so only its indices are captured.
						if self.hoisted_len() > at {
							if *operator == Operators::Assignment {
								self.capture_place(&left, &mut at)?;
							} else {
								left = self.capture(left, &mut at)?;
							}
						}
						Node::expression(Expressions::Operator {
							operator: *operator,
							left,
							right,
						})
					}
					parser::Expressions::Unary { operator, operand } => Node::expression(Expressions::Unary {
						operator: *operator,
						operand: self.lex(operand)?,
					}),
					parser::Expressions::Yield { .. } => {
						return Err(LexError::invalid(
							"A value without `;` can only end a block. The most likely cause is a parser change that placed a block value elsewhere.",
						));
					}
					parser::Expressions::VariableDeclaration { name, r#type } => {
						let r#type = resolve_type_name(self.program, &self.scopes, r#type)?;
						let name = self.program.intern(name);
						Node::expression(Expressions::VariableDeclaration { name, r#type })
					}
					parser::Expressions::Macro { name, body } => Node::r#macro(name, self.lex(body)?),
				};

				self.program.add(this)
			}
			parser::Nodes::Intrinsic {
				name,
				elements,
				r#return,
				..
			} => {
				let r#type = resolve_type(self.program, &self.scopes, r#return)?;
				let name = self.program.intern(name);
				let this: NodeId = self.program.add(Node::intrinsic(name, Vec::new(), r#type));
				self.lex_children(&this, elements)?;
				this
			}
			parser::Nodes::Const { name, r#type, value } => {
				let r#type = resolve_type_name(self.program, &self.scopes, r#type)?;
				let value = self.lex(value)?;
				let name = self.program.intern(name);
				self.program.add(Node::constant(name, r#type, value))
			}
		};

		Ok(node)
	}
}

/// Checks that a call to the function `name` is written with `?` exactly when the function can bail out, so a
/// bail-out is never ignored and `?` never follows a call that can't bail out.
fn validate_propagation(name: &dyn std::fmt::Display, bails: bool, propagates: bool) -> Result<(), LexError> {
	match (bails, propagates) {
		(true, false) => Err(LexError::invalid(format!(
			"Call to `{name}` ignores its bail-out. The most likely cause is a missing `?` after a call to a function that returns `| ()`; write `{name}(...)?` to pass the bail-out on."
		))),
		(false, true) => Err(LexError::invalid(format!(
			"`?` after a call to `{name}`, which can't bail out. The most likely cause is a `?` left after the function's return type lost its `| ()`; remove the `?`."
		))),
		_ => Ok(()),
	}
}

/// Rejects a function that returns an array of more than four elements or of non-scalar elements.
///
/// HLSL can't return arrays, so backends return only short `f32`, `u16`, and `u32` arrays, which they carry as vectors.
fn validate_return_type(name: &str, return_type: &parser::TypeName) -> Result<(), LexError> {
	let parser::TypeName::Array { element, count } = return_type else {
		return Ok(());
	};
	let compact = (2..=4).contains(count) && matches!(**element, parser::TypeName::Named("f32" | "u16" | "u32"));
	if compact {
		return Ok(());
	}
	Err(LexError::invalid(format!(
		"Function `{name}` can't return an array of {count} elements. The most likely cause is a function that returns a larger array; only arrays of two to four `f32`, `u16`, or `u32` values can be returned, so return a vector or struct with the values the caller needs instead. See {docs}.",
		docs = crate::online_docs_url(ARRAY_DOCS_PATH)
	)))
}
