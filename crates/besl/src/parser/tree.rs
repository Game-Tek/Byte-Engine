//! The syntax tree the BESL parser builds: nodes that preserve the source structure.
//!
//! # Example shader
//!
//! ```glsl
//! Light: struct {
//!     position: vec3,
//!     color: vec3,
//! }
//!
//! main: fn () -> void {
//!     gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
//! }
//! ```
//!
//! Build one with [`crate::parse`]. The tree records cross-references by name.
//! The [`crate::lexer`] module resolves those names later.

use std::borrow::Cow;
use std::num::{NonZeroU32, NonZeroUsize};

use crate::sampler::SamplerState;

/// The `ElseBranch` enum keeps `else if` chains distinct from plain `else` blocks,
/// so later stages can lower each form by structure. See [`Nodes::Conditional`].
#[derive(Clone, Debug)]
pub enum ElseBranch<'a> {
	/// An `else { ... }` block.
	Block(Vec<Node<'a>>),
	/// An `else if` link. The node is always a [`Nodes::Conditional`].
	If(Box<Node<'a>>),
}

impl<'a> ElseBranch<'a> {
	/// Returns the branch as a mutable statement list. An `else if` link is one conditional statement.
	pub fn statements_mut(&mut self) -> &mut [Node<'a>] {
		match self {
			Self::Block(statements) => statements,
			Self::If(conditional) => std::slice::from_mut(conditional),
		}
	}
}

/// The `MatchArm` struct holds one `pattern => body` arm of a `match` statement, as written in source.
/// The lexer checks and normalizes it into a [`crate::MatchArm`]. See [`Nodes::Match`].
#[derive(Clone, Debug)]
pub struct MatchArm<'a> {
	/// The alternatives of an or-pattern such as `1 | 2`. A single pattern is a one-element list.
	pub patterns: Vec<MatchPattern<'a>>,
	/// The arm body. An expression arm such as `0 => n = 1,` is one [`Expressions::Yield`] of that expression, the same
	/// as the block `0 => { n = 1 }`.
	pub statements: Vec<Node<'a>>,
}

/// The `MatchPattern` enum lists the pattern forms a `match` arm can test a scalar against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchPattern<'a> {
	/// A literal such as `3`, `true`, or `-1`. `negative` records a leading `-`.
	Literal { value: &'a str, negative: bool },
	/// The `_` pattern, which matches every value.
	Wildcard,
}

/// The `TypeName` enum preserves type structure while the parser still borrows source text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeName<'a> {
	Named(&'a str),
	Array { element: Box<TypeName<'a>>, count: u32 },
	Record { role: RecordRole, fields: Vec<TypeField<'a>> },
	/// A function return type written `T | ()`: the function returns a `T`, or bails out of the fragment with
	/// `return ();`. Only function and signature return types take it.
	Bailing(Box<TypeName<'a>>),
}

/// The `RecordRole` enum preserves how an anonymous record participates in a shader stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordRole {
	Interface,
	Output,
}

impl std::fmt::Display for RecordRole {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str(match self {
			Self::Interface => "interface",
			Self::Output => "output",
		})
	}
}

/// The `TypeField` struct identifies one named value in an anonymous record type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeField<'a> {
	pub name: &'a str,
	pub type_name: TypeName<'a>,
	/// Whether the field was written `primitive<T>`: a fragment input its mesh stage writes once per primitive.
	pub per_primitive: bool,
}

/// The `RecordField` struct pairs a record-literal field name with its value expression.
#[derive(Clone, Debug)]
pub struct RecordField<'a> {
	pub name: &'a str,
	pub value: Node<'a>,
}

impl<'a> From<&'a str> for TypeName<'a> {
	fn from(name: &'a str) -> Self {
		Self::Named(name)
	}
}

impl std::fmt::Display for TypeName<'_> {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::Named(name) => f.write_str(name),
			Self::Array { element, count } => write!(f, "{element}[{count}]"),
			Self::Record { role, fields } => {
				write!(f, "{role} {{")?;
				for (index, field) in fields.iter().enumerate() {
					if index == 0 {
						f.write_str(" ")?;
					} else {
						f.write_str(", ")?;
					}
					if field.per_primitive {
						write!(f, "{}: primitive<{}>", field.name, field.type_name)?;
					} else {
						write!(f, "{}: {}", field.name, field.type_name)?;
					}
				}
				f.write_str(if fields.is_empty() { "}" } else { " }" })
			}
			Self::Bailing(value) => write!(f, "{value} | ()"),
		}
	}
}

#[derive(Clone, Debug)]
pub struct Node<'a> {
	pub(crate) node: Nodes<'a>,
}

impl<'a> Node<'a> {
	pub fn root() -> Node<'a> {
		Self::scope("root", Vec::new())
	}

	pub fn root_with_children(children: Vec<Node<'a>>) -> Node<'a> {
		Self::scope("root", children)
	}

	pub fn scope(name: &'a str, children: Vec<Node<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Scope { name, children },
		}
	}

	/// Builds a layer: the descriptors, push constant block, and tile targets that `members` name, which a shader
	/// consumes as one value of the layer's type.
	pub fn layer(name: &'a str, members: Vec<(&'a str, Node<'a>)>) -> Node<'a> {
		Node {
			node: Nodes::Layer { name, members },
		}
	}

	/// Builds a signature, a function type made of `parts`. See [`SignaturePart`].
	pub fn signature(name: &'a str, parts: Vec<SignaturePart<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Signature { name, parts },
		}
	}

	/// Builds a function `name` that implements the signature `signature` names, with `statements` as its body.
	pub fn implementation(name: &'a str, signature: &'a str, statements: Vec<Node<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Implementation {
				name,
				signature,
				statements,
			},
		}
	}

	/// Builds a `name: mod;` declaration whose file [`crate::attach_module`] attaches later.
	pub fn file_module(name: &'a str) -> Node<'a> {
		Node {
			node: Nodes::FileModule { name },
		}
	}

	/// Builds a `use` declaration. With `glob`, it brings in every declaration of the module `path` names, as
	/// `use path::*;` does.
	pub fn r#use(path: &'a str, glob: bool) -> Node<'a> {
		Node {
			node: Nodes::Use { path, glob },
		}
	}

	pub fn r#struct(name: &'a str, fields: Vec<Node<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Struct { name, fields },
		}
	}

	pub fn member(name: &'a str, r#type: impl Into<String>) -> Node<'a> {
		Node {
			node: Nodes::Member {
				name,
				r#type: r#type.into(),
			},
		}
	}

	pub fn member_expression(name: impl Into<Cow<'a, str>>) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::Member { name: name.into() }),
		}
	}

	pub fn function(
		name: &'a str,
		params: Vec<Node<'a>>,
		return_type: impl Into<TypeName<'a>>,
		statements: Vec<Node<'a>>,
	) -> Node<'a> {
		Node {
			node: Nodes::Function {
				name,
				params,
				return_type: return_type.into(),
				statements,
				types: None,
			},
		}
	}

	/// Builds a `match` statement. The lexer rejects matches that don't cover every scrutinee value.
	pub fn r#match(scrutinee: Node<'a>, arms: Vec<MatchArm<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Match {
				scrutinee: Box::new(scrutinee),
				arms,
			},
		}
	}

	/// Builds an `if` statement. Pass `None` as `else_branch` for an `if` without an `else` branch.
	pub fn conditional(condition: Node<'a>, statements: Vec<Node<'a>>, else_branch: Option<ElseBranch<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Conditional {
				condition: Box::new(condition),
				statements,
				else_branch,
			},
		}
	}

	pub fn for_loop(initializer: Node<'a>, condition: Node<'a>, update: Node<'a>, statements: Vec<Node<'a>>) -> Node<'a> {
		Node {
			node: Nodes::ForLoop {
				initializer: Box::new(initializer),
				condition: Box::new(condition),
				update: Box::new(update),
				statements,
			},
		}
	}

	pub fn main_function(statements: Vec<Node<'a>>) -> Node<'a> {
		Self::function("main", Vec::new(), "void", statements)
	}

	/// Builds a resource binding. Pass [`Node::buffer`], [`Node::image`], or a `combined_*_image_sampler` builder as
	/// `r#type`.
	pub fn binding(name: &'a str, r#type: BindingResource<'a>, slot: u32, read: bool, write: bool) -> Node<'a> {
		Self::binding_with_count(name, r#type, slot, read, write, None, None)
	}

	fn binding_with_count(
		name: &'a str,
		r#type: BindingResource<'a>,
		slot: u32,
		read: bool,
		write: bool,
		memory_class: Option<BufferMemoryClass>,
		count: Option<NonZeroU32>,
	) -> Node<'a> {
		Node {
			node: Nodes::Binding {
				name,
				r#type,
				slot,
				read,
				write,
				memory_class,
				count,
			},
		}
	}

	pub fn binding_array(
		name: &'a str,
		r#type: BindingResource<'a>,
		slot: u32,
		read: bool,
		write: bool,
		count: u32,
	) -> Node<'a> {
		let count = NonZeroU32::new(count).expect(
			"Invalid binding array count. The most likely cause is that a resource array was declared with zero elements.",
		);
		Self::binding_with_count(name, r#type, slot, read, write, None, Some(count))
	}

	/// Declares a constant the host selects when it creates a pipeline.
	///
	/// `id` is the backend constant index. A scalar uses `id`; vector component `k` uses `id + k`, so the host gives each
	/// specialization a range that does not overlap another one. Pass the values with
	/// `ghi::resources::pipelines::SpecializationMapEntry` at the same ids.
	pub fn specialization(name: &'a str, r#type: &'a str, id: u32) -> Node<'a> {
		Node {
			node: Nodes::Specialization { name, r#type, id },
		}
	}

	/// Describes a buffer resource for [`Node::binding`] whose contents are `members`.
	pub fn buffer(members: Vec<Node<'a>>) -> BindingResource<'a> {
		BindingResource::Buffer { members }
	}

	/// Describes a storage image resource with texel `format` for [`Node::binding`].
	pub fn image(format: &'a str) -> BindingResource<'a> {
		BindingResource::Image { format }
	}

	pub fn push_constant(members: Vec<Node<'a>>) -> Node<'a> {
		Node {
			node: Nodes::PushConstant { members },
		}
	}

	/// Describes a sampled 2D texture resource for [`Node::binding`].
	pub fn combined_image_sampler() -> BindingResource<'a> {
		BindingResource::CombinedImageSampler { format: "" }
	}

	/// Describes a sampled layered 2D texture resource for [`Node::binding`].
	pub fn combined_array_image_sampler() -> BindingResource<'a> {
		BindingResource::CombinedImageSampler {
			format: "ArrayTexture2D",
		}
	}

	/// Describes a sampled cube-array texture resource for [`Node::binding`].
	pub fn combined_cube_array_image_sampler() -> BindingResource<'a> {
		BindingResource::CombinedImageSampler {
			format: "TextureCubeArray",
		}
	}

	pub fn r#macro(name: &'a str, body: Node<'a>) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::Macro {
				name,
				body: Box::new(body),
			}),
		}
	}

	pub fn sentence(expressions: Vec<Node<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::Expression(expressions)),
		}
	}

	pub fn expression(elements: Vec<Node<'a>>) -> Node<'a> {
		Self::sentence(elements)
	}

	pub fn accessor(left: Node<'a>, right: Node<'a>) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::Accessor {
				left: Box::new(left),
				right: Box::new(right),
			}),
		}
	}

	pub fn call(name: &'a str, parameters: Vec<Node<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::Call {
				name: TypeName::Named(name),
				parameters,
			}),
		}
	}

	/// Builds `left token right`, where `token` is a BESL operator such as `+` or `=`.
	///
	/// # Panics
	///
	/// Panics if `token` is not a BESL operator. The most likely cause is a generator that spelled an operator BESL
	/// does not define, such as `^`.
	pub fn operator(token: &str, left: Node<'a>, right: Node<'a>) -> Node<'a> {
		let operator = crate::Operators::from_token(token).unwrap_or_else(|| {
			panic!(
				"Invalid BESL operator `{token}`. The most likely cause is a generator that spelled an operator BESL does not define."
			)
		});
		Node {
			node: Nodes::Expression(Expressions::Operator {
				operator,
				left: Box::new(left),
				right: Box::new(right),
			}),
		}
	}

	pub fn assignment(left: Node<'a>, right: Node<'a>) -> Node<'a> {
		Self::operator("=", left, right)
	}

	/// Builds a typed local declaration.
	///
	/// Generated programs may own their local names, while parsed programs continue to borrow source text.
	pub fn variable_declaration(name: impl Into<Cow<'a, str>>, r#type: &'a str) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::VariableDeclaration {
				name: name.into(),
				r#type: TypeName::Named(r#type),
			}),
		}
	}

	pub fn literal_expression(value: impl Into<Cow<'a, str>>) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::Literal { value: value.into() }),
		}
	}

	/// Builds an anonymous record value from named field expressions.
	pub fn record_literal(fields: Vec<RecordField<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::RecordLiteral { fields }),
		}
	}

	pub fn return_value(value: Node<'a>) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::Return {
				value: Some(Box::new(value)),
			}),
		}
	}

	/// Builds the value a block ends with, written without `;`. See [`Expressions::Yield`].
	pub fn r#yield(value: Node<'a>) -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::Yield { value: Box::new(value) }),
		}
	}

	pub fn return_void() -> Node<'a> {
		Node {
			node: Nodes::Expression(Expressions::Return { value: None }),
		}
	}

	pub fn let_assignment(name: impl Into<Cow<'a, str>>, r#type: &'a str, value: Node<'a>) -> Node<'a> {
		Self::assignment(Self::variable_declaration(name, r#type), value)
	}

	pub fn member_assignment(name: &'a str, value: Node<'a>) -> Node<'a> {
		Self::assignment(Self::member_expression(name), value)
	}

	pub fn input(name: &'a str, format: &'a str, location: u8) -> Node<'a> {
		Node {
			node: Nodes::Input { name, format, location },
		}
	}

	pub fn output(name: &'a str, format: &'a str, location: u8) -> Node<'a> {
		Self::output_array(name, format, location, None, false)
	}

	/// Declares a mesh output array of `count` elements, with one element per vertex, which rasterization
	/// interpolates, when `per_vertex` is set, or one flat element per primitive otherwise. Without a `count` it
	/// declares a plain stage output, like [`Node::output`].
	pub fn output_array(
		name: &'a str,
		format: &'a str,
		location: u8,
		count: Option<NonZeroUsize>,
		per_vertex: bool,
	) -> Node<'a> {
		Node {
			node: Nodes::Output {
				name,
				format,
				location,
				count,
				per_vertex,
			},
		}
	}

	pub fn task_payload(name: &'a str, format: &'a str, count: NonZeroUsize) -> Node<'a> {
		Node {
			node: Nodes::TaskPayload { name, format, count },
		}
	}

	pub fn workgroup(name: &'a str, format: &'a str, count: Option<NonZeroUsize>) -> Node<'a> {
		Node {
			node: Nodes::Workgroup { name, format, count },
		}
	}

	pub fn intrinsic(name: &'a str, parameters: Node<'a>, body: Node<'a>, r#return: &'a str) -> Node<'a> {
		Self::intrinsic_with_parameters(name, vec![parameters], body, r#return)
	}

	/// Builds an intrinsic whose portable signature has more than one parameter.
	pub fn intrinsic_with_parameters(name: &'a str, parameters: Vec<Node<'a>>, body: Node<'a>, r#return: &'a str) -> Node<'a> {
		let mut elements = parameters;
		elements.push(body);
		Node {
			node: Nodes::Intrinsic {
				name,
				elements,
				r#return,
			},
		}
	}

	pub fn parameter(name: &'a str, r#type: impl Into<TypeName<'a>>) -> Node<'a> {
		Node {
			node: Nodes::Parameter {
				name,
				r#type: r#type.into(),
			},
		}
	}

	pub fn constant(name: &'a str, r#type: impl Into<TypeName<'a>>, value: Node<'a>) -> Node<'a> {
		Node {
			node: Nodes::Const {
				name,
				r#type: r#type.into(),
				value: Box::new(value),
			},
		}
	}

	/// Returns the name the node declares, which other declarations use it by. A push constant block takes the reserved
	/// `push_constant`, which shaders read it through.
	pub fn name(&self) -> Option<&'a str> {
		match &self.node {
			Nodes::Scope { name, .. }
			| Nodes::FileModule { name }
			| Nodes::Layer { name, .. }
			| Nodes::Signature { name, .. }
			| Nodes::Implementation { name, .. } => Some(name),
			Nodes::Use { .. } => None,
			Nodes::Struct { name, .. } => Some(name),
			Nodes::Member { name, .. } => Some(name),
			Nodes::Function { name, .. } => Some(name),
			Nodes::Conditional { .. } | Nodes::Match { .. } | Nodes::ForLoop { .. } => None,
			Nodes::Binding { name, .. } => Some(name),
			Nodes::Descriptor { name, .. } => Some(name),
			Nodes::Sampler { name, .. } => Some(name),
			Nodes::Specialization { name, .. } => Some(name),
			Nodes::Expression(_) => None,
			Nodes::Intrinsic { name, .. } => Some(name),
			Nodes::Parameter { name, .. } => Some(name),
			Nodes::PushConstant { .. } => Some("push_constant"),
			Nodes::Input { name, .. }
			| Nodes::Output { name, .. }
			| Nodes::TaskPayload { name, .. }
			| Nodes::Workgroup { name, .. } => Some(name),
			Nodes::Const { name, .. } => Some(name),
		}
	}

	pub fn node_mut(&mut self) -> &mut Nodes<'a> {
		// TODO: maybe do not expose nodes
		&mut self.node
	}

	pub fn node(&self) -> &Nodes<'a> {
		&self.node
	}

	pub fn get_mut(&mut self, name: &str) -> Option<&mut Node<'a>> {
		match &mut self.node {
			Nodes::Scope { children, .. } => children.iter_mut().find(|n| n.name() == Some(name)),
			_ => None,
		}
	}

	pub fn add(&mut self, children: Vec<Node<'a>>) {
		if let Nodes::Scope { children: c, .. } = &mut self.node {
			c.extend(children);
		} else {
			println!("Tried to add children to a non-scope node.");
		}
	}

	/// Places each scope's `main` function last. The stable sort keeps the other declarations in source order.
	pub(crate) fn sort(&mut self) {
		if let Nodes::Scope { children, .. } = &mut self.node {
			children.sort_by_key(|child| child.name() == Some("main"));
			children.iter_mut().for_each(|n| n.sort());
		}
	}
}

/// The `SignaturePart` enum describes one operand of a signature, such as `A` or `fn (x: X)` in `S: A + fn (x: X);`.
#[derive(Clone, Debug)]
pub enum SignaturePart<'a> {
	/// The signature at this path.
	Named(&'a str),
	/// Parameters and a return type written in place.
	Inline {
		params: Vec<Node<'a>>,
		return_type: TypeName<'a>,
	},
}

/// The `BindingResource` enum describes what a [`Nodes::Binding`] built by engine code gives shaders access to, so
/// the lexer can link every binding kind in one place.
#[derive(Clone, Debug)]
pub enum BindingResource<'a> {
	/// A buffer whose contents are `members`, which shaders read through the binding name.
	Buffer { members: Vec<Node<'a>> },
	/// A storage image with texel `format`.
	Image { format: &'a str },
	/// A sampled texture. `format` names the texture shape, or is empty for a 2D texture.
	CombinedImageSampler { format: &'a str },
}

#[derive(Clone, Debug)]
pub enum Nodes<'a> {
	/// A named group of BESL declarations, similar to a Rust module. It is a namespace: other modules reach its
	/// declarations through a path such as `name::item` or a [`Nodes::Use`].
	Scope {
		/// The name used for imports and namespaces.
		name: &'a str,
		children: Vec<Node<'a>>,
	},
	/// A `name: mod;` declaration whose file is not attached yet. [`crate::attach_module`] replaces it with a
	/// [`Nodes::Scope`] that holds the file's declarations.
	FileModule {
		name: &'a str,
	},
	/// A `use` declaration, which makes the declaration or module `path` names available by its last name. With
	/// `glob`, from `use path::*;`, it makes every declaration of that module available instead.
	Use {
		path: &'a str,
		glob: bool,
	},
	/// A layer: the descriptors, push constant block, and tile targets one shader parameter brings, each with the name
	/// code reaches it by through the parameter.
	Layer {
		name: &'a str,
		members: Vec<(&'a str, Node<'a>)>,
	},
	/// A signature: a function type made of `parts`, joined in order.
	Signature {
		name: &'a str,
		parts: Vec<SignaturePart<'a>>,
	},
	/// A function that implements the signature `signature` names. Linking gives it the signature's parameters and
	/// return type.
	Implementation {
		name: &'a str,
		signature: &'a str,
		statements: Vec<Node<'a>>,
	},
	/// A struct declaration and its fields.
	Struct {
		name: &'a str,
		fields: Vec<Node<'a>>,
	},
	/// A field declared in a struct.
	Member {
		name: &'a str,
		r#type: String,
	},
	/// A function declaration and body.
	Function {
		name: &'a str,
		params: Vec<Node<'a>>,
		return_type: TypeName<'a>,
		statements: Vec<Node<'a>>,
		/// The path of the module whose declarations the parameter and return types name, from the program root, when
		/// the function implements a signature another module declares. `None` names the function's own module.
		types: Option<Vec<&'a str>>,
	},
	/// An `if`, with an optional `else` or `else if` branch. As a statement its blocks run for their effects. As an
	/// operand, such as `let x: f32 = if (c) { a } else { b };`, each block ends in the value it yields; see
	/// [`Expressions::Yield`].
	Conditional {
		condition: Box<Node<'a>>,
		statements: Vec<Node<'a>>,
		else_branch: Option<ElseBranch<'a>>,
	},
	/// A `match` over a scalar value. It runs the first arm whose pattern matches. Like [`Nodes::Conditional`], it is a
	/// statement or, as an operand, a value its arms yield.
	Match {
		scrutinee: Box<Node<'a>>,
		arms: Vec<MatchArm<'a>>,
	},
	ForLoop {
		initializer: Box<Node<'a>>,
		condition: Box<Node<'a>>,
		update: Box<Node<'a>>,
		statements: Vec<Node<'a>>,
	},
	/// A shader resource binding built by engine code. Source declares resources as [`Nodes::Descriptor`].
	Binding {
		name: &'a str,
		r#type: BindingResource<'a>,
		slot: u32,
		read: bool,
		write: bool,
		memory_class: Option<BufferMemoryClass>,
		count: Option<NonZeroU32>,
	},
	/// A named resource descriptor declared directly in BESL source.
	Descriptor {
		name: &'a str,
		resource_type: &'a str,
		runtime_array: bool,
		format: Option<&'a str>,
		slot: u32,
		read: bool,
		write: bool,
		memory_class: Option<BufferMemoryClass>,
		count: Option<NonZeroU32>,
		/// The name of the [`Nodes::Sampler`] that fixes a texture's sampler, or `None` when the application binds one.
		sampler: Option<&'a str>,
		/// The render pass attachment an `InputAttachment` reads, as its `attachment` property declares it, or `None`
		/// when the descriptor declares none.
		attachment: Option<u32>,
	},
	/// A sampler declared in BESL source, which texture descriptors name in their `sampler` property.
	Sampler {
		name: &'a str,
		state: SamplerState,
	},
	/// A constant selected when the application creates a pipeline.
	Specialization {
		name: &'a str,
		r#type: &'a str,
		/// The first backend constant index. Vector components take consecutive indices.
		id: u32,
	},
	/// A small constant buffer updated during rendering.
	PushConstant {
		members: Vec<Node<'a>>,
	},
	Expression(Expressions<'a>),
	Intrinsic {
		name: &'a str,
		elements: Vec<Node<'a>>,
		r#return: &'a str,
	},
	Input {
		name: &'a str,
		format: &'a str,
		location: u8,
	},
	Output {
		name: &'a str,
		format: &'a str,
		location: u8,
		count: Option<NonZeroUsize>,
		/// Whether a mesh output array holds one element per vertex, interpolated across each triangle, instead of
		/// one flat element per primitive.
		per_vertex: bool,
	},
	/// An array carried from a task shader invocation group to the mesh work it emits.
	TaskPayload {
		name: &'a str,
		format: &'a str,
		count: NonZeroUsize,
	},
	/// Storage shared by all invocations in one task or compute workgroup.
	Workgroup {
		name: &'a str,
		format: &'a str,
		count: Option<NonZeroUsize>,
	},
	Parameter {
		name: &'a str,
		r#type: TypeName<'a>,
	},
	/// A named module-level value known at compile time.
	Const {
		name: &'a str,
		r#type: TypeName<'a>,
		value: Box<Node<'a>>,
	},
}

#[derive(Clone, Debug)]
pub enum Expressions<'a> {
	Expression(Vec<Node<'a>>),
	Accessor {
		left: Box<Node<'a>>,
		right: Box<Node<'a>>,
	},
	Member {
		name: Cow<'a, str>,
	},
	Literal {
		value: Cow<'a, str>,
	},
	RecordLiteral {
		fields: Vec<RecordField<'a>>,
	},
	Call {
		name: TypeName<'a>,
		parameters: Vec<Node<'a>>,
	},
	Operator {
		operator: crate::Operators,
		left: Box<Node<'a>>,
		right: Box<Node<'a>>,
	},
	/// A prefix operator applied to `operand`, such as `-x`, `!flag`, or `~mask`.
	Unary {
		operator: crate::UnaryOperators,
		operand: Box<Node<'a>>,
	},
	/// The value a block ends with: its last expression, written without `;`, as in Rust. The blocks of an `if` or
	/// `match` used as a value yield one. At the end of a statement block, the lexer accepts it only when it produces
	/// nothing, such as an assignment.
	Yield {
		value: Box<Node<'a>>,
	},
	VariableDeclaration {
		name: Cow<'a, str>,
		r#type: TypeName<'a>,
	},
	Macro {
		name: &'a str,
		body: Box<Node<'a>>,
	},
	Return {
		value: Option<Box<Node<'a>>>,
	},
	Continue,
	Break,
	/// `return ();`, which ends the fragment without its outputs. Only a function whose return type is
	/// [`TypeName::Bailing`] contains it.
	Bail,
	/// A call followed by `?`, such as `cutoff(opacity)?`, which bails out of the calling function when the called one
	/// bails out. `call` is always an [`Expressions::Call`].
	Propagate {
		call: Box<Node<'a>>,
	},
}

#[derive(Clone, Debug)]
pub(super) enum Atoms<'a> {
	Keyword,
	Continue,
	Break,
	/// `return ()`.
	Bail,
	Accessor,
	GroupedExpression(Vec<Atoms<'a>>),
	Member {
		name: &'a str,
	},
	Literal {
		value: &'a str,
	},
	RecordLiteral {
		fields: Vec<AtomRecordField<'a>>,
	},
	FunctionCall {
		name: TypeName<'a>,
		parameters: Vec<Vec<Atoms<'a>>>,
		/// Whether `?` follows the call.
		propagates: bool,
	},
	Operator {
		operator: crate::Operators,
	},
	/// A prefix operator that applies to the operand after it.
	Unary {
		operator: crate::UnaryOperators,
	},
	/// An `if` or `match` used as an operand. It is a whole operand, so precedence treats it like a group.
	Branch(Node<'a>),
	VariableDeclaration {
		name: &'a str,
		r#type: TypeName<'a>,
	},
}

/// The `AtomRecordField` struct preserves a record field until expression lowering builds its syntax node.
#[derive(Clone, Debug)]
pub(super) struct AtomRecordField<'a> {
	pub name: &'a str,
	pub value: Option<Vec<Atoms<'a>>>,
}

#[derive(Debug)]
pub enum ParsingFailReasons {
	/// The parser does not handle this type of syntax.
	NotMine,
	/// The parser started handling a sequence of tokens, but it encountered a syntax error.
	BadSyntax {
		message: String,
	},
	StreamEndedPrematurely,
	/// The syntax nests deeper than the parser accepts, so parsing stopped before it could overflow the stack.
	NestedTooDeeply {
		/// The deepest nesting the parser accepts.
		limit: u32,
	},
}

impl std::fmt::Display for ParsingFailReasons {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			ParsingFailReasons::NotMine => write!(f, "Parser cannot handle this syntax."),
			ParsingFailReasons::BadSyntax { message } => write!(f, "Bad syntax: {}", message),
			ParsingFailReasons::StreamEndedPrematurely => write!(f, "Token stream ended prematurely."),
			ParsingFailReasons::NestedTooDeeply { limit } => write!(
				f,
				"Syntax is nested too deeply. The most likely cause is a generated or malformed program with more than {limit} levels of nested values, blocks, or declarations. Split deep expressions into several `let` statements."
			),
		}
	}
}

impl ParsingFailReasons {
	/// Turns a [`ParsingFailReasons::NotMine`] refusal into a syntax error with `message`, for a token the current
	/// parser requires once it has recognized its syntax. Other errors pass through unchanged.
	pub(super) fn claimed(self, message: impl FnOnce() -> String) -> Self {
		match self {
			Self::NotMine => Self::BadSyntax { message: message() },
			error => error,
		}
	}
}

use super::iterator::Tokens;

/// The result type returned by a syntax parser.
pub(super) type FeatureParserResult<'i, 'a> = Result<(Node<'a>, Tokens<'i, 'a>), ParsingFailReasons>;

/// A function that tries to parse a token sequence.
pub(super) type FeatureParser<'i, 'a> = fn(Tokens<'i, 'a>) -> FeatureParserResult<'i, 'a>;

/// The result of an expression parser: where it stopped reading tokens.
pub(super) type ExpressionParserResult<'i, 'a> = Result<Tokens<'i, 'a>, ParsingFailReasons>;
/// A function that tries to parse expression tokens, appending the atoms it reads to the accumulator.
pub(super) type ExpressionParser<'i, 'a> =
	fn(Tokens<'i, 'a>, &mut Vec<Atoms<'a>>) -> ExpressionParserResult<'i, 'a>;

/// The `BufferMemoryClass` enum selects the memory region that best matches a buffer's shader access pattern.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BufferMemoryClass {
	/// Use constant memory for small values shared by the dispatch or draw.
	#[default]
	Constant,
	/// Use device memory for large data that varies between shader threads.
	Device,
}

impl BufferMemoryClass {
	/// Returns the value's source spelling, as the `memory` descriptor property writes it.
	pub fn token(self) -> &'static str {
		match self {
			Self::Constant => "constant",
			Self::Device => "device",
		}
	}
}
