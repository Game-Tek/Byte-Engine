//! Resolves parsed BESL syntax into a linked semantic tree for compilation.

use std::num::{NonZeroU32, NonZeroUsize};
use std::ops::{Index, IndexMut};

use super::resolution::{DescendantSearch, find_descendant};
use crate::parser::{BufferMemoryClass, Operators, UnaryOperators};

/// Dense arena index of a node in its owning [`Program`] (index via `program[id]`, compare by identity).
///
/// Stored as `index + 1` so [`Option<NodeId>`] uses the zero niche and stays 4 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct NodeId(NonZeroU32);

impl NodeId {
	/// Returns the node's position in its program, a stable key for tables that index nodes densely.
	pub(crate) fn index(self) -> usize {
		(self.0.get() - 1) as usize
	}

	/// Reconstructs a node id from its dense position in its program.
	pub(crate) fn from_index(index: usize) -> Self {
		let raw = u32::try_from(index)
			.ok()
			.and_then(|value| value.checked_add(1))
			.and_then(NonZeroU32::new)
			.expect(
				"A BESL program exceeded u32::MAX - 1 nodes. The most likely cause is runaway code generation. Split the program.",
			);
		Self(raw)
	}
}

/// Interned identifier in a [`Program`] for O(1) equality without string compares; read via [`Program::text`], create via [`Program::intern`].
///
/// Stored as `index + 1` so [`Option<Name>`] uses the zero niche and stays 4 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Name(NonZeroU32);

impl Name {
	/// The name [`Node::get_name`] gives a push constant block, interned first in every program.
	pub(crate) const PUSH_CONSTANT: Name = Name(NonZeroU32::MIN);

	/// Returns the name's dense 0-based index in its [`Names`] table hierarchy.
	fn index(self) -> u32 {
		self.0.get() - 1
	}

	/// Constructs a name from its dense 0-based index in its [`Names`] table hierarchy.
	fn from_index(index: u32) -> Self {
		let raw = index
			.checked_add(1)
			.and_then(NonZeroU32::new)
			.expect("A program holds fewer than 2^32 - 1 distinct names.");
		Self(raw)
	}
}

/// String-arena identifier interner layered over the shared built-ins table so programs don't duplicate built-in names.
#[derive(Clone)]
struct Names<'b> {
	/// Every text this table holds, one after another.
	arena: String,
	/// The byte range of each name's text in `arena`, indexed by the name's id minus `first`.
	spans: Vec<(u32, u32)>,
	/// The names this table holds, hashed and compared through `arena`.
	ids: hashbrown::HashTable<Name>,
	/// The table below this one, which answers for every name id under `first`.
	base: Option<&'b Names<'b>>,
	/// The id of this table's first name: the number of names its base holds.
	first: u32,
}

/// Hashes a name's text, the same way for lookups and for the texts already in a table.
fn hash_text(text: &str) -> u64 {
	use std::hash::BuildHasher;
	rustc_hash::FxBuildHasher.hash_one(text)
}

impl<'b> Names<'b> {
	/// Creates the bottom table, which holds the names other code relies on finding at fixed ids.
	fn new() -> Self {
		let mut names = Self::layered_over(None);
		let push_constant = names.intern("push_constant");
		debug_assert_eq!(push_constant, Name::PUSH_CONSTANT);
		names
	}

	/// Creates an empty table whose names follow the names of `base`.
	fn layered_over(base: Option<&'b Names<'b>>) -> Self {
		Self {
			arena: String::new(),
			spans: Vec::new(),
			ids: hashbrown::HashTable::new(),
			first: base.map_or(0, Names::len),
			base,
		}
	}

	/// Returns how many names this table and the tables below it hold.
	fn len(&self) -> u32 {
		self.first + u32::try_from(self.spans.len()).expect("A program holds fewer than 2^32 distinct names.")
	}

	/// Returns the text of `name`, which this table or one below it issued.
	fn text(&self, name: Name) -> &str {
		match name.index().checked_sub(self.first) {
			Some(own) => {
				let (start, end) = self.spans[own as usize];
				&self.arena[start as usize..end as usize]
			}
			None => self
				.base
				.expect("A name under a table's first id comes from its base.")
				.text(name),
		}
	}

	/// Returns the name whose text is `text`, or `None` when neither this table nor one below it holds it.
	fn find(&self, text: &str) -> Option<Name> {
		self.find_hashed(text, hash_text(text))
	}

	/// Looks `text` up by its precomputed `hash`, so a lookup through every layer hashes the text once.
	fn find_hashed(&self, text: &str, hash: u64) -> Option<Name> {
		if let Some(name) = self.base.and_then(|base| base.find_hashed(text, hash)) {
			return Some(name);
		}
		self.ids.find(hash, |name| self.text(*name) == text).copied()
	}

	/// Returns the name of `text`, storing the text the first time the program meets it.
	fn intern(&mut self, text: &str) -> Name {
		let hash = hash_text(text);
		if let Some(name) = self.find_hashed(text, hash) {
			return name;
		}
		let name = Name::from_index(self.len());
		let start = u32::try_from(self.arena.len()).expect("A program's names hold fewer than 2^32 bytes of text.");
		self.arena.push_str(text);
		let end = u32::try_from(self.arena.len()).expect("A program's names hold fewer than 2^32 bytes of text.");
		self.spans.push((start, end));
		// The table rehashes stored names when it grows, reading their text from the arena.
		let (arena, spans, first) = (&self.arena, &self.spans, self.first);
		self.ids.insert_unique(hash, name, |stored| {
			let (start, end) = spans[(stored.index() - first) as usize];
			hash_text(&arena[start as usize..end as usize])
		});
		name
	}
}

/// Reusable built-in types/intrinsics and name index; build once per owner and lend to [`Program::new`] to avoid rebuilding ~1k nodes per shader.
pub struct Builtins {
	program: Program<'static>,
	/// The built-ins named by each name, in root order, indexed by the name's id.
	by_name: Vec<Vec<NodeId>>,
}

impl Builtins {
	/// Builds the built-in types and intrinsics and indexes them by name. Next, pass it to [`Program::new`].
	pub fn new() -> Self {
		let program = Program::build_builtins();
		let mut by_name = vec![Vec::new(); program.names.len() as usize];
		for id in program.builtins() {
			if let Some(name) = program[id].get_name() {
				by_name[name.index() as usize].push(*id);
			}
		}
		#[cfg(debug_assertions)]
		assert_builtins_hide_no_declarations(&program, &by_name);
		Self { program, by_name }
	}
}

impl Default for Builtins {
	fn default() -> Self {
		Self::new()
	}
}

/// Debug check that no built-in exposes nested declarations missed by `builtins_by_name`, so root lookups can skip non-matching built-ins.
#[cfg(debug_assertions)]
fn assert_builtins_hide_no_declarations(program: &Program, builtins_by_name: &[Vec<NodeId>]) {
	use super::resolution::{DescendantSearch, find_descendant};

	let hidden: std::collections::BTreeSet<Name> = program
		.base_nodes
		.iter()
		.chain(&program.nodes)
		.filter_map(Node::get_name)
		.filter(|name| builtins_by_name[name.index() as usize].is_empty())
		.collect();
	for id in program.builtins() {
		let node = program[id].node();
		let declares_calls = match node {
			Nodes::Scope { .. } | Nodes::PushConstant { .. } => true,
			Nodes::Struct { fields, .. } => fields
				.iter()
				.any(|field| !matches!(program[field].node(), Nodes::Member { .. })),
			_ => false,
		};
		assert!(
			!declares_calls,
			"Built-in `{:?}` holds declarations a call could target.",
			program.name(*id)
		);
		for name in &hidden {
			assert!(
				find_descendant(program, id, *name, DescendantSearch::NonIntrinsic).is_none(),
				"Built-in `{:?}` lets a lookup reach `{}`, which the built-in index can't answer for.",
				program.name(*id),
				program.text(*name)
			);
		}
	}
}

/// FxHash map keyed by dense [`NodeId`]s (avoids SipHash overhead for trusted internal IDs).
pub type NodeMap<V> = std::collections::HashMap<NodeId, V, rustc_hash::FxBuildHasher>;

/// Dense bitset of visited [`NodeId`]s for hash-free graph walks; create via [`NodeSet::for_program`] (grows on demand).
#[derive(Clone, Debug, Default)]
pub struct NodeSet {
	words: Vec<u64>,
}

impl NodeSet {
	/// Creates an empty set with room for every node `program` holds now.
	pub fn for_program(program: &Program) -> Self {
		Self {
			words: vec![0; program.node_count().div_ceil(64)],
		}
	}

	/// Adds `node`, and returns whether it was absent, as [`std::collections::HashSet::insert`] does.
	pub fn insert(&mut self, node: NodeId) -> bool {
		let (word, bit) = (node.index() / 64, 1u64 << (node.index() % 64));
		if word >= self.words.len() {
			self.words.resize(word + 1, 0);
		}
		let absent = self.words[word] & bit == 0;
		self.words[word] |= bit;
		absent
	}

	/// Removes `node`, and returns whether it was present.
	pub fn remove(&mut self, node: NodeId) -> bool {
		let (word, bit) = (node.index() / 64, 1u64 << (node.index() % 64));
		let Some(word) = self.words.get_mut(word) else {
			return false;
		};
		let present = *word & bit != 0;
		*word &= !bit;
		present
	}

	/// Returns whether the set holds no node.
	pub fn is_empty(&self) -> bool {
		self.words.iter().all(|word| *word == 0)
	}

	/// Returns whether `node` is in the set.
	pub fn contains(&self, node: NodeId) -> bool {
		self.words
			.get(node.index() / 64)
			.is_some_and(|word| word & (1u64 << (node.index() % 64)) != 0)
	}
}

/// Arena-owned linked BESL program borrowing shared [`Builtins`]; create via [`Program::new`] and pass to [`crate::compile_to_besl`].
#[derive(Clone)]
pub struct Program<'b> {
	/// Read-only built-in nodes borrowed from [`Builtins`], occupying indices `0..base_nodes.len()`.
	base_nodes: &'b [Node],
	/// Program-owned nodes starting at `base_nodes.len()`: `root` first, then declarations and expressions added to this program.
	nodes: Vec<Node>,
	root: NodeId,
	/// The identifiers the program's nodes name, each stored once.
	names: Names<'b>,
	/// Prefix length of root children that are built-ins, preventing built-in lookups from matching user declarations.
	builtins: usize,
	/// Shared built-ins index (`None` only while constructing [`Builtins`]).
	shared: Option<&'b Builtins>,
}

impl<'b> Program<'b> {
	/// Returns the scope that holds the built-ins and, once linked, the program's declarations.
	pub fn root(&self) -> NodeId {
		self.root
	}

	/// Returns the built-in types and intrinsics that [`Program::new`] placed at the front of the root scope.
	pub(crate) fn builtins(&self) -> &[NodeId] {
		match self[self.root].node() {
			Nodes::Scope { children, .. } => &children[..self.builtins.min(children.len())],
			_ => &[],
		}
	}

	/// Returns the declarations of the root scope after the built-ins: the program's own, and the ones it imported.
	pub(crate) fn root_declarations(&self) -> &[NodeId] {
		match self[self.root].node() {
			Nodes::Scope { children, .. } => &children[self.builtins.min(children.len())..],
			_ => &[],
		}
	}

	/// Returns built-ins named `name` in root overload order via the shared index instead of scanning ~1k built-ins.
	pub(crate) fn builtins_named(&self, name: Name) -> &'b [NodeId] {
		let Some(shared) = self.shared else {
			return &[];
		};
		let named = shared.by_name.get(name.index() as usize).map_or(&[][..], Vec::as_slice);
		debug_assert!(
			named
				.iter()
				.all(|id| self.builtins().contains(id) && self[*id].get_name() == Some(name)),
			"The built-ins of this program don't match the shared built-in index."
		);
		named
	}

	/// Returns the name whose text is `text`, interning it if the program doesn't hold it yet.
	pub fn intern(&mut self, text: &str) -> Name {
		self.names.intern(text)
	}

	/// Returns the name whose text is `text`, or `None` when no node of the program can be named `text`.
	pub fn find_name(&self, text: &str) -> Option<Name> {
		self.names.find(text)
	}

	/// Returns the text of `name`.
	pub fn text(&self, name: Name) -> &str {
		self.names.text(name)
	}

	/// Returns total node count, matching dense [`NodeId`] indices.
	pub(crate) fn node_count(&self) -> usize {
		self.base_nodes.len() + self.nodes.len()
	}

	/// Moves `node` into the arena and returns its id (attach via [`Node::add_child`] to make reachable).
	pub fn add(&mut self, mut node: Node) -> NodeId {
		// Lower single-member fixed-array buffers to flat arrays so backends handle one shape (keep wrapper for descriptor arrays).
		if let Nodes::Binding(binding) = &mut node.node
			&& binding.count.is_none()
		{
			let lowered = self.lowered_single_array(std::mem::replace(&mut binding.r#type, BindingTypes::AccelerationStructure));
			binding.r#type = lowered;
		}
		let id = NodeId::from_index(self.node_count());
		self.nodes.push(node);
		id
	}

	/// Adds `node` to the root scope and returns its id, for declarations a host provides before compiling.
	pub fn add_to_root(&mut self, node: Node) -> NodeId {
		let id = self.add(node);
		let root = self.root;
		self[root].add_child(id);
		id
	}

	/// Returns the name of node `id`, if it has one.
	pub fn name(&self, id: NodeId) -> Option<&str> {
		self[id].get_name().map(|name| self.text(name))
	}

	/// Returns the direct child of `parent` named `child_name` (searches declarations on containers, else [`Nodes::children`]).
	pub fn get_child(&self, parent: NodeId, child_name: &str) -> Option<NodeId> {
		// A name no node carries names no child, so the search compares interned names only.
		let child_name = self.find_name(child_name)?;
		let node = &self[parent];
		let declarations: &[NodeId] = match node.node() {
			Nodes::Scope { children, .. }
			| Nodes::Struct { fields: children, .. }
			| Nodes::Intrinsic { elements: children, .. } => children,
			_ => &[],
		};
		declarations
			.iter()
			.chain(node.node().children())
			.find(|child| self[*child].get_name() == Some(child_name))
			.copied()
	}

	/// Recursively searches under `parent` for a node named `child_name`.
	pub fn get_descendant(&self, parent: NodeId, child_name: &str) -> Option<NodeId> {
		find_descendant(self, &parent, self.find_name(child_name)?, DescendantSearch::Any)
	}

	/// Returns the `main` entry-point function by walking scopes only (ignoring struct fields and locals).
	pub fn get_main(&self) -> Option<NodeId> {
		self.find_main(self.root, self.find_name("main")?)
	}

	/// Finds the function named `main` under `id`. See [`Program::get_main`].
	fn find_main(&self, id: NodeId, main: Name) -> Option<NodeId> {
		match self[id].node() {
			Nodes::Function(function) if function.name == main => Some(id),
			Nodes::Scope { children, .. } => children.iter().find_map(|child| self.find_main(*child, main)),
			_ => None,
		}
	}

	/// Returns `function` and all transitively called functions in first-call order (skipping intrinsic/macro bodies).
	pub(crate) fn reachable_functions(&self, function: NodeId) -> Vec<NodeId> {
		let mut seen = NodeSet::for_program(self);
		let mut functions = Vec::new();
		let mut stack = Vec::new();
		if seen.insert(function) {
			functions.push(function);
			stack.push(function);
		}

		// Iterative traversal keeps deep expression or constant chains from overflowing the call stack.
		while let Some(node) = stack.pop() {
			match self[node].node() {
				Nodes::Expression(Expressions::FunctionCall { function, parameters }) => {
					// Push parameters in reverse so the callee and earlier arguments run in source order.
					stack.extend(parameters.iter().rev().copied());
					if matches!(self[function].node(), Nodes::Function(_)) && seen.insert(*function) {
						functions.push(*function);
						stack.push(*function);
					}
				}
				// Intrinsic bodies and macro bodies are expanded by each backend, so calls inside them are not followed.
				Nodes::Expression(Expressions::IntrinsicCall(call)) => {
					stack.extend(call.arguments.iter().rev().copied());
				}
				Nodes::Expression(Expressions::Macro { .. }) => {}
				Nodes::Expression(Expressions::Member { source, .. }) => {
					if let Nodes::Const { value, .. } = self[source].node()
						&& seen.insert(*source)
					{
						stack.push(*value);
					}
				}
				other => {
					let start = stack.len();
					stack.extend(other.children().copied());
					stack[start..].reverse();
				}
			}
		}

		functions
	}

	/// Lowers a buffer whose only member is a fixed array into [`BindingTypes::BufferArray`].
	fn lowered_single_array(&self, r#type: BindingTypes) -> BindingTypes {
		if let BindingTypes::Buffer { members } = &r#type
			&& let [member] = members.as_slice()
			&& let Nodes::Member {
				name,
				r#type: element,
				count: Some(count),
			} = self[member].node()
		{
			return BindingTypes::BufferArray {
				element: *element,
				fixed: Some(FixedArray {
					count: *count,
					alias: self.text(*name).to_string(),
				}),
			};
		}
		r#type
	}
}

impl Index<NodeId> for Program<'_> {
	type Output = Node;

	fn index(&self, id: NodeId) -> &Node {
		let index = id.index();
		match index.checked_sub(self.base_nodes.len()) {
			Some(own) => &self.nodes[own],
			None => &self.base_nodes[index],
		}
	}
}

impl IndexMut<NodeId> for Program<'_> {
	fn index_mut(&mut self, id: NodeId) -> &mut Node {
		let own = id.index().checked_sub(self.base_nodes.len()).expect(
			"Built-in nodes are shared and immutable. The most likely cause is mutating a built-in type or intrinsic instead of a program declaration.",
		);
		&mut self.nodes[own]
	}
}

impl Index<&NodeId> for Program<'_> {
	type Output = Node;

	fn index(&self, id: &NodeId) -> &Node {
		&self[*id]
	}
}

impl IndexMut<&NodeId> for Program<'_> {
	fn index_mut(&mut self, id: &NodeId) -> &mut Node {
		&mut self[*id]
	}
}

impl std::fmt::Debug for Program<'_> {
	/// Prints root declarations excluding shared built-ins.
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_list()
			.entries(self.root_declarations().iter().map(|id| (self.name(*id), self[id].node())))
			.finish()
	}
}

#[derive(Clone)]
pub struct Node {
	pub(super) node: Nodes,
}

impl<'b> Program<'b> {
	/// Creates a program seeded with `builtins`, ready for host declarations and [`crate::compile_to_besl`].
	pub fn new(builtins: &'b Builtins) -> Program<'b> {
		let prototype = &builtins.program;
		// Built-in nodes occupy `0..base_len` and are never mutated, so the program borrows them directly and clones only `root`.
		let base_len = prototype.root.index();
		debug_assert_eq!(base_len + 1, prototype.nodes.len());
		let mut nodes = Vec::with_capacity(256);
		nodes.push(prototype.nodes[base_len].clone());
		Program {
			base_nodes: &prototype.nodes[..base_len],
			nodes,
			root: prototype.root,
			// The program's own names go in a table over the built-ins' one, so the built-ins' names cost nothing here.
			names: Names::layered_over(Some(&prototype.names)),
			builtins: prototype.builtins,
			shared: Some(builtins),
		}
	}
}

impl Program<'static> {
	/// Builds the built-in types and intrinsics, which [`Builtins::new`] indexes and [`Program::new`] copies.
	// Keep the built-in registry contiguous so overload ordering and shared type handles remain auditable together.
	#[allow(clippy::too_many_lines)]
	fn build_builtins() -> Self {
		let mut owned = Program {
			base_nodes: &[],
			nodes: Vec::with_capacity(2048),
			root: NodeId::from_index(0),
			names: Names::new(),
			builtins: 0,
			shared: None,
		};
		let program = &mut owned;
		let mut types = BuiltinTypes(Vec::with_capacity(32));
		for name in ["void", "bool", "u8", "u16", "u32", "i32", "f16", "f32"] {
			types.declare(program, name, Vec::new());
		}
		// Vectors and matrices, as the type name, the component type, and the component count.
		for (name, component, count) in [
			("vec2u16", "u16", 2),
			("vec4u16", "u16", 4),
			("vec2u", "u32", 2),
			("vec2i", "i32", 2),
			("vec2f16", "f16", 2),
			("vec2f", "f32", 2),
			("vec3f16", "f16", 3),
			("vec3f", "f32", 3),
			("vec3u", "u32", 3),
			("vec4u", "u32", 4),
			("vec4f16", "f16", 4),
			("vec4f", "f32", 4),
			("mat4f", "vec4f", 4),
			("mat4x3f", "vec3f", 4),
		] {
			let component = types.get(component);
			let fields = ["x", "y", "z", "w"][..count]
				.iter()
				.map(|axis| {
					let axis = program.intern(axis);
					program.add(Node::member(axis, component))
				})
				.collect();
			types.declare(program, name, fields);
		}
		for name in [
			"Texture2D",
			"Texture3D",
			"TextureCube",
			"TextureCubeArray",
			"ArrayTexture2D",
			UNSIGNED_TEXTURE_2D,
			UNSIGNED_TEXTURE_3D,
			STORAGE_IMAGE_3D,
			FLOAT_INPUT_ATTACHMENT,
			UNSIGNED_INPUT_ATTACHMENT,
			"atomicu32",
			"atomici32",
			"AccelerationStructure",
		] {
			types.declare(program, name, Vec::new());
		}
		// Plain struct so shaders can read/construct `Hit` in `HIT_MEMBERS` order.
		let hit_members = crate::HIT_MEMBERS
			.iter()
			.map(|(name, r#type)| {
				let r#type = types.get(r#type);
				let name = program.intern(name);
				program.add(Node::member(name, r#type))
			})
			.collect();
		types.declare(program, crate::HIT_STRUCT, hit_members);

		let mut builtins: Vec<NodeId> = types.0.iter().map(|(_, id)| *id).collect();
		// Implicit raster builtins use placeholder locations mapped to native builtins by backends/VM, never stage attributes.
		for (name, r#type, location) in [
			(crate::PIXEL_BUILTIN, "vec2u", u8::MAX - 3),
			(crate::PRIMITIVE_INDEX_BUILTIN, "u32", u8::MAX - 2),
			(crate::VERTEX_INDEX_BUILTIN, "u32", u8::MAX - 1),
			(crate::INSTANCE_INDEX_BUILTIN, "u32", u8::MAX),
		] {
			let name = program.intern(name);
			builtins.push(program.add(Node::input(name, types.get(r#type), location)));
		}
		for signature in INTRINSICS {
			builtins.push(types.intrinsic(program, signature, &[]));
		}

		// Generic intrinsic families (`T` = operand, `R` = result); order matters because call resolution picks first match.
		let same = |types: &[&'static str]| types.iter().map(|r#type| (*r#type, *r#type)).collect::<Vec<_>>();
		// Vector reductions return the vector's scalar component type.
		let reduced =
			|types: [&'static str; 6]| types.map(|r#type| (r#type, if r#type.ends_with("16") { "f16" } else { "f32" }));
		let float_vectors = ["vec4f", "vec3f", "vec2f", "vec2f16", "vec3f16", "vec4f16"];
		// Scalars first so untyped literal calls resolve to scalar overloads.
		let float_types = same(&["f32", "f16", "vec2f", "vec3f", "vec4f", "vec2f16", "vec3f16", "vec4f16"]);
		// The ordering intrinsics also accept integers, for index and texel arithmetic.
		let mut ordered_types = float_types.clone();
		ordered_types.extend(same(&["i32", "u32", "vec2i", "vec2u", "vec3u", "vec4u"]));
		let mut families = vec![
			(
				"dot(left: T, right: T) -> R",
				reduced(["vec2f", "vec4f", "vec3f", "vec2f16", "vec3f16", "vec4f16"]).to_vec(),
			),
			("length(value: T) -> R", reduced(float_vectors).to_vec()),
			("normalize(value: T) -> T", same(&float_vectors)),
			("max(left: T, right: T) -> T", ordered_types.clone()),
			("min(left: T, right: T) -> T", ordered_types.clone()),
			("clamp(value: T, minimum: T, maximum: T) -> T", ordered_types),
			("pow(value: T, exponent: T) -> T", float_types.clone()),
			("step(edge: T, value: T) -> T", float_types.clone()),
			("smoothstep(edge0: T, edge1: T, value: T) -> T", float_types.clone()),
			("fma(multiplicand: T, multiplier: T, addend: T) -> T", float_types.clone()),
		];
		families.extend(UNARY_FLOAT_INTRINSICS.map(|signature| (signature, float_types.clone())));
		families.extend([
			(
				"distance(left: T, right: T) -> R",
				reduced(["vec2f", "vec3f", "vec4f", "vec2f16", "vec3f16", "vec4f16"]).to_vec(),
			),
			("reflect(incident: T, normal: T) -> T", same(&["vec2f", "vec3f", "vec4f"])),
		]);
		families.extend(
			[
				"is_nan(value: T) -> bool",
				"is_infinite(value: T) -> bool",
				"is_finite(value: T) -> bool",
				"is_normal(value: T) -> bool",
			]
			.map(|signature| (signature, same(&["f16", "f32"]))),
		);
		// `mix` blends two same-typed values by one scalar factor.
		families.push((
			"mix(left: T, right: T, factor: f32) -> T",
			same(&["f32", "vec2f", "vec3f", "vec4f"]),
		));
		// Conversions take one `value` of the source type and return the target type.
		families.extend([
			("f16(value: T) -> f16", same(&["f32", "f16", "u32", "i32"])),
			("u16(value: T) -> u16", same(&["u32"])),
			("u8(value: T) -> u8", same(&["u32"])),
			("f32(value: T) -> f32", same(&["f16", "u32", "i32"])),
			("vec2f16(value: T) -> vec2f16", same(&["vec2f", "vec2f16"])),
			("vec3f16(value: T) -> vec3f16", same(&["vec3f", "vec3f16"])),
			("vec4f16(value: T) -> vec4f16", same(&["vec4f", "vec4f16"])),
			("vec2f(value: T) -> vec2f", same(&["vec2f16"])),
			("vec3f(value: T) -> vec3f", same(&["vec3f16"])),
			("vec4f(value: T) -> vec4f", same(&["vec4f16"])),
			("u32(value: T) -> u32", same(&["u32", "u8", "u16", "i32", "f16", "f32"])),
		]);
		for (signature, overloads) in families {
			for (operand, result) in overloads {
				builtins.push(types.intrinsic(program, signature, &[("T", operand), ("R", result)]));
			}
		}
		for signature in INVOCATION_INTRINSICS {
			builtins.push(types.intrinsic(program, signature, &[]));
		}
		// Relaxed 32-bit scalar atomics (`A` = atomic type, `T` = scalar type).
		for (atomic, scalar) in [("atomicu32", "u32"), ("atomici32", "i32")] {
			for signature in ATOMIC_INTRINSICS {
				builtins.push(types.intrinsic(program, signature, &[("A", atomic), ("T", scalar)]));
			}
		}

		let builtin_count = builtins.len();
		let root_name = program.intern("root");
		let root = program.add(Node::new(Nodes::Scope {
			name: root_name,
			children: builtins,
		}));
		owned.root = root;
		owned.builtins = builtin_count;
		owned
	}
}

/// Registry of declared built-in types used while populating intrinsic tables.
struct BuiltinTypes(Vec<(&'static str, NodeId)>);

impl BuiltinTypes {
	/// Declares the built-in struct `name` with `fields`, which is empty for a primitive or resource type.
	fn declare(&mut self, program: &mut Program, name: &'static str, fields: Vec<NodeId>) {
		let interned = program.intern(name);
		self.0.push((name, program.add(Node::r#struct(interned, fields))));
	}

	fn get(&self, name: &str) -> NodeId {
		self.0
			.iter()
			.find(|(declared, _)| *declared == name)
			.map(|(_, id)| *id)
			.unwrap_or_else(|| panic!("Built-in type `{name}` isn't declared. The most likely cause is an intrinsic table entry that names a type declared after it, or a misspelled type. Declare the type first."))
	}

	/// Parses `name(param: type, ...) -> type`, applying `substitutions`, and adds the intrinsic node.
	fn intrinsic(&self, program: &mut Program, signature: &str, substitutions: &[(&str, &str)]) -> NodeId {
		let r#type = |name: &str| {
			let name = substitutions
				.iter()
				.find(|(key, _)| *key == name)
				.map_or(name, |(_, r#type)| r#type);
			self.get(name)
		};
		let malformed =
			|| format!("Intrinsic signature `{signature}` is malformed. Write it as `name(parameter: type, ...) -> type`.");
		let (name, rest) = signature.split_once('(').unwrap_or_else(|| panic!("{}", malformed()));
		let (parameters, result) = rest.split_once(") -> ").unwrap_or_else(|| panic!("{}", malformed()));
		let parameters = parameters
			.split(", ")
			.filter(|parameter| !parameter.is_empty())
			.map(|parameter| {
				let (name, type_name) = parameter.split_once(": ").unwrap_or_else(|| panic!("{}", malformed()));
				(name, r#type(type_name))
			})
			.collect();
		builtin_intrinsic(program, name, parameters, r#type(result))
	}
}

/// The built-in intrinsics with one signature each, in overload order, as [`BuiltinTypes::intrinsic`] reads them.
const INTRINSICS: [&str; 59] = [
	"sample(texture_sampler: Texture2D, uv: vec2f) -> vec4f",
	"sample(texture_sampler: ArrayTexture2D, uv: vec2f, layer: u32) -> vec4f",
	"texture_lod(texture: Texture2D, uv: vec2f) -> vec4f",
	"texture_lod(texture: Texture2D, uv: vec2f, lod: f32) -> vec4f",
	"texture_lod(texture: Texture3D, uv: vec3f) -> vec4f",
	"texture_lod(texture: TextureCube, direction: vec3f, lod: f32) -> vec4f",
	// Integer texture overloads follow float overloads so untyped resources match float first while typed descriptors pick uint.
	"texture_lod(texture: Texture2D<uint>, uv: vec2f, lod: f32) -> vec4u",
	"texture_lod(texture: Texture3D<uint>, uv: vec3f) -> vec4u",
	"texture_cube_array_lod(texture: TextureCubeArray, direction: vec3f, cube: u32, lod: f32) -> vec4f",
	"downsample_min(texture: Texture2D, uv: vec2f, lod: f32) -> f32",
	"downsample_max(texture: Texture2D, uv: vec2f, lod: f32) -> f32",
	"downsample_max(texture: ArrayTexture2D, uv: vec2f, layer: u32, lod: f32) -> f32",
	// `gather` returns channel 0 of the 4 mip-0 texels around UV: (x,y)=second row L->R, (z,w)=first row R->L.
	"gather(texture: Texture2D, uv: vec2f) -> vec4f",
	"gather(texture: ArrayTexture2D, uv: vec2f, layer: u32) -> vec4f",
	"gather(texture: Texture2D<uint>, uv: vec2f) -> vec4u",
	"fetch(texture: Texture2D, coord: vec2u) -> vec4f",
	"fetch(texture: ArrayTexture2D, coord: vec2u, layer: u32) -> vec4f",
	"fetch(texture: Texture2D<uint>, coord: vec2u) -> vec4u",
	"cross(left: vec3f, right: vec3f) -> vec3f",
	"find_lsb(value: u32) -> u32",
	"bit_count(value: u32) -> u32",
	"float_bits_to_uint(value: f32) -> u32",
	"uint_bits_to_float(value: u32) -> f32",
	"atan2(y: f32, x: f32) -> f32",
	"sincos(value: f32) -> vec2f",
	"round_to_i32(value: vec2f) -> vec2i",
	"subgroup_ballot(predicate: bool) -> vec4u",
	"subgroup_ballot_any(mask: vec4u) -> bool",
	"subgroup_ballot_find_lsb(mask: vec4u) -> u32",
	"subgroup_ballot_count(mask: vec4u) -> u32",
	"subgroup_ballot_and_not(mask: vec4u, removed: vec4u) -> vec4u",
	"subgroup_exclusive_count(predicate: bool) -> u32",
	"subgroup_broadcast_u32(value: u32, source_lane: u32) -> u32",
	"subgroup_broadcast_f32(value: f32, source_lane: u32) -> f32",
	"subgroup_shuffle_xor_f32(value: f32, mask: u32) -> f32",
	"workgroup_barrier() -> void",
	"set_task_mesh_output_count(count: u32) -> void",
	"thread_id() -> vec2u",
	"set_mesh_output_counts(vertex_count: u32, primitive_count: u32) -> void",
	"set_mesh_vertex_position(vertex_index: u32, position: vec4f) -> void",
	"set_mesh_triangle(primitive_index: u32, triangle: vec3u) -> void",
	"set_mesh_primitive_render_target_array_index(primitive_index: u32, array_index: u32) -> void",
	"image_load(image: Texture2D, coord: vec2u) -> vec4f",
	"image_load_u32(image: Texture2D, coord: vec2u) -> u32",
	"texture_size(texture: Texture2D) -> vec2u",
	"texture_size(texture: ArrayTexture2D) -> vec2u",
	"image_size(image: Texture2D) -> vec2u",
	"guard_image_bounds(image: Texture2D, coord: vec2u) -> void",
	"write(image: Texture2D, coord: vec2u, value: vec4f) -> void",
	// Tile-output `write` follows storage-image `write` so untyped resources match storage images first.
	"write(output: vec4f, pixel: vec2u, value: vec4f) -> void",
	"output_extent() -> vec2u",
	// Fragment pixel-local input attachment loads (typed descriptors select exact overload).
	"load(attachment: InputAttachment<float>) -> vec4f",
	"load(attachment: InputAttachment<uint>) -> vec4u",
	// Writes one unsigned texel of an `r32ui` storage image, the counterpart of `image_load_u32`.
	"write_u32(image: Texture2D, coord: vec2u, value: u32) -> void",
	"image_atomic_or(image: Texture2D, coord: vec2u, value: u32) -> u32",
	"image_atomic_max(image: Texture2D, coord: vec2u, value: u32) -> u32",
	// 3D storage images follow every 2D overload, so untyped resources keep matching the 2D ones first.
	"image_load(image: StorageImage3D, coord: vec3u) -> vec4f",
	"image_size(image: StorageImage3D) -> vec3u",
	"write(image: StorageImage3D, coord: vec3u, value: vec4f) -> void",
];

/// The component-wise float intrinsics that take one value and return its type, declared for every float type.
const UNARY_FLOAT_INTRINSICS: [&str; 19] = [
	"abs(value: T) -> T",
	"sign(value: T) -> T",
	"sqrt(value: T) -> T",
	"inversesqrt(value: T) -> T",
	"exp(value: T) -> T",
	"exp2(value: T) -> T",
	"log2(value: T) -> T",
	"sin(value: T) -> T",
	"cos(value: T) -> T",
	"tan(value: T) -> T",
	"asin(value: T) -> T",
	"radians(value: T) -> T",
	"floor(value: T) -> T",
	"ceil(value: T) -> T",
	"round(value: T) -> T",
	"fract(value: T) -> T",
	"fwidth(value: T) -> T",
	"dfdx(value: T) -> T",
	"dfdy(value: T) -> T",
];

/// Invocation and ray-query intrinsics (`invoke` is instantiated per program because its payload type varies).
const INVOCATION_INTRINSICS: [&str; 16] = [
	"thread_idx() -> u32",
	"subgroup_lane_index() -> u32",
	"threadgroup_position() -> u32",
	"thread_position() -> u32",
	"thread_layer() -> u32",
	"intersect(scene: AccelerationStructure, mask: u32, origin: vec3f, direction: vec3f, t_min: f32, t_max: f32) -> Hit",
	"trace_occlusion(scene: AccelerationStructure, mask: u32, origin: vec3f, direction: vec3f, t_min: f32, t_max: f32) -> bool",
	"launch_index() -> vec3u",
	"launch_size() -> vec3u",
	"hit_distance() -> f32",
	"hit_custom_index() -> u32",
	"hit_geometry_index() -> u32",
	"hit_primitive_index() -> u32",
	"hit_barycentrics() -> vec2f",
	"ray_origin() -> vec3f",
	"ray_direction() -> vec3f",
];

/// The buffer and workgroup atomics, where `A` is an atomic type and `T` its scalar type.
const ATOMIC_INTRINSICS: [&str; 11] = [
	"atomic_load(value: A) -> T",
	"atomic_store(value: A, stored: T) -> void",
	"atomic_exchange(value: A, stored: T) -> T",
	"atomic_compare_exchange(value: A, expected: T, desired: T) -> T",
	"atomic_add(value: A, increment: T) -> T",
	"atomic_sub(value: A, decrement: T) -> T",
	"atomic_min(value: A, candidate: T) -> T",
	"atomic_max(value: A, candidate: T) -> T",
	"atomic_and(value: A, mask: T) -> T",
	"atomic_or(value: A, mask: T) -> T",
	"atomic_xor(value: A, mask: T) -> T",
];

impl Node {
	/// Creates a `use` importing `target` as `name`, or wildcard-importing module `target` when `None`.
	pub fn r#use(name: Option<Name>, target: &NodeId) -> Node {
		Node {
			node: Nodes::Use { name, target: *target },
		}
	}

	/// Creates a scope that groups child nodes.
	pub fn scope(name: Name) -> Node {
		Node {
			node: Nodes::Scope {
				name,
				children: Vec::with_capacity(16),
			},
		}
	}

	/// Creates a named struct definition from its fields.
	pub fn r#struct(name: Name, fields: Vec<NodeId>) -> Node {
		Node {
			node: Nodes::Struct {
				name,
				template: None,
				fields,
			},
		}
	}

	pub fn member(name: Name, r#type: NodeId) -> Node {
		Node {
			node: Nodes::Member {
				name,
				r#type,
				count: None,
			},
		}
	}

	pub fn array(name: Name, r#type: NodeId, size: usize) -> Node {
		Node {
			node: Nodes::Member {
				name,
				r#type,
				count: Some(NonZeroUsize::new(size).expect("Invalid size")),
			},
		}
	}

	pub fn function(name: Name, params: Vec<NodeId>, return_type: NodeId, statements: Vec<NodeId>) -> Node {
		Node {
			node: Nodes::Function(Box::new(FunctionNode {
				name,
				params,
				return_type,
				statements,
				bails: false,
			})),
		}
	}

	/// Builds a two-way branch on a `bool`. Pass `None` as `else_branch` for a branch without an `else`.
	pub fn conditional(condition: NodeId, statements: Vec<NodeId>, else_branch: Option<ElseBranch>) -> Node {
		Node {
			node: Nodes::Conditional(Box::new(ConditionalNode {
				condition,
				statements,
				else_branch,
			})),
		}
	}

	/// Builds a `when` over an integer `scrutinee` with distinct `arms` labels and `default`; prefer [`crate::compile_to_besl`] to validate.
	pub fn when(scrutinee: NodeId, r#type: NodeId, arms: Vec<WhenArm>, default: Vec<NodeId>) -> Node {
		Node {
			node: Nodes::When(Box::new(WhenNode {
				scrutinee,
				r#type,
				arms,
				default,
			})),
		}
	}

	pub fn for_loop(initializer: NodeId, condition: NodeId, update: NodeId, statements: Vec<NodeId>) -> Node {
		Node {
			node: Nodes::ForLoop {
				initializer,
				condition,
				update,
				statements,
			},
		}
	}

	pub fn expression(expression: Expressions) -> Node {
		Node {
			node: Nodes::Expression(expression),
		}
	}

	pub fn r#macro(name: &str, body: NodeId) -> Node {
		Node {
			node: Nodes::Expression(Expressions::Macro {
				name: name.to_string(),
				body,
			}),
		}
	}

	/// Builds a device-backed binding. Use [`Self::binding_in_memory`] for dispatch-shared constant data.
	pub fn binding(name: Name, r#type: BindingTypes, slot: u32, read: bool, write: bool) -> Node {
		Self::binding_in_memory(name, r#type, slot, read, write, BufferMemoryClass::Device, None)
	}

	/// Builds a binding with explicit `memory_class` and optional array `count` (see [`Self::binding_array`]).
	pub fn binding_in_memory(
		name: Name,
		r#type: BindingTypes,
		slot: u32,
		read: bool,
		write: bool,
		memory_class: BufferMemoryClass,
		count: Option<NonZeroU32>,
	) -> Node {
		// `Program::add` lowers a single buffer whose only member is a fixed array.
		Node {
			node: Nodes::Binding(Box::new(BindingNode {
				name,
				r#type,
				slot,
				read,
				write,
				memory_class,
				count,
				layout: None,
				placement: None,
			})),
		}
	}

	/// Assigns a binding to shared descriptor-set `layout` (no-op for non-bindings; unset belongs to the program's own layout).
	pub fn in_layout(mut self, layout: &str) -> Node {
		if let Nodes::Binding(binding) = &mut self.node {
			binding.layout = Some(layout.to_string());
		}
		self
	}

	pub fn binding_array(name: Name, r#type: BindingTypes, slot: u32, read: bool, write: bool, count: usize) -> Node {
		let count = u32::try_from(count)
			.expect("Invalid binding array count. The most likely cause is that a resource array exceeds u32::MAX elements.");
		let count = NonZeroU32::new(count).expect(
			"Invalid binding array count. The most likely cause is that a resource array was declared with zero elements.",
		);
		Self::binding_in_memory(name, r#type, slot, read, write, BufferMemoryClass::Device, Some(count))
	}

	pub fn push_constant(members: Vec<NodeId>) -> Node {
		Node {
			node: Nodes::PushConstant { members },
		}
	}

	pub fn intrinsic(name: Name, elements: Vec<NodeId>, r#return: NodeId) -> Node {
		Node {
			node: Nodes::Intrinsic {
				name,
				elements,
				r#return,
			},
		}
	}

	/// Declares a host-selected constant whose backend index starts at `id`. See [`crate::parser::Node::specialization`].
	pub fn specialization(name: Name, r#type: NodeId, id: u32) -> Node {
		Node {
			node: Nodes::Specialization { name, r#type, id },
		}
	}

	pub fn constant(name: Name, r#type: NodeId, value: NodeId) -> Node {
		Node {
			node: Nodes::Const { name, r#type, value },
		}
	}

	pub fn input(name: Name, format: NodeId, location: u8) -> Node {
		Node {
			node: Nodes::Input {
				name,
				format,
				location,
				per_primitive: false,
			},
		}
	}

	pub fn output(name: Name, format: NodeId, location: u8) -> Node {
		Self::output_array(name, format, location, None, false)
	}

	/// Declares a mesh output array (`per_vertex` = interpolated, else flat per-primitive), or a plain output when `count` is `None`.
	pub fn output_array(name: Name, format: NodeId, location: u8, count: Option<NonZeroUsize>, per_vertex: bool) -> Node {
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

	pub fn task_payload(name: Name, format: NodeId, count: NonZeroUsize) -> Node {
		Node {
			node: Nodes::TaskPayload { name, format, count },
		}
	}

	pub fn workgroup(name: Name, format: NodeId, count: Option<NonZeroUsize>) -> Node {
		Node {
			node: Nodes::Workgroup { name, format, count },
		}
	}

	pub fn new(node: Nodes) -> Node {
		Node { node }
	}

	/// Appends `child` to container nodes (no-op on others) and returns it.
	pub fn add_child(&mut self, child: NodeId) -> NodeId {
		match &mut self.node {
			Nodes::Scope { children, .. }
			| Nodes::Struct { fields: children, .. }
			| Nodes::PushConstant { members: children }
			| Nodes::Intrinsic { elements: children, .. } => children.push(child),
			Nodes::Function(function) => function.statements.push(child),
			_ => {}
		}
		child
	}

	pub fn add_children(&mut self, children: Vec<NodeId>) {
		for child in children {
			self.add_child(child);
		}
	}

	pub fn node(&self) -> &Nodes {
		&self.node
	}

	pub fn get_name(&self) -> Option<Name> {
		match &self.node {
			Nodes::Scope { name, .. }
			| Nodes::Signature { name }
			| Nodes::Member { name, .. }
			| Nodes::Struct { name, .. }
			| Nodes::Intrinsic { name, .. }
			| Nodes::Parameter { name, .. }
			| Nodes::Specialization { name, .. }
			| Nodes::Const { name, .. }
			| Nodes::Input { name, .. }
			| Nodes::Output { name, .. }
			| Nodes::TaskPayload { name, .. }
			| Nodes::Workgroup { name, .. } => Some(*name),
			Nodes::Layer(layer) => Some(layer.name),
			Nodes::Function(function) => Some(function.name),
			Nodes::Binding(binding) => Some(binding.name),
			Nodes::PushConstant { .. } => Some(Name::PUSH_CONSTANT),
			Nodes::Expression(Expressions::VariableDeclaration { name, .. } | Expressions::Member { name, .. }) => Some(*name),
			_ => None,
		}
	}

	pub fn node_mut(&mut self) -> &mut Nodes {
		&mut self.node
	}
}

/// Retains a lowered fixed-size array buffer's wrapper member name so `binding.alias[i]` still resolves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedArray {
	pub count: NonZeroUsize,
	/// The wrapper member's name. `binding.alias[i]` reads `binding[i]`.
	pub alias: String,
}

impl BindingTypes {
	/// True for read-only `Image` bindings so backends emit sampled textures without storage usage (preserving Metal compression).
	pub fn is_sampled_image(&self, read: bool, write: bool) -> bool {
		matches!(self, Self::Image { .. }) && read && !write
	}
}

/// Maximum descriptor sets per shader (bounded by Metal buffer slots and Vulkan/DX12 push-data limits).
pub const MAX_DESCRIPTOR_SETS: u32 = 15;

/// Dense descriptor-set placement computed by [`crate::place_descriptors`] so all backends and VM address bindings identically.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Placement {
	/// Set index: `main`'s layer params in order, then backend-injected sets, then program-local descriptors.
	pub set: u32,
	/// How many descriptors the bindings before this one in its set hold: the index of its first descriptor.
	pub resource: u32,
	/// Sampler offset before this binding in its set (only application-bound samplers consume slots).
	pub sampler: u32,
}

/// Synthetic built-in type for unsigned `Texture2D` descriptors (non-identifier so user source can't name it).
pub(crate) const UNSIGNED_TEXTURE_2D: &str = "Texture2D<uint>";
/// The built-in type of a `Texture3D` descriptor with an unsigned texel format; see [`UNSIGNED_TEXTURE_2D`].
pub(crate) const UNSIGNED_TEXTURE_3D: &str = "Texture3D<uint>";
/// The built-in type of a `StorageImage3D` descriptor, which the `vec3u` overloads of the image intrinsics take.
pub(crate) const STORAGE_IMAGE_3D: &str = "StorageImage3D";

/// Synthetic built-in type for float `InputAttachment` descriptors (non-identifier so user source can't name it).
pub(crate) const FLOAT_INPUT_ATTACHMENT: &str = "InputAttachment<float>";
/// The built-in type of an `InputAttachment<r32ui>` descriptor, which the unsigned overload of `load` takes.
pub(crate) const UNSIGNED_INPUT_ATTACHMENT: &str = "InputAttachment<uint>";
/// How many attachments of a render pass an `InputAttachment` can name: its `attachment` ranges below it.
pub const MAX_INPUT_ATTACHMENTS: u8 = 8;

/// Unsigned integer texel format on [`BindingTypes::CombinedImageSampler`] for non-filtering integer texture reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
	feature = "serialization",
	derive(serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
pub enum UnsignedTexels {
	/// One 8-bit unsigned integer, written `r8ui`.
	R8,
	/// One 16-bit unsigned integer, written `r16ui`.
	R16,
	/// One 32-bit unsigned integer, written `r32ui`.
	R32,
}

impl UnsignedTexels {
	/// Returns the format a descriptor's `token` names, or `None` when it isn't an unsigned integer format.
	pub fn from_token(token: &str) -> Option<Self> {
		match token {
			"r8ui" => Some(Self::R8),
			"r16ui" => Some(Self::R16),
			"r32ui" => Some(Self::R32),
			_ => None,
		}
	}
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingTypes {
	Buffer {
		members: Vec<NodeId>,
	},
	/// Flat storage buffer array (runtime `T[]` or lowered single-member fixed-array struct).
	BufferArray {
		element: NodeId,
		fixed: Option<FixedArray>,
	},
	/// A texture shaders sample. `format` names the texture shape, or is empty for a 2D texture.
	CombinedImageSampler {
		format: String,
		/// Unsigned texel format ([`UnsignedTexels`]), or `None` for float textures.
		texels: Option<UnsignedTexels>,
		/// Fixed [`crate::sampler`] state, or `None` if application-bound.
		sampler: Option<crate::SamplerState>,
	},
	/// Storage image with explicit `format` (e.g., `rgba16f`) or `None` for formatless images.
	Image {
		format: Option<String>,
		/// Which coordinates address a texel: see [`ImageShape`].
		shape: ImageShape,
	},
	/// Read-only top-level acceleration structure for `intersect` and `trace_occlusion`.
	AccelerationStructure,
	/// Pixel-local render-pass color attachment read via `load` (Metal `[[color(n)]]`, Vulkan subpass input, D3D12 SRV).
	InputAttachment {
		/// `Some(UnsignedTexels::R32)` for `vec4u` `r32ui` attachments, or `None` for `vec4f`.
		texels: Option<UnsignedTexels>,
		/// The attachment's index among the render pass's color attachments, below [`MAX_INPUT_ATTACHMENTS`].
		attachment: u8,
	},
}

/// The `ImageShape` enum names how a storage image's texels are addressed, which decides the coordinate its
/// intrinsics take and the view an application binds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(
	feature = "serialization",
	derive(serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
pub enum ImageShape {
	/// A `StorageImage`: one 2D image, addressed by a `vec2u`.
	#[default]
	Flat,
	/// A `StorageImageArray`: a 2D array, whose `image[layer]` selects the layer a `vec2u` then addresses.
	Layered,
	/// A `StorageImage3D`: one 3D image, addressed by a `vec3u`.
	Volume,
}

/// Keeps `else if` chains distinct from `else` blocks for [`Nodes::Conditional`].
#[derive(Clone, Debug)]
pub enum ElseBranch {
	/// An `else { ... }` block.
	Block(Vec<NodeId>),
	/// An `else if` link. The node is always a [`Nodes::Conditional`].
	If(NodeId),
}

impl ElseBranch {
	/// Returns branch statements as a slice (an `else if` link yields a 1-element slice) for uniform walking.
	pub fn statements(&self) -> &[NodeId] {
		match self {
			Self::Block(statements) => statements,
			Self::If(conditional) => std::slice::from_ref(conditional),
		}
	}
}

/// The `WhenArm` struct holds one case of a [`Nodes::When`], so backends can lower it to a `switch` case.
#[derive(Clone, Debug)]
pub struct WhenArm {
	/// Distinct scalar case values (`bool` as `0`/`1`) selecting this arm.
	pub values: Vec<i64>,
	pub statements: Vec<NodeId>,
}

/// The `LayerNode` struct stores the boxed payload of [`Nodes::Layer`], keeping the [`Nodes`] enum compact.
#[derive(Clone, Debug)]
pub struct LayerNode {
	pub name: Name,
	/// The layer's path from the program root, such as `::byte_engine::layouts::scene::Scene`, which names its set.
	pub path: String,
	pub members: Vec<NodeId>,
	/// The name code reaches the push constant member by, which a push constant block doesn't carry itself.
	pub push_constant: Option<String>,
	/// Parameter index in `main` (determines reflection set order), or `None` if `main` omits this layer.
	pub entry: Option<usize>,
}

/// The `FunctionNode` struct stores the boxed payload of [`Nodes::Function`], keeping the [`Nodes`] enum compact.
#[derive(Clone, Debug)]
pub struct FunctionNode {
	pub name: Name,
	pub params: Vec<NodeId>,
	/// The type the function returns, without the `| ()` of a bailing function.
	pub return_type: NodeId,
	pub statements: Vec<NodeId>,
	/// True for `-> T | ()` functions that can fragment-bail via `return ();` (called with `?`).
	pub bails: bool,
}

/// The `ConditionalNode` struct stores the boxed payload of [`Nodes::Conditional`], keeping the [`Nodes`] enum compact.
#[derive(Clone, Debug)]
pub struct ConditionalNode {
	pub condition: NodeId,
	pub statements: Vec<NodeId>,
	pub else_branch: Option<ElseBranch>,
}

/// The `WhenNode` struct stores the boxed payload of [`Nodes::When`], keeping the [`Nodes`] enum compact.
#[derive(Clone, Debug)]
pub struct WhenNode {
	pub scrutinee: NodeId,
	/// The scrutinee's type. It is `bool`, `u8`, `u16`, `u32`, or `i32`.
	pub r#type: NodeId,
	pub arms: Vec<WhenArm>,
	pub default: Vec<NodeId>,
}

/// The `BindingNode` struct stores the boxed payload of [`Nodes::Binding`], keeping the [`Nodes`] enum compact.
#[derive(Clone, Debug)]
pub struct BindingNode {
	pub name: Name,
	/// The binding's number within its descriptor set, as `binding:` writes it. Each set numbers its bindings from 0.
	pub slot: u32,
	pub read: bool,
	pub write: bool,
	pub memory_class: BufferMemoryClass,
	pub r#type: BindingTypes,
	pub count: Option<NonZeroU32>,
	/// Descriptor-set layout name (layer path, or `None` for program-local layout).
	pub layout: Option<String>,
	/// Resolved set/resource/sampler placement ([`crate::place_descriptors`]), or `None` if unused by `main`.
	pub placement: Option<Placement>,
}

/// The `IntrinsicCallNode` struct stores the boxed payload of [`Expressions::IntrinsicCall`], keeping [`Expressions`] compact.
#[derive(Clone, Debug)]
pub struct IntrinsicCallNode {
	pub intrinsic: NodeId,
	pub arguments: Vec<NodeId>,
	pub elements: Vec<NodeId>,
}

#[derive(Clone, Debug)]
pub enum Nodes {
	/// Module or program root scope; external code accesses declarations via paths or [`Nodes::Use`].
	Scope {
		name: Name,
		children: Vec<NodeId>,
	},
	/// Import (`name: Some` for single item, `None` for `use module::*;`); linking-only, emits nothing.
	Use {
		name: Option<Name>,
		target: NodeId,
	},
	/// Layer grouping descriptors (into layout `path`), push constant, and tile targets passed via one `main` parameter.
	Layer(Box<LayerNode>),
	/// Function type signature retained by name only for `use` resolution after linking expands parameters.
	Signature {
		name: Name,
	},
	Struct {
		name: Name,
		template: Option<NodeId>,
		fields: Vec<NodeId>,
	},
	Member {
		name: Name,
		r#type: NodeId,
		count: Option<NonZeroUsize>,
	},
	Function(Box<FunctionNode>),
	/// `if`/`else` branch lowered from bool `when` or short-circuit (`&&`/`||`) guards so backends don't emit `switch`.
	Conditional(Box<ConditionalNode>),
	/// Disjoint-label `when` over an integer (or `_`-first bool) with first-match-wins resolved; lowers to `switch`.
	When(Box<WhenNode>),
	ForLoop {
		initializer: NodeId,
		condition: NodeId,
		update: NodeId,
		statements: Vec<NodeId>,
	},
	Specialization {
		name: Name,
		r#type: NodeId,
		/// The first backend constant index. Vector components take consecutive indices.
		id: u32,
	},
	Expression(Expressions),
	Binding(Box<BindingNode>),
	PushConstant {
		members: Vec<NodeId>,
	},
	Intrinsic {
		name: Name,
		elements: Vec<NodeId>,
		r#return: NodeId,
	},
	Input {
		name: Name,
		format: NodeId,
		location: u8,
		/// True for per-primitive mesh-to-fragment inputs (Vulkan requires both stages to match).
		per_primitive: bool,
	},
	Output {
		name: Name,
		format: NodeId,
		location: u8,
		count: Option<NonZeroUsize>,
		/// True for interpolated per-vertex mesh outputs, false for flat per-primitive outputs.
		per_vertex: bool,
	},
	TaskPayload {
		name: Name,
		format: NodeId,
		count: NonZeroUsize,
	},
	Workgroup {
		name: Name,
		format: NodeId,
		count: Option<NonZeroUsize>,
	},
	Parameter {
		name: Name,
		r#type: NodeId,
	},
	/// A named module-level value known at compile time.
	Const {
		name: Name,
		r#type: NodeId,
		value: NodeId,
	},
}

const _: () = assert!(size_of::<Node>() <= 40);

impl Nodes {
	/// Iterates owned executable children in source order (statements, branches, operands), never declaration references or containers.
	pub fn children(&self) -> impl Iterator<Item = &NodeId> {
		let (singles, first, second): ([Option<&NodeId>; 3], &[NodeId], &[NodeId]) = match self {
			Nodes::Function(function) => ([None; 3], &function.statements, &[]),
			Nodes::ForLoop {
				initializer,
				condition,
				update,
				statements,
			} => ([Some(initializer), Some(condition), Some(update)], statements, &[]),
			Nodes::Const { value, .. } => ([Some(value), None, None], &[], &[]),
			Nodes::Expression(expression) => match expression {
				Expressions::Return { value } => ([value.as_ref(), None, None], &[], &[]),
				Expressions::Expression { elements } => ([None; 3], elements, &[]),
				Expressions::FunctionCall { parameters, .. } => ([None; 3], parameters, &[]),
				Expressions::IntrinsicCall(call) => ([None; 3], &call.arguments, &call.elements),
				Expressions::Operator { left, right, .. } | Expressions::Accessor { left, right } => {
					([Some(left), Some(right), None], &[], &[])
				}
				Expressions::Unary { operand, .. } => ([Some(operand), None, None], &[], &[]),
				Expressions::Ternary {
					condition,
					if_true,
					if_false,
				} => ([Some(condition), Some(if_true), Some(if_false)], &[], &[]),
				Expressions::Macro { body, .. } => ([Some(body), None, None], &[], &[]),
				Expressions::Continue
				| Expressions::Break
				| Expressions::Bail { .. }
				| Expressions::Member { .. }
				| Expressions::Literal { .. }
				| Expressions::VariableDeclaration { .. } => ([None; 3], &[], &[]),
			},
			_ => ([None; 3], &[], &[]),
		};
		singles
			.into_iter()
			.flatten()
			.chain(first)
			.chain(second)
			.chain(self.branch_children())
	}

	/// Iterates condition/scrutinee and branch statements for [`Nodes::Conditional`]/[`Nodes::When`], else empty.
	pub fn branch_children(&self) -> impl Iterator<Item = &NodeId> {
		let (head, statements, arms, tail): (_, &[_], &[WhenArm], &[_]) = match self {
			Nodes::Conditional(conditional) => (
				Some(&conditional.condition),
				&conditional.statements,
				&[],
				conditional.else_branch.as_ref().map_or(&[], ElseBranch::statements),
			),
			Nodes::When(when) => (Some(&when.scrutinee), &[], &when.arms, &when.default),
			_ => (None, &[], &[], &[]),
		};
		head.into_iter()
			.chain(statements)
			.chain(arms.iter().flat_map(|arm| &arm.statements))
			.chain(tail)
	}

	pub fn is_leaf(&self) -> bool {
		matches!(
			self,
			Nodes::Parameter { .. }
				| Nodes::Scope { .. }
				| Nodes::Intrinsic { .. }
				| Nodes::Member { .. }
				| Nodes::Expression(_)
		)
	}

	/// Reports whether a value this node names can be indexed with `[]`. Types are read from `program`.
	pub fn is_indexable(&self, program: &Program) -> bool {
		let type_is_indexable = |r#type: &NodeId| {
			let r#type = &program[r#type];
			matches!(r#type.node(), Nodes::Struct { template: Some(_), .. })
				|| r#type
					.get_name()
					.map(|name| program.text(name))
					.is_some_and(|name| name.starts_with("vec") || name.starts_with("mat"))
		};

		match self {
			Nodes::Binding(binding)
				if matches!(binding.r#type, BindingTypes::BufferArray { .. }) || binding.count.is_some() =>
			{
				true
			}
			Nodes::Member { r#type, count, .. } => count.is_some() || type_is_indexable(r#type),
			Nodes::Input { format, .. } => type_is_indexable(format),
			Nodes::Output { format, count, .. } => count.is_some() || type_is_indexable(format),
			Nodes::TaskPayload { .. } => true,
			Nodes::Workgroup { count, format, .. } => count.is_some() || type_is_indexable(format),
			Nodes::Parameter { r#type, .. }
			| Nodes::Specialization { r#type, .. }
			| Nodes::Const { r#type, .. }
			| Nodes::Expression(Expressions::VariableDeclaration { r#type, .. }) => type_is_indexable(r#type),
			Nodes::Expression(Expressions::Member { source, .. }) => program[source].node().is_indexable(program),
			Nodes::Expression(Expressions::Accessor { right, .. }) => program[right].node().is_indexable(program),
			// A parenthesized value indexes like the value inside it, as in `(values)[i]`.
			Nodes::Expression(Expressions::Expression { elements }) if elements.len() == 1 => {
				program[elements[0]].node().is_indexable(program)
			}
			_ => false,
		}
	}

	/// Reports whether this node is, or reads a member of, a storage buffer binding.
	pub fn is_buffer_binding(&self, program: &Program) -> bool {
		match self {
			Nodes::Binding(binding)
				if matches!(binding.r#type, BindingTypes::Buffer { .. } | BindingTypes::BufferArray { .. }) =>
			{
				true
			}
			Nodes::Expression(Expressions::Member { source, .. }) => program[source].node().is_buffer_binding(program),
			_ => false,
		}
	}
}

/// Collects the names of `nodes` so Debug output lists children by name instead of printing whole subtrees.
#[derive(Clone, Debug)]
pub enum Expressions {
	Return {
		value: Option<NodeId>,
	},
	Continue,
	/// Leaves the innermost enclosing loop.
	Break,
	/// Fragment bail-out (`return ();`) inside `bails` functions; emits discard plus a zero return of `return_type`.
	Bail {
		return_type: NodeId,
	},
	Member {
		name: Name,
		source: NodeId,
	},
	Expression {
		elements: Vec<NodeId>,
	},
	Literal {
		value: Name,
	},
	FunctionCall {
		function: NodeId,
		parameters: Vec<NodeId>,
	},
	IntrinsicCall(Box<IntrinsicCallNode>),
	Operator {
		operator: Operators,
		left: NodeId,
		right: NodeId,
	},
	/// A prefix operator applied to `operand`, such as `-x`, `!flag`, or `~mask`.
	Unary {
		operator: UnaryOperators,
		operand: NodeId,
	},
	/// Pure-value bool `when` lowered to short-circuit `?:` (statement-bearing arms lower to [`Nodes::Conditional`]).
	Ternary {
		condition: NodeId,
		if_true: NodeId,
		if_false: NodeId,
	},
	VariableDeclaration {
		name: Name,
		r#type: NodeId,
	},
	Accessor {
		left: NodeId,
		right: NodeId,
	},
	Macro {
		name: String,
		body: NodeId,
	},
}

impl Expressions {
	/// Builds a boxed [`Expressions::IntrinsicCall`] expression.
	pub fn intrinsic_call(intrinsic: NodeId, arguments: Vec<NodeId>, elements: Vec<NodeId>) -> Self {
		Self::IntrinsicCall(Box::new(IntrinsicCallNode {
			intrinsic,
			arguments,
			elements,
		}))
	}
}

pub(super) fn builtin_intrinsic(
	program: &mut Program,
	name: &str,
	parameters: Vec<(&str, NodeId)>,
	r#return: NodeId,
) -> NodeId {
	let parameters = parameters
		.into_iter()
		.map(|(name, r#type)| {
			let name = program.intern(name);
			program.add(Node::new(Nodes::Parameter { name, r#type }))
		})
		.collect();
	let name = program.intern(name);
	program.add(Node::intrinsic(name, parameters, r#return))
}

/// Built-in scalar types with a byte representation in storage buffers. `bool`, `void`, and resource handles have none.
pub(crate) const STORABLE_SCALAR_TYPES: [&str; 6] = ["u8", "u16", "u32", "i32", "f16", "f32"];
