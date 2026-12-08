use std::fmt::Write as _;

use utils::Extent;

use crate::shader::graph::dependency_order;

/// The `CompiledShader` struct provides compiled bytes and reflection metadata across compiler backends.
pub struct CompiledShader {
	pub binary: Box<[u8]>,
	pub extent: Option<Extent>,
}

#[derive(Clone, Copy, Debug)]
pub enum Stages {
	Vertex,
	Compute {
		local_size: Extent,
	},
	Task {
		local_size: Extent,
		maximum_mesh_threadgroups: u32,
	},
	Mesh {
		maximum_vertices: u32,
		maximum_primitives: u32,
		local_size: Extent,
	},
	Fragment {
		/// Whether the depth and stencil tests run before the shader, so it runs, and its storage writes land, only
		/// for fragments that pass them. A stage with them can't write a `depth` output.
		early_fragment_tests: bool,
	},
	/// A compute-like stage for screen passes whose results are color attachments. It runs once per `tile` x `tile`
	/// pixel tile of its outputs, with `local_size` threads per tile. Metal runs it as a tile function inside a render
	/// pass, so its outputs never need shader-write usage; other platforms run it as a compute shader.
	Tile {
		tile: u32,
		local_size: Extent,
	},
	/// The shader a ray tracing pipeline launches once for each point of a grid. It finds hits with `intersect` and
	/// shades them with `invoke`.
	RayGeneration,
	/// The shader a ray tracing pipeline's hit group runs when `invoke` shades a hit. It takes and returns the payload.
	ClosestHit,
}

impl Stages {
	/// Returns the workgroup size of a compute, task, or mesh stage, or `None` for raster stages.
	pub(crate) fn local_size(self) -> Option<Extent> {
		match self {
			Stages::Compute { local_size }
			| Stages::Task { local_size, .. }
			| Stages::Mesh { local_size, .. }
			| Stages::Tile { local_size, .. } => Some(local_size),
			Stages::Vertex | Stages::Fragment { .. } | Stages::RayGeneration | Stages::ClosestHit => None,
		}
	}

	/// Reports whether the stage belongs to a ray tracing pipeline.
	pub(crate) fn is_ray_tracing(self) -> bool {
		matches!(self, Stages::RayGeneration | Stages::ClosestHit)
	}

	/// Reports whether the stage reads interpolated inputs, so backends mark integer inputs as flat.
	///
	/// Only fragment inputs and raster-producing outputs participate in interpolation.
	pub(crate) fn interpolates_inputs(self) -> bool {
		matches!(self, Stages::Fragment { .. })
	}

	/// Reports whether the stage writes interpolated outputs, so backends mark integer outputs as flat.
	pub(crate) fn interpolates_outputs(self) -> bool {
		matches!(self, Stages::Vertex | Stages::Mesh { .. })
	}
}

#[derive(Debug)]
pub struct Settings {
	pub(crate) stage: Stages,
	pub(crate) name: String,
	/// Whether to collapse every placed descriptor set into set 0 before reflection and lowering.
	pub(crate) flatten_sets: bool,
}

/// The `ShaderFormatting` struct provides shared text formatting rules for shader generators.
#[derive(Clone, Copy)]
pub(crate) struct ShaderFormatting {
	minified: bool,
}

impl ShaderFormatting {
	pub(crate) fn new(minified: bool) -> Self {
		Self { minified }
	}

	pub(crate) fn break_str(&self) -> &'static str {
		if self.minified { "" } else { "\n" }
	}

	pub(crate) fn space_str(&self) -> &'static str {
		if self.minified { "" } else { " " }
	}

	pub(crate) fn comma_str(&self) -> &'static str {
		if self.minified { "," } else { ", " }
	}

	pub(crate) fn push_indentation(&self, string: &mut String, indent: usize) {
		if !self.minified {
			for _ in 0..indent {
				string.push('\t');
			}
		}
	}

	pub(crate) fn push_block_start(&self, string: &mut String) {
		string.push(')');
		string.push_str(self.space_str());
		string.push('{');
		string.push_str(self.break_str());
	}

	pub(crate) fn push_statement_end(&self, string: &mut String) {
		string.push(';');
		string.push_str(self.break_str());
	}
}

/// The prefix a backend adds to a BESL name that would collide with its target shader language.
///
/// BESL already rejects its own keywords, but names such as `float`, `sampler`, or `half` are valid BESL
/// identifiers and reserved words in GLSL, HLSL, or MSL. See [`Identifier`] for how backends apply it.
pub(crate) const RESERVED_IDENTIFIER_PREFIX: &str = "besl_";

/// Starts the name of the global that holds a binding in a backend that declares bindings as globals, so no local
/// hides it.
///
/// A shader may name a local like a binding it reads through its set, such as
/// `let albedo_root: vec4f = fetch(subsurface.albedo_root, pixel);`, and a local hides a global of the same name. The
/// prefix starts with [`RESERVED_IDENTIFIER_PREFIX`], which [`Identifier`] escapes in every BESL name, so no BESL name
/// is written as one of these.
pub(crate) const BINDING_GLOBAL_PREFIX: &str = "besl_binding_";

/// Returns the name of the global that holds the binding `name`, in a backend that declares bindings as globals; see
/// [`BINDING_GLOBAL_PREFIX`]. Every declaration and every use of a binding writes it, so they always agree.
pub(crate) fn binding_global(name: &str) -> impl std::fmt::Display + '_ {
	std::fmt::from_fn(move |formatter| write!(formatter, "{BINDING_GLOBAL_PREFIX}{name}"))
}

/// The `Identifier` struct exists so every backend writes a BESL name the same way at its declaration and at
/// each use, keeping names that collide with the target language's reserved words valid after lowering.
///
/// Backends build it through [`NodeEmitter::identifier`] and write it with [`Identifier::push_to`] or
/// `format!`. Names that already start with [`RESERVED_IDENTIFIER_PREFIX`] are prefixed too, so a BESL name
/// such as `besl_float` cannot collide with the escaped form of `float`.
#[derive(Clone, Copy)]
pub(crate) struct Identifier<'a> {
	name: &'a str,
	prefixed: bool,
}

impl Identifier<'_> {
	/// Appends the backend-safe name to `string` without allocating.
	pub(crate) fn push_to(self, string: &mut String) {
		if self.prefixed {
			string.push_str(RESERVED_IDENTIFIER_PREFIX);
		}
		string.push_str(self.name);
	}
}

impl std::fmt::Display for Identifier<'_> {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		if self.prefixed {
			f.write_str(RESERVED_IDENTIFIER_PREFIX)?;
		}
		f.write_str(self.name)
	}
}

/// Optimizes `program` from its `main`, as every backend expects before it emits, and returns it for reading.
///
/// Backend generators call it when they are created, so that emission only reads the program.
pub(crate) fn optimized_for_emission<'p, 'b>(program: &'p mut besl::Program<'b>) -> &'p besl::Program<'b> {
	if let Some(main) = program.get_main() {
		besl::optimization::optimize(program, &main);
	}
	program
}

/// Returns the reachable non-leaf shader nodes in emission order. `program` must already be optimized; see
/// [`optimized_for_emission`].
pub(crate) fn ordered_shader_nodes(
	program: &besl::Program,
	main_function_node: &besl::NodeId,
	backend_name: &str,
) -> Vec<besl::NodeId> {
	assert!(
		matches!(program[main_function_node].node(), besl::Nodes::Function { .. }),
		"{backend_name} shader generation requires a function node as the main function. The provided node was not a function."
	);

	let mut ordered = dependency_order(program, main_function_node);
	ordered.retain(|node| {
		let node = &program[node];
		!node.node().is_leaf()
			&& !matches!(
				node.node(),
				besl::Nodes::Conditional { .. } | besl::Nodes::When { .. } | besl::Nodes::ForLoop { .. }
			)
	});
	ordered
}

/// Rejects shared storage in stages that do not have workgroup execution semantics.
pub(crate) fn validate_workgroup_storage_stage(
	program: &besl::Program,
	stage: &Stages,
	order: &[besl::NodeId],
) -> Result<(), ()> {
	if matches!(
		stage,
		Stages::Compute { .. } | Stages::Task { .. } | Stages::Mesh { .. } | Stages::Tile { .. }
	) || !order
		.iter()
		.any(|node| matches!(program[node].node(), besl::Nodes::Workgroup { .. }))
	{
		Ok(())
	} else {
		Err(())
	}
}

/// Recovers the indexed mesh output that a member expression names, so backends can address its vertex or primitive
/// structure field.
///
/// Passes the output name and whether the output is per-vertex to `target`, so each backend copies only the name it
/// emits.
pub(crate) fn mesh_output_target<R>(
	program: &besl::Program,
	member: &besl::NodeId,
	target: impl FnOnce(&str, bool) -> R,
) -> Option<R> {
	let member = &program[member];
	let besl::Nodes::Expression(besl::Expressions::Member { source, .. }) = member.node() else {
		return None;
	};
	let source = &program[source];
	let besl::Nodes::Output {
		name,
		count: Some(_),
		per_vertex,
		..
	} = source.node()
	else {
		return None;
	};
	Some(target(program.text(*name), *per_vertex))
}

/// Reports whether a BESL input is one of the implicit vertex invocation indices.
pub(crate) fn is_vertex_builtin_input(name: &str) -> bool {
	matches!(name, besl::VERTEX_INDEX_BUILTIN | besl::INSTANCE_INDEX_BUILTIN)
}

/// Reports whether a BESL input is an implicit raster value, which backends read from a native builtin instead of a
/// stage attribute.
pub(crate) fn is_raster_builtin_input(name: &str) -> bool {
	is_vertex_builtin_input(name) || is_fragment_builtin_input(name)
}

/// Reports whether a BESL input is an implicit fragment value: the primitive index or the pixel.
pub(crate) fn is_fragment_builtin_input(name: &str) -> bool {
	matches!(name, besl::PRIMITIVE_INDEX_BUILTIN | besl::PIXEL_BUILTIN)
}

/// Rejects raster builtins outside the stage that supplies them or with another representation than their own.
///
/// Vertex invocation indices and the layer output belong to the vertex stage, and the primitive index and the pixel to
/// the fragment stage. The pixel is a `vec2u`, and every other builtin a `u32`.
pub(crate) fn validate_raster_builtins(program: &besl::Program, stage: &Stages, order: &[besl::NodeId]) -> Result<(), ()> {
	for node in order {
		let node = &program[node];
		let vertex = matches!(stage, Stages::Vertex);
		let (in_stage, format, expected) = match node.node() {
			besl::Nodes::Input { name, format, .. } if is_vertex_builtin_input(program.text(*name)) => (vertex, format, "u32"),
			besl::Nodes::Input { name, format, .. } if is_fragment_builtin_input(program.text(*name)) => (
				matches!(stage, Stages::Fragment { .. }),
				format,
				if program.text(*name) == besl::PIXEL_BUILTIN { "vec2u" } else { "u32" },
			),
			besl::Nodes::Output { name, format, .. } if besl::is_render_target_array_index_output(program.text(*name)) => {
				(vertex, format, "u32")
			}
			besl::Nodes::Output { name, format, .. } if besl::is_fragment_depth_output(program.text(*name)) => {
				(matches!(stage, Stages::Fragment { .. }), format, "f32")
			}
			_ => continue,
		};
		if !in_stage || program.name(*format) != Some(expected) {
			return Err(());
		}
	}
	Ok(())
}

/// Writes the name of the flag that records a loop `break` inside the arms of the flagged match at `depth`.
fn push_when_break_flag(string: &mut String, depth: usize) {
	let _ = write!(string, "{RESERVED_IDENTIFIER_PREFIX}when_break_{depth}");
}

/// Reports whether `statement` holds a `break` that leaves a loop around it, outside any nested loop.
fn breaks_enclosing_loop(program: &besl::Program, statement: &besl::NodeId) -> bool {
	match program[statement].node() {
		besl::Nodes::Expression(besl::Expressions::Break) => true,
		// A condition or scrutinee can't hold a `break`, so walking every branch child only finds branch statements.
		branch @ (besl::Nodes::Conditional { .. } | besl::Nodes::When { .. }) => {
			branch.branch_children().any(|node| breaks_enclosing_loop(program, node))
		}
		_ => false,
	}
}

/// Writes one `switch` case label for a match value. `i32` scrutinees use signed labels and every other type
/// uses unsigned labels, matching the 32-bit value the `switch` tests.
fn push_switch_label(string: &mut String, value: i64, signed: bool) {
	string.push_str("case ");
	let _ = match (signed, value) {
		// `2147483648` doesn't fit a signed literal, so the minimum is spelled as an expression.
		(true, value) if value == i64::from(i32::MIN) => write!(string, "({}-1)", i32::MIN + 1),
		(true, value) => write!(string, "{value}"),
		(false, value) => write!(string, "{value}u"),
	};
	string.push(':');
}

pub(crate) fn emit_statement_block<F>(
	string: &mut String,
	formatting: ShaderFormatting,
	statements: &[besl::NodeId],
	indent: usize,
	mut emit_statement: F,
) where
	F: FnMut(&mut String, &besl::NodeId),
{
	for statement in statements {
		formatting.push_indentation(string, indent);
		emit_statement(string, statement);
		formatting.push_statement_end(string);
	}
}

/// Reports whether the BESL type `name` is a texture, which a function parameter can take. Backends whose textures
/// carry no sampler of their own pair each such parameter with one.
pub(crate) fn is_texture_besl_type(name: &str) -> bool {
	matches!(
		name,
		"Texture2D" | "Texture3D" | "TextureCube" | "TextureCubeArray" | "ArrayTexture2D"
	)
}

/// Returns the value a specialization constant of the scalar BESL type `name` takes when the host passes none.
///
/// The spelling is valid in GLSL, HLSL, and MSL. The types match the ones `ghi::resources::pipelines::SpecializationConstant`
/// carries.
fn specialization_default(name: &str) -> &'static str {
	match name {
		"bool" => "false",
		"u32" => "0u",
		"i32" => "0",
		"f32" => "0.0",
		_ => panic!(
			"Unsupported specialization type `{name}`. The most likely cause is a specialization declared with a type other than bool, u32, i32, f32, or a vector of f32."
		),
	}
}

pub(crate) fn is_builtin_struct_type(name: &str) -> bool {
	matches!(
		name,
		"void"
			| "bool" | "vec2u16"
			| "vec4u16"
			| "vec2u" | "vec3u"
			| "vec4u" | "vec2i"
			| "vec2f16"
			| "vec3f16"
			| "vec4f16"
			| "vec2f" | "vec3f"
			| "vec4f" | "mat2f"
			| "mat3f" | "mat4f"
			| "mat4x3f"
			| "f16" | "f32"
			| "u8" | "u16"
			| "u32" | "i32"
			| "Texture2D"
			| "Texture3D"
			| "TextureCube"
			| "TextureCubeArray"
			| "ArrayTexture2D"
			| "VertexOutput"
			| "PrimitiveOutput"
			| "atomicu32"
			| "atomici32"
	)
}

/// Returns the name of `parameter` when it is a function parameter of a texture type.
fn texture_parameter_name(program: &besl::Program, parameter: &besl::NodeId) -> Option<String> {
	let parameter = &program[parameter];
	let besl::Nodes::Parameter { name, r#type } = parameter.node() else {
		return None;
	};
	program
		.name(*r#type)
		.filter(|type_name| is_texture_besl_type(type_name))
		.map(|_| program.text(*name).to_owned())
}

/// Reports whether the BESL type `name` holds integers, which stage interfaces must pass without interpolation.
///
/// Backends call it with the BESL type name, before translating it, to add `flat`, `nointerpolation`, or `[[flat]]`
/// to integer stage inputs and outputs.
pub(crate) fn is_integer_besl_type(name: &str) -> bool {
	matches!(
		name,
		"u8" | "u16" | "u32" | "i32" | "vec2u" | "vec2u16" | "vec4u16" | "vec2i" | "vec3u" | "vec4u"
	)
}

/// Splits an array type name into its element type and its element count.
///
/// BESL writes an array type as `element[count]`, so `vec4f[3]` splits into `vec4f` and `3`. A backend whose
/// language declares arrays in C position uses this to place the count after the variable name. Returns
/// `None` for a type that is not an array.
pub(crate) fn array_type_parts(source: &str) -> Option<(&str, &str)> {
	let (element_type, count) = source.split_once('[')?;
	Some((element_type, count.trim_end_matches(']')))
}

/// Splits an array type that stays an array in generated code into its element type and element count.
///
/// Returns `None` for types that aren't arrays and for short scalar arrays, which lower to vectors through
/// [`scalar_array_vector_type`]. Backends use it to spell local, parameter, and constructed arrays.
pub(crate) fn value_array_parts(source: &str) -> Option<(&str, &str)> {
	if scalar_array_vector_type(source).is_some() {
		return None;
	}
	array_type_parts(source)
}

/// Returns the element expressions of a call that constructs an array kept as an array, or `None` for any other node.
pub(crate) fn array_constructor_elements<'p>(
	program: &'p besl::Program<'_>,
	node: &besl::NodeId,
) -> Option<&'p [besl::NodeId]> {
	match program[node].node() {
		besl::Nodes::Expression(besl::Expressions::FunctionCall { function, parameters })
			if program.name(*function).and_then(value_array_parts).is_some() =>
		{
			Some(parameters.as_slice())
		}
		_ => None,
	}
}

/// Returns the vector that carries a short scalar array through backends that cannot return native arrays.
pub(crate) fn scalar_array_vector_type(source: &str) -> Option<&'static str> {
	match source {
		"f32[2]" => Some("vec2f"),
		"f32[3]" => Some("vec3f"),
		"f32[4]" => Some("vec4f"),
		"u16[2]" => Some("vec2u16"),
		"u16[3]" => Some("vec3u16"),
		"u16[4]" => Some("vec4u16"),
		"u32[2]" => Some("vec2u"),
		"u32[3]" => Some("vec3u"),
		"u32[4]" => Some("vec4u"),
		_ => None,
	}
}

impl Settings {
	fn normalize_local_size(extent: Extent) -> Extent {
		Extent::new(extent.width().max(1), extent.height().max(1), extent.depth().max(1))
	}

	pub fn compute(extent: Extent) -> Settings {
		Self::from_stage(Stages::Compute {
			local_size: Self::normalize_local_size(extent),
		})
	}

	/// Returns the settings of a tile shader that runs on `tile` x `tile` pixel tiles with `local_size` threads each.
	///
	/// Each thread writes a block of `tile / local_size` pixels along each axis. `.besl.bead` parsing checks the tile
	/// and the workgroup against the stage's rules before calling this.
	pub fn tile(tile: u32, local_size: Extent) -> Settings {
		Self::from_stage(Stages::Tile {
			tile,
			local_size: Self::normalize_local_size(local_size),
		})
	}

	pub fn task(local_size: Extent, maximum_mesh_threadgroups: u32) -> Settings {
		assert!(
			maximum_mesh_threadgroups > 0,
			"Invalid task mesh-threadgroup limit. The most likely cause is that a task shader was configured to emit zero mesh threadgroups."
		);
		Self::from_stage(Stages::Task {
			local_size: Self::normalize_local_size(local_size),
			maximum_mesh_threadgroups,
		})
	}

	pub fn mesh(maximum_vertices: u32, maximum_primitives: u32, local_size: Extent) -> Settings {
		Self::from_stage(Stages::Mesh {
			maximum_vertices,
			maximum_primitives,
			local_size: Self::normalize_local_size(local_size),
		})
	}

	pub fn fragment() -> Settings {
		Self::from_stage(Stages::Fragment {
			early_fragment_tests: false,
		})
	}

	/// Returns the settings of a fragment shader that runs only for fragments that pass the depth and stencil tests,
	/// so its storage writes land only at visible fragments. Use it for a pass that writes per-pixel data beside
	/// its color, such as the transparent phase's forward draws.
	pub fn fragment_with_early_tests() -> Settings {
		Self::from_stage(Stages::Fragment {
			early_fragment_tests: true,
		})
	}

	pub fn vertex() -> Settings {
		Self::from_stage(Stages::Vertex)
	}

	/// Returns the settings of a ray generation shader. Next, generate the closest hits its pipeline runs with
	/// [`Self::closest_hit`].
	pub fn ray_generation() -> Settings {
		Self::from_stage(Stages::RayGeneration)
	}

	/// Returns the settings of a closest-hit shader, which a ray generation shader runs through `invoke`.
	pub fn closest_hit() -> Settings {
		Self::from_stage(Stages::ClosestHit)
	}

	fn from_stage(stage: Stages) -> Self {
		Settings {
			stage,
			name: "shader".to_string(),
			flatten_sets: false,
		}
	}

	pub fn name(mut self, name: String) -> Self {
		self.name = name;
		self
	}

	/// Collapses all placed descriptor sets into set 0, used by fused pixel chains whose step layers have distinct
	/// descriptor names.
	pub(crate) fn flatten_sets(mut self, flatten_sets: bool) -> Self {
		self.flatten_sets = flatten_sets;
		self
	}
}

fn type_uses_f16(program: &besl::Program, r#type: &besl::NodeId) -> bool {
	matches!(program.name(*r#type), Some("f16" | "vec2f16" | "vec3f16" | "vec4f16"))
}

/// Reports whether a node resolves to a value that uses f16 components.
fn expression_uses_f16(program: &besl::Program, node: &besl::NodeId) -> bool {
	match program[node].node() {
		besl::Nodes::Member { r#type, .. }
		| besl::Nodes::Parameter { r#type, .. }
		| besl::Nodes::Input { format: r#type, .. }
		| besl::Nodes::Output { format: r#type, .. }
		| besl::Nodes::TaskPayload { format: r#type, .. }
		| besl::Nodes::Workgroup { format: r#type, .. }
		| besl::Nodes::Specialization { r#type, .. }
		| besl::Nodes::Const { r#type, .. }
		| besl::Nodes::Expression(besl::Expressions::VariableDeclaration { r#type, .. }) => type_uses_f16(program, r#type),
		besl::Nodes::Struct { name, .. } => matches!(program.text(*name), "f16" | "vec2f16" | "vec3f16" | "vec4f16"),
		besl::Nodes::Function { return_type, .. }
		| besl::Nodes::Intrinsic {
			r#return: return_type, ..
		} => type_uses_f16(program, return_type),
		besl::Nodes::Expression(expression) => match expression {
			besl::Expressions::Member { source, .. } => expression_uses_f16(program, source),
			besl::Expressions::FunctionCall { function, .. } => expression_uses_f16(program, function),
			besl::Expressions::IntrinsicCall { intrinsic, .. } => expression_uses_f16(program, intrinsic),
			besl::Expressions::Operator { operator, left, right } => {
				if *operator == besl::Operators::Assignment {
					expression_uses_f16(program, left)
				} else {
					expression_uses_f16(program, left) || expression_uses_f16(program, right)
				}
			}
			besl::Expressions::Expression { elements } if elements.len() == 1 => expression_uses_f16(program, &elements[0]),
			besl::Expressions::Accessor { left, right } => {
				expression_uses_f16(program, left) || expression_uses_f16(program, right)
			}
			besl::Expressions::Unary { operand, .. } => expression_uses_f16(program, operand),
			besl::Expressions::Ternary { if_true, if_false, .. } => {
				expression_uses_f16(program, if_true) || expression_uses_f16(program, if_false)
			}
			_ => false,
		},
		_ => false,
	}
}

/// Reports whether a node contains one numeric literal that can require explicit narrowing.
fn is_numeric_literal(program: &besl::Program, node: &besl::NodeId) -> bool {
	match program[node].node() {
		besl::Nodes::Expression(besl::Expressions::Literal { value }) => value.parse::<f32>().is_ok(),
		besl::Nodes::Expression(besl::Expressions::Expression { elements }) if elements.len() == 1 => {
			is_numeric_literal(program, &elements[0])
		}
		// A negative literal such as `-1.0` narrows like the literal it negates.
		besl::Nodes::Expression(besl::Expressions::Unary {
			operator: besl::UnaryOperators::Negate,
			operand,
		}) => is_numeric_literal(program, operand),
		_ => false,
	}
}

/// The `NodeEmitter` trait provides shared code generation helpers for shader language backends.
///
/// Backends implement the required methods and inherit default implementations for
/// common emit operations like `emit_wrapped_expression`, `emit_type_name`, and
/// `emit_call_arguments`.
pub(crate) trait NodeEmitter<'p> {
	/// Returns the linked program the emitter writes. The reference outlives any borrow of the emitter, so callers can
	/// hold nodes they read while they emit.
	fn program(&self) -> &'p besl::Program<'p>;

	/// Maps a BESL type name to the backend's native type name.
	fn type_from_besl(source: &str) -> &str;

	/// Whether the backend uses minified output.
	fn minified(&self) -> bool;

	/// Reports whether a BESL name collides with a reserved word of the target shader language.
	///
	/// Include keywords, reserved words, built-in type names, and names the backend itself emits into user
	/// scopes. BESL keywords never reach this check because the BESL compiler rejects them. Backends call
	/// [`Self::identifier`] instead of this method when they write a name.
	fn is_reserved_identifier(name: &str) -> bool;

	/// Wraps a BESL name so it is written without colliding with the target language.
	///
	/// Use it at every declaration and every reference of a user name so both sides stay in sync.
	fn identifier(name: &str) -> Identifier<'_> {
		let prefixed = name.starts_with(RESERVED_IDENTIFIER_PREFIX) || Self::is_reserved_identifier(name);
		Identifier { name, prefixed }
	}

	/// Maps a non-array BESL type name to its backend spelling.
	///
	/// Built-in BESL types translate through [`Self::type_from_besl`]. User structs, and user functions reached
	/// through call syntax, go through [`Self::identifier`] so they match their escaped declarations.
	fn type_identifier(source: &str) -> Identifier<'_> {
		let translated = Self::type_from_besl(source);
		if translated != source || is_builtin_struct_type(source) {
			Identifier {
				name: translated,
				prefixed: false,
			}
		} else {
			Self::identifier(source)
		}
	}

	/// Returns the depth of the flagged match whose arm is being emitted, or `None` inside a loop body.
	///
	/// A `switch` case can't `break` its enclosing loop, so a `break` in a flagged `when` arm sets that `when`'s
	/// flag instead. Backends store an `Option<usize>` field, starting at `None`, and return it here.
	/// [`Self::emit_when_node`] and [`Self::emit_for_loop_node`] update it.
	fn when_break_depth(&mut self) -> &mut Option<usize>;

	/// Appends the string representation of a BESL node to the output buffer.
	///
	/// Backends match the nodes whose lowering is their own, such as bindings and stage interfaces, and pass every
	/// other node to [`Self::emit_common_node`].
	fn emit_node(&mut self, string: &mut String, node: &besl::NodeId);

	/// Writes the nodes every backend lowers alike: declarations that emit nothing, functions, structs,
	/// specializations, members, parameters, and statements and expressions.
	///
	/// Panics on a node that only the backend's [`Self::emit_node`] lowers.
	fn emit_common_node(&mut self, string: &mut String, this_node: &besl::NodeId) {
		let program = self.program();
		match program[this_node].node() {
			// A `use` and a signature only link names, and a layer's members emit where code reads them.
			besl::Nodes::Scope { .. } | besl::Nodes::Use { .. } | besl::Nodes::Layer { .. } | besl::Nodes::Signature { .. } => {
			}
			besl::Nodes::Function {
				name,
				statements,
				return_type,
				params,
				..
			} => self.emit_function_node(string, this_node, program.text(*name), statements, return_type, params),
			// The ray tracing prelude declares `Hit` before the helpers that return it.
			besl::Nodes::Struct { name, .. } if program.text(*name) == besl::HIT_STRUCT => {}
			besl::Nodes::Struct {
				name, fields, template, ..
			} => self.emit_struct_node(string, program.text(*name), fields, template),
			besl::Nodes::Specialization { name, r#type, id } => {
				self.emit_specialization_node(string, program.text(*name), r#type, *id)
			}
			besl::Nodes::Member { name, r#type, count } => {
				if let Some(type_name) = program.name(*r#type) {
					// A member may be a user struct, which is declared under its escaped name.
					Self::type_identifier(type_name).push_to(string);
					string.push(' ');
				}
				Self::identifier(program.text(*name)).push_to(string);
				if let Some(count) = count {
					let _ = write!(string, "[{count}]");
				}
			}
			besl::Nodes::Parameter { name, r#type } => {
				self.emit_variable_declaration(string, program.text(*name), program.name(*r#type).unwrap())
			}
			besl::Nodes::Expression(expression) => self.emit_expression_node(string, expression),
			besl::Nodes::Conditional {
				condition,
				statements,
				else_branch,
			} => self.emit_conditional_node(string, condition, statements, else_branch.as_ref()),
			besl::Nodes::When {
				scrutinee,
				r#type,
				arms,
				default,
			} => self.emit_when_node(string, scrutinee, r#type, arms, default),
			besl::Nodes::ForLoop {
				initializer,
				condition,
				update,
				statements,
			} => self.emit_for_loop_node(string, initializer, condition, update, statements),
			besl::Nodes::Intrinsic { elements, .. } => {
				for element in elements {
					self.emit_node(string, element);
				}
			}
			besl::Nodes::PushConstant { .. }
			| besl::Nodes::Input { .. }
			| besl::Nodes::Output { .. }
			| besl::Nodes::TaskPayload { .. }
			| besl::Nodes::Workgroup { .. }
			| besl::Nodes::Binding { .. }
			| besl::Nodes::Const { .. } => unreachable!("The backend lowers its own declarations in `emit_node`."),
		}
	}

	/// Emits a backend intrinsic call.
	fn emit_intrinsic_call(
		&mut self,
		string: &mut String,
		intrinsic: &besl::NodeId,
		arguments: &[besl::NodeId],
		elements: &[besl::NodeId],
	);

	fn emit_separator(&self, string: &mut String) {
		string.push_str(ShaderFormatting::new(self.minified()).comma_str());
	}

	/// Opens a struct declaration. Pass an [`Identifier`] for user structs so the name is backend-safe.
	fn emit_named_struct_start(&self, string: &mut String, name: impl std::fmt::Display) {
		let formatting = ShaderFormatting::new(self.minified());
		let _ = write!(string, "struct {name}{}{{{}", formatting.space_str(), formatting.break_str());
	}

	fn emit_struct_declaration_end(&self, string: &mut String) {
		string.push_str("};");
		string.push_str(ShaderFormatting::new(self.minified()).break_str());
	}

	/// Writes the struct `name` that task and mesh stages share as their one payload, with a member for each
	/// `task_payload` array of `payloads`, in order, so both stages agree on its layout.
	fn emit_task_payload_struct<'a>(
		&self,
		string: &mut String,
		name: &str,
		payloads: impl IntoIterator<Item = &'a besl::NodeId>,
	) {
		let program = self.program();
		self.emit_named_struct_start(string, name);
		for payload in payloads {
			let payload = &program[payload];
			let besl::Nodes::TaskPayload { name, format, count } = payload.node() else {
				continue;
			};
			self.emit_indentation(string, 1);
			Self::type_identifier(program.name(*format).unwrap()).push_to(string);
			let _ = write!(string, " {}[{count}]", Self::identifier(program.text(*name)));
			self.emit_statement_end(string);
		}
		self.emit_struct_declaration_end(string);
	}

	fn emit_block_end(&self, string: &mut String) {
		string.push('}');
		string.push_str(ShaderFormatting::new(self.minified()).break_str());
	}

	fn emit_indentation(&self, string: &mut String, indent: usize) {
		ShaderFormatting::new(self.minified()).push_indentation(string, indent);
	}

	fn emit_statement_end(&self, string: &mut String) {
		ShaderFormatting::new(self.minified()).push_statement_end(string);
	}

	/// Writes the platform statement that discards the fragment, without its `;`.
	fn emit_discard(&mut self, string: &mut String) {
		string.push_str("discard");
	}

	/// Writes `return ();`, without the final `;`: the platform discard, then the ordinary exit of a function that
	/// returns `return_type`. The exit is needed because a discard can demote the invocation to a helper lane that keeps
	/// running instead of ending it. See [`Self::emit_bail_exit`].
	fn emit_bail(&mut self, string: &mut String, return_type: &besl::NodeId) {
		self.emit_discard(string);
		string.push_str("; ");
		self.emit_bail_exit(string, return_type);
	}

	/// Writes the `return` that follows the discard of a bail-out: a bare `return` from a `void` function, otherwise
	/// the return of a zero value of `return_type`, which the caller computes with but whose effects never land.
	fn emit_bail_exit(&mut self, string: &mut String, return_type: &besl::NodeId) {
		self.emit_zero_return(string, return_type);
	}

	/// Writes `return` from a function that returns `return_type`, with a zero value unless it is `void`.
	fn emit_zero_return(&mut self, string: &mut String, return_type: &besl::NodeId) {
		string.push_str("return");
		if self.program().name(*return_type) != Some("void") {
			string.push(' ');
			self.emit_zero_value(string, return_type);
		}
	}

	/// Writes a zero value of the type `type`, for the return of a helper that bailed out. Every member, component,
	/// and element is zero.
	fn emit_zero_value(&mut self, string: &mut String, r#type: &besl::NodeId);

	fn emit_function_extra_parameters(
		&mut self,
		_string: &mut String,
		_node: &besl::NodeId,
		_name: &str,
		_has_previous_parameter: bool,
	) {
	}

	fn emit_function_attributes(&mut self, _string: &mut String, _node: &besl::NodeId, _name: &str) {}

	/// Writes statements that run before the body of the function `name`, right after its opening brace, such as an
	/// entry point copying a stage value its helpers read into a global. Backends without any keep the default.
	fn emit_function_prologue(&mut self, _string: &mut String, _node: &besl::NodeId, _name: &str) {}

	fn emit_function_statement_block(&mut self, string: &mut String, statements: &[besl::NodeId], indent: usize) {
		let formatting = ShaderFormatting::new(self.minified());
		emit_statement_block(string, formatting, statements, indent, |string, statement| {
			self.emit_node(string, statement)
		});
	}

	fn emit_function_call_extra_arguments(
		&mut self,
		_string: &mut String,
		_function: &besl::NodeId,
		_has_previous_argument: bool,
	) {
	}

	/// Emits the sampler a backend pairs with the texture parameter `name`, right after that parameter. Backends
	/// whose texture types carry their sampler emit nothing.
	fn emit_texture_parameter_sampler(&mut self, _string: &mut String, _name: &str) {}

	/// Emits the sampler paired with `argument`, a texture passed to a function, right after that argument, so it
	/// matches what [`Self::emit_texture_parameter_sampler`] declared.
	fn emit_texture_argument_sampler(&mut self, _string: &mut String, _argument: &besl::NodeId) {}

	/// Gives a backend the opportunity to replace call syntax for callable types such as aggregate structs.
	fn emit_function_call(&mut self, _string: &mut String, _function: &besl::NodeId, _parameters: &[besl::NodeId]) -> bool {
		false
	}

	fn emit_expression_member(&mut self, _string: &mut String, _name: besl::Name, _source: &besl::NodeId) -> bool {
		false
	}

	/// Writes `left.right` or `left[right]`. A compound base such as `(a + b)` keeps its parentheses, because member
	/// access and indexing bind tighter than any operator.
	fn emit_accessor_expression(&mut self, string: &mut String, left: &besl::NodeId, right: &besl::NodeId) {
		let program = self.program();
		self.emit_wrapped_expression(string, left);
		if program[left].node().is_indexable(program) {
			string.push('[');
			self.emit_node(string, right);
			string.push(']');
		} else {
			string.push('.');
			self.emit_node(string, right);
		}
	}

	fn emit_function_node(
		&mut self,
		string: &mut String,
		this_node: &besl::NodeId,
		name: &str,
		statements: &[besl::NodeId],
		return_type: &besl::NodeId,
		params: &[besl::NodeId],
	) {
		let program = self.program();
		self.emit_function_attributes(string, this_node, name);
		Self::emit_type_name(string, program.name(*return_type).unwrap());
		string.push(' ');
		Self::identifier(name).push_to(string);
		string.push('(');
		self.emit_function_parameters(string, params);
		self.emit_function_extra_parameters(string, this_node, name, !params.is_empty());
		ShaderFormatting::new(self.minified()).push_block_start(string);
		self.emit_function_prologue(string, this_node, name);
		self.emit_function_statement_block(string, statements, 1);
		self.emit_block_end(string);
	}

	/// The qualifier that declares a specialization aggregate, such as `const` or `static const`.
	const SPECIALIZATION_QUALIFIER: &'static str;

	/// Writes the declaration of one scalar specialization constant, without the line break.
	///
	/// `type_name` is already translated, `name` is the constant's name, `id` is the pipeline constant index, and
	/// `default` is the value, spelled for the target language, that backends without a host override use.
	/// [`Self::emit_specialization_node`] calls it.
	fn emit_specialization_constant(
		&self,
		string: &mut String,
		type_name: &str,
		name: std::fmt::Arguments<'_>,
		id: u32,
		default: &str,
	);

	/// Writes a specialization block.
	///
	/// A scalar becomes one constant at `id`. A vector becomes one constant per component, named `<name>_<field>`, at
	/// `id + component`, followed by an aggregate named `name` that collects them.
	///
	/// Backends call it for [`besl::Nodes::Specialization`] and customize it through
	/// [`Self::emit_specialization_constant`] and [`Self::SPECIALIZATION_QUALIFIER`].
	fn emit_specialization_node(&self, string: &mut String, name: &str, r#type: &besl::NodeId, id: u32) {
		let program = self.program();
		let r#type = &program[r#type];
		let besl_type_name = program.text(r#type.get_name().unwrap());
		let type_name = Self::type_identifier(besl_type_name);
		let break_str = ShaderFormatting::new(self.minified()).break_str();
		let constant = |string: &mut String, scalar: &str, constant_name: &dyn std::fmt::Display, id: u32| {
			let default = specialization_default(scalar);
			self.emit_specialization_constant(
				string,
				Self::type_from_besl(scalar),
				format_args!("{constant_name}"),
				id,
				default,
			);
			string.push_str(break_str);
		};
		// Scalars are structs without fields.
		let fields = match r#type.node() {
			besl::Nodes::Struct { fields, .. } => fields.as_slice(),
			_ => &[],
		};
		if fields.is_empty() {
			constant(string, besl_type_name, &Self::identifier(name), id);
			return;
		}

		// Declare every component at consecutive IDs after the specialization's own.
		for (component, field) in (0u32..).zip(fields) {
			if let besl::Nodes::Member {
				name: member_name,
				r#type,
				..
			} = program[field].node()
			{
				constant(
					string,
					program.name(*r#type).unwrap(),
					&format_args!("{name}_{member_name}", member_name = program.text(*member_name)),
					id + component,
				);
			}
		}

		// Collect the constants into the aggregate the shader reads.
		let _ = write!(
			string,
			"{} {type_name} {}={type_name}(",
			Self::SPECIALIZATION_QUALIFIER,
			Self::identifier(name)
		);
		let mut separator = "";
		for field in fields {
			if let besl::Nodes::Member { name: member_name, .. } = program[field].node() {
				let _ = write!(
					string,
					"{separator}{name}_{member_name}",
					member_name = program.text(*member_name)
				);
				separator = ",";
			}
		}
		string.push_str(");");
		string.push_str(break_str);
	}

	fn emit_struct_node(&mut self, string: &mut String, name: &str, fields: &[besl::NodeId], template: &Option<besl::NodeId>) {
		if template.is_some() || is_builtin_struct_type(name) {
			return;
		}

		let formatting = ShaderFormatting::new(self.minified());
		self.emit_named_struct_start(string, Self::identifier(name));
		emit_statement_block(string, formatting, fields, 1, |string, field| self.emit_node(string, field));
		self.emit_struct_declaration_end(string);
	}

	/// Emits a local variable's or a parameter's type and name.
	///
	/// The default places an array dimension on the type, as GLSL writes `float[3] values`. A backend whose
	/// language declares arrays in C position overrides this to write `float values[3]` instead.
	fn emit_variable_declaration(&mut self, string: &mut String, name: &str, type_name: &str) {
		Self::emit_type_name(string, type_name);
		string.push(' ');
		Self::identifier(name).push_to(string);
	}

	/// Writes a type and a name with an array count after the name, as C-like languages declare arrays.
	///
	/// HLSL declares every array this way, and MSL declares module constants this way. Short scalar arrays are
	/// vectors, so they keep their vector type before the name.
	fn emit_c_declaration(string: &mut String, name: &str, type_name: &str) {
		if let Some((element_type, count)) = value_array_parts(type_name) {
			let _ = write!(
				string,
				"{} {}[{count}]",
				Self::type_identifier(element_type),
				Self::identifier(name)
			);
		} else {
			Self::emit_type_name(string, type_name);
			string.push(' ');
			Self::identifier(name).push_to(string);
		}
	}

	/// Gives a backend the opportunity to replace expression syntax before portable lowering.
	fn emit_expression_override(&mut self, _string: &mut String, _expression: &besl::Expressions) -> bool {
		false
	}

	fn emit_expression_node(&mut self, string: &mut String, expression: &besl::Expressions) {
		let program = self.program();
		if self.emit_expression_override(string, expression) {
			return;
		}

		let formatting = ShaderFormatting::new(self.minified());
		match expression {
			besl::Expressions::Operator { operator, left, right } => {
				// A numeric literal beside an f16 value is cast, because GLSL does not implicitly narrow float literals to
				// float16_t. The f16 walks run only for literal operands.
				let left_as_f16 = *operator != besl::Operators::Assignment
					&& is_numeric_literal(program, left)
					&& expression_uses_f16(program, right);
				let right_as_f16 = is_numeric_literal(program, right) && expression_uses_f16(program, left);

				self.emit_operand(string, left, left_as_f16);
				string.push_str(formatting.space_str());
				string.push_str(operator.token());
				string.push_str(formatting.space_str());
				self.emit_operand(string, right, right_as_f16);
			}
			besl::Expressions::Unary { operator, operand } => {
				string.push_str(operator.token());
				self.emit_wrapped_expression(string, operand);
			}
			besl::Expressions::Ternary {
				condition,
				if_true,
				if_false,
			} => {
				// As with binary operators, a numeric literal branch beside an f16 branch is cast, because GLSL does not
				// implicitly narrow float literals to float16_t and both branches must have one type.
				let true_as_f16 = is_numeric_literal(program, if_true) && expression_uses_f16(program, if_false);
				let false_as_f16 = is_numeric_literal(program, if_false) && expression_uses_f16(program, if_true);
				self.emit_wrapped_expression(string, condition);
				string.push_str(formatting.space_str());
				string.push('?');
				string.push_str(formatting.space_str());
				self.emit_operand(string, if_true, true_as_f16);
				string.push_str(formatting.space_str());
				string.push(':');
				string.push_str(formatting.space_str());
				self.emit_operand(string, if_false, false_as_f16);
			}
			besl::Expressions::FunctionCall {
				parameters, function, ..
			} => {
				let function_ref = *function;
				if self.emit_function_call(string, &function_ref, parameters) {
					return;
				}
				let function = &program[function_ref];
				let name = program.text(function.get_name().unwrap());
				Self::emit_type_name(string, name);
				let texture_parameters: Vec<bool> = match function.node() {
					besl::Nodes::Function { params, .. } => params
						.iter()
						.map(|parameter| texture_parameter_name(program, parameter).is_some())
						.collect(),
					_ => Vec::new(),
				};
				string.push('(');
				for (index, argument) in parameters.iter().enumerate() {
					if index > 0 {
						self.emit_separator(string);
					}
					self.emit_node(string, argument);
					if texture_parameters.get(index).copied().unwrap_or(false) {
						self.emit_texture_argument_sampler(string, argument);
					}
				}
				self.emit_function_call_extra_arguments(string, &function_ref, !parameters.is_empty());
				string.push(')');
			}
			besl::Expressions::IntrinsicCall {
				intrinsic,
				arguments,
				elements,
			} => {
				self.emit_intrinsic_call(string, intrinsic, arguments, elements);
			}
			besl::Expressions::Expression { elements } => {
				for element in elements {
					self.emit_node(string, element);
				}
			}
			besl::Expressions::Macro { .. } => {}
			besl::Expressions::Member { name, source, .. } => {
				if self.emit_expression_member(string, *name, source) {
					return;
				}
				Self::identifier(program.text(*name)).push_to(string);
			}
			besl::Expressions::VariableDeclaration { name, r#type } => {
				self.emit_variable_declaration(string, program.text(*name), program.name(*r#type).unwrap());
			}
			besl::Expressions::Literal { value } => string.push_str(value),
			besl::Expressions::Return { value } => {
				string.push_str("return");
				if let Some(value) = value {
					string.push(' ');
					self.emit_node(string, value);
				}
			}
			besl::Expressions::Continue => string.push_str("continue"),
			besl::Expressions::Break => self.emit_break(string),
			besl::Expressions::Bail { return_type } => self.emit_bail(string, return_type),
			besl::Expressions::Accessor { left, right } => self.emit_accessor_expression(string, left, right),
		}
	}

	fn emit_conditional_node(
		&mut self,
		string: &mut String,
		condition: &besl::NodeId,
		statements: &[besl::NodeId],
		else_branch: Option<&besl::ElseBranch>,
	) {
		let program = self.program();
		let formatting = ShaderFormatting::new(self.minified());
		string.push_str("if(");
		self.emit_node(string, condition);
		formatting.push_block_start(string);
		self.emit_function_statement_block(string, statements, 1);

		let Some(else_branch) = else_branch else {
			self.emit_block_end(string);
			return;
		};

		string.push('}');
		string.push_str(formatting.space_str());
		string.push_str("else");

		match else_branch {
			besl::ElseBranch::If(conditional) => {
				// Emit the link directly so backend-specific conditional rewrites never apply to an `else if`.
				let conditional = &program[conditional];
				let besl::Nodes::Conditional {
					condition,
					statements,
					else_branch,
				} = conditional.node()
				else {
					unreachable!("An `else if` link always holds a conditional node");
				};
				string.push(' ');
				self.emit_conditional_node(string, condition, statements, else_branch.as_ref());
			}
			besl::ElseBranch::Block(statements) => {
				string.push_str(formatting.space_str());
				string.push('{');
				string.push_str(formatting.break_str());
				self.emit_function_statement_block(string, statements, 1);
				self.emit_block_end(string);
			}
		}
	}

	/// Emits a BESL `break`, which always leaves the innermost loop. See [`Self::when_break_depth`].
	fn emit_break(&mut self, string: &mut String) {
		if let Some(depth) = *self.when_break_depth() {
			push_when_break_flag(string, depth);
			string.push_str("=true");
			self.emit_statement_end(string);
		}
		string.push_str("break");
	}

	/// Emits a `when` on an integer as a `switch` whose cases never fall through.
	///
	/// When an arm holds a `break` for an enclosing loop, the `switch` is wrapped in a block with a flag.
	/// The arm sets the flag and leaves the `switch`, and the code after it breaks the loop, as Rust does.
	fn emit_when_node(
		&mut self,
		string: &mut String,
		scrutinee: &besl::NodeId,
		r#type: &besl::NodeId,
		arms: &[besl::WhenArm],
		default: &[besl::NodeId],
	) {
		let program = self.program();
		let formatting = ShaderFormatting::new(self.minified());
		let outer_depth = *self.when_break_depth();
		let cases = arms
			.iter()
			.map(|arm| (&arm.values[..], &arm.statements[..]))
			.chain([(&[][..], default)]);
		let flag_depth = cases
			.clone()
			.flat_map(|(_, statements)| statements)
			.any(|node| breaks_enclosing_loop(program, node))
			.then(|| outer_depth.map_or(0, |depth| depth + 1));

		if let Some(depth) = flag_depth {
			string.push('{');
			string.push_str("bool ");
			push_when_break_flag(string, depth);
			string.push_str("=false");
			self.emit_statement_end(string);
		}

		// Every target switches on a 32-bit integer, so narrower scalars and `bool` widen to `uint`.
		let (signed, widen) = match program.name(*r#type) {
			Some("i32") => (true, false),
			Some("u32") => (false, false),
			_ => (false, true),
		};
		string.push_str(if widen { "switch(uint(" } else { "switch(" });
		self.emit_node(string, scrutinee);
		if widen {
			string.push(')');
		}
		formatting.push_block_start(string);

		*self.when_break_depth() = flag_depth.or(outer_depth);
		for (values, statements) in cases {
			for &value in values {
				push_switch_label(string, value, signed);
			}
			// Only the default case has no labels.
			if values.is_empty() {
				string.push_str("default:");
			}
			// Braces scope each arm's declarations, which C++-based targets require inside a case.
			string.push('{');
			string.push_str(formatting.break_str());
			self.emit_function_statement_block(string, statements, 1);
			string.push_str("break");
			self.emit_statement_end(string);
			self.emit_block_end(string);
		}
		*self.when_break_depth() = outer_depth;
		string.push('}');

		if let Some(depth) = flag_depth {
			string.push_str("if(");
			push_when_break_flag(string, depth);
			formatting.push_block_start(string);
			// Emitted at the outer depth, so a match nested in another flagged arm forwards the break to its flag.
			self.emit_break(string);
			self.emit_statement_end(string);
			string.push_str("}}");
		}
	}

	fn emit_for_loop_node(
		&mut self,
		string: &mut String,
		initializer: &besl::NodeId,
		condition: &besl::NodeId,
		update: &besl::NodeId,
		statements: &[besl::NodeId],
	) {
		let formatting = ShaderFormatting::new(self.minified());
		string.push_str("for(");
		self.emit_node(string, initializer);
		string.push(';');
		self.emit_node(string, condition);
		string.push(';');
		self.emit_node(string, update);
		formatting.push_block_start(string);
		// A `break` in the body leaves this loop, even when the loop sits inside a `when` arm.
		let outer_depth = self.when_break_depth().take();
		self.emit_function_statement_block(string, statements, 1);
		*self.when_break_depth() = outer_depth;
		self.emit_block_end(string);
	}

	/// Wraps a node's string representation in parentheses when the node is an operator or
	/// expression, otherwise emits it directly.
	fn emit_wrapped_expression(&mut self, string: &mut String, node: &besl::NodeId) {
		let program = self.program();
		match program[node].node() {
			// A nested prefix operator is wrapped too, so `-(-x)` never prints as the decrement `--x`.
			besl::Nodes::Expression(
				besl::Expressions::Operator { .. }
				| besl::Expressions::Expression { .. }
				| besl::Expressions::Unary { .. }
				| besl::Expressions::Ternary { .. },
			) => {
				string.push('(');
				self.emit_node(string, node);
				string.push(')');
			}
			_ => self.emit_node(string, node),
		}
	}

	/// Writes one operand of an operator or a branch of a conditional value, cast to `f16` when `as_f16` is set and
	/// wrapped in parentheses when it is compound.
	fn emit_operand(&mut self, string: &mut String, value: &besl::NodeId, as_f16: bool) {
		if as_f16 {
			Self::emit_type_name(string, "f16");
			string.push('(');
			self.emit_node(string, value);
			string.push(')');
		} else {
			self.emit_wrapped_expression(string, value);
		}
	}

	/// Emits a type name with optional array dimension suffix, delegating type mapping to
	/// [`Self::type_from_besl`].
	fn emit_type_name(string: &mut String, source: &str) {
		if let Some(vector_type) = scalar_array_vector_type(source) {
			string.push_str(Self::type_from_besl(vector_type));
		} else if let Some((element_type, count)) = array_type_parts(source) {
			let _ = write!(string, "{}[{count}]", Self::type_identifier(element_type));
		} else {
			Self::type_identifier(source).push_to(string);
		}
	}

	/// Emits a function's comma-separated parameter declarations, each texture parameter followed by the sampler the
	/// backend pairs with it.
	fn emit_function_parameters(&mut self, string: &mut String, params: &[besl::NodeId]) {
		let program = self.program();
		for (index, parameter) in params.iter().enumerate() {
			if index > 0 {
				self.emit_separator(string);
			}
			self.emit_node(string, parameter);
			if let Some(name) = texture_parameter_name(program, parameter) {
				self.emit_texture_parameter_sampler(string, &name);
			}
		}
	}

	/// Emits comma-separated call arguments with the backend's formatting rules.
	fn emit_call_arguments(&mut self, string: &mut String, arguments: &[besl::NodeId]) {
		for (i, argument) in arguments.iter().enumerate() {
			if i > 0 {
				self.emit_separator(string);
			}
			self.emit_node(string, argument);
		}
	}

	/// Writes an intrinsic lowering spelled as `template`, target-language text with placeholders: `$0` to `$9` write
	/// that argument, `$*` writes every argument as [`Self::emit_call_arguments`] does, and `$,` writes the separator.
	/// `$` followed by a letter and a digit, such as `$s0`, writes that argument through
	/// [`Self::emit_template_argument`].
	///
	/// Backends write every lowering whose shape doesn't depend on the program this way, so each one reads as the
	/// code it emits.
	fn emit_template(&mut self, string: &mut String, template: &str, arguments: &[besl::NodeId]) {
		let mut rest = template;
		while let Some(start) = rest.find('$') {
			string.push_str(&rest[..start]);
			let placeholder = &rest.as_bytes()[start + 1..];
			let argument = |digit: u8| usize::from(digit - b'0');
			let length = match placeholder[0] {
				digit @ b'0'..=b'9' => {
					self.emit_node(string, &arguments[argument(digit)]);
					2
				}
				b'*' => {
					self.emit_call_arguments(string, arguments);
					2
				}
				b',' => {
					self.emit_separator(string);
					2
				}
				kind => {
					self.emit_template_argument(string, kind, arguments, argument(placeholder[1]));
					3
				}
			};
			rest = &rest[start + length..];
		}
		string.push_str(rest);
	}

	/// Writes `arguments[index]` the way the template placeholder `$<kind><index>` asks, such as the sampler paired
	/// with a texture. See [`Self::emit_template`]; backends without such placeholders keep the default.
	fn emit_template_argument(&mut self, _string: &mut String, kind: u8, _arguments: &[besl::NodeId], _index: usize) {
		unreachable!("The backend's intrinsic templates use no `${}` placeholder.", kind as char)
	}
}

#[cfg(test)]
pub mod tests {
	use utils::Extent;

	/// Returns the built-in type `name` of `program`, such as `f32`.
	pub fn builtin(program: &besl::Program, name: &str) -> besl::NodeId {
		program
			.get_child(program.root(), name)
			.unwrap_or_else(|| panic!("Expected built-in type '{name}'"))
	}

	/// Adds `members` to `program` and returns a buffer type that holds them, for bindings tests declare directly.
	pub fn buffer(program: &mut besl::Program, members: Vec<besl::Node>) -> besl::BindingTypes {
		let members = members.into_iter().map(|member| program.add(member)).collect();
		besl::BindingTypes::Buffer { members }
	}

	/// Links `script` under the declarations `program` holds. The linked program's `main` is the fixture's entry point.
	fn link<'b>(script: &str, program: besl::Program<'b>) -> besl::Program<'b> {
		besl::compile_to_besl(script, program).expect("Expected the fixture shader to link")
	}

	#[test]
	fn workgroup_storage_is_limited_to_compute_and_task_stages() {
		let builtins = besl::Builtins::new();
		let mut program = besl::compile_to_besl(
			r#"
			scratch: workgroup<f32, 64>;
			main: fn () -> void {
				scratch[thread_idx()] = 1.0;
			}
			"#,
			besl::Program::new(&builtins),
		)
		.expect("workgroup fixture should link");
		let main = program.get_main().expect("workgroup fixture should contain main");
		besl::optimization::optimize(&mut program, &main);
		let order = super::ordered_shader_nodes(&program, &main, "stage validation");

		assert!(
			super::validate_workgroup_storage_stage(
				&program,
				&super::Stages::Compute {
					local_size: Extent::square(8)
				},
				&order
			)
			.is_ok()
		);
		assert!(
			super::validate_workgroup_storage_stage(
				&program,
				&super::Stages::Task {
					local_size: Extent::line(32),
					maximum_mesh_threadgroups: 32,
				},
				&order,
			)
			.is_ok()
		);
		assert!(super::validate_workgroup_storage_stage(&program, &super::Stages::Fragment { early_fragment_tests: false }, &order).is_err());
	}

	pub fn bindings<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		link(
			r#"
		Buff: struct { member: f32 }
		buff: descriptor<{ type: Buff, binding: 0, access: read_write }>;
		image: descriptor<{ type: StorageImage<r8>, binding: 1, access: write }>;
		texture: descriptor<{ type: Texture2D, binding: 2, access: read }>;
		main: fn () -> void {
			buff;
			image;
			texture;
		}
		"#,
			besl::Program::new(builtins),
		)
	}

	/// Builds the 52-byte meshlet record, whose `vec4f` members follow 16 bytes of scalars and are followed by a
	/// `vec2u16`, to verify scalar-aligned vector storage across backends.
	pub fn vec4f_meshlet_binding<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		link(
			r#"
		Meshlet: struct {
			primitive_offset: u32,
			triangle_offset: u32,
			primitive_count: u32,
			triangle_count: u32,
			center_radius: vec4f,
			cone_apex_cutoff: vec4f,
			cone_axis: vec2u16,
		}
		Buff: struct { meshlets: Meshlet[2] }
		buff: descriptor<{ type: Buff, binding: 0, access: read }>;
		main: fn () -> void {
			let center: vec4f = buff.meshlets[1].center_radius;
			center.x;
			buff.meshlets[0].cone_apex_cutoff.w;
		}
		"#,
			besl::Program::new(builtins),
		)
	}

	/// Builds a flattened vec2u16 array binding used to verify native-width backend storage strides.
	pub fn vec2u16_array_binding<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		link(
			r#"
		Buff: struct { values: vec2u16[2] }
		buff: descriptor<{ type: Buff, binding: 0, access: read_write }>;
		main: fn () -> void { buff.values[1]; }
		"#,
			besl::Program::new(builtins),
		)
	}

	/// Builds mixed packed-u16 storage members used to verify backend alignment against the VM layout.
	pub fn mixed_vec4u16_binding<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		link(
			r#"
		Buff: struct { value: vec4u16, tail: u16 }
		buff: descriptor<{ type: Buff, binding: 0, access: read_write }>;
		main: fn () -> void { buff.value; buff.tail; }
		"#,
			besl::Program::new(builtins),
		)
	}

	/// Builds mixed f16 storage members used to verify native backend type and packing mappings.
	pub fn mixed_f16_storage_binding<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		link(
			r#"
		Buff: struct { scalar: f16, uv: vec2f16, normal: vec3f16, color: vec4f16 }
		buff: descriptor<{ type: Buff, binding: 0, access: read_write }>;
		main: fn () -> void {
			let uv32: vec2f = vec2f(0.25, 0.75);
			let uv16: vec2f16 = vec2f16(uv32);
			let sampled_uv: vec2f = vec2f(uv16);
			let weight16: f16 = f16(0.5);
			let weight32: f32 = f32(weight16);
			let literal: f16 = 0.25;
			let doubled: f16 = weight16 * 2.0;
			let scaled_uv: vec2f16 = uv16 * 2.0;
			let buffer_uv: vec2f16 = buff.uv;
			let buffer_scaled_uv: vec2f16 = buffer_uv * 2.0;
			buff.scalar;
			buff.uv;
			buff.normal;
			buff.color;
			sampled_uv;
			weight32;
			literal;
			doubled;
			scaled_uv;
			buffer_scaled_uv;
		}
		"#,
			besl::Program::new(builtins),
		)
	}

	/// Builds a mesh shader that writes one per-vertex and one per-primitive output array, used to verify where each
	/// backend declares mesh outputs.
	pub fn vertex_and_primitive_mesh_outputs<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		besl::compile_to_besl(
			r#"
			out_primitive_index: output<u32, 1, 1>;
			out_uv: vertex_output<vec2f, 2, 3>;

			main: fn () -> void {
				let lane: u32 = thread_idx();
				set_mesh_output_counts(3, 1);
				when lane < 3 {
					true => {
						set_mesh_vertex_position(lane, vec4f(f32(lane), 0.0, 0.0, 1.0));
						out_uv[lane] = vec2f(f32(lane), 1.0);
					}
					false => {}
				}
				when lane < 1 {
					true => {
						set_mesh_triangle(0, vec3u(0, 1, 2));
						out_primitive_index[0] = lane;
					}
					false => {}
				}
			}
			"#,
			besl::Program::new(builtins),
		)
		.expect("Expected mesh shader source to compile")
	}

	/// Builds packed integer vector inputs and outputs used to verify interpolation qualifiers.
	pub fn packed_u16_stage_io<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		link(
			r#"
		packed_input: input<vec2u16, 0>;
		packed_output: output<vec4u16, 1>;
		main: fn () -> void { packed_input; packed_output; }
		"#,
			besl::Program::new(builtins),
		)
	}

	pub fn same_named_buffer_member_access<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		link(
			r#"
		Meshes: struct { meshes: u32[2] }
		meshes: descriptor<{ type: Meshes, binding: 0, access: read }>;
		PixelMapping: struct { pixel_mapping: u32[2] }
		pixel_mapping: descriptor<{ type: PixelMapping, binding: 1, access: write }>;
		main: fn () -> void {
			pixel_mapping.pixel_mapping[0] = meshes.meshes[1];
		}
		"#,
			besl::Program::new(builtins),
		)
	}

	/// Builds a `main` that reads one specialization of each supported shape: `bool`, `u32`, and `f32` scalars at ids 0,
	/// 1, and 2, and a `vec3f` whose components start at id 4.
	pub fn specializations<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		let script = r#"
		main: fn () -> void {
			enabled;
			count;
			scale;
			color;
		}
		"#;

		let mut program = besl::Program::new(builtins);

		for (name, r#type, id) in [
			("enabled", "bool", 0),
			("count", "u32", 1),
			("scale", "f32", 2),
			("color", "vec3f", 4),
		] {
			let r#type = builtin(&program, r#type);
			let name = program.intern(name);
			program.add_to_root(besl::Node::specialization(name, r#type, id));
		}

		link(script, program)
	}

	/// Builds a compute `main` that reads one exact texel with `fetch`.
	pub fn texel_fetch<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		link(
			r#"
		texture: descriptor<{ type: Texture2D, binding: 0, access: read }>;
		main: fn () -> void {
			let coord: vec2u = vec2u(1, 2);
			let texel: vec4f = fetch(texture, coord);
			texel;
		}
		"#,
			besl::Program::new(builtins),
		)
	}

	/// Returns the linked program, whose `main` calls `used`, which calls `used_by_used`, and never calls `not_used`.
	pub fn cull_unused_functions<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		let script = r#"
		used_by_used: fn () -> void {}
		used: fn() -> void {
			used_by_used();
		}
		not_used: fn() -> void {}

		main: fn () -> void {
			used();
		}
		"#;

		besl::compile_to_besl(&script, besl::Program::new(builtins)).unwrap()
	}

	pub fn push_constant<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		let script = r#"
		main: fn () -> void {
			push_constant;
		}
		"#;

		let mut program = besl::Program::new(builtins);

		let u32_t = builtin(&program, "u32");
		let material_id_name = program.intern("material_id");
		let material_id = program.add(besl::Node::member(material_id_name, u32_t));
		program.add_to_root(besl::Node::push_constant(vec![material_id]));

		link(script, program)
	}

	pub fn const_variable<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
		let script = r#"
		PI: const f32 = 3.14;

		main: fn () -> void {
			PI;
		}
		"#;

		link(script, besl::Program::new(builtins))
	}
}

pub use Settings as ShaderGenerationSettings;
