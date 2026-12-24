use std::fmt::Write as _;
use std::num::NonZeroUsize;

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
		/// Runs depth/stencil tests before the shader so storage writes only hit visible fragments (forbids `depth` output).
		early_fragment_tests: bool,
	},
	/// Per-pixel stage without geometry: runs once for each pixel a screen draw covers, after the depth test unless it returns
	/// `depth`. `PlatformShaderLanguage::lower_stage` turns it into the fragment stage backends generate.
	Screen,
	/// Per-tile screen stage (`tile`×`tile` pixels, `local_size` threads): Metal tile function (no UAV needed) or compute elsewhere.
	Tile {
		tile: u32,
		local_size: Extent,
	},
	/// Ray generation shader launched per grid point (`intersect` + `invoke`).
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
			Stages::Vertex | Stages::Fragment { .. } | Stages::Screen | Stages::RayGeneration | Stages::ClosestHit => None,
		}
	}

	/// Reports whether the stage belongs to a ray tracing pipeline.
	pub(crate) fn is_ray_tracing(self) -> bool {
		matches!(self, Stages::RayGeneration | Stages::ClosestHit)
	}

	/// Reports whether the stage reads interpolated inputs (fragment only) so integer inputs get flat qualifiers.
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

/// Prefix escaping BESL identifiers that are reserved in GLSL/HLSL/MSL (see [`Identifier`]).
pub(crate) const RESERVED_IDENTIFIER_PREFIX: &str = "besl_";

/// Prefix for global bindings so same-named locals never shadow them (starts with [`RESERVED_IDENTIFIER_PREFIX`], so unreachable by user names).
pub(crate) const BINDING_GLOBAL_PREFIX: &str = "besl_binding_";

/// Formats a global binding name with [`BINDING_GLOBAL_PREFIX`] so declarations and uses agree.
pub(crate) fn binding_global(name: &str) -> impl std::fmt::Display + '_ {
	std::fmt::from_fn(move |formatter| write!(formatter, "{BINDING_GLOBAL_PREFIX}{name}"))
}

/// Escaped BESL identifier built via [`NodeEmitter::identifier`]; also prefixes names starting with [`RESERVED_IDENTIFIER_PREFIX`] to prevent collisions.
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

/// Optimizes `program` from `main` upfront so backend emission only needs a shared borrow.
pub(crate) fn optimized_for_emission<'p, 'b>(program: &'p mut besl::Program<'b>) -> &'p besl::Program<'b> {
	if let Some(main) = program.get_main() {
		besl::optimization::optimize(program, &main);
	}
	program
}

/// Returns reachable non-leaf shader nodes in emission order for an already-optimized `program` ([`optimized_for_emission`]).
pub(crate) fn ordered_shader_nodes(
	program: &besl::Program,
	main_function_node: &besl::NodeId,
	backend_name: &str,
) -> Vec<besl::NodeId> {
	assert!(
		matches!(program[main_function_node].node(), besl::Nodes::Function(_)),
		"{backend_name} shader generation requires a function node as the main function. The provided node was not a function."
	);

	let mut ordered = dependency_order(program, main_function_node);
	ordered.retain(|node| {
		let node = &program[node];
		!node.node().is_leaf()
			&& !matches!(
				node.node(),
				besl::Nodes::Conditional(_) | besl::Nodes::When(_) | besl::Nodes::ForLoop { .. }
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

/// If `member` references an indexed mesh output, passes `(output_name, per_vertex)` to `target`.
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

/// Reports whether `name` is an implicit raster builtin rather than a stage attribute.
pub(crate) fn is_raster_builtin_input(name: &str) -> bool {
	is_vertex_builtin_input(name) || is_fragment_builtin_input(name)
}

/// Reports whether a BESL input is an implicit fragment value: the primitive index or the pixel.
pub(crate) fn is_fragment_builtin_input(name: &str) -> bool {
	matches!(name, besl::PRIMITIVE_INDEX_BUILTIN | besl::PIXEL_BUILTIN)
}

/// Validates stage and type (`vec2u` for pixel, `f32` for depth, `u32` for indices/layer) of raster builtins.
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
		branch @ (besl::Nodes::Conditional(_) | besl::Nodes::When(_)) => {
			branch.branch_children().any(|node| breaks_enclosing_loop(program, node))
		}
		_ => false,
	}
}

/// Writes a `switch` case label matching the 32-bit signed (`i32`) or unsigned (`u32`) scrutinee.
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

/// True for BESL texture types (backends without combined image-samplers pair these parameters with a sampler).
pub(crate) fn is_texture_besl_type(name: &str) -> bool {
	matches!(
		name,
		"Texture2D" | "Texture3D" | "TextureCube" | "TextureCubeArray" | "ArrayTexture2D"
	)
}

/// Default literal (valid in GLSL/HLSL/MSL) for a scalar specialization constant type.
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

/// True for integer BESL types that require `flat`/`nointerpolation`/`[[flat]]` on stage I/O.
pub(crate) fn is_integer_besl_type(name: &str) -> bool {
	matches!(
		name,
		"u8" | "u16" | "u32" | "i32" | "vec2u" | "vec2u16" | "vec4u16" | "vec2i" | "vec3u" | "vec4u"
	)
}

/// Splits `element[count]` into `(element, count)`, or `None` for non-arrays.
pub(crate) fn array_type_parts(source: &str) -> Option<(&str, &str)> {
	let (element_type, count) = source.split_once('[')?;
	Some((element_type, count.trim_end_matches(']')))
}

/// Like [`array_type_parts`], but returns `None` for short scalar arrays lowered to vectors ([`scalar_array_vector_type`]).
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

	/// Settings for a `tile`×`tile` tile shader with `local_size` threads (pre-validated by `.besl.bead` parsing).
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

	/// Settings for a fragment shader with early depth/stencil tests so storage writes only hit visible fragments.
	pub fn fragment_with_early_tests() -> Settings {
		Self::from_stage(Stages::Fragment {
			early_fragment_tests: true,
		})
	}

	/// Settings for a screen shader, which a screen pipeline runs once per pixel. It tests depth before it runs unless it
	/// returns `depth`.
	pub fn screen() -> Settings {
		Self::from_stage(Stages::Screen)
	}

	pub fn vertex() -> Settings {
		Self::from_stage(Stages::Vertex)
	}

	/// Settings for a ray generation shader (pair with [`Self::closest_hit`]).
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

	/// Collapses all descriptor sets into set 0 for fused pixel chains with distinct descriptor names.
	pub(crate) fn flatten_sets(mut self, flatten_sets: bool) -> Self {
		self.flatten_sets = flatten_sets;
		self
	}
}

/// True for 16-bit floating-point BESL scalar and vector types.
pub(crate) fn is_f16_besl_type(name: &str) -> bool {
	matches!(name, "f16" | "vec2f16" | "vec3f16" | "vec4f16")
}

fn type_uses_f16(program: &besl::Program, r#type: &besl::NodeId) -> bool {
	program.name(*r#type).is_some_and(is_f16_besl_type)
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
		besl::Nodes::Struct { name, .. } => is_f16_besl_type(program.text(*name)),
		besl::Nodes::Function(function) => type_uses_f16(program, &function.return_type),
		besl::Nodes::Intrinsic {
			r#return: return_type, ..
		} => type_uses_f16(program, return_type),
		besl::Nodes::Expression(expression) => match expression {
			besl::Expressions::Member { source, .. } => expression_uses_f16(program, source),
			besl::Expressions::FunctionCall { function, .. } => expression_uses_f16(program, function),
			besl::Expressions::IntrinsicCall(call) => expression_uses_f16(program, &call.intrinsic),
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
		besl::Nodes::Expression(besl::Expressions::Literal { value }) => program.text(*value).parse::<f32>().is_ok(),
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

/// Outcome of [`NodeEmitter::emit_backend_intrinsic_pre_body`] before BESL intrinsic-body expansion runs.
pub(crate) enum IntrinsicPreBody {
	/// The backend already emitted the call directly into `string`.
	Done,
	/// Emit this template with [`NodeEmitter::emit_template`].
	Template(&'static str),
	/// Not handled pre-body; proceed to BESL body expansion and [`NodeEmitter::emit_backend_intrinsic`].
	NotHandled,
}

/// Shared code-generation helpers for GLSL, HLSL, and MSL backends.
pub(crate) trait NodeEmitter<'p> {
	/// Returns the linked program with lifetime `'p` so callers can hold node refs across `&mut self` emissions.
	fn program(&self) -> &'p besl::Program<'p>;

	/// Maps a BESL type name to the backend's native type name.
	fn type_from_besl(source: &str) -> &str;

	/// Whether the backend uses minified output.
	fn minified(&self) -> bool;

	/// True if `name` collides with a target-language keyword, builtin type, or emitter-injected name; call via [`Self::identifier`].
	fn is_reserved_identifier(name: &str) -> bool;

	/// Escapes a user identifier consistently at declarations and uses so it never collides with target keywords.
	fn identifier(name: &str) -> Identifier<'_> {
		let prefixed = name.starts_with(RESERVED_IDENTIFIER_PREFIX) || Self::is_reserved_identifier(name);
		Identifier { name, prefixed }
	}

	/// Maps a non-array BESL type to its backend spelling (built-ins via [`Self::type_from_besl`], user structs/calls via [`Self::identifier`]).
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

	/// Depth of the enclosing flagged `when` (`None` inside a loop), so `break` inside a `switch` can break the enclosing loop via a flag.
	fn when_break_depth(&mut self) -> &mut Option<usize>;

	/// Emits one BESL node; backends handle stage/binding nodes and delegate the rest to [`Self::emit_common_node`].
	fn emit_node(&mut self, string: &mut String, node: &besl::NodeId);

	/// Emits backend-independent nodes (functions, structs, specializations, statements, expressions); panics on backend-specific declarations.
	fn emit_common_node(&mut self, string: &mut String, this_node: &besl::NodeId) {
		let program = self.program();
		match program[this_node].node() {
			// A `use` and a signature only link names, and a layer's members emit where code reads them.
			besl::Nodes::Scope { .. } | besl::Nodes::Use { .. } | besl::Nodes::Layer(_) | besl::Nodes::Signature { .. } => {}
			besl::Nodes::Function(function) => self.emit_function_node(
				string,
				this_node,
				program.text(function.name),
				&function.statements,
				&function.return_type,
				&function.params,
			),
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
			besl::Nodes::Conditional(conditional) => self.emit_conditional_node(
				string,
				&conditional.condition,
				&conditional.statements,
				conditional.else_branch.as_ref(),
			),
			besl::Nodes::When(when) => {
				self.emit_when_node(string, &when.scrutinee, &when.r#type, &when.arms, &when.default)
			}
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
			| besl::Nodes::Binding(_)
			| besl::Nodes::Const { .. } => unreachable!("The backend lowers its own declarations in `emit_node`."),
		}
	}

	/// Emits a closest-hit stage value (`hit_distance`, `ray_origin`, etc.).
	fn emit_hit_value(&self, string: &mut String, name: &str);

	/// Emits backend intrinsics that must bypass BESL intrinsic-body expansion.
	fn emit_backend_intrinsic_pre_body(
		&mut self,
		string: &mut String,
		name: &str,
		arguments: &[besl::NodeId],
	) -> IntrinsicPreBody;

	/// Emits backend intrinsics that do not expand a BESL body; returns an optional template for [`Self::emit_template`].
	fn emit_backend_intrinsic(
		&mut self,
		string: &mut String,
		name: &str,
		definition: &[besl::NodeId],
		return_type: &besl::NodeId,
		arguments: &[besl::NodeId],
		elements: &[besl::NodeId],
	) -> Option<&'static str>;

	/// Emits a BESL intrinsic call: hit values, pre-body backend lowerings, BESL body expansion, then backend lowerings.
	fn emit_intrinsic_call(
		&mut self,
		string: &mut String,
		intrinsic: &besl::NodeId,
		arguments: &[besl::NodeId],
		elements: &[besl::NodeId],
	) {
		let program = self.program();
		let besl::Nodes::Intrinsic {
			name,
			elements: definition,
			r#return,
		} = program[intrinsic].node()
		else {
			unreachable!("An intrinsic call always calls an intrinsic.");
		};
		let name = program.text(*name);

		match name {
			"hit_distance"
			| "hit_custom_index"
			| "hit_geometry_index"
			| "hit_primitive_index"
			| "hit_barycentrics"
			| "ray_origin"
			| "ray_direction" => {
				self.emit_hit_value(string, name);
				return;
			}
			_ => {}
		}

		match self.emit_backend_intrinsic_pre_body(string, name, arguments) {
			IntrinsicPreBody::Done => return,
			IntrinsicPreBody::Template(template) => {
				self.emit_template(string, template, arguments);
				return;
			}
			IntrinsicPreBody::NotHandled => {}
		}

		// Every other intrinsic with a body emits its expansion.
		if definition
			.iter()
			.any(|element| !matches!(program[element].node(), besl::Nodes::Parameter { .. }))
		{
			for element in elements {
				self.emit_node(string, element);
			}
			return;
		}

		if let Some(template) = self.emit_backend_intrinsic(string, name, definition, r#return, arguments, elements) {
			self.emit_template(string, template, arguments);
		}
	}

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

	/// Emits a complete `struct <name> { <members...> };` declaration.
	fn emit_named_struct(&mut self, string: &mut String, name: impl std::fmt::Display, members: &[besl::NodeId]) {
		let formatting = ShaderFormatting::new(self.minified());
		self.emit_named_struct_start(string, name);
		emit_statement_block(string, formatting, members, 1, |string, member| self.emit_node(string, member));
		self.emit_struct_declaration_end(string);
	}

	/// Emits a workgroup-shared declaration (`<qualifier> <type> <name>[<count>];`).
	fn emit_workgroup_declaration(
		&self,
		string: &mut String,
		qualifier: &str,
		indent: usize,
		name: &str,
		format: &besl::NodeId,
		count: Option<NonZeroUsize>,
	) {
		self.emit_indentation(string, indent);
		let _ = write!(
			string,
			"{qualifier} {} {}",
			Self::type_identifier(self.program().name(*format).unwrap()),
			Self::identifier(name)
		);
		if let Some(count) = count {
			let _ = write!(string, "[{count}]");
		}
		self.emit_statement_end(string);
	}

	/// Emits a C-style constant declaration (`<qualifier> T name[N] = { ... };`) with brace-initialization for native arrays.
	fn emit_c_const_node(
		&mut self,
		string: &mut String,
		qualifier: &str,
		name: &str,
		r#type: &besl::NodeId,
		value: &besl::NodeId,
	) {
		let program = self.program();
		let type_name = program.name(*r#type).unwrap();
		string.push_str(qualifier);
		string.push(' ');
		Self::emit_c_declaration(string, name, type_name);
		string.push_str(" = ");
		// Short scalar arrays lower to vectors; only native arrays take a brace initializer.
		if let Some(elements) = array_constructor_elements(program, value) {
			string.push('{');
			self.emit_call_arguments(string, elements);
			string.push('}');
		} else {
			self.emit_node(string, value);
		}
		self.emit_statement_end(string);
	}

	/// Emits the shared task/mesh payload struct with each `task_payload` array in order so both stages match layouts.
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

	/// Emits `return ();` (discard + [`Self::emit_bail_exit`]) because discard may demote to a helper lane instead of exiting.
	fn emit_bail(&mut self, string: &mut String, return_type: &besl::NodeId) {
		self.emit_discard(string);
		string.push_str("; ");
		self.emit_bail_exit(string, return_type);
	}

	/// Emits the `return` after a bail-out discard (zero-valued for non-void helpers).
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

	/// Emits a zero-initialized value of `r#type` for a bailed-out helper's return.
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

	/// Emits optional statements right after a function's `{` (e.g., copying stage inputs to globals for helpers).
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

	/// Emits the paired sampler parameter after texture parameter `name` for backends without combined image-samplers.
	fn emit_texture_parameter_sampler(&mut self, _string: &mut String, _name: &str) {}

	/// Emits the paired sampler argument after texture `argument`, matching [`Self::emit_texture_parameter_sampler`].
	fn emit_texture_argument_sampler(&mut self, _string: &mut String, _argument: &besl::NodeId) {}

	/// Gives a backend the opportunity to replace call syntax for callable types such as aggregate structs.
	fn emit_function_call(&mut self, _string: &mut String, _function: &besl::NodeId, _parameters: &[besl::NodeId]) -> bool {
		false
	}

	fn emit_expression_member(&mut self, _string: &mut String, _name: besl::Name, _source: &besl::NodeId) -> bool {
		false
	}

	/// Emits `left.right` or `left[right]`, parenthesizing compound `left` since postfix ops bind tighter.
	fn emit_accessor_expression(&mut self, string: &mut String, left: &besl::NodeId, right: &besl::NodeId) {
		self.emit_default_accessor_expression(string, left, right);
	}

	/// Default `left.right` / `left[right]` emission for backends whose [`Self::emit_accessor_expression`] override
	/// handles backend-specific targets first and delegates the general case here.
	fn emit_default_accessor_expression(&mut self, string: &mut String, left: &besl::NodeId, right: &besl::NodeId) {
		let program = self.program();
		self.emit_wrapped_expression(string, left);
		if !matches!(
			program[right].node(),
			besl::Nodes::Expression(besl::Expressions::Member { .. })
		) {
			string.push('[');
			self.emit_node(string, right);
			string.push(']');
		} else {
			string.push('.');
			self.emit_node(string, right);
		}
	}

	/// Emits `function` under unescaped backend `name` after verifying its parameter count.
	fn emit_function_as(
		&mut self,
		string: &mut String,
		function: &besl::NodeId,
		name: &str,
		expected_parameters: usize,
	) -> Result<(), ()> {
		let program = self.program();
		let besl::Nodes::Function(function_node) = program[function].node() else {
			return Err(());
		};
		let (params, return_type, statements) = (&function_node.params, &function_node.return_type, &function_node.statements);
		if params.len() != expected_parameters {
			return Err(());
		}
		Self::emit_type_name(string, program.name(*return_type).ok_or(())?);
		let _ = write!(string, " {name}(");
		self.emit_function_parameters(string, params);
		self.emit_function_extra_parameters(string, function, name, !params.is_empty());
		ShaderFormatting::new(self.minified()).push_block_start(string);
		self.emit_function_statement_block(string, statements, 1);
		self.emit_block_end(string);
		Ok(())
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

	/// Emits one scalar specialization constant (no trailing newline) using already-translated `type_name` and `default`.
	fn emit_specialization_constant(
		&self,
		string: &mut String,
		type_name: &str,
		name: std::fmt::Arguments<'_>,
		id: u32,
		default: &str,
	);

	/// Emits a scalar specialization constant at `id`, or per-component constants at `id + component` assembled into a `SPECIALIZATION_QUALIFIER` vector.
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
		self.emit_named_struct(string, Self::identifier(name), fields);
	}

	/// Emits a local/parameter declaration (default GLSL-style `T[N] x`; override for C-style `T x[N]`).
	fn emit_variable_declaration(&mut self, string: &mut String, name: &str, type_name: &str) {
		Self::emit_type_name(string, type_name);
		string.push(' ');
		Self::identifier(name).push_to(string);
	}

	/// Emits a C-style declaration (`T name[N]` for non-vector arrays, used by HLSL and MSL constants).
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
				// Cast numeric literals paired with `f16` (GLSL doesn't implicitly narrow literals to `float16_t`).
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
				// Cast numeric literal branch paired with `f16` so both ternary branches share one type in GLSL.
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
					besl::Nodes::Function(function) => function
						.params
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
			besl::Expressions::IntrinsicCall(call) => {
				self.emit_intrinsic_call(string, &call.intrinsic, &call.arguments, &call.elements);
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
			besl::Expressions::Literal { value } => string.push_str(program.text(*value)),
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
				let besl::Nodes::Conditional(conditional) = conditional.node() else {
					unreachable!("An `else if` link always holds a conditional node");
				};
				string.push(' ');
				self.emit_conditional_node(
					string,
					&conditional.condition,
					&conditional.statements,
					conditional.else_branch.as_ref(),
				);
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

	/// Emits a non-fallthrough `switch`, wrapping with a break flag if any arm breaks an enclosing loop.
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

	/// Parenthesizes compound expressions so operator precedence and unary chains (`-(-x)`) stay intact.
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

	/// Emits an operand/branch, explicitly casting to `f16` when `as_f16` is set.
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

	/// Emits a type name (including short-array vector lowering and array suffixes) via [`Self::type_from_besl`].
	fn emit_type_name(string: &mut String, source: &str) {
		if let Some(vector_type) = scalar_array_vector_type(source) {
			string.push_str(Self::type_from_besl(vector_type));
		} else if let Some((element_type, count)) = array_type_parts(source) {
			let _ = write!(string, "{}[{count}]", Self::type_identifier(element_type));
		} else {
			Self::type_identifier(source).push_to(string);
		}
	}

	/// Emits comma-separated parameters, appending paired samplers after texture parameters.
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

	/// Expands an intrinsic `template` (`$0`–`$9` arg, `$*` all args, `$,` separator, `$<kind><digit>` via [`Self::emit_template_argument`]).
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

	/// Handles custom `$<kind><index>` placeholders for [`Self::emit_template`] (e.g., paired samplers).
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

	/// 52-byte meshlet fixture to verify scalar-aligned `vec4f`/`vec2u16` storage across backends.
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

	/// Mesh shader fixture with per-vertex and per-primitive outputs to verify backend output declarations.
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

	/// Fixture exercising `bool`/`u32`/`f32` (ids 0–2) and `vec3f` (id 4) specialization constants.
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
