use utils::hash::{HashMap, HashSet};

use super::{RAY_TRACING_STAGE_INTRINSICS, any_code_node};

/// The `Generator` struct exists to generate Metal Shading Language shaders from BESL ASTs.
///
/// Raster-stage IO uses conventional BESL names for Metal semantics. The implicit vertex values
/// `vertex_index` and `instance_index` are emitted as entry-point parameters with `[[vertex_id]]`
/// and `[[instance_id]]` instead of vertex-attribute struct fields. Fragment inputs named
/// `front_facing` are emitted as a `[[front_facing]]` entry-point parameter, and the implicit fragment value
/// `primitive_index` as a `[[primitive_id]]` one. A vertex `render_target_array_index` output is emitted as the
/// `[[render_target_array_index]]` member of `VertexOutput`. Fragment outputs named
/// `depth`, `stencil`, and `sample_mask` are emitted with their matching Metal attributes; other
/// fragment outputs are emitted as color attachments by location. Fragment shaders may also return
/// an explicit output struct directly. Integer user varyings are emitted as `[[flat]]` user attributes.
///
/// # Parameters
///
/// - `minified`: Controls compact shader output. The default is `true` in release builds.
pub struct Generator<'p> {
	/// The linked program whose nodes the generator reads.
	pub(crate) program: &'p besl::Program<'p>,
	pub(crate) minified: bool,
	pub(crate) stage_context: Option<StageContext>,
	/// The bytes of each `[[threadgroup(n)]]` argument of the last tile function generated, by index. Empty for every
	/// other stage. See [`Self::tile_threadgroup_memory`].
	pub(crate) tile_threadgroup_memory: Vec<u32>,
	/// Set while emitting a struct that a raster entry point returns. Metal rejects packed vectors in stage
	/// interfaces, so its members keep native vector types.
	pub(crate) in_stage_interface_struct: bool,
	/// Set while emitting the body of a fragment entry point that returns `FragmentOutput out`, so a bail-out returns
	/// `out` instead of nothing.
	pub(crate) in_fragment_output_body: bool,
	pub(crate) packed_mat4x3_members: Vec<besl::NodeId>,
	pub(crate) when_break_depth: Option<usize>,
	/// The hidden kernel values each emitted function needs, analyzed once per shader before emission.
	pub(crate) hidden_contexts: HashMap<besl::NodeId, HiddenContext>,
	/// The program's descriptor sets by position, each with every binding of its layout in slot order, or `None` for
	/// a set the shader takes no argument buffer for. Set `n` binds at buffer index [`ARGUMENT_BUFFER_BINDING_BASE`]
	/// plus `n`, whichever other sets the shader takes, so a layer keeps its index in every shader that takes it at
	/// that position.
	pub(crate) argument_sets: Vec<Option<Vec<besl::NodeId>>>,
	/// The argument set that holds each binding, by binding name. An input attachment has none: its value arrives as a
	/// `[[color(n)]]` parameter, so it keeps its plain name.
	pub(crate) binding_sets: HashMap<besl::Name, usize>,
	/// The input attachments code reachable from `main` reads, in set and slot order. A fragment entry point takes each
	/// as a `[[color(n)]]` parameter and forwards them to the helpers that read resources. See
	/// [`Self::emit_input_attachment_parameters`].
	pub(crate) input_attachments: Vec<besl::NodeId>,
}

/// The `HiddenContext` struct records which hidden kernel values one function forwards, so that emitting its
/// declaration and every call to it doesn't walk its body and callees again.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct HiddenContext {
	/// The function reads a binding, push constant, workgroup value, or task payload, directly or through a callee.
	pub(crate) requires_resources: bool,
	/// The function reads the subgroup lane index, directly or through a callee.
	pub(crate) uses_simd_lane_id: bool,
	/// The function reads a ray tracing stage value or calls `invoke`, directly or through a callee.
	pub(crate) uses_ray_tracing_inputs: bool,
}

/// The Metal buffer index of a ray generation kernel's shader binding table: the visible function table that holds
/// the closest hit of each record.
///
/// The Metal GHI backend binds the table at the same index.
pub(crate) const SHADER_BINDING_TABLE_BINDING_INDEX: u32 = 14;

pub(crate) const PUSH_CONSTANT_BINDING_INDEX: u32 = 15;

/// The Metal buffer index of a tile function's output extent, a `uint2`, which a tile function has no builtin for.
///
/// The Metal GHI backend binds the render pass's extent at the same index when it dispatches a tile function.
pub(crate) const TILE_EXTENT_BINDING_INDEX: u32 = 13;

/// The struct that holds one pixel of every output of a tile function: its implicit imageblock layout.
pub(crate) const TILE_OUTPUTS_STRUCT: &str = "_besl_tile_outputs";

/// The type of the imageblock a tile function and its helpers write their outputs to.
pub(crate) const TILE_BLOCK_TYPE: &str = "imageblock<_besl_tile_outputs, imageblock_layout_implicit>";

/// The Metal buffer index of a shader's first descriptor set. Each further set takes the next index.
///
/// The Metal GHI backend binds each set's argument buffer at the same indices.
pub(crate) const ARGUMENT_BUFFER_BINDING_BASE: u32 = 16;

/// The `SetArgument` struct writes the name of the entry-point parameter that carries one descriptor set, so every
/// declaration, forwarded argument, and resource reference spells it the same way.
pub(crate) struct SetArgument(pub(crate) usize);

impl std::fmt::Display for SetArgument {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		write!(formatter, "set{}", self.0)
	}
}

/// Selects the Metal address space from the buffer's declared memory class and access mode.
pub(crate) fn buffer_address_space(memory_class: besl::BufferMemoryClass, write: bool) -> &'static str {
	match (memory_class, write) {
		(_, true) => "device",
		(besl::BufferMemoryClass::Constant, false) => "constant",
		(besl::BufferMemoryClass::Device, false) => "const device",
	}
}

/// The `MeshWrite` struct is one field write into a mesh vertex or primitive at `index`.
pub(crate) struct MeshWrite {
	/// Whether the write targets a vertex instead of a primitive.
	pub(crate) per_vertex: bool,
	pub(crate) field: String,
	pub(crate) index: besl::NodeId,
	pub(crate) value: besl::NodeId,
}

#[derive(Clone, Debug)]
pub(crate) struct MeshStageContext {
	pub(crate) has_resources: bool,
	pub(crate) has_push_constant: bool,
	pub(crate) has_task_payload: bool,
	/// Mesh output fields in declaration order, each with whether it belongs to `VertexOutput` instead of
	/// `PrimitiveOutput`.
	pub(crate) mesh_output_fields: Vec<(bool, String)>,
	pub(crate) workgroups: Vec<StageWorkgroup>,
	pub(crate) maximum_vertices: u32,
	pub(crate) maximum_primitives: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct TaskStageContext {
	pub(crate) has_resources: bool,
	pub(crate) has_push_constant: bool,
	pub(crate) has_task_payload: bool,
	pub(crate) workgroups: Vec<StageWorkgroup>,
}

#[derive(Clone, Debug)]
pub(crate) struct StageWorkgroup {
	pub(crate) name: besl::Name,
	pub(crate) msl_type: String,
	pub(crate) count: Option<usize>,
}

/// The `TileStageContext` struct carries what a tile function's imageblock reads and writes need: its tile size, its
/// thread count, the number of distinct color members in `_besl_tile_outputs` (which decides whether a write must keep
/// the other members of the pixel), and the imageblock member name of each `InputAttachment` binding.
#[derive(Clone, Debug)]
pub(crate) struct TileStageContext {
	/// Pixels along each edge of a tile.
	pub(crate) tile: u32,
	/// Threads along each edge of a tile.
	pub(crate) threads: u32,
	/// Total distinct color fields in `_besl_tile_outputs` (outputs plus non-overlapping input attachments).
	pub(crate) imageblock_field_count: usize,
	/// Maps each reachable `InputAttachment` binding node to its member name in `_besl_tile_outputs`.
	pub(crate) input_attachment_fields: Vec<(besl::NodeId, String)>,
}

#[derive(Clone, Debug)]
pub(crate) struct ComputeStageContext {
	pub(crate) has_resources: bool,
	pub(crate) has_push_constant: bool,
	pub(crate) workgroups: Vec<StageWorkgroup>,
}

/// The `RayTracingStageContext` struct carries what a ray tracing stage forwards to the helpers that need it: the
/// launch point or the hit it runs for, the closest hits a ray generation shader invokes, and the resources it reads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RayTracingStageContext {
	/// Whether the stage is a closest hit, which reads a hit, instead of a ray generation shader, which reads its
	/// launch point.
	pub(crate) closest_hit: bool,
	pub(crate) has_push_constant: bool,
	/// Whether a ray generation shader calls `invoke`, so its helpers receive the shader binding table and the
	/// addresses the closest hits read.
	pub(crate) invokes: bool,
}

/// The `RasterStageContext` struct carries the flat argument buffer and the push constants into binding-dependent raster
/// helpers, and tells the entry point which invocation indices it binds. Only `main` reads the indices: `StageInput`
/// fields are reachable only through its parameter.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RasterStageContext {
	pub(crate) has_resources: bool,
	pub(crate) has_push_constant: bool,
	pub(crate) has_vertex_index: bool,
	pub(crate) has_instance_index: bool,
	/// Whether the stage is a fragment, whose entry point takes its window position as `_besl_fragment_position`.
	pub(crate) fragment: bool,
	/// Whether the fragment entry point runs only for fragments that pass the depth and stencil tests.
	pub(crate) early_fragment_tests: bool,
}

#[derive(Clone, Debug)]
pub(crate) enum StageContext {
	Compute(ComputeStageContext),
	/// A tile function is a kernel whose body follows the compute rules, plus the imageblock it writes its outputs to.
	Tile {
		compute: ComputeStageContext,
		tile: TileStageContext,
	},
	Raster(RasterStageContext),
	Task(TaskStageContext),
	Mesh(MeshStageContext),
	RayTracing(RayTracingStageContext),
}

impl StageContext {
	pub(crate) fn has_push_constant(&self) -> bool {
		match self {
			Self::Compute(context) | Self::Tile { compute: context, .. } => context.has_push_constant,
			Self::Raster(context) => context.has_push_constant,
			Self::Task(context) => context.has_push_constant,
			Self::Mesh(context) => context.has_push_constant,
			Self::RayTracing(context) => context.has_push_constant,
		}
	}

	pub(crate) fn has_resources(&self) -> bool {
		match self {
			Self::Compute(context) | Self::Tile { compute: context, .. } => context.has_resources,
			Self::Raster(context) => context.has_resources,
			Self::Task(context) => context.has_resources,
			Self::Mesh(context) => context.has_resources,
			Self::RayTracing(_) => true,
		}
	}

	pub(crate) fn workgroups(&self) -> &[StageWorkgroup] {
		match self {
			Self::Compute(context) | Self::Tile { compute: context, .. } => &context.workgroups,
			Self::Task(context) => &context.workgroups,
			Self::Mesh(context) => &context.workgroups,
			Self::Raster(_) | Self::RayTracing(_) => &[],
		}
	}

	pub(crate) fn tile(&self) -> Option<&TileStageContext> {
		match self {
			Self::Tile { tile, .. } => Some(tile),
			_ => None,
		}
	}

	pub(crate) fn mesh(&self) -> Option<&MeshStageContext> {
		match self {
			Self::Mesh(mesh) => Some(mesh),
			_ => None,
		}
	}
}

#[derive(Default)]
pub(crate) struct ClassifiedNodes<'a> {
	pub(crate) bindings: Vec<&'a besl::NodeId>,
	pub(crate) inputs: Vec<&'a besl::NodeId>,
	pub(crate) outputs: Vec<&'a besl::NodeId>,
	pub(crate) task_payloads: Vec<&'a besl::NodeId>,
	pub(crate) workgroups: Vec<&'a besl::NodeId>,
	pub(crate) declarations: Vec<&'a besl::NodeId>,
	pub(crate) functions: Vec<&'a besl::NodeId>,
	pub(crate) push_constant: Option<&'a besl::NodeId>,
}

impl<'p> Generator<'p> {
	/// Returns the bytes of each `[[threadgroup(n)]]` argument of the tile function generated last, by index, each a
	/// multiple of 16. A render pass that dispatches it reserves them in order at 16-byte-aligned offsets.
	pub fn tile_threadgroup_memory(&self) -> &[u32] {
		&self.tile_threadgroup_memory
	}

	/// Creates an MSL transpiler for `program` with the default formatting mode, after optimizing the program for
	/// emission. The transpiler reads the program until it is dropped.
	pub fn new(program: &'p mut besl::Program) -> Self {
		let program = crate::shader::generator::optimized_for_emission(program);
		Generator {
			program,
			minified: !cfg!(debug_assertions), // Minify by default in release mode
			stage_context: None,
			tile_threadgroup_memory: Vec::new(),
			in_stage_interface_struct: false,
			in_fragment_output_body: false,
			packed_mat4x3_members: Vec::new(),
			when_break_depth: None,
			hidden_contexts: HashMap::default(),
			argument_sets: Vec::new(),
			binding_sets: HashMap::default(),
			input_attachments: Vec::new(),
		}
	}

	pub fn minified(mut self, minified: bool) -> Self {
		self.minified = minified;
		self
	}

	pub(crate) fn tile_stage_context(&self) -> Option<&TileStageContext> {
		self.stage_context.as_ref().and_then(StageContext::tile)
	}

	pub(crate) fn mesh_stage_context(&self) -> Option<&MeshStageContext> {
		self.stage_context.as_ref().and_then(StageContext::mesh)
	}

	/// Returns the hidden kernel values a function forwards, as analyzed for the shader being generated.
	pub(crate) fn hidden_context(&self, function: &besl::NodeId) -> HiddenContext {
		self.hidden_contexts
			.get(function)
			.copied()
			.unwrap_or_else(|| analyze_hidden_context(self.program, function, &mut HashMap::default()))
	}
}

/// Analyzes every function in `order` once, so emitting each declaration and call site is a lookup.
pub(crate) fn analyze_hidden_contexts(program: &besl::Program, order: &[besl::NodeId]) -> HashMap<besl::NodeId, HiddenContext> {
	let mut contexts = HashMap::with_capacity_and_hasher(order.len(), Default::default());
	for node in order {
		if matches!(program[node].node(), besl::Nodes::Function { .. }) {
			analyze_hidden_context(program, node, &mut contexts);
		}
	}
	contexts
}

/// Detects whether a function's reachable AST needs backend resource parameters, the subgroup lane index, or a ray
/// tracing stage's values.
///
/// Callees are analyzed once and their results reused through `contexts`, so a call graph costs one walk per
/// function instead of one walk per call site.
fn analyze_hidden_context(
	program: &besl::Program,
	function: &besl::NodeId,
	contexts: &mut HashMap<besl::NodeId, HiddenContext>,
) -> HiddenContext {
	if let Some(context) = contexts.get(function) {
		return *context;
	}
	// Shaders can't recurse, but a placeholder keeps a malformed call graph from looping.
	contexts.insert(*function, HiddenContext::default());

	// A node already visited returns false: a true result ends the whole walk, so every finished node was false, and a
	// node still on the path is a cycle that cannot add a resource.
	fn node_requires_resource_context(
		program: &besl::Program,
		node: &besl::NodeId,
		visited: &mut besl::NodeSet,
		contexts: &mut HashMap<besl::NodeId, HiddenContext>,
	) -> bool {
		if !visited.insert(*node) {
			return false;
		}

		let mut visit = |child: &besl::NodeId| node_requires_resource_context(program, child, visited, contexts);
		match program[node].node() {
			besl::Nodes::Binding { .. }
			| besl::Nodes::TaskPayload { .. }
			| besl::Nodes::Workgroup { .. }
			| besl::Nodes::PushConstant { .. } => true,
			besl::Nodes::Scope { children, .. } | besl::Nodes::Struct { fields: children, .. } => {
				children.iter().any(&mut visit)
			}
			besl::Nodes::Function {
				params,
				return_type,
				statements,
				..
			} => params.iter().any(&mut visit) || visit(return_type) || statements.iter().any(&mut visit),
			branch @ (besl::Nodes::Conditional { .. } | besl::Nodes::When { .. }) => branch.branch_children().any(&mut visit),
			besl::Nodes::ForLoop {
				initializer,
				condition,
				update,
				statements,
			} => visit(initializer) || visit(condition) || visit(update) || statements.iter().any(&mut visit),
			besl::Nodes::Parameter { r#type, .. }
			| besl::Nodes::Member { r#type, .. }
			| besl::Nodes::Specialization { r#type, .. }
			| besl::Nodes::Input { format: r#type, .. }
			| besl::Nodes::Output { format: r#type, .. } => visit(r#type),
			besl::Nodes::Expression(expression) => match expression {
				besl::Expressions::Operator { left, right, .. } | besl::Expressions::Accessor { left, right } => {
					visit(left) || visit(right)
				}
				besl::Expressions::Unary { operand, .. } => visit(operand),
				besl::Expressions::Ternary {
					condition,
					if_true,
					if_false,
				} => visit(condition) || visit(if_true) || visit(if_false),
				// Calls use `contexts` directly, so this arm walks without the `visit` closure.
				besl::Expressions::FunctionCall {
					function, parameters, ..
				} => {
					let callee = *function;
					let callee_requires = if matches!(program[callee].node(), besl::Nodes::Function { .. }) {
						analyze_hidden_context(program, &callee, contexts).requires_resources
					} else {
						node_requires_resource_context(program, &callee, visited, contexts)
					};
					callee_requires
						|| parameters
							.iter()
							.any(|parameter| node_requires_resource_context(program, parameter, visited, contexts))
				}
				besl::Expressions::IntrinsicCall { arguments, elements, .. } => {
					arguments.iter().chain(elements).any(&mut visit)
				}
				besl::Expressions::Expression { elements } => elements.iter().any(&mut visit),
				besl::Expressions::Macro { body, .. } => visit(body),
				besl::Expressions::Member { source, .. } => visit(source),
				besl::Expressions::VariableDeclaration { r#type, .. } => visit(r#type),
				besl::Expressions::Return { value } => value.as_ref().is_some_and(&mut visit),
				besl::Expressions::Literal { .. }
				| besl::Expressions::Continue
				| besl::Expressions::Break
				| besl::Expressions::Bail { .. } => false,
			},
			_ => false,
		}
	}

	let requires_resources =
		node_requires_resource_context(program, function, &mut besl::NodeSet::for_program(program), contexts);
	// The lane index and the ray tracing stage values are kernel builtins, so every caller on the path to their use
	// must forward them. One walk finds both, and stops once it has.
	let mut uses_simd_lane_id = false;
	let mut uses_ray_tracing_inputs = false;
	any_code_node(program, function, false, &mut |node| {
		let callee = match program[node].node() {
			besl::Nodes::Expression(besl::Expressions::IntrinsicCall { intrinsic, .. }) => {
				match program.name(*intrinsic) {
					Some("subgroup_lane_index") => uses_simd_lane_id = true,
					Some(name) if RAY_TRACING_STAGE_INTRINSICS.contains(&name) => uses_ray_tracing_inputs = true,
					_ => {}
				}
				None
			}
			besl::Nodes::Expression(besl::Expressions::FunctionCall { function, .. }) => Some(*function),
			_ => None,
		};
		if let Some(callee) = callee
			&& matches!(program[callee].node(), besl::Nodes::Function { .. })
		{
			let callee = analyze_hidden_context(program, &callee, contexts);
			uses_simd_lane_id |= callee.uses_simd_lane_id;
			uses_ray_tracing_inputs |= callee.uses_ray_tracing_inputs;
		}
		uses_simd_lane_id && uses_ray_tracing_inputs
	});
	let context = HiddenContext {
		requires_resources,
		uses_simd_lane_id,
		uses_ray_tracing_inputs,
	};
	contexts.insert(*function, context);
	context
}
