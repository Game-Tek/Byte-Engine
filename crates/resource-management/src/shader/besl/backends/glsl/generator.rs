use std::fmt::Write as _;

use super::super::{ResourceAccessorKind, intrinsic_requirements, is_two, resource_accessor, resource_reference_kind};
use crate::shader::generator::{
	NodeEmitter, ShaderFormatting, ShaderGenerationSettings, Stages, emit_statement_block, is_integer_besl_type,
	is_texture_besl_type, ordered_shader_nodes,
};

pub(super) mod mesh_shading;
pub(super) mod ray_tracing;
mod reserved;

/// The specialization constant id that holds where the pipeline binds a shader's set 0. Set position `s` reads its
/// pipeline set index from id `SET_SPECIALIZATION_BASE + s`, and defaults to `s`.
///
/// The Vulkan GHI backend fills these constants with the same base, `SET_SPECIALIZATION_BASE` in
/// `ghi/src/vulkan/descriptor_heap.rs`. It sits well above the ids BESL programs give their specializations, and
/// below glslang's limit of 2047.
pub(crate) const SET_SPECIALIZATION_BASE: u32 = 1984;

/// The byte of the push data where a shader's own push constants start, after the sets' base indices.
pub(crate) const PUSH_CONSTANT_OFFSET: u32 = 128;

/// The stride, in bytes, of every resource heap alias. Each descriptor takes one 64-byte slot of the resource heap.
const RESOURCE_DESCRIPTOR_STRIDE: u32 = 64;

/// Names the push data member that holds, for each pipeline set, its resource base index in `.x` and its sampler base
/// index in `.y`.
const SET_BASES: &str = "_besl_sets";

/// Names the sampler heap alias that both application-bound and fixed samplers are read from.
const SAMPLER_HEAP: &str = "_besl_samplers";

/// Narrows 32-bit float vectors to f16 vectors through function calls, which GLSL never folds into constants.
///
/// glslang turns a narrowing of specialization constants, such as a material's static color into an `f16vec4`, into
/// `OpSpecConstantOp FConvert` on a vector, which crashes NVIDIA's Vulkan shader compiler (595.44.16 and 615.71.09)
/// during pipeline creation. A call keeps the narrowing a runtime conversion, which the compiler inlines.
/// The f16 overloads keep a conversion from an f16 vector, which BESL also allows, an identity.
const F16_VECTOR_CONVERSIONS: &str = "f16vec2 _besl_f16vec2(vec2 value){return f16vec2(value);}\n\
	f16vec3 _besl_f16vec3(vec3 value){return f16vec3(value);}\n\
	f16vec4 _besl_f16vec4(vec4 value){return f16vec4(value);}\n\
	f16vec2 _besl_f16vec2(f16vec2 value){return value;}\n\
	f16vec3 _besl_f16vec3(f16vec3 value){return value;}\n\
	f16vec4 _besl_f16vec4(f16vec4 value){return value;}\n";

/// The `Features` struct holds what a shader's reachable code needs of GLSL beyond the core language, which picks its
/// version, extensions, and prelude.
struct Features {
	f16: bool,
	subgroups: bool,
	ray_queries: bool,
	ray_tracing: bool,
	/// Fragment inputs that a mesh stage writes once per primitive.
	primitive_inputs: bool,
	/// A vertex shader writes `gl_Layer`, which core GLSL only lets a geometry shader write.
	layer_output: bool,
	/// The shader reads a descriptor, so it declares heap aliases and the sets' base indices.
	descriptors: bool,
	/// The shader samples a texture, so it declares the sampler heap alias.
	samplers: bool,
	/// The shader declares push constants, whose block also holds the sets' base indices.
	push_constants: bool,
}

/// The `Generator` struct exists to produce GLSL source for Vulkan-backed shader pipelines.
///
/// # Parameters
///
/// - `minified`: Controls compact shader output. The default is `true` in release builds.
pub struct Generator<'p> {
	/// The linked program whose nodes the generator reads.
	pub(crate) program: &'p besl::Program<'p>,
	minified: bool,
	/// The stage being generated, which decides interpolation qualifiers and workgroup storage support.
	stage: Stages,
	when_break_depth: Option<usize>,
	/// The program's `task_payload` arrays, in declaration order, which become the members of one payload struct.
	task_payloads: Vec<besl::NodeId>,
	/// One bit per set position whose pipeline index constant is already declared.
	declared_sets: u32,
	/// One bit per texture type whose resource heap alias texture parameters read is already declared.
	declared_parameter_textures: u8,
}

impl<'p> Generator<'p> {
	/// Creates a GLSL transpiler for `program` with the default formatting mode, after optimizing the program for
	/// emission. The transpiler reads the program until it is dropped.
	pub fn new(program: &'p mut besl::Program) -> Self {
		let program = crate::shader::generator::optimized_for_emission(program);
		Generator {
			program,
			minified: !cfg!(debug_assertions), // Minify by default in release mode
			stage: Stages::Vertex,
			when_break_depth: None,
			task_payloads: Vec::new(),
			declared_sets: 0,
			declared_parameter_textures: 0,
		}
	}

	pub fn minified(mut self, minified: bool) -> Self {
		self.minified = minified;
		self
	}

	/// Generates a GLSL shader from a BESL AST.
	///
	/// # Arguments
	///
	/// * `shader_compilation_settings` - The shader compilation settings.
	/// * `main_function_node` - The shader's main function node.
	///
	/// # Returns
	///
	/// The GLSL shader as a string.
	///
	/// # Panics
	///
	/// Panics if the main function node is not a function node.
	pub fn generate(
		&mut self,
		shader_compilation_settings: &ShaderGenerationSettings,
		main_function_node: &besl::NodeId,
	) -> Result<String, ()> {
		let program = self.program;
		self.stage = shader_compilation_settings.stage;
		self.declared_sets = 0;
		self.declared_parameter_textures = 0;
		let mut string = String::with_capacity(2048);
		let mut order = ordered_shader_nodes(program, main_function_node, "GLSL");
		// Every reachable descriptor is addressed through its set's base indices, so it needs a placement in a set the
		// push data holds bases for.
		let mut descriptors = false;
		let mut samplers = false;
		for node in &order {
			if let besl::Nodes::Binding { placement, r#type, .. } = program[node].node() {
				if placement.is_none_or(|placement| placement.set >= besl::MAX_DESCRIPTOR_SETS) {
					return Err(());
				}
				descriptors = true;
				samplers |= matches!(r#type, besl::BindingTypes::CombinedImageSampler { .. });
			}
		}
		let push_constants = hoist_push_constant(program, &mut order);
		crate::shader::generator::validate_workgroup_storage_stage(program, &shader_compilation_settings.stage, &order)?;
		self.task_payloads = order
			.iter()
			.filter(|node| matches!(program[*node].node(), besl::Nodes::TaskPayload { .. }))
			.cloned()
			.collect();
		crate::shader::generator::validate_raster_builtins(program, &shader_compilation_settings.stage, &order)?;
		let requirements = intrinsic_requirements(program, &order);
		let ray_queries = self.uses_ray_queries(&order, &requirements);
		let features = Features {
			// Reachable code needs native 16-bit floating-point arithmetic when it declares or converts to an f16 type.
			f16: requirements.uses_f16
				|| order.iter().any(|node| {
					matches!(program[node].node(), besl::Nodes::Struct { name, .. } if matches!(program.text(*name), "f16" | "vec2f16" | "vec3f16" | "vec4f16"))
				}),
			subgroups: requirements.uses_subgroup_intrinsics,
			ray_queries,
			ray_tracing: self.uses_ray_tracing(self.stage, &order, ray_queries),
			primitive_inputs: order
				.iter()
				.any(|node| matches!(program[node].node(), besl::Nodes::Input { per_primitive: true, .. })),
			layer_output: order.iter().any(
				|node| matches!(program[node].node(), besl::Nodes::Output { name, .. } if besl::is_render_target_array_index_output(program.text(*name))),
			),
			descriptors,
			samplers,
			push_constants,
		};
		if features.subgroups
			&& !matches!(
				shader_compilation_settings.stage,
				Stages::Compute { .. } | Stages::Task { .. } | Stages::Mesh { .. }
			) {
			return Err(());
		}

		self.generate_glsl_header_block(&mut string, shader_compilation_settings, &features);
		if features.ray_tracing {
			self.emit_ray_tracing_prelude(&mut string, &requirements);
		}

		// Ray tracing stages exchange the payload as callable data, which is declared right after the payload's struct.
		let payload = match self.stage {
			Stages::RayGeneration => super::super::invoke_payload(program, &order),
			Stages::ClosestHit => match program[main_function_node].node() {
				besl::Nodes::Function { return_type, .. } => Some(*return_type),
				_ => None,
			},
			_ => None,
		};
		let payload = payload.and_then(|payload| program[payload].get_name());
		for node in order {
			if node == *main_function_node {
				self.emit_entry_point(&mut string, &node)?;
				continue;
			}
			self.emit_node(&mut string, &node);
			if let besl::Nodes::Struct { name, .. } = program[node].node()
				&& payload == Some(*name)
			{
				self.emit_call_data(&mut string, program.text(*name));
			}
		}

		Ok(string)
	}

	/// Emits `main`, as GLSL's `main` for most stages. A closest hit and a task stage run it as a function of their
	/// own, which their entry point calls.
	fn emit_entry_point(&mut self, string: &mut String, main: &besl::NodeId) -> Result<(), ()> {
		match self.stage {
			Stages::ClosestHit => self.emit_closest_hit_entry_point(string, main),
			Stages::Task { .. } => self.emit_task_entry_point(string, main),
			_ => {
				self.emit_node(string, main);
				Ok(())
			}
		}
	}

	/// Emits the function `main` under `name`, after checking it takes `parameters` parameters. The backend owns the
	/// name, so it is written as it is rather than escaped like a user name.
	fn emit_main_as(&mut self, string: &mut String, main: &besl::NodeId, name: &str, parameters: usize) -> Result<(), ()> {
		let program = self.program;
		let node = &program[main];
		let besl::Nodes::Function {
			params,
			return_type,
			statements,
			..
		} = node.node()
		else {
			return Err(());
		};
		if params.len() != parameters {
			return Err(());
		}
		Self::emit_type_name(string, program.name(*return_type).ok_or(())?);
		let _ = write!(string, " {name}(");
		self.emit_function_parameters(string, params);
		ShaderFormatting::new(self.minified).push_block_start(string);
		self.emit_function_statement_block(string, statements, 1);
		self.emit_block_end(string);
		Ok(())
	}

	/// Emits the GLSL version, stage, extension, and layout declarations.
	fn generate_glsl_header_block(
		&self,
		glsl_block: &mut String,
		compilation_settings: &ShaderGenerationSettings,
		features: &Features,
	) {
		// Ray tracing and ray queries need GLSL 4.60. Other shaders keep 4.50, so their SPIR-V stays as it was.
		glsl_block.push_str(if features.ray_tracing {
			"#version 460 core\n"
		} else {
			"#version 450 core\n"
		});

		match compilation_settings.stage {
			Stages::Vertex => glsl_block.push_str("#pragma shader_stage(vertex)\n"),
			Stages::Fragment { early_fragment_tests } => {
				glsl_block.push_str("#pragma shader_stage(fragment)\n");
				if early_fragment_tests {
					glsl_block.push_str("layout(early_fragment_tests) in;\n");
				}
			}
			Stages::Compute { .. } => glsl_block.push_str("#pragma shader_stage(compute)\n"),
			Stages::Tile { .. } => {
				unreachable!(
					"A tile shader reaches GLSL already rewritten into a compute shader by `PlatformShaderLanguage::lower_stage`."
				)
			}
			Stages::Task { .. } => glsl_block.push_str("#pragma shader_stage(task)\n"),
			Stages::Mesh { .. } => glsl_block.push_str("#pragma shader_stage(mesh)\n"),
			Stages::RayGeneration => glsl_block.push_str("#pragma shader_stage(raygen)\n"),
			// The ray generation shader calls a hit's closest hit through the shader binding table, so it is callable.
			Stages::ClosestHit => glsl_block.push_str("#pragma shader_stage(callable)\n"),
		}

		glsl_block.push_str("#extension GL_EXT_shader_16bit_storage:require\n");
		glsl_block.push_str("#extension GL_EXT_shader_explicit_arithmetic_types:require\n");
		if features.f16 {
			glsl_block.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_float16:require\n");
		}
		glsl_block.push_str("#extension GL_EXT_nonuniform_qualifier:require\n");
		glsl_block.push_str("#extension GL_EXT_scalar_block_layout:require\n");
		glsl_block.push_str("#extension GL_EXT_buffer_reference:enable\n");
		glsl_block.push_str("#extension GL_EXT_buffer_reference2:enable\n");
		glsl_block.push_str("#extension GL_EXT_shader_image_load_formatted:enable\n");
		if features.descriptors {
			glsl_block.push_str("#extension GL_EXT_descriptor_heap:require\n");
		}
		// Read-only images are textures without a sampler, which `texelFetch` and `textureSize` read through this.
		glsl_block.push_str("#extension GL_EXT_samplerless_texture_functions:enable\n");
		if compilation_settings.stage.is_ray_tracing() {
			glsl_block.push_str("#extension GL_EXT_ray_tracing:require\n");
		}
		if features.ray_queries {
			glsl_block.push_str("#extension GL_EXT_ray_query:require\n");
		}
		// Inputs that a mesh stage writes once per primitive need the extension even in a fragment shader.
		if matches!(compilation_settings.stage, Stages::Task { .. } | Stages::Mesh { .. }) || features.primitive_inputs {
			glsl_block.push_str("#extension GL_EXT_mesh_shader:require\n");
		}
		if features.layer_output {
			glsl_block.push_str("#extension GL_ARB_shader_viewport_layer_array:require\n");
		}

		match compilation_settings.stage {
			Stages::Compute { .. } if features.subgroups => {
				glsl_block.push_str("#extension GL_KHR_shader_subgroup_basic:require\n");
				glsl_block.push_str("#extension GL_KHR_shader_subgroup_ballot:require\n");
				glsl_block.push_str("#extension GL_KHR_shader_subgroup_shuffle:require\n");
			}
			Stages::Mesh {
				maximum_vertices,
				maximum_primitives,
				..
			} => {
				let _ = writeln!(
					glsl_block,
					"layout(triangles,max_vertices={maximum_vertices},max_primitives={maximum_primitives}) out;"
				);
				// Raster positions are invariant, so a second draw over the same triangles reaches the depth a first one wrote.
				glsl_block.push_str("out gl_MeshPerVertexEXT{invariant vec4 gl_Position;}gl_MeshVerticesEXT[];\n");
			}
			// Raster positions are invariant, so a second draw over the same triangles reaches the depth a first one wrote.
			Stages::Vertex => glsl_block.push_str("invariant gl_Position;\n"),
			_ => {}
		}

		if let Some(local_size) = compilation_settings.stage.local_size() {
			let _ = writeln!(
				glsl_block,
				"layout(local_size_x={},local_size_y={},local_size_z={}) in;",
				local_size.width(),
				local_size.height(),
				local_size.depth()
			);
		}
		// `set_task_mesh_output_count` stores the grid size here for the task entry point, from any function.
		if matches!(compilation_settings.stage, Stages::Task { .. }) {
			let _ = writeln!(glsl_block, "shared uint {};", mesh_shading::TASK_MESH_COUNT);
		}

		// Buffers hold matrices as their column vectors back to back, as `ghi::pod` lays them out, which is GLSL's
		// default column-major layout.

		glsl_block.push_str("const float PI = 3.14159265359;");
		glsl_block.push_str(
			"bool _besl_is_finite(float value){return !isnan(value)&&!isinf(value);}\n\
			 bool _besl_is_normal(float value){return _besl_is_finite(value)&&abs(value)>=1.1754943508222875e-38;}\n",
		);
		if features.f16 {
			glsl_block.push_str(
				"bool _besl_is_finite(float16_t value){return !isnan(value)&&!isinf(value);}\n\
				 bool _besl_is_normal(float16_t value){return _besl_is_finite(value)&&abs(value)>=float16_t(0.00006103515625);}\n",
			);
			glsl_block.push_str(F16_VECTOR_CONVERSIONS);
		}
		let break_str = ShaderFormatting::new(self.minified).break_str();
		// A shader with push constants declares the sets' base indices in their block, where its `PushConstant` node is.
		if features.descriptors && !features.push_constants {
			let _ = write!(
				glsl_block,
				"layout(push_constant,scalar)uniform PushConstant{{uvec2 {SET_BASES}[{}];}}push_constant;{break_str}",
				besl::MAX_DESCRIPTOR_SETS
			);
		}
		// Fixed samplers and the ones the application binds share the sampler heap, at the device's sampler stride.
		if features.samplers {
			let _ = write!(
				glsl_block,
				"layout(descriptor_heap)uniform sampler {SAMPLER_HEAP}[];{break_str}"
			);
		}
		glsl_block.push_str(break_str);
	}

	/// Declares the specialization constant that holds the pipeline index of the shader's set `set`, once per shader.
	fn declare_set(&mut self, string: &mut String, set: u32) {
		if self.declared_sets & (1 << set) != 0 {
			return;
		}
		self.declared_sets |= 1 << set;
		let _ = write!(
			string,
			"layout(constant_id={})const uint _besl_set{set}={set}u;{}",
			SET_SPECIALIZATION_BASE + set,
			ShaderFormatting::new(self.minified).break_str()
		);
	}

	/// Writes the heap index of descriptor `offset` of the shader's set `set`, plus `index` when one element of an array
	/// is picked. `component` is `x` for the resource heap and `y` for the sampler heap.
	///
	/// An index any expression picks may differ across a draw, so it is marked non-uniform.
	fn emit_heap_index(&mut self, string: &mut String, set: u32, component: char, offset: u32, index: Option<&besl::NodeId>) {
		if index.is_some() {
			string.push_str("nonuniformEXT(");
		}
		let _ = write!(string, "push_constant.{SET_BASES}[_besl_set{set}].{component}+{offset}u");
		if let Some(index) = index {
			string.push_str("+(");
			self.emit_node(string, index);
			string.push_str("))");
		}
	}

	/// Writes the descriptor `binding` names, or element `index` of it when it is an array, through the variable or heap
	/// alias its declaration made. A texture the shader samples is combined with its sampler, as GLSL's texture
	/// functions take it.
	fn emit_binding_access(&mut self, string: &mut String, binding: &besl::NodeId, index: Option<&besl::NodeId>) {
		let program = self.program;
		let node = &program[binding];
		let besl::Nodes::Binding { name, r#type, .. } = node.node() else {
			unreachable!("Expected a binding node.");
		};
		match r#type {
			besl::BindingTypes::CombinedImageSampler { format, texels, .. } => {
				string.push_str(combined_sampler_type(format, texels.is_some()));
				string.push('(');
				self.emit_texture_and_sampler(string, binding, index);
				string.push(')');
			}
			// Structures, buffers, and input attachments are variables of their own, which the pipeline maps to their heap
			// slots.
			besl::BindingTypes::AccelerationStructure
			| besl::BindingTypes::Buffer { .. }
			| besl::BindingTypes::BufferArray { .. }
			| besl::BindingTypes::InputAttachment { .. } => {
				let _ = write!(string, "{}", crate::shader::generator::binding_global(program.text(*name)));
				if let Some(index) = index {
					string.push_str("[nonuniformEXT(");
					self.emit_node(string, index);
					string.push_str(")]");
				}
				// A buffer array's block holds one member with the binding's name.
				if let besl::BindingTypes::BufferArray { .. } = r#type {
					string.push('.');
					Self::identifier(program.text(*name)).push_to(string);
				}
			}
			_ => self.emit_resource_element(string, binding, index),
		}
	}

	/// Writes the acceleration structure binding `argument` names, or the element of it that `argument` picks, which
	/// the ray query helpers trace.
	fn emit_acceleration_structure(&mut self, string: &mut String, argument: &besl::NodeId) {
		let program = self.program;
		// A descriptor array element names its binding through an accessor.
		let (binding, index) = match program[argument].node() {
			besl::Nodes::Expression(besl::Expressions::Accessor { left, right }) => {
				(direct_binding(program, left), Some(*right))
			}
			_ => (direct_binding(program, argument), None),
		};
		let Some(binding) = binding else {
			unreachable!(
				"`intersect` and `trace_occlusion` take an acceleration structure binding, which semantic analysis checks."
			);
		};
		self.emit_binding_access(string, &binding, index.as_ref());
	}

	/// Writes the resource heap element of `binding`, or of its element `index`.
	fn emit_resource_element(&mut self, string: &mut String, binding: &besl::NodeId, index: Option<&besl::NodeId>) {
		let program = self.program;
		let node = &program[binding];
		let besl::Nodes::Binding {
			name,
			placement: Some(placement),
			..
		} = node.node()
		else {
			unreachable!("`generate` admits only placed bindings.");
		};
		let _ = write!(string, "{}", crate::shader::generator::binding_global(program.text(*name)));
		string.push('[');
		self.emit_heap_index(string, placement.set, 'x', placement.resource, index);
		string.push(']');
	}

	/// Writes the texture of the texture binding `binding`, or of its element `index`, then a comma and its sampler:
	/// the one the application binds in the set, or the fixed one at the sampler heap index its state decides.
	fn emit_texture_and_sampler(&mut self, string: &mut String, binding: &besl::NodeId, index: Option<&besl::NodeId>) {
		self.emit_resource_element(string, binding, index);
		string.push(',');
		string.push_str(SAMPLER_HEAP);
		string.push('[');
		self.emit_sampler_index(string, binding, index);
		string.push(']');
	}

	/// Writes the heap indices of the texture binding `binding`, or of its element `index`: its texture's resource heap
	/// index, a comma, and its sampler's sampler heap index.
	fn emit_texture_and_sampler_indices(&mut self, string: &mut String, binding: &besl::NodeId, index: Option<&besl::NodeId>) {
		let program = self.program;
		let placement = match program[binding].node() {
			besl::Nodes::Binding {
				placement: Some(placement),
				..
			} => *placement,
			_ => unreachable!("`generate` admits only placed bindings."),
		};
		self.emit_heap_index(string, placement.set, 'x', placement.resource, index);
		string.push(',');
		self.emit_sampler_index(string, binding, index);
	}

	/// Writes the sampler heap index of the sampler of the texture binding `binding`, or of its element `index`.
	fn emit_sampler_index(&mut self, string: &mut String, binding: &besl::NodeId, index: Option<&besl::NodeId>) {
		let program = self.program;
		let node = &program[binding];
		let besl::Nodes::Binding {
			r#type: besl::BindingTypes::CombinedImageSampler { sampler, .. },
			placement: Some(placement),
			..
		} = node.node()
		else {
			unreachable!("Expected a placed texture binding.");
		};
		match sampler {
			Some(sampler) => {
				let _ = write!(string, "{}u", sampler.fixed_index());
			}
			None => self.emit_heap_index(string, placement.set, 'y', placement.sampler, index),
		}
	}

	/// Declares, once per shader, the resource heap alias that a texture parameter of BESL type `type_name` reads.
	fn declare_parameter_texture(&mut self, string: &mut String, type_name: &str) {
		let texture_type = parameter_texture_type(type_name);
		let bit = match texture_type {
			"texture3D" => 1,
			"textureCube" => 2,
			"textureCubeArray" => 4,
			"texture2DArray" => 8,
			_ => 16,
		};
		if self.declared_parameter_textures & bit != 0 {
			return;
		}
		self.declared_parameter_textures |= bit;
		let _ = write!(
			string,
			"layout(descriptor_heap,descriptor_stride={RESOURCE_DESCRIPTOR_STRIDE}) uniform {texture_type} _besl_{texture_type}[];{}",
			ShaderFormatting::new(self.minified).break_str()
		);
	}

	/// Writes a texture argument of a user function as the resource heap index of the texture, a comma, and the
	/// sampler heap index of its sampler, which the parameter pair takes.
	fn emit_texture_argument(&mut self, string: &mut String, argument: &besl::NodeId) {
		let program = self.program;
		// A descriptor array element names its binding through an accessor.
		let (binding, index) = match program[argument].node() {
			besl::Nodes::Expression(besl::Expressions::Accessor { left, right }) => {
				(direct_binding(program, left), Some(*right))
			}
			_ => (direct_binding(program, argument), None),
		};
		if let Some(binding) = binding
			&& matches!(
				program[binding].node(),
				besl::Nodes::Binding {
					r#type: besl::BindingTypes::CombinedImageSampler { .. },
					..
				}
			) {
			self.emit_texture_and_sampler_indices(string, &binding, index.as_ref());
			return;
		}
		// A texture parameter passes on with the sampler it came with.
		if let Some(name) = texture_parameter(program, argument) {
			let name = Self::identifier(&name);
			let _ = write!(string, "{name},{name}_sampler");
			return;
		}
		self.emit_node(string, argument);
	}

	// Emits ordinary 2D samples, descriptor-array samples, and one selected 2D-array layer, which the three-argument
	// overload names as its last argument.
	fn emit_sample(&mut self, string: &mut String, arguments: &[besl::NodeId]) {
		if arguments.len() == 3 {
			return self.emit_template(string, "texture($0$,vec3($1$,float($2)))", arguments);
		}
		match resource_accessor(self.program, &arguments[0]) {
			Some((ResourceAccessorKind::Texture2DArrayLayer, resource, layer)) => {
				self.emit_template(string, "texture($0$,vec3($1$,float($2)))", &[resource, arguments[1], layer])
			}
			_ => self.emit_template(string, "texture($0$,$1)", arguments),
		}
	}

	/// Writes the extent of `image` as an `ivec2`: `textureSize` for a `sampled` texture and `imageSize` for a storage
	/// image.
	fn emit_image_size(&mut self, string: &mut String, image: &besl::NodeId, sampled: bool) {
		string.push_str(if sampled { "textureSize(" } else { "imageSize(" });
		// A layer of a `StorageImageArray` has its array's size, without the layer count GLSL adds as `z`.
		let layered = besl::layered_image_access(self.program, image);
		self.emit_node(string, layered.as_ref().map_or(image, |(image, _)| image));
		string.push_str(if sampled { ",0)" } else { ")" });
		if layered.is_some() {
			string.push_str(".xy");
		}
	}

	/// Emits `image`, an image intrinsic's resource argument, followed by its texel coordinate `coord`: `image,
	/// ivec2(coord)`, or `image, ivec3(ivec2(coord), int(layer))` for a layer of a `StorageImageArray`, whose array
	/// GLSL declares as one `image2DArray`.
	fn emit_image_and_coord(&mut self, string: &mut String, image: &besl::NodeId, coord: &besl::NodeId) {
		match besl::layered_image_access(self.program, image) {
			Some((image, layer)) => self.emit_template(string, "$0$,ivec3(ivec2($1),int($2))", &[image, *coord, layer]),
			None => self.emit_template(string, "$0$,ivec2($1)", &[*image, *coord]),
		}
	}
}

/// Reports whether `image`, an image intrinsic's argument, names a sampled image or one element of an array of them.
/// GLSL declares those as textures without a sampler, which `texelFetch` and `textureSize` read.
fn reads_sampled_image(program: &besl::Program, image: &besl::NodeId) -> bool {
	besl::referenced_binding(program, image).is_some_and(|binding| {
		matches!(program[binding].node(), besl::Nodes::Binding { r#type, read, write, .. } if r#type.is_sampled_image(*read, *write))
	})
}

/// Returns the binding `node` names directly, as a reference to it, without an accessor in between.
fn direct_binding(program: &besl::Program, node: &besl::NodeId) -> Option<besl::NodeId> {
	match program[node].node() {
		besl::Nodes::Binding { .. } => Some(*node),
		besl::Nodes::Expression(besl::Expressions::Member { source, .. })
			if matches!(program[source].node(), besl::Nodes::Binding { .. }) =>
		{
			Some(*source)
		}
		_ => None,
	}
}

/// Reports whether the assignment target `target` names the vertex layer output, which GLSL writes through
/// `gl_Layer`.
fn writes_render_target_array_index(program: &besl::Program, target: &besl::NodeId) -> bool {
	match program[target].node() {
		besl::Nodes::Expression(besl::Expressions::Expression { elements }) if elements.len() == 1 => {
			writes_render_target_array_index(program, &elements[0])
		}
		besl::Nodes::Expression(besl::Expressions::Member { source, .. }) => matches!(
			program[source].node(),
			besl::Nodes::Output { name, count: None, .. } if besl::is_render_target_array_index_output(program.text(*name))
		),
		_ => false,
	}
}

/// Returns the name of the texture parameter `node` names, as a reference to it.
fn texture_parameter(program: &besl::Program, node: &besl::NodeId) -> Option<String> {
	let node = &program[node];
	let besl::Nodes::Expression(besl::Expressions::Member { source, .. }) = node.node() else {
		return None;
	};
	let source = &program[source];
	let besl::Nodes::Parameter { name, r#type } = source.node() else {
		return None;
	};
	program
		.name(*r#type)
		.is_some_and(is_texture_besl_type)
		.then(|| program.text(*name).to_owned())
}

/// Moves the push constant block, and the structs its members name, to the front of `order`, and returns whether the
/// program has one.
///
/// The block holds the sets' base indices that every descriptor access reads, so it has to be declared before any
/// function that reads a descriptor. `order` lists dependencies first, so moving a dependency-closed group to the front
/// keeps every node after what it names.
fn hoist_push_constant(program: &besl::Program, order: &mut Vec<besl::NodeId>) -> bool {
	/// Appends `node`'s struct dependencies, then `node`, to `group`, once each.
	fn collect(program: &besl::Program, node: &besl::NodeId, group: &mut Vec<besl::NodeId>) {
		if group.contains(node) {
			return;
		}
		match program[node].node() {
			besl::Nodes::PushConstant { members: children } | besl::Nodes::Struct { fields: children, .. } => {
				children.iter().for_each(|child| collect(program, child, group))
			}
			besl::Nodes::Member { r#type, .. } => collect(program, r#type, group),
			_ => {}
		}
		group.push(*node);
	}

	let Some(push_constant) = order
		.iter()
		.find(|node| matches!(program[**node].node(), besl::Nodes::PushConstant { .. }))
		.cloned()
	else {
		return false;
	};
	let mut group = Vec::new();
	collect(program, &push_constant, &mut group);
	// Only emitted nodes move; members and built-in types are not in `order`.
	group.retain(|node| order.contains(node));
	order.retain(|node| !group.contains(node));
	group.append(order);
	*order = group;
	true
}

/// Returns the BESL type a stage input or output of type `besl_type` is declared as between stages.
///
/// Vulkan passes 16-bit values between stages only on devices with `storageInputOutput16`, which NVIDIA GPUs lack,
/// and 8-bit values on none, so narrow inputs and outputs travel as their 32-bit types. Writes widen implicitly, and
/// reads narrow back; see `emit_expression_member`.
fn interface_type(besl_type: &str) -> &str {
	match besl_type {
		"f16" => "f32",
		"vec2f16" => "vec2f",
		"vec3f16" => "vec3f",
		"vec4f16" => "vec4f",
		"u8" | "u16" => "u32",
		"vec2u16" => "vec2u",
		"vec3u16" => "vec3u",
		"vec4u16" => "vec4u",
		other => other,
	}
}

/// Returns how a texture of BESL shape `format` is declared in the resource heap: as a texture without its sampler,
/// with unsigned texels when `unsigned` says it is an integer texture.
fn texture_declaration(format: &str, unsigned: bool) -> &'static str {
	match (format, unsigned) {
		("Texture3D", true) => "uniform utexture3D",
		(_, true) => "uniform utexture2D",
		("Texture3D", false) => "uniform texture3D",
		("TextureCube", false) => "uniform textureCube",
		("TextureCubeArray", false) => "uniform textureCubeArray",
		("ArrayTexture2D", false) => "uniform texture2DArray",
		(_, false) => "uniform texture2D",
	}
}

/// Returns the GLSL texture type that a texture parameter of BESL type `type_name` reads its texture as.
fn parameter_texture_type(type_name: &str) -> &'static str {
	match type_name {
		"Texture3D" => "texture3D",
		"TextureCube" => "textureCube",
		"TextureCubeArray" => "textureCubeArray",
		"ArrayTexture2D" => "texture2DArray",
		_ => "texture2D",
	}
}

/// Returns the GLSL sampler type that combines a texture of BESL shape `format` with a sampler. An integer texture,
/// which `unsigned` marks, takes the type whose reads return unsigned vectors.
fn combined_sampler_type(format: &str, unsigned: bool) -> &'static str {
	match (format, unsigned) {
		("Texture3D", true) => "usampler3D",
		(_, true) => "usampler2D",
		("Texture3D", false) => "sampler3D",
		("TextureCube", false) => "samplerCube",
		("TextureCubeArray", false) => "samplerCubeArray",
		("ArrayTexture2D", false) => "sampler2DArray",
		(_, false) => "sampler2D",
	}
}

impl<'p> NodeEmitter<'p> for Generator<'p> {
	fn program(&self) -> &'p besl::Program<'p> {
		self.program
	}

	/// Translates BESL intrinsic type names to GLSL type names, such as `vec2f` to `vec2`.
	fn type_from_besl(source: &str) -> &str {
		match source {
			"void" => "void",
			"atomicu32" => "uint32_t",
			"atomici32" => "int32_t",
			"vec2f16" => "f16vec2",
			"vec3f16" => "f16vec3",
			"vec4f16" => "f16vec4",
			"vec2f" => "vec2",
			"vec2u" => "uvec2",
			"vec2i" => "ivec2",
			"vec2u16" => "u16vec2",
			"vec3u16" => "u16vec3",
			"vec4u16" => "u16vec4",
			"vec3u" => "uvec3",
			"vec4u" => "uvec4",
			"vec3f" => "vec3",
			"vec4f" => "vec4",
			"mat2f" => "mat2",
			"mat3f" => "mat3",
			"mat4f" => "mat4",
			"mat4x3f" => "mat4x3",
			"f16" => "float16_t",
			"f32" => "float",
			"u8" => "uint8_t",
			"u16" => "uint16_t",
			"u32" => "uint32_t",
			"i32" => "int32_t",
			// A texture parameter takes the texture's resource heap index, followed by its sampler's sampler heap index;
			// see `emit_texture_parameter_sampler`. glslang can't pass a heap alias's element to a function.
			"Texture2D" | "Texture3D" | "TextureCube" | "TextureCubeArray" | "ArrayTexture2D" => "uint",
			_ => source,
		}
	}
	const SPECIALIZATION_QUALIFIER: &'static str = "const";
	fn emit_specialization_constant(
		&self,
		string: &mut String,
		type_name: &str,
		name: std::fmt::Arguments<'_>,
		id: u32,
		default: &str,
	) {
		let _ = write!(string, "layout(constant_id={id})const {type_name} {name}={default};");
	}
	fn minified(&self) -> bool {
		self.minified
	}
	/// GLSL has no zero initializer for structs, so a struct the shader declares is built from its members' zero
	/// values. Scalars, vectors, and matrices convert `0`.
	fn emit_zero_value(&mut self, string: &mut String, r#type: &besl::NodeId) {
		let program = self.program;
		let name = program.name(*r#type).unwrap_or("void");
		// Built-in vectors are structs of their components too, but they translate to a GLSL name and convert `0`.
		let fields = match program[r#type].node() {
			besl::Nodes::Struct { fields, .. } if !fields.is_empty() && Self::type_from_besl(name) == name => fields,
			_ => {
				Self::emit_type_name(string, name);
				string.push_str("(0)");
				return;
			}
		};
		Self::emit_type_name(string, name);
		string.push('(');
		let members = fields.iter().filter_map(|field| match program[field].node() {
			besl::Nodes::Member { r#type, count, .. } => Some((r#type, count)),
			_ => None,
		});
		for (index, (r#type, count)) in members.enumerate() {
			if index > 0 {
				string.push(',');
			}
			match count {
				// An array member takes an array constructor of zero elements.
				Some(count) => {
					let element = program.name(*r#type).unwrap_or("void");
					Self::emit_type_name(string, element);
					let _ = write!(string, "[{count}](");
					for element_index in 0..count.get() {
						if element_index > 0 {
							string.push(',');
						}
						self.emit_zero_value(string, r#type);
					}
					string.push(')');
				}
				None => self.emit_zero_value(string, r#type),
			}
		}
		string.push(')');
	}
	fn when_break_depth(&mut self) -> &mut Option<usize> {
		&mut self.when_break_depth
	}
	fn is_reserved_identifier(name: &str) -> bool {
		reserved::is_reserved(name)
	}
	// Keep the intrinsic table contiguous so unsupported names cannot silently drift between GLSL call forms.
	#[allow(clippy::too_many_lines)]
	fn emit_intrinsic_call(
		&mut self,
		string: &mut String,
		intrinsic: &besl::NodeId,
		arguments: &[besl::NodeId],
		elements: &[besl::NodeId],
	) {
		let program = self.program;
		let besl::Nodes::Intrinsic {
			name,
			elements: definition,
			r#return,
		} = program[intrinsic].node()
		else {
			unreachable!("An intrinsic call always calls an intrinsic.");
		};
		let name = program.text(*name);

		let template = match name {
			// Ray tracing stage values are built-in variables, or members of the hit a closest hit shades. See
			// `ray_tracing.rs`.
			"launch_index" => "gl_LaunchIDEXT",
			"launch_size" => "gl_LaunchSizeEXT",
			"hit_distance"
			| "hit_custom_index"
			| "hit_geometry_index"
			| "hit_primitive_index"
			| "hit_barycentrics"
			| "ray_origin"
			| "ray_direction" => return Self::emit_hit_value(string, name),
			// These call the helpers the ray tracing prelude and the callable data declare.
			"intersect" => "_besl_intersect($a0$,$1$,$2$,$3$,$4$,$5)",
			"trace_occlusion" => "_besl_trace_occlusion($a0$,$1$,$2$,$3$,$4$,$5)",
			"invoke" => "_besl_invoke($*)",
			// Texture lowerings bypass intrinsic bodies.
			"sample" => return self.emit_sample(string, arguments),
			"sample_texture_2d_array_grad" => "textureGrad($g0$,$2$,$3$,$4)",
			"gather" if arguments.len() == 3 => "textureGather($0$,vec3($1$,float($2)))",
			"gather" => "textureGather($0$,$1)",
			"texture_lod" | "downsample_min" | "downsample_max" => {
				self.emit_template(
					string,
					match arguments.len() {
						4 => "textureLod($0$,vec3($1$,float($2))$,$3)",
						3 => "textureLod($0$,$1$,$2)",
						_ => "textureLod($0$,$1$,0.0)",
					},
					arguments,
				);
				if name != "texture_lod" {
					string.push_str(".x");
				}
				return;
			}
			"texture_cube_array_lod" => "textureLod($0$,vec4($1$,float($2))$,$3)",
			// Every other intrinsic with a body emits its expansion.
			_ if definition
				.iter()
				.any(|element| !matches!(program[element].node(), besl::Nodes::Parameter { .. })) =>
			{
				for element in elements {
					self.emit_node(string, element);
				}
				return;
			}
			// A sampled image is a texture without a sampler, which `texelFetch` reads like a fetch.
			"image_load_u32" if reads_sampled_image(program, &arguments[0]) => "texelFetch($c0,0).x",
			"image_load" if reads_sampled_image(program, &arguments[0]) => "texelFetch($c0,0)",
			"fetch" if arguments.len() == 3 => "texelFetch($0$,ivec3(ivec2($1),int($2)),0)",
			"fetch" => "texelFetch($0$,ivec2($1),0)",
			// A subpass input reads the fragment's own pixel. An `r32ui` attachment's texel is the `x` of a `uvec4`.
			"load" if program.name(*r#return) == Some("vec4u") => "uvec4(subpassLoad($0).x,0u,0u,0u)",
			"load" => "subpassLoad($0)",
			"texture_size" => "uvec2($t0)",
			"image_size" => "uvec2($z0)",
			"image_load" => "imageLoad($c0)",
			"image_load_u32" => "imageLoad($c0).x",
			"write" => "imageStore($c0$,$2)",
			"image_atomic_or" => "imageAtomicOr($c0$,$2)",
			"image_atomic_max" => "imageAtomicMax($c0$,$2)",
			"write_u32" => "imageStore($c0$,uvec4($2))",
			"guard_image_bounds" => "if($1.x>=uint($z0.x)||$1.y>=uint($z0.y)){return;}",
			"pow" if arguments.len() == 2 && is_two(program, &arguments[0]) => "exp2($1)",
			// findLSB returns -1 for zero, which converts to BESL's 0xFFFFFFFF.
			"find_lsb" => "uint(findLSB($*))",
			// bitCount returns a signed count.
			"bit_count" => "uint(bitCount($*))",
			"float_bits_to_uint" => "floatBitsToUint($*)",
			"uint_bits_to_float" => "uintBitsToFloat($*)",
			"sincos" => "vec2(sin($0), cos($0))",
			"round_to_i32" => "ivec2(round($0))",
			"atomic_sub" => "atomicAdd($0$,-($1))",
			"atomic_load" if program.name(*r#return) == Some("i32") => "atomicAdd($0$,0)",
			"atomic_load" => "atomicAdd($0$,0u)",
			// A fragment's invocation coordinate is the pixel it covers.
			"thread_id" if matches!(self.stage, Stages::Fragment { .. }) => "uvec2(gl_FragCoord.xy)",
			"thread_id" => "uvec2(gl_GlobalInvocationID.xy)",
			"thread_layer" => "uint(gl_GlobalInvocationID.z)",
			"thread_position" => "uint(gl_GlobalInvocationID.x)",
			"thread_idx" => "uint(gl_LocalInvocationIndex)",
			"subgroup_lane_index" => "gl_SubgroupInvocationID",
			"threadgroup_position" => "uint(gl_WorkGroupID.x)",
			"subgroup_ballot_any" => "any(notEqual($0, uvec4(0u)))",
			"subgroup_ballot_and_not" => "($0 & ~$1)",
			"subgroup_exclusive_count" => "subgroupBallotExclusiveBitCount(subgroupBallot($0))",
			"workgroup_barrier" => "barrier()",
			// The task entry point emits the mesh grid from this count once `main` returns. See `mesh_shading.rs`.
			"set_task_mesh_output_count" => {
				let _ = write!(string, "{}=", mesh_shading::TASK_MESH_COUNT);
				return self.emit_node(string, &arguments[0]);
			}
			"set_mesh_vertex_position" => "gl_MeshVerticesEXT[$0].gl_Position = $1",
			"set_mesh_triangle" => "gl_PrimitiveTriangleIndicesEXT[$0] = $1",
			"set_mesh_primitive_render_target_array_index" => "gl_MeshPrimitivesEXT[$0].gl_Layer = int($1)",
			// Every other intrinsic is a GLSL call, renamed where GLSL spells the operation differently.
			_ => {
				string.push_str(match name {
					"atan2" => "atan",
					"dfdx" => "dFdx",
					"dfdy" => "dFdy",
					"is_nan" => "isnan",
					"is_infinite" => "isinf",
					"is_finite" => "_besl_is_finite",
					"is_normal" => "_besl_is_normal",
					"u32" => "uint",
					// Narrowing to an f16 vector goes through a function; see `F16_VECTOR_CONVERSIONS`.
					"vec2f16" => "_besl_f16vec2",
					"vec3f16" => "_besl_f16vec3",
					"vec4f16" => "_besl_f16vec4",
					"f32" | "f16" | "u16" | "u8" | "vec2f" | "vec3f" | "vec4f" => Self::type_from_besl(name),
					"subgroup_ballot" => "subgroupBallot",
					"subgroup_ballot_find_lsb" => "subgroupBallotFindLSB",
					"subgroup_ballot_count" => "subgroupBallotBitCount",
					"subgroup_broadcast_u32" | "subgroup_broadcast_f32" => "subgroupBroadcast",
					"subgroup_shuffle_xor_f32" => "subgroupShuffleXor",
					"set_mesh_output_counts" => "SetMeshOutputsEXT",
					// GLSL has no atomic store, so a store is an exchange whose result is dropped.
					"atomic_exchange" | "atomic_store" => "atomicExchange",
					"atomic_add" => "atomicAdd",
					"atomic_min" => "atomicMin",
					"atomic_max" => "atomicMax",
					"atomic_and" => "atomicAnd",
					"atomic_or" => "atomicOr",
					"atomic_xor" => "atomicXor",
					"atomic_compare_exchange" => "atomicCompSwap",
					name => name,
				});
				"($*)"
			}
		};
		self.emit_template(string, template, arguments);
	}
	/// Writes the GLSL forms of an image or texture argument: `$a` an acceleration structure, `$g` the texture of a
	/// texture array at the index the next argument holds, `$c` an image followed by the coordinate the next argument
	/// holds, and `$t` and `$z` the extent of a texture and of an image.
	fn emit_template_argument(&mut self, string: &mut String, kind: u8, arguments: &[besl::NodeId], index: usize) {
		let argument = &arguments[index];
		match kind {
			b'a' => self.emit_acceleration_structure(string, argument),
			b'g' => {
				let Some(textures) = direct_binding(self.program, argument) else {
					unreachable!("`sample_texture_2d_array_grad` takes an array of textures as its first argument.");
				};
				self.emit_binding_access(string, &textures, Some(&arguments[index + 1]));
			}
			b'c' => self.emit_image_and_coord(string, argument, &arguments[index + 1]),
			b't' => self.emit_image_size(string, argument, true),
			b'z' => {
				let sampled = reads_sampled_image(self.program, argument);
				self.emit_image_size(string, argument, sampled)
			}
			_ => unreachable!("GLSL intrinsic templates use no `${}` placeholder.", kind as char),
		}
	}
	fn emit_texture_parameter_sampler(&mut self, string: &mut String, name: &str) {
		self.emit_separator(string);
		let _ = write!(string, "uint {}_sampler", Self::identifier(name));
	}
	/// Replaces a call to a function with texture parameters, whose arguments each pass a texture and its sampler.
	fn emit_function_call(&mut self, string: &mut String, function: &besl::NodeId, parameters: &[besl::NodeId]) -> bool {
		let program = self.program;
		let function = &program[function];
		let besl::Nodes::Function { name, params, .. } = function.node() else {
			return false;
		};
		let takes_texture = |parameter: &besl::NodeId| match program[parameter].node() {
			besl::Nodes::Parameter { r#type, .. } => program.name(*r#type).is_some_and(is_texture_besl_type),
			_ => false,
		};
		if !params.iter().any(takes_texture) {
			return false;
		}
		Self::emit_type_name(string, program.text(*name));
		string.push('(');
		for (index, argument) in parameters.iter().enumerate() {
			if index > 0 {
				self.emit_separator(string);
			}
			if params.get(index).is_some_and(takes_texture) {
				self.emit_texture_argument(string, argument);
			} else {
				self.emit_node(string, argument);
			}
		}
		string.push(')');
		true
	}
	fn emit_expression_override(&mut self, string: &mut String, expression: &besl::Expressions) -> bool {
		let program = self.program;
		let besl::Expressions::Operator {
			operator: besl::Operators::Assignment,
			left,
			right,
		} = expression
		else {
			return false;
		};
		if !writes_render_target_array_index(program, left) {
			return false;
		}
		// `gl_Layer` is an `int`, and GLSL doesn't convert the `u32` layer a vertex shader returns implicitly.
		let space = ShaderFormatting::new(self.minified).space_str();
		let _ = write!(string, "gl_Layer{space}={space}int(");
		self.emit_node(string, right);
		string.push(')');
		true
	}
	fn emit_expression_member(&mut self, string: &mut String, name: besl::Name, source: &besl::NodeId) -> bool {
		let program = self.program;
		// A descriptor lives in the heap, at its set's base index plus its offset in the set.
		if matches!(program[source].node(), besl::Nodes::Binding { .. }) {
			self.emit_binding_access(string, source, None);
			return true;
		}
		// A texture parameter holds heap indices, which a texture function reads through the heap aliases of its type.
		// A caller may pass an element any expression picks, so the indices may differ across a draw.
		if let besl::Nodes::Parameter { r#type, .. } = program[source].node()
			&& let Some(type_name) = program.name(*r#type)
			&& is_texture_besl_type(type_name)
		{
			let parameter = Self::identifier(program.text(name));
			let _ = write!(
				string,
				"{}(_besl_{}[nonuniformEXT({parameter})],{SAMPLER_HEAP}[nonuniformEXT({parameter}_sampler)])",
				// A function's texture parameter never holds an integer texture; the lexer rejects the call.
				combined_sampler_type(type_name, false),
				parameter_texture_type(type_name),
			);
			return true;
		}
		let source = &program[source];
		match source.node() {
			besl::Nodes::Input {
				name: input_name,
				format,
				..
			} if name == *input_name => match program.text(name) {
				besl::VERTEX_INDEX_BUILTIN => string.push_str("uint(gl_VertexIndex)"),
				besl::INSTANCE_INDEX_BUILTIN => string.push_str("uint(gl_InstanceIndex)"),
				besl::PRIMITIVE_INDEX_BUILTIN => string.push_str("uint(gl_PrimitiveID)"),
				// Vulkan's window coordinates start at the top-left pixel, whose center is (0.5, 0.5).
				besl::PIXEL_BUILTIN => string.push_str("uvec2(gl_FragCoord.xy)"),
				_ => {
					// A narrow input arrives widened, so reading it narrows it back to the type the shader declared.
					let format = &program[format];
					let besl_type = program.text(format.get_name().unwrap());
					if interface_type(besl_type) == besl_type {
						return false;
					}
					let _ = write!(string, "{}(", Self::type_from_besl(besl_type));
					Self::identifier(program.text(name)).push_to(string);
					string.push(')');
				}
			},
			besl::Nodes::Output {
				name: output_name,
				count: None,
				..
			} if self.stage.interpolates_outputs() && name == *output_name && besl::is_position_output(program.text(name)) => {
				string.push_str("gl_Position");
			}
			besl::Nodes::Output {
				name: output_name,
				count: None,
				..
			} if matches!(self.stage, Stages::Fragment { .. }) && name == *output_name && besl::is_fragment_depth_output(program.text(name)) => {
				string.push_str("gl_FragDepth");
			}
			// Every task payload array is a member of the one payload variable.
			besl::Nodes::TaskPayload { .. } => {
				let _ = write!(string, "{}.", mesh_shading::TASK_PAYLOAD);
				Self::identifier(program.text(name)).push_to(string);
			}
			_ => return false,
		}
		true
	}
	fn emit_accessor_expression(&mut self, string: &mut String, left: &besl::NodeId, right: &besl::NodeId) {
		let program = self.program;
		// An element of a descriptor array is the heap element its index picks past the array's first one.
		if let Some(binding) = direct_binding(program, left)
			&& matches!(program[binding].node(), besl::Nodes::Binding { count: Some(_), .. })
		{
			self.emit_binding_access(string, &binding, Some(right));
			return;
		}
		self.emit_wrapped_expression(string, left);
		if !matches!(
			program[right].node(),
			besl::Nodes::Expression(besl::Expressions::Member { .. })
		) && program[left].node().is_indexable(program)
		{
			string.push('[');
			self.emit_node(string, right);
			string.push(']');
		} else {
			string.push('.');
			self.emit_node(string, right);
		}
	}

	// Lowers the nodes whose GLSL form is this backend's own, such as bindings and stage interfaces, and passes
	// every other node to `NodeEmitter::emit_common_node`.
	#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
	fn emit_node(&mut self, string: &mut String, this_node: &besl::NodeId) {
		let program = self.program;
		let node = &program[this_node];
		let formatting = ShaderFormatting::new(self.minified);

		let break_char = formatting.break_str();
		let space_char = formatting.space_str();

		match node.node() {
			besl::Nodes::Function {
				name,
				statements,
				return_type,
				params,
				..
			} => {
				// Texture parameters read the heap aliases of their types, which are declared before the function.
				for parameter in params {
					if let besl::Nodes::Parameter { r#type, .. } = program[parameter].node()
						&& let Some(type_name) = program.name(*r#type)
						&& is_texture_besl_type(type_name)
					{
						self.declare_parameter_texture(string, type_name);
					}
				}
				self.emit_function_node(string, this_node, program.text(*name), statements, return_type, params)
			}
			// The sets' base indices come first, and the program's own members start at `PUSH_CONSTANT_OFFSET`.
			besl::Nodes::PushConstant { members } => {
				let _ = write!(
					string,
					"layout(push_constant,{space_char}scalar){space_char}uniform PushConstant{space_char}{{{break_char}"
				);
				formatting.push_indentation(string, 1);
				let _ = write!(string, "uvec2 {SET_BASES}[{}]", besl::MAX_DESCRIPTOR_SETS);
				formatting.push_statement_end(string);
				let mut first = true;
				emit_statement_block(string, formatting, members, 1, |string, member| {
					if std::mem::take(&mut first) {
						let _ = write!(string, "layout(offset={PUSH_CONSTANT_OFFSET}){space_char}");
					}
					self.emit_node(string, member)
				});
				let _ = write!(string, "}}{space_char}push_constant;{break_char}");
			}
			besl::Nodes::Input {
				name,
				location,
				format,
				per_primitive,
			} => {
				if crate::shader::generator::is_raster_builtin_input(program.text(*name)) {
					return;
				}
				let format = &program[format];
				let besl_type = program.text(format.get_name().unwrap());
				let _ = write!(
					string,
					"layout(location={location}){space_char}{}{}in {} {};{break_char}",
					if self.stage.interpolates_inputs() && is_integer_besl_type(besl_type) {
						"flat "
					} else {
						""
					},
					// Vulkan links a per-primitive mesh output only to an input declared per-primitive too.
					if *per_primitive { "perprimitiveEXT " } else { "" },
					Self::type_from_besl(interface_type(besl_type)),
					Self::identifier(program.text(*name))
				);
			}
			besl::Nodes::Output {
				name,
				location,
				format,
				count,
				per_vertex,
			} => {
				// The position, the layer, and the fragment depth are written to `gl_Position`, `gl_Layer`, and
				// `gl_FragDepth`, which need no declaration.
				if count.is_none()
					&& self.stage.interpolates_outputs()
					&& (besl::is_position_output(program.text(*name))
						|| besl::is_render_target_array_index_output(program.text(*name)))
				{
					return;
				}
				if count.is_none() && matches!(self.stage, Stages::Fragment { .. }) && besl::is_fragment_depth_output(program.text(*name)) {
					return;
				}
				let format = &program[format];
				let besl_type = program.text(format.get_name().unwrap());
				// Per-vertex mesh outputs interpolate like vertex-shader outputs, so integers stay flat.
				let interpolates = count.map_or(self.stage.interpolates_outputs(), |_| *per_vertex);
				let qualifier = if count.is_some() && !*per_vertex {
					"perprimitiveEXT "
				} else if interpolates && is_integer_besl_type(besl_type) {
					"flat "
				} else {
					""
				};
				let _ = write!(
					string,
					"layout(location={location}){space_char}{qualifier}out {} {}",
					Self::type_from_besl(interface_type(besl_type)),
					Self::identifier(program.text(*name))
				);
				if let Some(count) = count {
					let _ = write!(string, "[{count}]");
				}
				let _ = write!(string, ";{break_char}");
			}
			besl::Nodes::Workgroup { name, format, count }
				if matches!(self.stage, Stages::Compute { .. } | Stages::Task { .. } | Stages::Mesh { .. }) =>
			{
				let _ = write!(
					string,
					"shared {} {}",
					Self::type_identifier(program.name(*format).unwrap()),
					Self::identifier(program.text(*name))
				);
				if let Some(count) = count {
					let _ = write!(string, "[{count}]");
				}
				let _ = write!(string, ";{break_char}");
			}
			// The first payload array declares the payload struct, which holds all of them.
			besl::Nodes::TaskPayload { .. } => {
				if self.task_payloads.first() == Some(this_node) {
					self.emit_task_payload(string);
				}
			}
			// Stage validation admits workgroup storage only in compute and task stages.
			besl::Nodes::Workgroup { .. } => unreachable!("Expected workgroup storage only in compute and task stages"),
			// Acceleration structures and buffers are declared at their set and first descriptor, which the pipeline maps
			// to the set's heap range. Read through the heap alias instead, NVIDIA drivers lose the device when a ray query
			// traverses a structure, and read a buffer's struct members from the buffer's start instead of their offset.
			besl::Nodes::Binding {
				name,
				read,
				write,
				r#type:
					r#type @ (besl::BindingTypes::AccelerationStructure
					| besl::BindingTypes::Buffer { .. }
					| besl::BindingTypes::BufferArray { .. }),
				placement,
				count,
				..
			} => {
				let Some(placement) = placement else {
					unreachable!("`generate` admits only placed bindings.");
				};
				let _ = write!(string, "layout(set={},binding={}", placement.set, placement.resource);
				match r#type {
					besl::BindingTypes::AccelerationStructure => string.push_str(") uniform accelerationStructureEXT "),
					_ => {
						let access = match (*read, *write) {
							(true, false) => "readonly ",
							(false, true) => "writeonly ",
							_ => "",
						};
						let _ = write!(string, ",scalar) {access}buffer _{name}{{", name = program.text(*name));
					}
				}
				match r#type {
					besl::BindingTypes::Buffer { members } => {
						for member in members {
							self.emit_node(string, member);
							self.emit_statement_end(string);
						}
						string.push('}');
					}
					// The block's one member has the binding's name, which `emit_binding_access` reads it through.
					besl::BindingTypes::BufferArray { element, fixed } => {
						Self::emit_type_name(string, program.name(*element).unwrap());
						string.push(' ');
						Self::identifier(program.text(*name)).push_to(string);
						// Runtime arrays leave the count to the bound buffer.
						match fixed {
							Some(fixed) => {
								let _ = write!(string, "[{}];", fixed.count);
							}
							None => string.push_str("[];"),
						}
						string.push('}');
					}
					_ => {}
				}
				let _ = write!(string, "{}", crate::shader::generator::binding_global(program.text(*name)));
				if let Some(count) = count {
					let _ = write!(string, "[{count}]");
				}
				self.emit_statement_end(string);
			}
			// An input attachment is a subpass input at its set and first descriptor, like a buffer, which the pipeline
			// maps to the set's heap range. Declared through the heap, it would index the sampler heap and lose its
			// `InputAttachmentIndex` decoration. With `dynamic_rendering_local_read`'s identity mapping,
			// `input_attachment_index` names the color attachment at the same location: the descriptor's `attachment`.
			besl::Nodes::Binding {
				name,
				r#type: besl::BindingTypes::InputAttachment { texels, attachment },
				placement,
				..
			} => {
				let Some(placement) = placement else {
					unreachable!("`generate` admits only placed bindings.");
				};
				let input = if texels.is_some() { "usubpassInput" } else { "subpassInput" };
				let _ = write!(
					string,
					"layout(set={},binding={},input_attachment_index={attachment}) uniform {input} {}",
					placement.set,
					placement.resource,
					crate::shader::generator::binding_global(program.text(*name))
				);
				self.emit_statement_end(string);
			}
			// Each image descriptor declares an unsized array that aliases the resource heap at 64-byte slots, which code
			// indexes from its set's base index. See `Generator::emit_binding_access`.
			besl::Nodes::Binding {
				name,
				read,
				write,
				r#type,
				placement,
				..
			} => {
				let Some(placement) = placement else {
					unreachable!("`generate` admits only placed bindings.");
				};
				self.declare_set(string, placement.set);
				// A sampled image is a texture without a sampler, which takes no format or access qualifier.
				let sampled_image = r#type.is_sampled_image(*read, *write);
				let binding_type = match r#type {
					besl::BindingTypes::Image { format, layered } => {
						let unsigned = format.as_deref().and_then(besl::UnsignedTexels::from_token).is_some();
						match (sampled_image, unsigned, layered) {
							(true, true, false) => "uniform utexture2D",
							(true, false, false) => "uniform texture2D",
							(false, true, false) => "uniform uimage2D",
							(false, false, false) => "uniform image2D",
							(true, true, true) => "uniform utexture2DArray",
							(true, false, true) => "uniform texture2DArray",
							(false, true, true) => "uniform uimage2DArray",
							(false, false, true) => "uniform image2DArray",
						}
					}
					// The texture alone lives in the resource heap; its sampler is combined with it where it is read.
					besl::BindingTypes::CombinedImageSampler { format, texels, .. } => {
						texture_declaration(format, texels.is_some())
					}
					besl::BindingTypes::AccelerationStructure
					| besl::BindingTypes::Buffer { .. }
					| besl::BindingTypes::BufferArray { .. }
					| besl::BindingTypes::InputAttachment { .. } => {
						unreachable!("Acceleration structures, buffers, and input attachments are declared above.")
					}
				};

				let _ = write!(
					string,
					"layout(descriptor_heap,descriptor_stride={RESOURCE_DESCRIPTOR_STRIDE}"
				);
				if let besl::BindingTypes::Image {
					format: Some(format), ..
				} = r#type && !sampled_image
				{
					string.push(',');
					string.push_str(format);
				}
				// Sampled images take no access qualifier.
				let access = match r#type {
					besl::BindingTypes::CombinedImageSampler { .. } => "",
					_ if sampled_image => "",
					_ if *read && !*write => "readonly ",
					_ if *write && !*read => "writeonly ",
					_ => "",
				};
				let _ = write!(string, ") {access}{binding_type} ");
				let _ = write!(string, "{}", crate::shader::generator::binding_global(program.text(*name)));
				string.push_str("[]");

				self.emit_statement_end(string);
			}
			besl::Nodes::Const { name, r#type, value } => {
				let type_name = program.name(*r#type).unwrap().to_string();
				string.push_str("const ");
				Self::emit_type_name(string, &type_name);
				string.push(' ');
				Self::identifier(program.text(*name)).push_to(string);
				string.push_str(" = ");
				// GLSL converts no literal to a narrow scalar implicitly, so a narrow constant constructs its value.
				let narrow = matches!(type_name.as_str(), "f16" | "u16" | "u8");
				if narrow {
					let _ = write!(string, "{}(", Self::type_from_besl(&type_name));
				}
				self.emit_node(string, value);
				if narrow {
					string.push(')');
				}
				let _ = write!(string, ";{break_char}");
			}
			_ => self.emit_common_node(string, this_node),
		}
	}
}
