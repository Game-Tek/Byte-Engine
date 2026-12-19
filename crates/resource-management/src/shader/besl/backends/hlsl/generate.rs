use super::*;
/// The program-scope copy of a pixel shader's window position, which `thread_id`, `input.pixel`, and input attachment
/// reads take the pixel from, in `main` and in helpers alike.
pub(crate) const FRAGMENT_POSITION: &str = "_besl_fragment_position";

/// The pixel shader entry-point parameter that receives the window position, which the entry point copies into
/// [`FRAGMENT_POSITION`] before its body runs.
pub(crate) const FRAGMENT_POSITION_PARAMETER: &str = "_besl_fragment_position_input";

/// The helper that holds a task shader's BESL `main`; see [`Generator::emit_hlsl_task_entry`].
const TASK_BODY_FUNCTION: &str = "besl_task_body";

/// The prefix of the group-shared array a task shader writes one payload into before the entry point hands it on; see
/// [`Generator::emit_hlsl_task_entry`].
pub(crate) const TASK_PAYLOAD_STAGING_PREFIX: &str = "besl_payload_";

/// The dispatch builtins a compute-like entry point receives, as the task body helper declares them.
const TASK_DISPATCH_BUILTINS: [&str; 4] = [
	"uint3 dispatch_thread_id",
	"uint3 group_thread_id",
	"uint3 group_id",
	"uint group_thread_index",
];

impl<'p> Generator<'p> {
	/// Generates an HLSL shader from a BESL AST.
	///
	/// # Arguments
	///
	/// * `shader_compilation_settings` - The shader compilation settings.
	/// * `main_function_node` - The shader's main function node.
	///
	/// # Returns
	///
	/// The HLSL shader as a string.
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
		let mut string = String::with_capacity(2048);
		let order = ordered_shader_nodes(program, main_function_node, "HLSL");
		crate::shader::generator::validate_workgroup_storage_stage(program, &shader_compilation_settings.stage, &order)?;
		crate::shader::generator::validate_raster_builtins(program, &shader_compilation_settings.stage, &order)?;
		let requirements = intrinsic_requirements(program, &order);
		if requirements.uses_subgroup_intrinsics
			&& !matches!(self.stage, Stages::Compute { .. } | Stages::Task { .. } | Stages::Mesh { .. })
		{
			return Err(());
		}
		self.mesh_uses_render_target_array_index = requirements.uses_render_target_array_index;
		self.task_payloads.clear();
		self.mesh_outputs.clear();
		self.raster_inputs.clear();
		self.raster_outputs.clear();
		self.user_struct_constructors.clear();
		self.packed_write_counter = 0;
		self.atomic_helper_counter = 0;
		self.helpers.clear();
		self.constructed_arrays.clear();
		self.substitutions.clear();
		for node in &order {
			match program[node].node() {
				besl::Nodes::TaskPayload { .. } => self.task_payloads.push(*node),
				besl::Nodes::Output { count: Some(_), .. } => self.mesh_outputs.push(*node),
				besl::Nodes::Input { .. } => self.raster_inputs.push(*node),
				besl::Nodes::Output { count: None, .. } => self.raster_outputs.push(*node),
				_ => {}
			}
		}
		// D3D12 links a stage's outputs to the next stage's inputs by signature register, in declaration order, so both
		// stages declare the position first and the varyings by location. A pixel shader then reads every varying a
		// vertex or mesh shader writes up to its last input, wherever each was declared.
		self.raster_inputs.sort_by_key(|node| io_order(program, node));
		self.raster_outputs.sort_by_key(|node| io_order(program, node));
		self.mesh_outputs.sort_by_key(|node| io_order(program, node));
		self.generate_hlsl_header_block(&mut string, shader_compilation_settings, &requirements);
		if self.uses_ray_tracing(self.stage, &order, &requirements) {
			self.emit_ray_tracing_prelude(&mut string, &requirements);
		}
		emit_set_bases(program, &mut string, &order, ShaderFormatting::new(self.minified).break_str())?;
		if matches!(self.stage, Stages::Task { .. }) {
			string.push_str("groupshared uint32_t besl_mesh_output_count;");
			string.push_str(ShaderFormatting::new(self.minified).break_str());
		}
		if matches!(self.stage, Stages::Mesh { .. }) {
			self.emit_mesh_output_structs(&mut string);
		}

		// Ray tracing stages exchange the payload in a call struct, which is declared right after the payload's struct.
		let payload = match self.stage {
			Stages::RayGeneration => super::super::invoke_payload(program, &order),
			Stages::ClosestHit => match program[main_function_node].node() {
				besl::Nodes::Function { return_type, .. } => Some(*return_type),
				_ => None,
			},
			_ => None,
		};
		let payload = payload.and_then(|payload| program[payload].get_name());

		// Each constructed user struct gets its factory right after its declaration. Constructor calls are emitted after
		// the struct they construct, so the factories are inserted once emission has recorded every call.
		let mut struct_ends = Vec::new();
		for node in order {
			let start = string.len();
			if node == *main_function_node && matches!(self.stage, Stages::ClosestHit) {
				self.emit_closest_hit_entry_point(&mut string, &node)?;
			} else {
				self.emit_node_string(&mut string, &node);
			}
			// The atomics a function runs and the arrays it builds call helpers that go right before it.
			if !self.helpers.is_empty() {
				string.insert_str(start, &self.helpers);
				self.helpers.clear();
			}
			if node == *main_function_node && matches!(self.stage, Stages::ClosestHit) {
				continue;
			}
			if let besl::Nodes::Struct { name, fields, .. } = program[node].node() {
				struct_ends.push((string.len(), node));
				if payload == Some(*name) {
					self.emit_call_data(&mut string, program.text(*name), fields)?;
				}
			}
		}
		for (end, node) in struct_ends.into_iter().rev() {
			if let besl::Nodes::Struct { name, fields, .. } = program[node].node()
				&& self.user_struct_constructors.contains(&node)
			{
				let mut factory = String::new();
				self.emit_hlsl_struct_factory(&mut factory, program.text(*name), fields);
				string.insert_str(end, &factory);
			}
		}

		Ok(string)
	}

	/// Emits an amplification entry point with the group-shared payload required by `DispatchMesh`.
	///
	/// The body writes each payload into a group-shared array of its own, and the entry point copies the arrays into the
	/// `DispatchMesh` payload once every lane is done. On DX12 (seen on an RTX 3060), a task shader that updated the
	/// dispatched payload in place, as BESL task shaders do when they compact and group entries, handed the mesh stage
	/// corrupted words; writing the dispatched payload once, from finished arrays, hands on what the body wrote.
	///
	/// DXIL requires `DispatchMesh` on every path out of the entry point, but BESL lets a task shader return early, as
	/// Metal and Vulkan do. So the BESL `main` becomes the [`TASK_BODY_FUNCTION`] helper, where a `return` only leaves
	/// the helper, and the entry point calls it, converges every lane, and dispatches the count BESL selected.
	pub(crate) fn emit_hlsl_task_entry(
		&mut self,
		string: &mut String,
		node: &besl::NodeId,
		statements: &[besl::NodeId],
		return_type: &besl::NodeId,
		params: &[besl::NodeId],
	) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		let return_type_name = program.name(*return_type).unwrap().to_string();
		if self.task_payloads.is_empty() {
			self.emit_function_attributes(string, node, "main");
			Self::emit_type_name(string, &return_type_name);
			string.push(' ');
			// `main` is reserved, so the entry point is written as `besl_main` like any other escaped name.
			Self::identifier("main").push_to(string);
			string.push('(');
			self.emit_call_arguments(string, params);
			self.emit_function_extra_parameters(string, node, "main", !params.is_empty());
			formatting.push_block_start(string);
			self.emit_function_statement_block(string, statements, 1);
			self.emit_block_end(string);
			return;
		}

		// Every amplification lane contributes to one payload, so it must use group-shared storage.
		string.push_str("groupshared ObjectPayload payload;");
		string.push_str(formatting.break_str());

		// The body takes the entry point's parameters and the dispatch builtins under the names its statements use.
		Self::emit_type_name(string, &return_type_name);
		let _ = write!(string, " {TASK_BODY_FUNCTION}(");
		self.emit_call_arguments(string, params);
		for (index, builtin) in TASK_DISPATCH_BUILTINS.iter().enumerate() {
			if index > 0 || !params.is_empty() {
				self.emit_separator(string);
			}
			string.push_str(builtin);
		}
		formatting.push_block_start(string);
		self.emit_function_statement_block(string, statements, 1);
		self.emit_block_end(string);

		self.emit_function_attributes(string, node, "main");
		Self::emit_type_name(string, &return_type_name);
		string.push(' ');
		Self::identifier("main").push_to(string);
		string.push('(');
		self.emit_call_arguments(string, params);
		self.emit_function_extra_parameters(string, node, "main", !params.is_empty());
		formatting.push_block_start(string);
		formatting.push_indentation(string, 1);
		let _ = write!(string, "{TASK_BODY_FUNCTION}(");
		let mut forwarded = params
			.iter()
			.filter_map(|param| match program[param].node() {
				besl::Nodes::Parameter { name, .. } => Some(Self::identifier(program.text(*name)).to_string()),
				_ => None,
			})
			.collect::<Vec<_>>();
		forwarded.extend(
			TASK_DISPATCH_BUILTINS
				.iter()
				.map(|builtin| builtin.rsplit(' ').next().unwrap().to_string()),
		);
		for (index, argument) in forwarded.iter().enumerate() {
			if index > 0 {
				self.emit_separator(string);
			}
			string.push_str(argument);
		}
		string.push(')');
		formatting.push_statement_end(string);
		// Lanes that returned early wait here with the rest, so every lane reaches the one dispatch.
		formatting.push_indentation(string, 1);
		string.push_str("GroupMemoryBarrierWithGroupSync()");
		formatting.push_statement_end(string);
		// The lanes copy the finished payload arrays word by word, striped across the workgroup.
		let Stages::Task { local_size, .. } = self.stage else {
			unreachable!("Only task shaders emit an amplification entry point.");
		};
		let lanes = local_size.width() * local_size.height() * local_size.depth();
		for payload in &self.task_payloads {
			let payload = &self.program[payload];
			let besl::Nodes::TaskPayload { name, count, .. } = payload.node() else {
				continue;
			};
			let name = Self::identifier(self.program.text(*name));
			formatting.push_indentation(string, 1);
			let _ = write!(
				string,
				"for(uint besl_payload_index=group_thread_index;besl_payload_index<{count};besl_payload_index+={lanes}){{payload.{name}[besl_payload_index]={TASK_PAYLOAD_STAGING_PREFIX}{name}[besl_payload_index];}}"
			);
			string.push_str(formatting.break_str());
		}
		formatting.push_indentation(string, 1);
		string.push_str("GroupMemoryBarrierWithGroupSync()");
		formatting.push_statement_end(string);
		formatting.push_indentation(string, 1);
		string.push_str("DispatchMesh(besl_mesh_output_count, 1, 1, payload)");
		formatting.push_statement_end(string);
		self.emit_block_end(string);
	}

	/// Emits a field-by-field factory because DXC does not support user-defined struct constructor expressions.
	pub(crate) fn emit_hlsl_struct_factory(&mut self, string: &mut String, name: &str, fields: &[besl::NodeId]) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		let _ = write!(string, "{} besl_construct_{name}(", Self::identifier(name));
		for (index, field) in fields.iter().enumerate() {
			let field = &program[field];
			let besl::Nodes::Member {
				name: field_name,
				r#type,
				count,
			} = field.node()
			else {
				continue;
			};
			if index > 0 {
				string.push_str(formatting.comma_str());
			}
			Self::emit_type_name(string, program.name(*r#type).unwrap());
			let _ = write!(string, " besl_argument_{field_name}", field_name = program.text(*field_name));
			if let Some(count) = count {
				let _ = write!(string, "[{count}]");
			}
		}
		formatting.push_block_start(string);

		formatting.push_indentation(string, 1);
		let _ = write!(string, "{} besl_value", Self::identifier(name));
		formatting.push_statement_end(string);
		for field_node in fields {
			let field = &program[field_node];
			let besl::Nodes::Member {
				name: field_name, count, ..
			} = field.node()
			else {
				continue;
			};
			let member = Self::identifier(program.text(*field_name));
			let mut window = String::new();
			if self.emit_windowed_factory_field(&mut window, field_node, fields) {
				if !window.is_empty() {
					formatting.push_indentation(string, 1);
					string.push_str(&window);
					formatting.push_statement_end(string);
				}
				continue;
			}
			formatting.push_indentation(string, 1);
			if let Some(count) = count {
				let _ = write!(
					string,
					"[unroll] for(uint besl_index=0;besl_index<{count};++besl_index){{besl_value.{member}[besl_index]=besl_argument_{field_name}[besl_index];}}{}",
					formatting.break_str(),
					field_name = program.text(*field_name),
				);
			} else {
				let _ = write!(
					string,
					"besl_value.{member}=besl_argument_{field_name}",
					field_name = program.text(*field_name)
				);
				formatting.push_statement_end(string);
			}
		}
		formatting.push_indentation(string, 1);
		string.push_str("return besl_value");
		formatting.push_statement_end(string);
		self.emit_block_end(string);
	}

	/// Translates BESL intrinsic type names to HLSL type names, such as `vec2f` to `float2`.
	pub(crate) fn translate_type(source: &str) -> &str {
		match source {
			"void" => "void",
			"vec2f16" => "float16_t2",
			"vec3f16" => "float16_t3",
			"vec4f16" => "float16_t4",
			"vec2f" => "float2",
			"vec2u" => "uint2",
			"vec2i" => "int2",
			"vec2u16" => "uint16_t2",
			"vec3u16" => "uint16_t3",
			"vec4u16" => "uint16_t4",
			"vec3u" => "uint3",
			"vec4u" => "uint4",
			"vec3f" => "float3",
			"vec4f" => "float4",
			"mat2f" => "float2x2",
			"mat3f" => "float3x3",
			"mat4f" => "float4x4",
			"mat4x3f" => "float4x3",
			"f16" => "float16_t",
			"f32" => "float",
			"u8" => "uint",
			"u16" => "uint16_t",
			"u32" => "uint32_t",
			"atomicu32" => "uint32_t",
			"i32" => "int32_t",
			"atomici32" => "int32_t",
			"Texture2D" => "Texture2D",
			"Texture3D" => "Texture3D",
			"TextureCube" => "TextureCube<float4>",
			"TextureCubeArray" => "TextureCubeArray<float4>",
			"ArrayTexture2D" => "Texture2DArray<float4>",
			_ => source,
		}
	}

	// Lowers the nodes whose HLSL form is this backend's own, such as bindings and stage interfaces, and passes
	// every other node to `NodeEmitter::emit_common_node`.
	#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
	pub(crate) fn emit_node_string(&mut self, string: &mut String, this_node: &besl::NodeId) {
		let program = self.program;
		if let Some(substitute) = self.substitutions.get(this_node) {
			string.push_str(substitute);
			return;
		}
		// A `let` or a constant initializes an array with braces; an array built anywhere else calls a constructor.
		if let Some(elements) = crate::shader::generator::array_constructor_elements(program, this_node) {
			let elements = elements.to_vec();
			self.emit_hlsl_array_constructor(string, this_node, &elements);
			return;
		}

		let node = &program[this_node];
		let formatting = ShaderFormatting::new(self.minified);

		let break_char = formatting.break_str();

		match node.node() {
			besl::Nodes::Function {
				name,
				statements,
				return_type,
				params,
				..
			} => {
				// The shared emitter escapes the reserved `main` to the `besl_main` entry point.
				if program.text(*name) == "main" && matches!(self.stage, Stages::Task { .. }) {
					self.emit_hlsl_task_entry(string, this_node, statements, return_type, params);
				} else if program.text(*name) == "main" && matches!(self.stage, Stages::RayGeneration) {
					self.emit_ray_generation_entry_point(string, statements);
				} else {
					self.emit_function_node(string, this_node, program.text(*name), statements, return_type, params);
				}
			}
			// The ray tracing prelude declares `Hit`, which the shared lowering skips.
			besl::Nodes::Struct {
				name, fields, template, ..
			} if program.text(*name) != besl::HIT_STRUCT => {
				let fields = self.windowed_members(fields);
				self.emit_struct_node(string, program.text(*name), &fields, template)
			}
			besl::Nodes::PushConstant { members } => {
				// Push constants are the root constants at b0; the set bases follow at b1 and descriptors take no register.
				if !self.minified {
					string.push_str("// Root constants\n");
				}
				self.emit_named_struct_start(string, "PushConstant");
				let members = self.windowed_members(members);
				emit_statement_block(string, formatting, &members, 1, |string, member| {
					self.emit_node_string(string, member)
				});
				self.emit_struct_declaration_end(string);
				let _ = write!(
					string,
					"ConstantBuffer<PushConstant> push_constant : register(b0, space0);{break_char}"
				);
			}
			// DXC treats Vulkan specialization attributes as resource metadata, so use plain HLSL constants.
			besl::Nodes::Member { name, r#type, count } => {
				if let Some(type_name) = program.name(*r#type) {
					// HLSL float4x3 has four rows, so row-major packing reads the four stored BESL columns as its rows.
					if type_name == "mat4x3f" {
						string.push_str("row_major ");
					}
					// A member may be a user struct, which is declared under its escaped name.
					Self::type_identifier(type_name).push_to(string);
					string.push(' ');
				}
				Self::identifier(program.text(*name)).push_to(string);
				if let Some(count) = count {
					let _ = write!(string, "[{count}]");
				}
			}
			besl::Nodes::Input {
				name, location, format, ..
			} => {
				if matches!(self.stage, Stages::Vertex | Stages::Fragment { .. }) {
					return;
				}
				let format = &program[format];
				let besl_type = program.text(format.get_name().unwrap());

				// HLSL uses semantics like TEXCOORD0, TEXCOORD1, etc.
				let _ = write!(
					string,
					"{}{} {} : TEXCOORD{location};{break_char}",
					if self.stage.interpolates_inputs() && is_integer_besl_type(besl_type) {
						"nointerpolation "
					} else {
						""
					},
					Self::translate_type(besl_type),
					Self::identifier(program.text(*name))
				);
			}
			besl::Nodes::Output {
				name,
				location,
				format,
				count,
				..
			} => {
				if count.is_some() || matches!(self.stage, Stages::Vertex | Stages::Fragment { .. }) {
					return;
				}
				let format = &program[format];
				let besl_type = program.text(format.get_name().unwrap());

				// HLSL uses SV_Target0, SV_Target1, etc. for render targets
				let _ = write!(
					string,
					"{}{} {} : SV_Target{location};{break_char}",
					if self.stage.interpolates_outputs() && is_integer_besl_type(besl_type) {
						"nointerpolation "
					} else {
						""
					},
					Self::translate_type(besl_type),
					Self::identifier(program.text(*name))
				);
			}
			besl::Nodes::TaskPayload { name, format, count } => {
				if self.task_payloads.first() == Some(this_node) {
					self.emit_object_payload_struct(string);
				}
				// A task shader writes each payload into its own array; see `emit_hlsl_task_entry`.
				if matches!(self.stage, Stages::Task { .. }) {
					let _ = write!(
						string,
						"groupshared {} {TASK_PAYLOAD_STAGING_PREFIX}{}[{count}];{break_char}",
						Self::type_identifier(program.name(*format).unwrap()),
						Self::identifier(program.text(*name))
					);
				}
			}
			besl::Nodes::Workgroup { name, format, count } => {
				let _ = write!(
					string,
					"groupshared {} {}",
					Self::type_identifier(program.name(*format).unwrap()),
					Self::identifier(program.text(*name))
				);
				if let Some(count) = count {
					let _ = write!(string, "[{count}]");
				}
				let _ = write!(string, ";{break_char}");
			}
			besl::Nodes::Binding {
				name,
				read,
				write,
				r#type,
				count,
				placement,
				..
			} => {
				// Descriptors live in the shader-visible heaps, at their set's base plus their placement in the set.
				// `generate` rejects reachable bindings without a placement before it emits any node.
				let placement = placement.expect("HLSL generation emits only placed bindings");
				let count = count.map(|count| count.get());
				let read_only = *read && !*write;
				let buffer_type = if read_only { "StructuredBuffer" } else { "RWStructuredBuffer" };
				let resource = DescriptorIndex::Set {
					set: placement.set,
					sampler: false,
					offset: placement.resource,
				};

				match r#type {
					besl::BindingTypes::Buffer { members } => {
						self.emit_named_struct_start(string, format_args!("_{name}", name = program.text(*name)));
						let members = self.windowed_members(members);
						emit_statement_block(string, formatting, &members, 1, |string, member| {
							self.emit_node_string(string, member)
						});
						self.emit_struct_declaration_end(string);

						emit_descriptor_declaration(
							string,
							break_char,
							format_args!("{buffer_type}<_{name}>", name = program.text(*name)),
							crate::shader::generator::binding_global(program.text(*name)),
							resource,
							count,
						);
					}
					besl::BindingTypes::BufferArray { element, .. } => {
						let element = &program[element];
						let element_type = program.text(element.get_name().unwrap());
						// Narrow elements share 32-bit words so their lane writes can use InterlockedCompareExchange.
						let narrow = super::hlsl_narrow_element(element_type).is_some();
						// A `mat4x3f` element needs row-major packing, as a `mat4x3f` struct member gets, so the four stored
						// BESL columns read as the rows of HLSL's float4x3. DXC ignores `row_major` in a template argument and
						// would read every matrix transposed, so the element is a struct whose one member carries it.
						let wrapped_matrix = element_type == "mat4x3f";
						let wrapper = format!("_{}", program.text(*name));
						if wrapped_matrix {
							self.emit_named_struct_start(string, &wrapper);
							let _ = write!(
								string,
								"{}row_major float4x3 value;{break_char}",
								if self.minified { "" } else { "\t" }
							);
							self.emit_struct_declaration_end(string);
						}
						let element_type = Self::type_identifier(element_type);
						let element_type: &dyn std::fmt::Display = if narrow {
							&"uint"
						} else if wrapped_matrix {
							&wrapper
						} else {
							&element_type
						};
						emit_descriptor_declaration(
							string,
							break_char,
							format_args!("{buffer_type}<{element_type}>"),
							crate::shader::generator::binding_global(program.text(*name)),
							resource,
							count,
						);
					}
					besl::BindingTypes::Image { format, shape } => {
						// A UAV (unordered access view) for images the shader writes, and an SRV (shader resource view) for
						// images it only reads, which binds as a sampled image. Both read with `image[coord]`, a layered
						// image with `image[uint3(coord, layer)]`, and a volume with its `uint3` coordinate.
						let texture_type = match (read_only, shape) {
							(true, besl::ImageShape::Flat) => "Texture2D",
							(false, besl::ImageShape::Flat) => "RWTexture2D",
							(true, besl::ImageShape::Layered) => "Texture2DArray",
							(false, besl::ImageShape::Layered) => "RWTexture2DArray",
							(true, besl::ImageShape::Volume) => "Texture3D",
							(false, besl::ImageShape::Volume) => "RWTexture3D",
						};
						let element_type = match format.as_deref() {
							Some(format) if besl::UnsignedTexels::from_token(format).is_some() => "uint",
							Some("r16") => "unorm float4",
							_ => "float4",
						};

						emit_descriptor_declaration(
							string,
							break_char,
							format_args!("{texture_type}<{element_type}>"),
							crate::shader::generator::binding_global(program.text(*name)),
							resource,
							count,
						);
					}
					besl::BindingTypes::CombinedImageSampler {
						format,
						texels,
						sampler,
					} => {
						// HLSL separates textures and samplers, so a combined sampler becomes a texture and a sampler.
						let texture_type = match format.as_str() {
							"Texture3D" => "Texture3D",
							"TextureCube" => "TextureCube",
							"TextureCubeArray" => "TextureCubeArray",
							"ArrayTexture2D" => "Texture2DArray",
							_ => "Texture2D",
						};
						// An integer texture reads as unsigned vectors with its texel in `x`. Sampling one needs Shader
						// Model 6.7, which the compute profile this backend compiles for includes.
						let element_type = if texels.is_some() { "<uint4>" } else { "<float4>" };
						// References build the sampler name from the texture's global, so both use one name.
						let name = crate::shader::generator::binding_global(program.text(*name)).to_string();

						emit_descriptor_declaration(
							string,
							break_char,
							format_args!("{texture_type}{element_type}"),
							&name,
							resource,
							count,
						);
						// A fixed sampler sits at the sampler heap index its state decides; the application binds the
						// others into the set's sampler range.
						let sampler = match sampler {
							Some(state) => DescriptorIndex::FixedSampler(state.fixed_index()),
							None => DescriptorIndex::Set {
								set: placement.set,
								sampler: true,
								offset: placement.sampler,
							},
						};
						emit_descriptor_declaration(
							string,
							break_char,
							"SamplerState",
							format_args!("{name}_sampler"),
							sampler,
							count,
						);
					}
					besl::BindingTypes::AccelerationStructure => {
						emit_descriptor_declaration(
							string,
							break_char,
							"RaytracingAccelerationStructure",
							crate::shader::generator::binding_global(program.text(*name)),
							resource,
							count,
						);
					}
					// Direct3D 12 has no framebuffer reads, so the application binds the attachment's image as a shader
					// resource, which `load` reads at the fragment's pixel. A `U32` attachment reads as one `uint`.
					besl::BindingTypes::InputAttachment { texels, .. } => {
						let element_type = if texels.is_some() { "uint" } else { "float4" };
						emit_descriptor_declaration(
							string,
							break_char,
							format_args!("Texture2D<{element_type}>"),
							crate::shader::generator::binding_global(program.text(*name)),
							resource,
							count,
						);
					}
				}
			}
			besl::Nodes::Const { name, r#type, value } => {
				self.emit_const_node(string, program.text(*name), r#type, value);
			}
			_ => self.emit_common_node(string, this_node),
		}
	}

	pub(crate) fn generate_hlsl_header_block(
		&self,
		hlsl_block: &mut String,
		compilation_settings: &ShaderGenerationSettings,
		requirements: &IntrinsicRequirements,
	) {
		// Generated HLSL uses the engine's modern-only DXIL contract.
		hlsl_block.push_str("// Shader Model 6.9\n");

		// Shader type as comment (user preference: Option B), followed by the stage's feature requirements.
		let (stage, requirement) = match compilation_settings.stage {
			Stages::Vertex => ("vertex", ""),
			Stages::Fragment { .. } => ("fragment", ""),
			Stages::Compute { .. } => (
				"compute",
				"// Requires: Wave intrinsics (WaveGetLaneCount, WaveGetLaneIndex, etc.)\n",
			),
			Stages::Task { .. } => ("amplification", "// Requires: Amplification shader support\n"),
			Stages::Mesh { .. } => ("mesh", "// Requires: Mesh shader support\n"),
			// DXR shaders compile as libraries, and a closest hit runs as a callable shader. See `ray_tracing.rs`.
			Stages::RayGeneration => ("raygeneration", "// Requires: Ray tracing tier 1.1\n"),
			Stages::ClosestHit => ("callable", "// Requires: Ray tracing tier 1.1\n"),
			Stages::Tile { .. } => {
				unreachable!(
					"A tile shader reaches HLSL already rewritten into a compute shader by `PlatformShaderLanguage::lower_stage`."
				)
			}
		};
		let _ = write!(
			hlsl_block,
			"// #pragma shader_stage({stage})\n// Requires: native 16-bit, wave, and 64-bit integer shader operations\n{requirement}"
		);

		// Matrix layout, then constants. Buffers hold BESL matrices as their columns, so HLSL loads them column-major
		// and they equal the BESL matrices; `mat4x3f` members override it, see the member declarations.
		hlsl_block.push_str("#pragma pack_matrix(column_major)\nstatic const float PI = 3.14159265359;");
		// A pixel shader's position is an entry-point parameter, which helpers can't see, so the entry point copies it
		// into this static, which `main` and every helper read. See `Generator::emit_function_prologue`.
		if matches!(compilation_settings.stage, Stages::Fragment { .. }) {
			let _ = write!(hlsl_block, "\nstatic float4 {FRAGMENT_POSITION};");
		}

		hlsl_block.push_str(ShaderFormatting::new(self.minified).break_str());
		if requirements.uses_texture_size {
			// `GetDimensions` writes the size through out-parameters, so these return it as a value a size query can be
			// used as anywhere. An array texture writes its layer count too, which the size leaves out.
			hlsl_block.push_str(
				"template<typename T> uint2 _besl_texture_size(T texture) { uint2 size; texture.GetDimensions(size.x, size.y); return size; }\n\
				 template<typename T> uint2 _besl_array_texture_size(T texture) { uint3 size; texture.GetDimensions(size.x, size.y, size.z); return size.xy; }\n\
				 template<typename T> uint3 _besl_volume_size(T texture) { uint3 size; texture.GetDimensions(size.x, size.y, size.z); return size; }\n",
			);
		}
		if requirements.uses_subgroup_intrinsics {
			hlsl_block.push_str(
				"bool _besl_subgroup_ballot_any(uint4 mask) { return any(mask); }\n\
				 uint _besl_subgroup_ballot_find_lsb(uint4 mask) { if (mask.x != 0u) { return firstbitlow(mask.x); } if (mask.y != 0u) { return 32u + firstbitlow(mask.y); } if (mask.z != 0u) { return 64u + firstbitlow(mask.z); } if (mask.w != 0u) { return 96u + firstbitlow(mask.w); } return 0xffffffffu; }\n\
				 uint _besl_subgroup_ballot_count(uint4 mask) { return countbits(mask.x) + countbits(mask.y) + countbits(mask.z) + countbits(mask.w); }\n\
				 uint4 _besl_subgroup_ballot_and_not(uint4 mask, uint4 removed) { return mask & ~removed; }\n\
				 float _besl_subgroup_shuffle_xor_f32(float value, uint mask) { return WaveReadLaneAt(value, WaveGetLaneIndex() ^ mask); }\n",
			);
		}
		if requirements.uses_fma {
			// These helpers preserve BESL's one-rounding FMA contract.
			hlsl_block.push_str(
				"// A binary16 product is exact in binary32. TwoSum recovers the addition residual so a binary32 midpoint can be rounded on the exact side.\n\
float16_t _besl_fma_f16(float16_t first, float16_t second, float16_t third) { precise float product = float(first) * float(second); precise float addend = float(third); precise float sum = product + addend; if (!isfinite(sum)) { return float16_t(sum); } precise float virtual_addend = sum - product; precise float residual = (product - (sum - virtual_addend)) + (addend - virtual_addend); uint rounded_bits = f32tof16(sum) & 0xffffu; float rounded = f16tof32(rounded_bits); if (residual == 0.0 || rounded == sum) { return float16_t(rounded); } bool rounded_below = rounded < sum; bool negative = (rounded_bits & 0x8000u) != 0u; uint adjacent_bits = rounded_bits + (rounded_below != negative ? 1u : 0xffffffffu); float adjacent = f16tof32(adjacent_bits); float midpoint = !isfinite(rounded) || !isfinite(adjacent) ? (sum < 0.0 ? -65520.0 : 65520.0) : rounded + (adjacent - rounded) * 0.5; if (sum != midpoint) { return float16_t(rounded); } bool rounded_follows_residual = (residual > 0.0 && rounded > sum) || (residual < 0.0 && rounded < sum); return float16_t(rounded_follows_residual ? rounded : adjacent); }\n\
float16_t2 _besl_fma_f16(float16_t2 first, float16_t2 second, float16_t2 third) { return float16_t2(_besl_fma_f16(first.x, second.x, third.x), _besl_fma_f16(first.y, second.y, third.y)); }\n\
float16_t3 _besl_fma_f16(float16_t3 first, float16_t3 second, float16_t3 third) { return float16_t3(_besl_fma_f16(first.x, second.x, third.x), _besl_fma_f16(first.y, second.y, third.y), _besl_fma_f16(first.z, second.z, third.z)); }\n\
float16_t4 _besl_fma_f16(float16_t4 first, float16_t4 second, float16_t4 third) { return float16_t4(_besl_fma_f16(first.x, second.x, third.x), _besl_fma_f16(first.y, second.y, third.y), _besl_fma_f16(first.z, second.z, third.z), _besl_fma_f16(first.w, second.w, third.w)); }\n",
			);
		}
	}
}

/// The `DescriptorIndex` enum names where one descriptor of a binding sits in a shader-visible heap, so a declaration
/// can read it with `ResourceDescriptorHeap` or `SamplerDescriptorHeap`.
#[derive(Clone, Copy)]
pub(crate) enum DescriptorIndex {
	/// `offset` descriptors past the base of the set at position `set`: the set's resource base, or its sampler base
	/// when `sampler` is set.
	Set { set: u32, sampler: bool, offset: u32 },
	/// A fixed sampler, at the sampler heap index its state decides. See [`besl::SamplerState::fixed_index`].
	FixedSampler(u32),
}

impl std::fmt::Display for DescriptorIndex {
	/// Writes the heap index expression. A set's two bases are root constants: set `s` keeps its resource base in
	/// `_besl_sets[s >> 1][(s & 1) * 2]` and its sampler base in the component after it.
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match *self {
			Self::Set { set, sampler, offset } => {
				let component = ["x", "y", "z", "w"][((set & 1) * 2 + u32::from(sampler)) as usize];
				write!(formatter, "_besl_sets[{}].{component}", set >> 1)?;
				if offset != 0 {
					write!(formatter, "+{offset}u")?;
				}
				Ok(())
			}
			Self::FixedSampler(index) => write!(formatter, "{index}u"),
		}
	}
}

/// Declares the root constants that hold the base heap indices of each set the shader reads, sized to the last of
/// them, or nothing when the shader reads no descriptor.
///
/// Returns an error when a reachable binding has no placement, which linking gives every binding of a set `main`
/// takes, or when the shader reads more sets than the root constants hold.
fn emit_set_bases(program: &besl::Program, string: &mut String, order: &[besl::NodeId], break_char: &str) -> Result<(), ()> {
	let mut set_count = 0u32;
	for node in order {
		if let besl::Nodes::Binding { placement, .. } = program[node].node() {
			set_count = set_count.max(placement.ok_or(())?.set + 1);
		}
	}
	if set_count == 0 {
		return Ok(());
	}
	if set_count > besl::MAX_DESCRIPTOR_SETS {
		return Err(());
	}
	let _ = write!(
		string,
		"cbuffer _BeslSets : register(b1, space0) {{ uint4 _besl_sets[{}]; }};{break_char}",
		set_count.div_ceil(2)
	);
	Ok(())
}

/// Declares the binding `name` of `count` descriptors of `type_name` read from the heap at `index`.
///
/// A single descriptor is a static global. An array is a static global of a struct whose `operator[]` reads element
/// `i` at `index + i`, so references index it as they would a native array. Lanes may pick different elements, so
/// the element's heap index is always marked non-uniform.
fn emit_descriptor_declaration(
	string: &mut String,
	break_char: &str,
	type_name: impl std::fmt::Display,
	name: impl std::fmt::Display,
	index: DescriptorIndex,
	count: Option<u32>,
) {
	let heap = match index {
		DescriptorIndex::Set { sampler: false, .. } => "ResourceDescriptorHeap",
		DescriptorIndex::Set { sampler: true, .. } | DescriptorIndex::FixedSampler(_) => "SamplerDescriptorHeap",
	};
	if count.is_none() {
		let _ = write!(string, "static {type_name} {name} = {heap}[{index}];{break_char}");
		return;
	}
	let _ = write!(
		string,
		"struct _besl_array_{name} {{ {type_name} operator[](uint i) {{ return "
	);
	match index {
		// Every element of a fixed sampler array is the same sampler.
		DescriptorIndex::FixedSampler(_) => {
			let _ = write!(string, "{heap}[{index}]");
		}
		DescriptorIndex::Set { .. } => {
			let _ = write!(string, "{heap}[NonUniformResourceIndex({index}+i)]");
		}
	}
	let _ = write!(string, "; }} }};{break_char}static _besl_array_{name} {name};{break_char}");
}

/// Returns where raster stage input or output `node` goes in its stage's signature: the position and vertex indices
/// first, then the varyings by location, then the system values the next stage doesn't declare, so every varying
/// lines up with the register the previous stage wrote it to.
fn io_order(program: &besl::Program, node: &besl::NodeId) -> (u8, u8) {
	match program[node].node() {
		besl::Nodes::Input { name, .. } if crate::shader::generator::is_vertex_builtin_input(program.text(*name)) => (0, 0),
		besl::Nodes::Input { name, .. } if program.text(*name) == besl::PRIMITIVE_INDEX_BUILTIN => (2, 0),
		besl::Nodes::Output { name, .. } if besl::is_position_output(program.text(*name)) => (0, 0),
		besl::Nodes::Output { name, .. } if besl::is_render_target_array_index_output(program.text(*name)) => (2, 0),
		besl::Nodes::Input { location, .. } | besl::Nodes::Output { location, .. } => (1, *location),
		_ => (1, u8::MAX),
	}
}
