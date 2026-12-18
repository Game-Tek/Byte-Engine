use super::*;
impl<'p> Generator<'p> {
	pub(crate) fn emit_declarations(&mut self, string: &mut String, nodes: &[&besl::NodeId]) {
		for node in nodes {
			self.emit_node_string(string, node);
		}
	}

	/// Emits declared types. `stage_interface` names the struct a raster entry point returns, whose members stay
	/// native.
	pub(crate) fn emit_storage_declarations(
		&mut self,
		string: &mut String,
		nodes: &[&besl::NodeId],
		stage_interface: Option<&besl::NodeId>,
	) {
		for node in nodes {
			self.in_stage_interface_struct = stage_interface == Some(*node);
			self.emit_node_string(string, node);
			self.in_stage_interface_struct = false;
		}
	}

	pub(crate) fn emit_buffer_binding_structs(&mut self, string: &mut String, bindings: &[&besl::NodeId]) {
		let program = self.program;
		for binding in bindings {
			if let besl::Nodes::Binding {
				r#type: besl::BindingTypes::Buffer { members },
				..
			} = program[*binding].node()
			{
				self.emit_buffer_binding_struct(string, binding, members.as_slice());
			}
		}
	}

	/// Emits the shared MSL module skeleton for a shader stage: storage declarations, push constant and binding
	/// structs, stage-specific types, helper functions, and the stage entry point, restoring `stage_context` afterwards.
	pub(crate) fn emit_shader_module<R>(
		&mut self,
		string: &mut String,
		order: &[besl::NodeId],
		stage_interface: Option<&besl::NodeId>,
		prepare_stage: impl FnOnce(&mut Self, &mut String, &ClassifiedNodes<'_>) -> StageContext,
		emit_entry_point: impl FnOnce(&mut Self, &mut String, &ClassifiedNodes<'_>) -> R,
	) -> R {
		let nodes = self.classify_nodes(order);
		self.emit_storage_declarations(string, &nodes.declarations, stage_interface);
		if let Some(push_constant) = nodes.push_constant {
			self.emit_push_constant_struct(string, push_constant);
		}
		self.emit_buffer_binding_structs(string, &nodes.bindings);
		self.emit_argument_buffer_structs(string);
		let context = prepare_stage(self, string, &nodes);
		let previous_stage_context = self.stage_context.replace(context);
		self.emit_functions(string, &nodes.functions);
		let result = emit_entry_point(self, string, &nodes);
		self.stage_context = previous_stage_context;
		result
	}

	/// Generates a vertex or fragment shader: the shared resource declarations, the stage's IO structs, the helper
	/// functions, and the entry point.
	pub(crate) fn generate_raster_shader(
		&mut self,
		string: &mut String,
		order: &[besl::NodeId],
		main_function_node: &besl::NodeId,
		stage: Stages,
	) {
		let vertex = matches!(stage, Stages::Vertex);
		let return_type = match self.program[main_function_node].node() {
			besl::Nodes::Function { return_type, .. } => Some(*return_type),
			_ => None,
		};
		self.emit_shader_module(
			string,
			order,
			return_type.as_ref(),
			|this, string, nodes| {
				if vertex {
					this.emit_vertex_input_struct(string, &nodes.inputs);
					this.emit_vertex_output_struct(string, &nodes.outputs);
				} else {
					this.emit_fragment_input_struct(string, &nodes.inputs);
					if !nodes.outputs.is_empty() {
						this.emit_fragment_output_struct(string, &nodes.outputs);
					}
				}
				// Only vertex shaders receive the invocation indices.
				let program = this.program;
				let has_input = |builtin: &str| {
					vertex
						&& nodes.inputs.iter().any(
							|input| matches!(program[*input].node(), besl::Nodes::Input { name, .. } if program.text(*name) == builtin),
						)
				};
				StageContext::Raster(RasterStageContext {
					has_resources: this.has_argument_sets(),
					has_push_constant: nodes.push_constant.is_some(),
					has_vertex_index: has_input(besl::VERTEX_INDEX_BUILTIN),
					has_instance_index: has_input(besl::INSTANCE_INDEX_BUILTIN),
					fragment: !vertex,
					early_fragment_tests: matches!(
						stage,
						Stages::Fragment {
							early_fragment_tests: true
						}
					),
				})
			},
			|this, string, nodes| {
				let Some(StageContext::Raster(context)) = &this.stage_context else {
					return;
				};
				let context = *context;
				if vertex {
					this.emit_vertex_entry_point(string, main_function_node, &nodes.inputs, &nodes.outputs, context);
				} else {
					this.emit_fragment_entry_point(string, main_function_node, &nodes.inputs, &nodes.outputs, context);
				}
			},
		);
	}

	/// Emits every helper function's prototype, then every body, so helpers can call each other in any order.
	pub(crate) fn emit_functions(&mut self, string: &mut String, functions: &[&besl::NodeId]) {
		for node in functions.iter().rev() {
			self.emit_function_prototype(string, node);
		}
		for node in functions.iter().rev() {
			self.emit_node_string(string, node);
		}
	}

	/// Records the workgroup variables a compute or object entry point declares and forwards to its helpers.
	fn stage_workgroups(&self, workgroups: &[&besl::NodeId]) -> Vec<StageWorkgroup> {
		let program = self.program;
		workgroups
			.iter()
			.filter_map(|workgroup| {
				let workgroup = &program[*workgroup];
				let besl::Nodes::Workgroup { name, format, count } = workgroup.node() else {
					return None;
				};
				let msl_type = Self::type_identifier(program.name(*format).unwrap()).to_string();
				Some(StageWorkgroup {
					name: *name,
					msl_type,
					count: count.map(|count| count.get()),
				})
			})
			.collect()
	}

	pub(crate) fn emit_vertex_input_struct(&mut self, string: &mut String, inputs: &[&besl::NodeId]) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		self.emit_named_struct_start(string, "VertexInput");

		for input in inputs {
			let input = &program[*input];
			let besl::Nodes::Input {
				name, location, format, ..
			} = input.node()
			else {
				continue;
			};
			if crate::shader::generator::is_vertex_builtin_input(program.text(*name)) {
				continue;
			}
			formatting.push_indentation(string, 1);
			let _ = write!(
				string,
				"{} {} [[attribute({location})]]",
				Self::translate_type(program.name(*format).unwrap()),
				Self::identifier(program.text(*name))
			);
			formatting.push_statement_end(string);
		}

		self.emit_struct_declaration_end(string);
	}

	pub(crate) fn emit_fragment_input_struct(&mut self, string: &mut String, inputs: &[&besl::NodeId]) {
		let program = self.program;
		self.emit_named_struct_start(string, "FragmentInput");

		for input in inputs {
			let input = &program[*input];
			let besl::Nodes::Input {
				name, location, format, ..
			} = input.node()
			else {
				continue;
			};
			// Raster builtins arrive as entry-point parameters instead of stage attributes.
			if program.text(*name) == "front_facing"
				|| crate::shader::generator::is_fragment_builtin_input(program.text(*name))
			{
				continue;
			}
			self.emit_user_attribute(string, program.text(*name), format, *location);
		}

		self.emit_struct_declaration_end(string);
	}

	/// Emits one user attribute field that links a raster stage output to the next stage's input.
	///
	/// Metal cannot interpolate integers, so integer attributes are `[[flat]]`.
	fn emit_user_attribute(&self, string: &mut String, name: &str, format: &besl::NodeId, location: u8) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		formatting.push_indentation(string, 1);
		let format = &program[format];
		let type_name = program.text(format.get_name().unwrap());
		let _ = write!(string, "{} {}", Self::translate_type(type_name), Self::identifier(name));
		if is_integer_besl_type(type_name) {
			string.push_str(" [[flat]]");
		}
		let _ = write!(string, " [[user(locn{location})]]");
		formatting.push_statement_end(string);
	}

	pub(crate) fn emit_fragment_output_struct(&mut self, string: &mut String, outputs: &[&besl::NodeId]) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		self.emit_named_struct_start(string, "FragmentOutput");

		for output in outputs {
			let output = &program[*output];
			let besl::Nodes::Output {
				name,
				location,
				format,
				count: None,
				..
			} = output.node()
			else {
				continue;
			};
			formatting.push_indentation(string, 1);
			let _ = write!(
				string,
				"{} {}",
				Self::translate_type(program.name(*format).unwrap()),
				Self::identifier(program.text(*name))
			);
			match program.text(*name) {
				name if besl::is_fragment_depth_output(name) => string.push_str(" [[depth(any)]]"),
				"stencil" => string.push_str(" [[stencil]]"),
				"sample_mask" => string.push_str(" [[sample_mask]]"),
				_ => {
					let _ = write!(string, " [[color({location})]]");
				}
			}
			formatting.push_statement_end(string);
		}

		self.emit_struct_declaration_end(string);
	}

	pub(crate) fn emit_vertex_output_struct(&mut self, string: &mut String, outputs: &[&besl::NodeId]) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		self.emit_named_struct_start(string, "VertexOutput");

		formatting.push_indentation(string, 1);
		// Raster positions are invariant, see `-fpreserve-invariance`.
		string.push_str("float4 position [[position, invariant]]");
		formatting.push_statement_end(string);

		for output in outputs {
			let output = &program[*output];
			let besl::Nodes::Output {
				name,
				location,
				format,
				count: None,
				..
			} = output.node()
			else {
				continue;
			};
			if besl::is_position_output(program.text(*name)) {
				continue;
			}
			if besl::is_render_target_array_index_output(program.text(*name)) {
				formatting.push_indentation(string, 1);
				string.push_str("uint render_target_array_index [[render_target_array_index]]");
				formatting.push_statement_end(string);
				continue;
			}
			self.emit_user_attribute(string, program.text(*name), format, *location);
		}

		self.emit_struct_declaration_end(string);
	}

	pub(crate) fn emit_raster_input_locals(
		&mut self,
		string: &mut String,
		inputs: &[&besl::NodeId],
		input_name: &str,
		builtin_values: &[(&str, &str)],
		indent: usize,
	) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		for input in inputs {
			let input = &program[*input];
			let besl::Nodes::Input { name, format, .. } = input.node() else {
				continue;
			};
			let builtin_value = builtin_values
				.iter()
				.find_map(|(builtin_name, value)| (*builtin_name == program.text(*name)).then_some(*value));
			// Builtin entry-point parameters already use their BESL names and need no local mirror.
			if builtin_value == Some(program.text(*name)) {
				continue;
			}
			formatting.push_indentation(string, indent);
			let _ = write!(
				string,
				"{} {}",
				Self::translate_type(program.name(*format).unwrap()),
				Self::identifier(program.text(*name))
			);
			string.push('=');
			if let Some(value) = builtin_value {
				string.push_str(value);
			} else {
				string.push_str(input_name);
				string.push('.');
				Self::identifier(program.text(*name)).push_to(string);
			}
			formatting.push_statement_end(string);
		}
	}

	pub(crate) fn emit_raster_output_locals(&mut self, string: &mut String, outputs: &[&besl::NodeId], indent: usize) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		for output in outputs {
			let output = &program[*output];
			let besl::Nodes::Output { name, format, count, .. } = output.node() else {
				continue;
			};
			if count.is_some() {
				continue;
			}
			formatting.push_indentation(string, indent);
			let _ = write!(
				string,
				"{} {}",
				Self::translate_type(program.name(*format).unwrap()),
				Self::identifier(program.text(*name))
			);
			formatting.push_statement_end(string);
		}
	}

	pub(crate) fn emit_raster_output_assignments(
		&mut self,
		string: &mut String,
		outputs: &[&besl::NodeId],
		output_name: &str,
		indent: usize,
	) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		for output in outputs {
			let output = &program[*output];
			let besl::Nodes::Output { name, count, .. } = output.node() else {
				continue;
			};
			if count.is_some() {
				continue;
			}
			formatting.push_indentation(string, indent);
			string.push_str(output_name);
			string.push('.');
			if besl::is_position_output(program.text(*name)) {
				string.push_str("position");
			} else if besl::is_render_target_array_index_output(program.text(*name)) {
				string.push_str("render_target_array_index");
			} else {
				Self::identifier(program.text(*name)).push_to(string);
			}
			string.push('=');
			Self::identifier(program.text(*name)).push_to(string);
			formatting.push_statement_end(string);
		}
	}

	pub(crate) fn emit_vertex_entry_point(
		&mut self,
		string: &mut String,
		main_function_node: &besl::NodeId,
		inputs: &[&besl::NodeId],
		outputs: &[&besl::NodeId],
		context: RasterStageContext,
	) {
		let program = self.program;
		let node = &program[main_function_node];
		let besl::Nodes::Function { statements, .. } = node.node() else {
			return;
		};
		let formatting = ShaderFormatting::new(self.minified);

		string.push_str("vertex VertexOutput ");
		string.push_str(MSL_ENTRY_POINT);
		string.push_str("(VertexInput in [[stage_in]]");
		if context.has_vertex_index {
			self.emit_separator(string);
			let _ = write!(string, "uint {} [[vertex_id]]", besl::VERTEX_INDEX_BUILTIN);
		}
		if context.has_instance_index {
			self.emit_separator(string);
			let _ = write!(string, "uint {} [[instance_id]]", besl::INSTANCE_INDEX_BUILTIN);
		}
		if context.has_push_constant {
			self.emit_separator(string);
			self.emit_push_constant_parameter(string);
		}
		if context.has_resources {
			self.emit_separator(string);
			self.emit_argument_buffer_parameter(string);
		}

		formatting.push_block_start(string);

		// Mirror BESL global stage inputs and outputs through local variables so both ordinary BESL
		// assignments and raw statement snippets lower to a valid Metal entry point.
		self.emit_raster_input_locals(
			string,
			inputs,
			"in",
			&[
				(besl::VERTEX_INDEX_BUILTIN, besl::VERTEX_INDEX_BUILTIN),
				(besl::INSTANCE_INDEX_BUILTIN, besl::INSTANCE_INDEX_BUILTIN),
			],
			1,
		);
		formatting.push_indentation(string, 1);
		string.push_str("VertexOutput out");
		formatting.push_statement_end(string);
		self.emit_raster_output_locals(string, outputs, 1);

		self.emit_statement_block(string, statements, 1);

		self.emit_raster_output_assignments(string, outputs, "out", 1);
		formatting.push_indentation(string, 1);
		string.push_str("return out");
		formatting.push_statement_end(string);

		self.emit_block_end(string);
	}

	pub(crate) fn emit_fragment_entry_point(
		&mut self,
		string: &mut String,
		main_function_node: &besl::NodeId,
		inputs: &[&besl::NodeId],
		outputs: &[&besl::NodeId],
		context: RasterStageContext,
	) {
		let program = self.program;
		let node = &program[main_function_node];
		let besl::Nodes::Function {
			statements, return_type, ..
		} = node.node()
		else {
			return;
		};
		let formatting = ShaderFormatting::new(self.minified);
		let return_type_name = program.name(*return_type).unwrap_or("void").to_string();
		let returns_explicit_output = return_type_name != "void";
		let has_outputs = !outputs.is_empty();

		if context.early_fragment_tests {
			string.push_str("[[early_fragment_tests]] ");
		}
		string.push_str("fragment ");
		if returns_explicit_output {
			Self::emit_type_name(string, &return_type_name);
		} else if has_outputs {
			string.push_str("FragmentOutput");
		} else {
			string.push_str("void");
		}
		string.push(' ');
		string.push_str(MSL_ENTRY_POINT);
		string.push_str("(FragmentInput in [[stage_in]]");
		// The window position, which `thread_id` reads as the fragment's pixel.
		self.emit_separator(string);
		string.push_str("float4 _besl_fragment_position [[position]]");
		let has_input = |builtin: &str| {
			inputs.iter().any(
				|input| matches!(program[*input].node(), besl::Nodes::Input { name, .. } if program.text(*name) == builtin),
			)
		};
		if has_input("front_facing") {
			self.emit_separator(string);
			string.push_str("bool front_facing [[front_facing]]");
		}
		if has_input(besl::PRIMITIVE_INDEX_BUILTIN) {
			self.emit_separator(string);
			let _ = write!(string, "uint {} [[primitive_id]]", besl::PRIMITIVE_INDEX_BUILTIN);
		}
		if context.has_push_constant {
			self.emit_separator(string);
			self.emit_push_constant_parameter(string);
		}
		if context.has_resources {
			self.emit_separator(string);
			self.emit_argument_buffer_parameter(string);
		}
		self.emit_input_attachment_parameters(string);

		formatting.push_block_start(string);

		// Mirror BESL global stage inputs through local variables so ordinary BESL can read
		// stage inputs while explicit output structs can be returned directly.
		self.emit_raster_input_locals(
			string,
			inputs,
			"in",
			&[
				("front_facing", "front_facing"),
				(besl::PRIMITIVE_INDEX_BUILTIN, besl::PRIMITIVE_INDEX_BUILTIN),
				// The pixel comes from the one `[[position]]` parameter the entry point always takes.
				(besl::PIXEL_BUILTIN, "uint2(_besl_fragment_position.xy)"),
			],
			1,
		);

		if returns_explicit_output {
			self.emit_statement_block(string, statements, 1);
		} else if has_outputs {
			formatting.push_indentation(string, 1);
			string.push_str("FragmentOutput out");
			formatting.push_statement_end(string);
			self.emit_raster_output_locals(string, outputs, 1);

			self.in_fragment_output_body = true;
			self.emit_statement_block(string, statements, 1);
			self.in_fragment_output_body = false;

			self.emit_raster_output_assignments(string, outputs, "out", 1);
			formatting.push_indentation(string, 1);
			string.push_str("return out");
			formatting.push_statement_end(string);
		} else {
			self.emit_statement_block(string, statements, 1);
		}

		self.emit_block_end(string);
	}

	/// Emits a tile shader as a Metal tile function: a kernel that a render pass dispatches once per tile, which writes
	/// its `output` declarations to the pass's color attachments through an implicit imageblock.
	///
	/// The body follows the compute lowering. The entry point derives the compute invocation values from the thread's
	/// place in its tile, so helpers receive the same context as compute helpers, plus the imageblock and the extent.
	pub(crate) fn generate_tile_shader(
		&mut self,
		string: &mut String,
		order: &[besl::NodeId],
		main_function_node: &besl::NodeId,
		tile: u32,
		threads: u32,
		uses_simd_lane_id: bool,
	) {
		self.emit_shader_module(
			string,
			order,
			None,
			|this, string, nodes| {
				let (imageblock_field_count, input_attachment_fields) = this.emit_tile_outputs_struct(string, &nodes.outputs);
				let program = this.program;
				// Tile functions take their workgroup storage as threadgroup arguments, whose sizes the render pass reserves.
				this.tile_threadgroup_memory = nodes
					.workgroups
					.iter()
					.filter_map(|workgroup| match program[*workgroup].node() {
						besl::Nodes::Workgroup { format, count, .. } => {
							// The stage rules allow only types with a known size, so the fallback never applies.
							let bytes = super::super::tile::workgroup_bytes(program.name(*format).unwrap_or_default()).unwrap_or(16)
								* count.map_or(1, |count| count.get() as u32);
							// Metal places threadgroup arguments at 16-byte offsets.
							Some(bytes.next_multiple_of(16))
						}
						_ => None,
					})
					.collect();
				StageContext::Tile {
					compute: ComputeStageContext {
						has_resources: this.has_argument_sets(),
						has_push_constant: nodes.push_constant.is_some(),
						workgroups: this.stage_workgroups(&nodes.workgroups),
					},
					tile: TileStageContext {
						tile,
						threads,
						imageblock_field_count,
						input_attachment_fields,
					},
				}
			},
			|this, string, nodes| {
				this.emit_tile_entry_point(
					string,
					main_function_node,
					nodes.push_constant,
					&nodes.workgroups,
					uses_simd_lane_id,
				);
			},
		);
	}

	/// Emits the struct that holds one pixel of every tile output and reachable input attachment at its color index.
	///
	/// When an input attachment shares a color index with a `vec4f` output, both map to that output's member so the
	/// implicit imageblock never declares duplicate `[[color(n)]]` fields. Returns the total emitted member count and
	/// the member name for each reachable input attachment.
	fn emit_tile_outputs_struct(
		&mut self,
		string: &mut String,
		outputs: &[&besl::NodeId],
	) -> (usize, Vec<(besl::NodeId, String)>) {
		let program = self.program;
		let formatting = ShaderFormatting::new(self.minified);
		self.emit_named_struct_start(string, TILE_OUTPUTS_STRUCT);
		let mut output_members: Vec<(u8, String)> = Vec::new();
		for output in outputs {
			let output = &program[*output];
			let besl::Nodes::Output { name, location, .. } = output.node() else {
				continue;
			};
			let mut member = String::new();
			Self::identifier(program.text(*name)).push_to(&mut member);
			formatting.push_indentation(string, 1);
			let _ = write!(string, "float4 {member} [[color({location})]]");
			formatting.push_statement_end(string);
			output_members.push((*location, member));
		}
		let mut field_count = output_members.len();
		let mut input_attachment_fields = Vec::with_capacity(self.input_attachments.len());
		for &binding_node in &self.input_attachments {
			let besl::Nodes::Binding {
				name,
				r#type: besl::BindingTypes::InputAttachment { texels, attachment },
				..
			} = program[binding_node].node()
			else {
				continue;
			};
			if let Some((_, existing_member)) = output_members.iter().find(|(location, _)| location == attachment) {
				input_attachment_fields.push((binding_node, existing_member.clone()));
				continue;
			}
			let member = crate::shader::generator::binding_global(program.text(*name)).to_string();
			formatting.push_indentation(string, 1);
			let _ = write!(
				string,
				"{} {member} [[color({attachment})]]",
				input_attachment_type(texels.is_some()),
			);
			formatting.push_statement_end(string);
			field_count += 1;
			input_attachment_fields.push((binding_node, member));
		}
		self.emit_struct_declaration_end(string);
		(field_count, input_attachment_fields)
	}

	pub(crate) fn generate_compute_shader(
		&mut self,
		string: &mut String,
		order: &[besl::NodeId],
		main_function_node: &besl::NodeId,
		uses_simd_lane_id: bool,
	) {
		self.emit_shader_module(
			string,
			order,
			None,
			|this, string, nodes| {
				this.emit_declarations(string, &nodes.inputs);
				this.emit_declarations(string, &nodes.outputs);
				StageContext::Compute(ComputeStageContext {
					has_resources: this.has_argument_sets(),
					has_push_constant: nodes.push_constant.is_some(),
					workgroups: this.stage_workgroups(&nodes.workgroups),
				})
			},
			|this, string, nodes| {
				this.emit_compute_entry_point(
					string,
					main_function_node,
					nodes.push_constant,
					&nodes.workgroups,
					uses_simd_lane_id,
				);
			},
		);
	}

	pub(crate) fn generate_task_shader(
		&mut self,
		string: &mut String,
		order: &[besl::NodeId],
		main_function_node: &besl::NodeId,
		maximum_mesh_threadgroups: u32,
		uses_simd_lane_id: bool,
	) {
		self.emit_shader_module(
			string,
			order,
			None,
			|this, string, nodes| {
				this.emit_object_payload_struct(string, &nodes.task_payloads);
				StageContext::Task(TaskStageContext {
					has_resources: this.has_argument_sets(),
					has_push_constant: nodes.push_constant.is_some(),
					has_task_payload: !nodes.task_payloads.is_empty(),
					workgroups: this.stage_workgroups(&nodes.workgroups),
				})
			},
			|this, string, nodes| {
				let has_resources = this.has_argument_sets();
				this.emit_task_entry_point(
					string,
					main_function_node,
					has_resources,
					nodes.push_constant,
					&nodes.task_payloads,
					&nodes.workgroups,
					maximum_mesh_threadgroups,
					uses_simd_lane_id,
				);
			},
		);
	}

	pub(crate) fn generate_mesh_shader(
		&mut self,
		string: &mut String,
		order: &[besl::NodeId],
		main_function_node: &besl::NodeId,
		maximum_vertices: u32,
		maximum_primitives: u32,
		uses_render_target_array_index: bool,
		uses_simd_lane_id: bool,
	) {
		self.emit_shader_module(
			string,
			order,
			None,
			|this, string, nodes| {
				let program = this.program;
				let mesh_output_fields = nodes
					.outputs
					.iter()
					.filter_map(|output| {
						let output = &program[*output];
						let besl::Nodes::Output {
							name,
							count: Some(_),
							per_vertex,
							..
						} = output.node()
						else {
							return None;
						};
						Some((*per_vertex, Self::mesh_output_field_name(program.text(*name)).to_string()))
					})
					.collect();
				this.emit_declarations(string, &nodes.inputs);
				this.emit_object_payload_struct(string, &nodes.task_payloads);
				this.emit_mesh_output_structs(string, &nodes.outputs, uses_render_target_array_index);
				StageContext::Mesh(MeshStageContext {
					has_resources: this.has_argument_sets(),
					has_push_constant: nodes.push_constant.is_some(),
					has_task_payload: !nodes.task_payloads.is_empty(),
					mesh_output_fields,
					workgroups: this.stage_workgroups(&nodes.workgroups),
					maximum_vertices,
					maximum_primitives,
				})
			},
			|this, string, nodes| {
				let has_resources = this.has_argument_sets();
				this.emit_mesh_entry_point_argument_buffers(
					string,
					main_function_node,
					has_resources,
					nodes.push_constant,
					!nodes.task_payloads.is_empty(),
					&nodes.workgroups,
					maximum_vertices,
					maximum_primitives,
					uses_simd_lane_id,
				);
			},
		);
	}

	pub(crate) fn mesh_output_field_name(name: &str) -> &str {
		name.strip_prefix("out_").unwrap_or(name)
	}

	pub(crate) fn emit_mesh_output_structs(
		&mut self,
		string: &mut String,
		outputs: &[&besl::NodeId],
		uses_render_target_array_index: bool,
	) {
		let formatting = ShaderFormatting::new(self.minified);
		self.emit_named_struct_start(string, "VertexOutput");
		formatting.push_indentation(string, 1);
		// Raster positions are invariant, see `-fpreserve-invariance`.
		string.push_str("float4 position [[position, invariant]]");
		formatting.push_statement_end(string);
		self.emit_mesh_output_fields(string, outputs, true);
		self.emit_struct_declaration_end(string);

		self.emit_named_struct_start(string, "PrimitiveOutput");
		if uses_render_target_array_index {
			formatting.push_indentation(string, 1);
			string.push_str("uint render_target_array_index [[render_target_array_index]]");
			formatting.push_statement_end(string);
		}
		self.emit_mesh_output_fields(string, outputs, false);
		self.emit_struct_declaration_end(string);
	}

	/// Emits the mesh output arrays of one rate as user attributes of their native vertex or primitive struct.
	fn emit_mesh_output_fields(&self, string: &mut String, outputs: &[&besl::NodeId], vertex_rate: bool) {
		let program = self.program;
		for output in outputs {
			let output = &program[*output];
			let besl::Nodes::Output {
				name,
				location,
				format,
				count: Some(_),
				per_vertex,
			} = output.node()
			else {
				continue;
			};
			if *per_vertex == vertex_rate {
				self.emit_user_attribute(string, Self::mesh_output_field_name(program.text(*name)), format, *location);
			}
		}
	}
}
