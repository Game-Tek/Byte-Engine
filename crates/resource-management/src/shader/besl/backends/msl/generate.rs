use super::*;
impl<'p> Generator<'p> {
	/// Generates an MSL shader from a BESL AST.
	///
	/// # Arguments
	///
	/// * `shader_compilation_settings` - The shader compilation settings.
	/// * `main_function_node` - The shader's main function node.
	///
	/// # Returns
	///
	/// The MSL shader as a string.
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
		let order = ordered_shader_nodes(program, main_function_node, "MSL");
		self.collect_argument_sets(main_function_node, shader_compilation_settings.stage.is_ray_tracing())?;
		self.generate_order(shader_compilation_settings, main_function_node, &order)
	}

	/// Generates an MSL shader whose resource ABI holds every descriptor set layout `main` uses.
	///
	/// Code reachable from `main` is emitted. Each layout with a binding that code uses becomes one argument buffer
	/// that declares the layout's every binding, so every shader that shares the layout reads one native set. A layout
	/// `main` never reaches takes no argument buffer, except in a ray tracing stage, which takes every layout the
	/// program declares. A ray generation shader also takes the push constant the program declares: it passes the
	/// addresses of both to the closest hits it runs, which can read what the kernel doesn't.
	pub fn generate_program(&mut self, shader_compilation_settings: &ShaderGenerationSettings) -> Result<String, ()> {
		let program = self.program;
		let main = program.get_main().ok_or(())?;
		self.tile_threadgroup_memory.clear();
		let mut order = ordered_shader_nodes(program, &main, "MSL");
		Self::append_declared_bindings(program, &program.root(), &mut order);
		if matches!(shader_compilation_settings.stage, Stages::RayGeneration) {
			Self::append_declared_push_constant(program, &program.root(), &mut order);
		}
		self.collect_argument_sets(&program.root(), shader_compilation_settings.stage.is_ray_tracing())?;
		self.generate_order(shader_compilation_settings, &main, &order)
	}

	/// Records the descriptor sets the shader takes as argument buffers: every set under `scope`, the program's root or
	/// its `main`, that code reachable from `main` uses, or every set when `keep_unused` is set, as ray tracing stages
	/// need.
	///
	/// The sets come from the same reflection that produces the shader's persisted interface, at the same positions,
	/// so set `n` here is set `n` there whether or not the shader takes the sets before it.
	fn collect_argument_sets(&mut self, scope: &besl::NodeId, keep_unused: bool) -> Result<(), ()> {
		let program = self.program;
		let sets = crate::shader::besl::evaluation::collect_set_nodes(program, scope).map_err(|_| ())?;

		self.argument_sets.clear();
		self.binding_sets.clear();
		self.input_attachments.clear();
		for set in sets {
			if !keep_unused && set.used == 0 {
				self.argument_sets.push(None);
				continue;
			}
			// Every argument ID of the set must fit, so emission never wraps one.
			let mut ids = 0u32;
			for (index, node_id) in set.nodes.iter().enumerate() {
				let node = &program[node_id];
				let besl::Nodes::Binding { name, r#type, count, .. } = node.node() else {
					continue;
				};
				// An input attachment keeps its entry in the set, so the IDs after it don't move, but the shader reads
				// it through its `[[color(n)]]` parameter, and only when code reachable from `main` reads it.
				if let besl::BindingTypes::InputAttachment { .. } = r#type {
					ids = ids.checked_add(1).ok_or(())?;
					if set.used & (1 << index) != 0 {
						self.input_attachments.push(*node_id);
					}
					continue;
				}
				let count = count.map_or(1, |count| count.get());
				let reserved = match r#type {
					besl::BindingTypes::CombinedImageSampler { sampler: None, .. } => count.checked_mul(2).ok_or(())?,
					_ => count,
				};
				ids = ids.checked_add(reserved).ok_or(())?;
				self.binding_sets.insert(*name, self.argument_sets.len());
			}
			self.argument_sets.push(Some(set.nodes));
		}
		// Sets after the last one the shader takes need no position.
		while self.argument_sets.last().is_some_and(Option::is_none) {
			self.argument_sets.pop();
		}

		if self.argument_sets.len() > besl::MAX_DESCRIPTOR_SETS as usize {
			return Err(());
		}
		Ok(())
	}

	/// Appends authored binding declarations without traversing unreachable executable nodes.
	fn append_declared_bindings(program: &besl::Program, node: &besl::NodeId, order: &mut Vec<besl::NodeId>) {
		match program[node].node() {
			besl::Nodes::Binding { r#type, .. } => {
				match r#type {
					besl::BindingTypes::Buffer { members } => {
						for member in members {
							Self::append_storage_type_declarations(program, member, order);
						}
					}
					besl::BindingTypes::BufferArray { element, .. } => {
						Self::append_storage_type_declarations(program, element, order);
					}
					besl::BindingTypes::Image { .. }
					| besl::BindingTypes::CombinedImageSampler { .. }
					| besl::BindingTypes::AccelerationStructure
					| besl::BindingTypes::InputAttachment { .. } => {}
				}
				if !order.contains(node) {
					order.push(*node);
				}
			}
			// A layer's set belongs to the shader only when `main` takes the layer.
			besl::Nodes::Scope { children, .. }
			| besl::Nodes::Layer {
				members: children,
				entry: Some(_),
				..
			} => {
				for child in children {
					Self::append_declared_bindings(program, child, order);
				}
			}
			_ => {}
		}
	}

	/// Appends the push constant block `program` declares, and the structs its members use, when code reachable from
	/// `main` doesn't reach it.
	fn append_declared_push_constant(program: &besl::Program, node: &besl::NodeId, order: &mut Vec<besl::NodeId>) {
		match program[node].node() {
			besl::Nodes::PushConstant { members } => {
				for member in members {
					Self::append_storage_type_declarations(program, member, order);
				}
				if !order.contains(node) {
					order.push(*node);
				}
			}
			besl::Nodes::Scope { children, .. }
			| besl::Nodes::Layer {
				members: children,
				entry: Some(_),
				..
			} => {
				for child in children {
					Self::append_declared_push_constant(program, child, order);
				}
			}
			_ => {}
		}
	}

	/// Retains user struct declarations required to represent an authored buffer binding.
	fn append_storage_type_declarations(program: &besl::Program, node: &besl::NodeId, order: &mut Vec<besl::NodeId>) {
		let node_borrow = &program[node];
		match node_borrow.node() {
			besl::Nodes::Member { r#type, .. } => Self::append_storage_type_declarations(program, r#type, order),
			besl::Nodes::Struct { fields, .. } if !fields.is_empty() => {
				for field in fields {
					Self::append_storage_type_declarations(program, field, order);
				}
				if !order.contains(node) {
					order.push(*node);
				}
			}
			_ => {}
		}
	}

	/// Emits one shader from the reachable node order and its complete resource declarations.
	fn generate_order(
		&mut self,
		shader_compilation_settings: &ShaderGenerationSettings,
		main_function_node: &besl::NodeId,
		order: &[besl::NodeId],
	) -> Result<String, ()> {
		let program = self.program;
		crate::shader::generator::validate_workgroup_storage_stage(program, &shader_compilation_settings.stage, order)?;
		crate::shader::generator::validate_raster_builtins(program, &shader_compilation_settings.stage, order)?;
		let intrinsic_requirements = intrinsic_requirements(program, order);
		if intrinsic_requirements.uses_subgroup_intrinsics
			&& !matches!(
				shader_compilation_settings.stage,
				Stages::Compute { .. } | Stages::Tile { .. } | Stages::Task { .. } | Stages::Mesh { .. }
			)
		{
			return Err(());
		}
		self.collect_packed_mat4x3_members(order);
		self.hidden_contexts = analyze_hidden_contexts(program, order);

		let downsample_helper_capacity =
			if intrinsic_requirements.uses_downsample_min || intrinsic_requirements.uses_downsample_max {
				4096
			} else {
				0
			};
		let mut string = String::with_capacity(2048 + downsample_helper_capacity);

		let uses_ray_tracing = self.uses_ray_tracing(shader_compilation_settings.stage, order, &intrinsic_requirements);
		self.generate_msl_header_block(
			&mut string,
			shader_compilation_settings,
			&intrinsic_requirements,
			uses_ray_tracing,
		);
		self.emit_static_samplers(&mut string, order);

		match shader_compilation_settings.stage {
			Stages::Vertex if self.has_raster_interface(order) => {
				self.generate_raster_shader(&mut string, order, main_function_node, shader_compilation_settings.stage)
			}
			Stages::Fragment { .. } if self.has_raster_interface(order) || self.has_non_void_return(main_function_node) => {
				self.generate_raster_shader(&mut string, order, main_function_node, shader_compilation_settings.stage)
			}
			Stages::Compute { .. } => self.generate_compute_shader(
				&mut string,
				order,
				main_function_node,
				intrinsic_requirements.uses_simd_lane_id,
			),
			Stages::Tile { tile, local_size } => self.generate_tile_shader(
				&mut string,
				order,
				main_function_node,
				tile,
				local_size.width(),
				intrinsic_requirements.uses_simd_lane_id,
			),
			Stages::Task {
				maximum_mesh_threadgroups,
				..
			} => self.generate_task_shader(
				&mut string,
				order,
				main_function_node,
				maximum_mesh_threadgroups,
				intrinsic_requirements.uses_simd_lane_id,
			),
			Stages::Mesh {
				maximum_vertices,
				maximum_primitives,
				..
			} => self.generate_mesh_shader(
				&mut string,
				order,
				main_function_node,
				maximum_vertices,
				maximum_primitives,
				intrinsic_requirements.uses_render_target_array_index,
				intrinsic_requirements.uses_simd_lane_id,
			),
			Stages::RayGeneration => self.generate_ray_generation_shader(&mut string, order, main_function_node),
			Stages::ClosestHit => self.generate_closest_hit_shader(&mut string, order, main_function_node)?,
			_ => {
				for node in order {
					self.emit_node_string(&mut string, node);
				}
			}
		}

		Ok(string)
	}

	/// Finds every logical affine matrix that needs a packed Metal storage representation.
	///
	/// Members are recorded by their declaration node. A `mat4x3f` array buffer is recorded by its binding node.
	pub(crate) fn collect_packed_mat4x3_members(&mut self, order: &[besl::NodeId]) {
		let program = self.program;
		self.packed_mat4x3_members.clear();
		let mut visited_structs = Vec::new();
		for node_reference in order {
			let node = &program[node_reference];
			let besl::Nodes::Binding { r#type, .. } = node.node() else {
				continue;
			};
			match r#type {
				besl::BindingTypes::Buffer { members } => {
					for member in members {
						self.collect_packed_mat4x3_member(member, &mut visited_structs);
					}
				}
				besl::BindingTypes::BufferArray { element, .. } => {
					let element = &program[element];
					if element.get_name().map(|name| program.text(name)) == Some("mat4x3f") {
						self.packed_mat4x3_members.push(*node_reference);
					} else if let besl::Nodes::Struct { fields, .. } = element.node() {
						for field in fields {
							self.collect_packed_mat4x3_member(field, &mut visited_structs);
						}
					}
				}
				besl::BindingTypes::Image { .. }
				| besl::BindingTypes::CombinedImageSampler { .. }
				| besl::BindingTypes::AccelerationStructure
				| besl::BindingTypes::InputAttachment { .. } => {}
			}
		}
	}

	/// Recurses through one buffer member without changing the logical BESL type graph.
	pub(crate) fn collect_packed_mat4x3_member(&mut self, member: &besl::NodeId, visited_structs: &mut Vec<besl::NodeId>) {
		let program = self.program;
		let member_reference = *member;
		let r#type = {
			let member = &program[member];
			let besl::Nodes::Member { r#type, .. } = member.node() else {
				return;
			};
			if program.name(*r#type) == Some("mat4x3f")
				&& !self
					.packed_mat4x3_members
					.iter()
					.any(|candidate| candidate == &member_reference)
			{
				self.packed_mat4x3_members.push(member_reference);
			}
			*r#type
		};

		if visited_structs.iter().any(|candidate| candidate == &r#type) {
			return;
		}
		let fields = {
			let r#type = &program[r#type];
			let besl::Nodes::Struct { fields, .. } = r#type.node() else {
				return;
			};
			fields.clone()
		};
		visited_structs.push(r#type);
		for field in fields {
			self.collect_packed_mat4x3_member(&field, visited_structs);
		}
	}

	pub(crate) fn is_packed_mat4x3_member(&self, member: &besl::NodeId) -> bool {
		self.packed_mat4x3_members.iter().any(|candidate| candidate == member)
	}

	/// Returns whether `expression` names packed `mat4x3f` storage and, if so, whether that storage is an array.
	pub(crate) fn packed_mat4x3_storage_is_array(
		&self,
		expression: &besl::NodeId,
		parent: Option<&besl::NodeId>,
	) -> Option<bool> {
		let program = self.program;
		let expression = &program[expression];
		let besl::Nodes::Expression(besl::Expressions::Member { name, source }) = expression.node() else {
			return None;
		};
		let member = if self.is_packed_mat4x3_member(source) {
			*source
		} else {
			let parent_type = parent.and_then(|node| besl::infer_expression_type(program, node))?;
			let parent_type = &program[parent_type];
			let besl::Nodes::Struct { fields, .. } = parent_type.node() else {
				return None;
			};
			*fields.iter().find(|field| {
				self.is_packed_mat4x3_member(field)
					&& matches!(program[*field].node(), besl::Nodes::Member { name: field_name, .. } if field_name == name)
			})?
		};
		let member = &program[member];
		match member.node() {
			besl::Nodes::Member { count, .. } => Some(count.is_some()),
			besl::Nodes::Binding { .. } => Some(true),
			_ => None,
		}
	}

	/// Reports whether one accessor evaluates to a native matrix loaded from packed storage.
	pub(crate) fn accessor_returns_packed_mat4x3(&self, left: &besl::NodeId, right: &besl::NodeId) -> bool {
		let program = self.program;
		// Without packed matrix storage no accessor can return one, so skip the type inference below.
		if self.packed_mat4x3_members.is_empty() {
			return false;
		}
		if self.packed_mat4x3_storage_is_array(right, Some(left)) == Some(false) {
			return true;
		}

		if matches!(
			program[right].node(),
			besl::Nodes::Expression(besl::Expressions::Member { .. })
		) {
			return false;
		}

		if self.packed_mat4x3_storage_is_array(left, None) == Some(true) {
			return true;
		}

		let left = &program[left];
		let besl::Nodes::Expression(besl::Expressions::Accessor { right, .. }) = left.node() else {
			return false;
		};
		self.packed_mat4x3_storage_is_array(right, None) == Some(true)
	}

	pub(crate) fn expression_is_packed_mat4x3_accessor(&self, node: &besl::NodeId) -> bool {
		let program = self.program;
		let node = &program[node];
		let besl::Nodes::Expression(besl::Expressions::Accessor { left, right }) = node.node() else {
			return false;
		};
		self.accessor_returns_packed_mat4x3(left, right)
	}

	/// Emits a matrix product whose vector operand may be a packed storage read, converting that operand to its native
	/// vector type.
	///
	/// Metal converts packed vectors implicitly for arithmetic and built-in functions, but not for matrix
	/// multiplication. Returns `false`, without writing, when the product needs no conversion.
	pub(crate) fn emit_packed_vector_matrix_product(
		&mut self,
		string: &mut String,
		left: &besl::NodeId,
		right: &besl::NodeId,
	) -> bool {
		let program = self.program;
		let unpack_left = is_matrix_expression(program, right)
			.then(|| packed_vector_read(program, left))
			.flatten();
		let unpack_right = is_matrix_expression(program, left)
			.then(|| packed_vector_read(program, right))
			.flatten();
		if unpack_left.is_none() && unpack_right.is_none() {
			return false;
		}

		let formatting = ShaderFormatting::new(self.minified);
		for (index, (operand, unpack)) in [(left, unpack_left), (right, unpack_right)].into_iter().enumerate() {
			if index > 0 {
				string.push_str(formatting.space_str());
				string.push('*');
				string.push_str(formatting.space_str());
			}
			if let Some(vector) = unpack {
				string.push_str(Self::translate_type(program.name(vector).unwrap_or_default()));
				string.push('(');
				self.emit_node_string(string, operand);
				string.push(')');
			} else {
				self.emit_wrapped_expression(string, operand);
			}
		}
		true
	}

	/// Emits an accessor path without converting its final packed matrix storage value.
	pub(crate) fn emit_accessor_expression_raw(&mut self, string: &mut String, left: &besl::NodeId, right: &besl::NodeId) {
		let program = self.program;
		self.emit_wrapped_expression(string, left);
		// Array buffers are element pointers; struct buffers point at their wrapper.
		if runtime_buffer_element(program, left).is_some() {
			string.push('[');
			self.emit_node_string(string, right);
			string.push(']');
		} else if program[left].node().is_buffer_binding(program) {
			string.push_str("->");
			self.emit_node_string(string, right);
		} else if !matches!(
			program[right].node(),
			besl::Nodes::Expression(besl::Expressions::Member { .. })
		) && program[left].node().is_indexable(program)
		{
			string.push('[');
			self.emit_node_string(string, right);
			string.push(']');
		} else {
			string.push('.');
			self.emit_node_string(string, right);
		}
	}

	pub(crate) fn has_raster_interface(&self, order: &[besl::NodeId]) -> bool {
		let program = self.program;
		order
			.iter()
			.any(|node| matches!(program[node].node(), besl::Nodes::Input { .. } | besl::Nodes::Output { .. }))
	}

	pub(crate) fn has_non_void_return(&self, function_node: &besl::NodeId) -> bool {
		let program = self.program;
		matches!(
			program[function_node].node(),
			besl::Nodes::Function { return_type, .. } if program.name(*return_type).is_some_and(|name| name != "void")
		)
	}

	/// Writes one entry-point parameter per descriptor set the shader takes, each bound at the buffer index of its
	/// position.
	pub(crate) fn emit_argument_buffer_parameter(&self, string: &mut String) {
		let mut first = true;
		for set in 0..self.argument_sets.len() {
			if self.argument_sets[set].is_none() {
				continue;
			}
			if !std::mem::take(&mut first) {
				self.emit_separator(string);
			}
			let _ = write!(
				string,
				"constant _set{set}& {} [[buffer({})]]",
				SetArgument(set),
				ARGUMENT_BUFFER_BINDING_BASE + set as u32
			);
		}
	}

	/// Returns whether the shader takes any descriptor set as an argument buffer.
	pub(crate) fn has_argument_sets(&self) -> bool {
		self.argument_sets.iter().any(Option::is_some)
	}

	pub(crate) fn classify_nodes<'o>(&self, order: &'o [besl::NodeId]) -> ClassifiedNodes<'o> {
		let program = self.program;
		let mut nodes = ClassifiedNodes::default();

		for node in order {
			match program[node].node() {
				besl::Nodes::Binding { .. } => nodes.bindings.push(node),
				besl::Nodes::Input { .. } => nodes.inputs.push(node),
				besl::Nodes::Output { .. } => nodes.outputs.push(node),
				besl::Nodes::TaskPayload { .. } => nodes.task_payloads.push(node),
				besl::Nodes::Workgroup { .. } => nodes.workgroups.push(node),
				besl::Nodes::PushConstant { .. } => {
					if nodes.push_constant.is_none() {
						nodes.push_constant = Some(node);
					}
				}
				besl::Nodes::Function { name, .. } if program.text(*name) == "main" => {}
				besl::Nodes::Function { .. } => nodes.functions.push(node),
				besl::Nodes::Struct { .. }
				| besl::Nodes::Intrinsic { .. }
				| besl::Nodes::Const { .. }
				| besl::Nodes::Specialization { .. } => nodes.declarations.push(node),
				_ => {}
			}
		}

		nodes
	}
}

/// Returns the vector type that `expression` reads when the read may come from packed storage: a struct member, a
/// buffer element, or an array element. Locals, parameters, and computed values are always native vectors.
fn packed_vector_read(program: &besl::Program, expression: &besl::NodeId) -> Option<besl::NodeId> {
	match program[expression].node() {
		besl::Nodes::Expression(besl::Expressions::Expression { elements }) if elements.len() == 1 => {
			return packed_vector_read(program, &elements[0]);
		}
		// Negating or selecting a packed read keeps the packed type, which a matrix product rejects as well.
		besl::Nodes::Expression(besl::Expressions::Unary { operand, .. }) => return packed_vector_read(program, operand),
		besl::Nodes::Expression(besl::Expressions::Ternary { if_true, if_false, .. }) => {
			return packed_vector_read(program, if_true).or_else(|| packed_vector_read(program, if_false));
		}
		besl::Nodes::Expression(besl::Expressions::Accessor { .. }) => {}
		besl::Nodes::Expression(besl::Expressions::Member { source, .. })
			if matches!(program[source].node(), besl::Nodes::Member { .. }) => {}
		_ => return None,
	}
	besl::infer_expression_type(program, expression)
		.filter(|r#type| program.name(*r#type).is_some_and(|name| name.starts_with("vec")))
}

/// Reports whether `expression` produces a matrix value.
fn is_matrix_expression(program: &besl::Program, expression: &besl::NodeId) -> bool {
	besl::infer_expression_type(program, expression)
		.is_some_and(|r#type| program.name(r#type).is_some_and(|name| name.starts_with("mat")))
}
