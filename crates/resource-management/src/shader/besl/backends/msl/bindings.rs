use super::*;

/// The Metal type of an `AccelerationStructure` descriptor: a top-level structure whose instances hold the scene's
/// geometry. Metal binds it through a buffer index or an argument buffer member.
pub(crate) const ACCELERATION_STRUCTURE_TYPE: &str = "raytracing::instance_acceleration_structure";

/// The prefix of the name of an input attachment's placeholder entry in its set's argument buffer. See
/// [`Generator::emit_argument_buffer_field`].
pub(crate) const INPUT_ATTACHMENT_PLACEHOLDER_PREFIX: &str = "_besl_unused_";

/// Selects the Metal type a fragment reads an input attachment as: `uint` for a `U32` attachment, whose `r32ui`
/// texels Metal reads as one unsigned integer, and `float4` for any floating-point, normalized, or sRGB one.
pub(crate) const fn input_attachment_type(unsigned: bool) -> &'static str {
	if unsigned { "uint" } else { "float4" }
}

/// Selects the Metal texture element type and access for a storage image.
pub(crate) fn storage_image_type(format: Option<&str>, read: bool, write: bool) -> (&'static str, &'static str) {
	let element_type = match format.and_then(besl::UnsignedTexels::from_token) {
		Some(_) => "uint",
		None => "float",
	};
	let access = if read && write {
		"access::read_write"
	} else if write {
		"access::write"
	} else {
		"access::read"
	};
	(element_type, access)
}

/// Selects the Metal type of a texture shaders sample, from its BESL shape `format` and whether it is an integer
/// texture, whose reads return unsigned vectors.
pub(crate) fn sampled_texture_type(format: &str, unsigned: bool) -> &'static str {
	match (format, unsigned) {
		("Texture3D", true) => "texture3d<uint>",
		(_, true) => "texture2d<uint>",
		("Texture3D", false) => "texture3d<float>",
		("TextureCube", false) => "texturecube<float>",
		("TextureCubeArray", false) => "texturecube_array<float>",
		("ArrayTexture2D", false) => "texture2d_array<float>",
		(_, false) => "texture2d<float>",
	}
}

impl<'p> Generator<'p> {
	pub(crate) fn emit_push_constant_struct(&mut self, string: &mut String, push_constant: &besl::NodeId) {
		let program = self.program;
		let node = &program[push_constant];
		let besl::Nodes::PushConstant { members } = node.node() else {
			return;
		};

		self.emit_named_struct_start(string, "PushConstant");

		let formatting = ShaderFormatting::new(self.minified);
		emit_statement_block(string, formatting, members, 1, |string, member| {
			self.emit_node_string(string, member)
		});

		self.emit_struct_declaration_end(string);
	}

	pub(crate) fn emit_object_payload_struct(&mut self, string: &mut String, payloads: &[&besl::NodeId]) {
		if !payloads.is_empty() {
			self.emit_task_payload_struct(string, "ObjectPayload", payloads.iter().copied());
		}
	}

	/// Emits one argument-buffer struct per descriptor set the shader takes, named `_set<n>` after its position.
	///
	/// Argument IDs are dense and follow slot order: a binding takes one ID per array element, and a combined image
	/// sampler takes its textures first and then as many samplers. An ID is also the entry's index in the encoded
	/// buffer, which the Metal GHI backend lays out by the same rule, so every shader that shares a layout reads one
	/// buffer.
	pub(crate) fn emit_argument_buffer_structs(&mut self, string: &mut String) {
		for set in 0..self.argument_sets.len() {
			let Some(bindings) = self.argument_sets[set].clone() else {
				continue;
			};
			self.emit_named_struct_start(string, format_args!("_set{set}"));

			let mut next_id = 0;
			for binding in &bindings {
				self.emit_argument_buffer_field(string, binding, &mut next_id);
			}

			self.emit_struct_declaration_end(string);
		}
	}

	/// Emits one field at `next_id` and advances `next_id` past the IDs the field takes.
	pub(crate) fn emit_argument_buffer_field(&mut self, string: &mut String, binding_node: &besl::NodeId, next_id: &mut u32) {
		let program = self.program;
		let node = &program[binding_node];
		let besl::Nodes::Binding {
			name,
			read,
			write,
			memory_class,
			r#type,
			count,
			..
		} = node.node()
		else {
			return;
		};

		let descriptor_count = count.map(|count| count.get()).unwrap_or(1);
		let (primary_id, secondary_id) = (*next_id, *next_id + descriptor_count);
		*next_id += match r#type {
			besl::BindingTypes::CombinedImageSampler { sampler: None, .. } => 2 * descriptor_count,
			_ => descriptor_count,
		};
		let emit_suffix = |string: &mut String, argument_id: u32| {
			let _ = write!(string, " [[id({argument_id})]]");
			if let Some(count) = count {
				let _ = write!(string, "[{count}]");
			}
			self.emit_statement_end(string);
		};

		self.emit_indentation(string, 1);

		match r#type {
			besl::BindingTypes::Buffer { .. } => {
				let address_space = buffer_address_space(*memory_class, *write);
				string.push_str(address_space);
				string.push(' ');
				let _ = write!(
					string,
					"_{name}* {}",
					Self::identifier(program.text(*name)),
					name = program.text(*name)
				);
				emit_suffix(string, primary_id);
			}
			besl::BindingTypes::BufferArray { element, .. } => {
				let address_space = buffer_address_space(*memory_class, *write);
				string.push_str(address_space);
				string.push(' ');
				Self::emit_buffer_member_type(string, program.name(*element).unwrap());
				string.push_str("* ");
				Self::identifier(program.text(*name)).push_to(string);
				emit_suffix(string, primary_id);
			}
			besl::BindingTypes::Image { format, layered } => {
				let (element_type, access) = storage_image_type(format.as_deref(), *read, *write);
				// A layered image is one `texture2d_array`, whose `read` and `write` take the layer.
				let texture = if *layered { "texture2d_array" } else { "texture2d" };
				let _ = write!(
					string,
					"{texture}<{element_type}, {access}> {}",
					Self::identifier(program.text(*name))
				);
				emit_suffix(string, primary_id);
			}
			besl::BindingTypes::CombinedImageSampler {
				format,
				texels,
				sampler,
			} => {
				string.push_str(sampled_texture_type(format, texels.is_some()));
				string.push(' ');
				Self::identifier(program.text(*name)).push_to(string);
				emit_suffix(string, primary_id);

				// A sampler the shader fixes is a program-scope `constexpr sampler`, so the buffer holds only the texture.
				if sampler.is_none() {
					self.emit_indentation(string, 1);
					let _ = write!(string, "sampler {}_sampler", Self::identifier(program.text(*name)));
					emit_suffix(string, secondary_id);
				}
			}
			besl::BindingTypes::AccelerationStructure => {
				let _ = write!(
					string,
					"{ACCELERATION_STRUCTURE_TYPE} {}",
					Self::identifier(program.text(*name))
				);
				emit_suffix(string, primary_id);
			}
			// The fragment reads an input attachment through its `[[color(n)]]` parameter, so its entry holds nothing.
			// The entry stays, one texture-sized ID like every resource, because the Metal GHI backend lays the set out
			// by the same dense rule, and dropping it would move every later binding's ID. The GHI writes no resource
			// into it, and the shader never reads it.
			besl::BindingTypes::InputAttachment { .. } => {
				let _ = write!(
					string,
					"texture2d<float> {INPUT_ATTACHMENT_PLACEHOLDER_PREFIX}{}",
					Self::identifier(program.text(*name))
				);
				emit_suffix(string, primary_id);
			}
		}
	}

	/// Writes the `[[color(n)]]` entry-point parameter of every input attachment the shader reads, each after a
	/// separator. Metal reads the attachment's value at the fragment's pixel before the fragment runs, so the
	/// parameter is the value `load` returns.
	pub(crate) fn emit_input_attachment_parameters(&self, string: &mut String) {
		let program = self.program;
		for attachment in &self.input_attachments {
			let besl::Nodes::Binding {
				name,
				r#type: besl::BindingTypes::InputAttachment { texels, attachment },
				..
			} = program[attachment].node()
			else {
				continue;
			};
			self.emit_separator(string);
			let _ = write!(
				string,
				"{} {} [[color({attachment})]]",
				input_attachment_type(texels.is_some()),
				crate::shader::generator::binding_global(program.text(*name))
			);
		}
	}

	pub(crate) fn emit_buffer_binding_struct(
		&mut self,
		string: &mut String,
		binding_node: &besl::NodeId,
		members: &[besl::NodeId],
	) {
		let program = self.program;
		let binding = &program[binding_node];
		let besl::Nodes::Binding { name, .. } = binding.node() else {
			return;
		};

		self.emit_named_struct_start(string, format_args!("_{name}", name = program.text(*name)));

		let formatting = ShaderFormatting::new(self.minified);
		emit_statement_block(string, formatting, members, 1, |string, member| {
			self.emit_node_string(string, member)
		});

		self.emit_struct_declaration_end(string);
	}

	/// Emits the storage spelling of a struct member or array-buffer element type. User struct names keep their
	/// backend-safe name.
	///
	/// Every vector is packed, so it keeps the size and scalar alignment that HLSL, GLSL scalar layout, and the
	/// CPU-side `ghi::pod` vectors use: a native `float3` takes 16 bytes, and a native `float2` or `float4` needs an 8-
	/// or 16-byte offset. On Apple GPUs packed loads and stores at native offsets compile to the same instructions and
	/// run at the same speed as native ones. A shader that writes a lone `vec4` member into a buffer record measured
	/// about 10 % slower when the member crosses a 16-byte boundary, so keep written `vec4` members on 16-byte offsets.
	pub(crate) fn emit_buffer_member_type(string: &mut String, source: &str) {
		if source == "mat4x3f" {
			string.push_str("_besl_packed_float4x3");
		} else if source.starts_with("vec") {
			string.push_str("packed_");
			string.push_str(Self::translate_type(source));
		} else {
			Self::type_identifier(source).push_to(string);
		}
	}

	pub(crate) fn emit_compute_entry_point(
		&mut self,
		string: &mut String,
		main_function_node: &besl::NodeId,
		push_constant: Option<&besl::NodeId>,
		workgroups: &[&besl::NodeId],
		uses_simd_lane_id: bool,
	) {
		let program = self.program;
		let node = &program[main_function_node];
		let besl::Nodes::Function {
			name,
			statements,
			params,
			..
		} = node.node()
		else {
			return;
		};

		string.push_str("kernel void ");
		if program.text(*name) == "main" {
			string.push_str(MSL_ENTRY_POINT);
		} else {
			Self::identifier(program.text(*name)).push_to(string);
		}
		string.push('(');
		// Metal requires the grid position attributes to share a width; three dimensions carry `thread_layer`.
		string.push_str("uint3 gid [[thread_position_in_grid]]");
		self.emit_separator(string);
		string.push_str("uint thread_index [[thread_index_in_threadgroup]]");
		self.emit_separator(string);
		string.push_str("uint3 threadgroup_position [[threadgroup_position_in_grid]]");
		if uses_simd_lane_id {
			self.emit_separator(string);
			string.push_str("uint simd_lane_id [[thread_index_in_simdgroup]]");
		}

		for param in params {
			self.emit_separator(string);
			self.emit_node_string(string, param);
		}

		if push_constant.is_some() {
			self.emit_separator(string);
			self.emit_push_constant_parameter(string);
		}

		if self.has_argument_sets() {
			self.emit_separator(string);
			self.emit_argument_buffer_parameter(string);
		}

		ShaderFormatting::new(self.minified).push_block_start(string);

		self.emit_compute_workgroup_declarations(string, workgroups);
		self.emit_statement_block(string, statements, 1);

		self.emit_block_end(string);
	}

	/// Emits a tile function's entry point.
	///
	/// Metal gives a tile function its thread's place in the tile and the tile's place in the grid. The entry point
	/// rebuilds the compute values from them, `gid` as the tile's first thread plus the thread's position and
	/// `thread_index` in row-major order, so the body and its helpers lower exactly like a compute kernel's.
	pub(crate) fn emit_tile_entry_point(
		&mut self,
		string: &mut String,
		main_function_node: &besl::NodeId,
		push_constant: Option<&besl::NodeId>,
		workgroups: &[&besl::NodeId],
		uses_simd_lane_id: bool,
	) {
		let program = self.program;
		let node = &program[main_function_node];
		let besl::Nodes::Function { statements, .. } = node.node() else {
			return;
		};
		let threads = self.tile_stage_context.as_ref().map_or(1, |tile| tile.threads);

		let _ = write!(string, "kernel void {MSL_ENTRY_POINT}({TILE_BLOCK_TYPE} tile_block");
		self.emit_separator(string);
		string.push_str("ushort2 _besl_tile_thread [[thread_position_in_threadgroup]]");
		self.emit_separator(string);
		string.push_str("uint2 _besl_tile_group [[threadgroup_position_in_grid]]");
		if uses_simd_lane_id {
			self.emit_separator(string);
			string.push_str("uint simd_lane_id [[thread_index_in_simdgroup]]");
		}
		self.emit_separator(string);
		let _ = write!(
			string,
			"constant uint2& output_extent [[buffer({TILE_EXTENT_BINDING_INDEX})]]"
		);
		if push_constant.is_some() {
			self.emit_separator(string);
			self.emit_push_constant_parameter(string);
		}
		if self.has_argument_sets() {
			self.emit_separator(string);
			self.emit_argument_buffer_parameter(string);
		}
		// Tile functions can't declare threadgroup memory in their body, so workgroup storage arrives as arguments.
		for (index, workgroup) in workgroups.iter().enumerate() {
			let workgroup = &program[*workgroup];
			let besl::Nodes::Workgroup { name, format, count } = workgroup.node() else {
				continue;
			};
			self.emit_separator(string);
			let _ = write!(
				string,
				"threadgroup {}{} {} [[threadgroup({index})]]",
				Self::type_identifier(program.name(*format).unwrap()),
				if count.is_some() { "*" } else { "&" },
				Self::identifier(program.text(*name))
			);
		}
		ShaderFormatting::new(self.minified).push_block_start(string);

		self.emit_indentation(string, 1);
		string.push_str("uint3 threadgroup_position=uint3(_besl_tile_group,0u)");
		self.emit_statement_end(string);
		self.emit_indentation(string, 1);
		let _ = write!(
			string,
			"uint3 gid=uint3(_besl_tile_group*{threads}u+uint2(_besl_tile_thread),0u)"
		);
		self.emit_statement_end(string);
		self.emit_indentation(string, 1);
		let _ = write!(
			string,
			"uint thread_index=uint(_besl_tile_thread.y)*{threads}u+uint(_besl_tile_thread.x)"
		);
		self.emit_statement_end(string);
		self.emit_statement_block(string, statements, 1);

		self.emit_block_end(string);
	}

	/// Emits function-scope threadgroup variables shared by every invocation in one compute or object workgroup.
	pub(crate) fn emit_compute_workgroup_declarations(&mut self, string: &mut String, workgroups: &[&besl::NodeId]) {
		let program = self.program;
		for workgroup in workgroups {
			let workgroup = &program[*workgroup];
			let besl::Nodes::Workgroup { name, format, count } = workgroup.node() else {
				continue;
			};
			self.emit_indentation(string, 1);
			let _ = write!(
				string,
				"threadgroup {} {}",
				Self::type_identifier(program.name(*format).unwrap()),
				Self::identifier(program.text(*name))
			);
			if let Some(count) = count {
				let _ = write!(string, "[{count}]");
			}
			self.emit_statement_end(string);
		}
	}

	/// Writes an object or mesh entry point's authored, push-constant, and argument-buffer parameters, then the
	/// separator before its stage builtins.
	fn emit_kernel_entry_parameters(
		&mut self,
		string: &mut String,
		params: &[besl::NodeId],
		has_push_constant: bool,
		has_resources: bool,
	) {
		self.emit_call_arguments(string, params);
		let mut has_previous_parameter = !params.is_empty();
		if has_push_constant {
			if has_previous_parameter {
				self.emit_separator(string);
			}
			self.emit_push_constant_parameter(string);
			has_previous_parameter = true;
		}
		if has_resources {
			if has_previous_parameter {
				self.emit_separator(string);
			}
			self.emit_argument_buffer_parameter(string);
			has_previous_parameter = true;
		}
		if has_previous_parameter {
			self.emit_separator(string);
		}
	}

	pub(crate) fn emit_task_entry_point(
		&mut self,
		string: &mut String,
		main_function_node: &besl::NodeId,
		has_resources: bool,
		push_constant: Option<&besl::NodeId>,
		task_payloads: &[&besl::NodeId],
		workgroups: &[&besl::NodeId],
		maximum_mesh_threadgroups: u32,
		uses_simd_lane_id: bool,
	) {
		let program = self.program;
		let node = &program[main_function_node];
		let besl::Nodes::Function {
			name,
			statements,
			params,
			..
		} = node.node()
		else {
			return;
		};

		let _ = write!(
			string,
			"[[object, max_total_threadgroups_per_mesh_grid({maximum_mesh_threadgroups})]] void "
		);
		if program.text(*name) == "main" {
			string.push_str(MSL_ENTRY_POINT);
		} else {
			Self::identifier(program.text(*name)).push_to(string);
		}
		string.push('(');
		self.emit_kernel_entry_parameters(string, params, push_constant.is_some(), has_resources);
		string.push_str("uint thread_position [[thread_position_in_grid]]");
		self.emit_separator(string);
		string.push_str("uint thread_index [[thread_index_in_threadgroup]]");
		if uses_simd_lane_id {
			self.emit_separator(string);
			string.push_str("uint simd_lane_id [[thread_index_in_simdgroup]]");
		}
		if !task_payloads.is_empty() {
			self.emit_separator(string);
			string.push_str("object_data ObjectPayload& payload [[payload]]");
		}
		self.emit_separator(string);
		string.push_str("mesh_grid_properties mesh_grid");

		ShaderFormatting::new(self.minified).push_block_start(string);
		self.emit_compute_workgroup_declarations(string, workgroups);
		self.emit_statement_block(string, statements, 1);
		self.emit_block_end(string);
	}

	pub(crate) fn emit_mesh_entry_point_argument_buffers(
		&mut self,
		string: &mut String,
		main_function_node: &besl::NodeId,
		has_resources: bool,
		push_constant: Option<&besl::NodeId>,
		has_task_payload: bool,
		workgroups: &[&besl::NodeId],
		maximum_vertices: u32,
		maximum_primitives: u32,
		uses_simd_lane_id: bool,
	) {
		let program = self.program;
		let node = &program[main_function_node];
		let besl::Nodes::Function {
			name,
			statements,
			params,
			..
		} = node.node()
		else {
			return;
		};

		string.push_str("[[mesh]] void ");
		if program.text(*name) == "main" {
			string.push_str(MSL_ENTRY_POINT);
		} else {
			Self::identifier(program.text(*name)).push_to(string);
		}
		string.push('(');
		self.emit_kernel_entry_parameters(string, params, push_constant.is_some(), has_resources);
		string.push_str("uint threadgroup_position [[threadgroup_position_in_grid]]");
		self.emit_separator(string);
		string.push_str("uint thread_index [[thread_index_in_threadgroup]]");
		if uses_simd_lane_id {
			self.emit_separator(string);
			string.push_str("uint simd_lane_id [[thread_index_in_simdgroup]]");
		}
		if has_task_payload {
			self.emit_separator(string);
			string.push_str("const object_data ObjectPayload& payload [[payload]]");
		}
		self.emit_separator(string);
		let _ = write!(
			string,
			"metal::mesh<VertexOutput, PrimitiveOutput, {maximum_vertices}, {maximum_primitives}, topology::triangle> out_mesh"
		);

		ShaderFormatting::new(self.minified).push_block_start(string);

		self.emit_compute_workgroup_declarations(string, workgroups);
		self.emit_statement_block(string, statements, 1);

		self.emit_block_end(string);
	}

	/// Writes the entry-point parameter that binds the push-constant block at its fixed Metal buffer slot.
	pub(crate) fn emit_push_constant_parameter(&self, string: &mut String) {
		let _ = write!(
			string,
			"constant PushConstant& push_constant [[buffer({PUSH_CONSTANT_BINDING_INDEX})]]"
		);
	}

	/// Declares, at program scope, the `constexpr sampler` of every texture in `order` whose sampler the shader fixes.
	///
	/// Metal compiles the sampler into the shader, so neither the argument buffer nor the kernel takes one. It reads
	/// every level of the image. A min or max sampler declares no reduction: only Apple10 GPUs run one, so its reads
	/// reduce in shader code instead.
	pub(crate) fn emit_static_samplers(&self, string: &mut String, order: &[besl::NodeId]) {
		let program = self.program;
		use besl::sampler::{Address, Filter};

		for node in order {
			let node = &program[node];
			let besl::Nodes::Binding {
				name,
				r#type: besl::BindingTypes::CombinedImageSampler {
					sampler: Some(sampler), ..
				},
				..
			} = node.node()
			else {
				continue;
			};
			let filter = |filter| match filter {
				Filter::Nearest => "nearest",
				Filter::Linear => "linear",
			};
			let address = match sampler.address {
				Address::Clamp => "clamp_to_edge",
				Address::Repeat => "repeat",
				Address::Mirror => "mirrored_repeat",
			};
			string.push_str("constexpr sampler ");
			Self::emit_static_sampler_name(string, program.text(*name));
			let _ = write!(
				string,
				"(coord::normalized, filter::{}, mip_filter::{}, address::{address}",
				filter(sampler.filter),
				filter(sampler.mip_filter)
			);
			if sampler.anisotropy != besl::sampler::Anisotropy::Off {
				let _ = write!(string, ", max_anisotropy({})", sampler.anisotropy.samples());
			}
			string.push_str(");\n");
		}
	}

	/// Writes the program-scope name of the `constexpr sampler` the shader fixes for the texture binding `name`.
	pub(crate) fn emit_static_sampler_name(string: &mut String, name: &str) {
		string.push_str("_besl_");
		Self::identifier(name).push_to(string);
		string.push_str("_sampler");
	}

	/// Qualifies a resource through the argument buffer of its descriptor set, or names the entry-point parameter of
	/// an input attachment.
	pub(crate) fn emit_binding_reference(&self, string: &mut String, name: besl::Name) {
		if let Some(set) = self.binding_sets.get(&name) {
			let _ = write!(string, "{}.", SetArgument(*set));
		} else if self.reads_input_attachment(name) {
			let _ = write!(string, "{}", crate::shader::generator::binding_global(self.program.text(name)));
			return;
		}
		Self::identifier(self.program.text(name)).push_to(string);
	}

	/// Reports whether `name` is an input attachment the shader reads, which lives in no argument buffer.
	fn reads_input_attachment(&self, name: besl::Name) -> bool {
		self.input_attachments
			.iter()
			.any(|attachment| matches!(self.program[attachment].node(), besl::Nodes::Binding { name: binding, .. } if *binding == name))
	}

	/// Writes the implicit stage context of a BESL function: its declaration after the function's own parameters when
	/// `declare` is true, or the matching forwarded arguments at a call to it otherwise.
	///
	/// Metal has no module-level resources, push constants, workgroup storage, or stage builtins, so every helper that
	/// reaches them receives them as extra parameters. Declarations and calls walk the same list, so they always agree.
	/// Stage entry points write their own parameter lists, so `main` receives a context here only in a mesh stage and in
	/// a closest hit, whose `main` runs inside the visible entry point.
	/// Call it from [`crate::shader::generator::NodeEmitter::emit_function_extra_parameters`], from
	/// [`Self::emit_function_prototype`], and from
	/// [`crate::shader::generator::NodeEmitter::emit_function_call_extra_arguments`].
	pub(crate) fn emit_hidden_context(
		&self,
		string: &mut String,
		function: &besl::NodeId,
		has_previous_parameter: bool,
		declare: bool,
	) {
		let program = self.program;
		let is_main = match program[function].node() {
			besl::Nodes::Function { name, .. } => program.text(*name) == "main",
			// Struct constructors and intrinsics take no hidden context.
			_ => return,
		};

		// Writes one entry. Declarations get the type prefix; forwarded arguments are the parameter name alone.
		let mut has_previous_parameter = has_previous_parameter;
		let mut push = |string: &mut String, declaration: std::fmt::Arguments<'_>, name: &dyn std::fmt::Display| {
			if has_previous_parameter {
				self.emit_separator(string);
			}
			has_previous_parameter = true;
			if declare {
				let _ = string.write_fmt(declaration);
			}
			let _ = write!(string, "{name}");
		};

		if let Some(ray_tracing) = self.ray_tracing_stage_context {
			// A helper that reads no stage value and no resource takes no context.
			let context = self.hidden_context(function);
			if !is_main && !context.uses_ray_tracing_inputs && !context.requires_resources {
				return;
			}
			if ray_tracing.closest_hit {
				push(string, format_args!("thread const {}& ", besl::HIT_STRUCT), &HIT_ARGUMENT);
			} else {
				push(string, format_args!("uint3 "), &LAUNCH_INDEX_ARGUMENT);
				push(string, format_args!("uint3 "), &LAUNCH_SIZE_ARGUMENT);
				if ray_tracing.invokes {
					push(
						string,
						format_args!("visible_function_table<{CLOSEST_HIT_TYPE}> "),
						&HITS_ARGUMENT,
					);
					push(string, format_args!("thread const {CONTEXT_STRUCT}& "), &CONTEXT_ARGUMENT);
				}
			}
			if ray_tracing.has_push_constant {
				push(string, format_args!("constant PushConstant& "), &"push_constant");
			}
			for set in 0..self.argument_sets.len() {
				if self.argument_sets[set].is_some() {
					push(string, format_args!("constant _set{set}& "), &SetArgument(set));
				}
			}
		} else if is_main {
			let Some(mesh) = &self.mesh_stage_context else {
				return;
			};
			let uses_simd_lane_id = self.hidden_context(function).uses_simd_lane_id;
			if mesh.has_push_constant {
				push(string, format_args!("constant PushConstant& "), &"push_constant");
			}
			if mesh.has_resources {
				for set in 0..self.argument_sets.len() {
					if self.argument_sets[set].is_some() {
						push(string, format_args!("constant _set{set}& "), &SetArgument(set));
					}
				}
			}
			push(string, format_args!("uint "), &"threadgroup_position");
			push(string, format_args!("uint "), &"thread_index");
			if uses_simd_lane_id {
				push(string, format_args!("uint "), &"simd_lane_id");
			}
			if mesh.has_task_payload {
				push(string, format_args!("const object_data ObjectPayload& "), &"payload");
			}
			for workgroup in &mesh.workgroups {
				let pointer = if workgroup.count.is_some() { "*" } else { "&" };
				push(
					string,
					format_args!("threadgroup {}{pointer} ", workgroup.msl_type),
					&Self::identifier(self.program.text(workgroup.name)),
				);
			}
			push(
				string,
				format_args!(
					"metal::mesh<VertexOutput, PrimitiveOutput, {}, {}, topology::triangle> ",
					mesh.maximum_vertices, mesh.maximum_primitives
				),
				&"out_mesh",
			);
		} else if let Some(task) = &self.task_stage_context {
			let uses_simd_lane_id = self.hidden_context(function).uses_simd_lane_id;
			if task.has_push_constant {
				push(string, format_args!("constant PushConstant& "), &"push_constant");
			}
			if task.has_resources {
				for set in 0..self.argument_sets.len() {
					if self.argument_sets[set].is_some() {
						push(string, format_args!("constant _set{set}& "), &SetArgument(set));
					}
				}
			}
			if task.has_task_payload {
				push(string, format_args!("object_data ObjectPayload& "), &"payload");
			}
			push(string, format_args!("uint "), &"thread_position");
			push(string, format_args!("uint "), &"thread_index");
			if uses_simd_lane_id {
				push(string, format_args!("uint "), &"simd_lane_id");
			}
			for workgroup in &task.workgroups {
				let pointer = if workgroup.count.is_some() { "*" } else { "&" };
				push(
					string,
					format_args!("threadgroup {}{pointer} ", workgroup.msl_type),
					&Self::identifier(self.program.text(workgroup.name)),
				);
			}
			push(string, format_args!("thread mesh_grid_properties& "), &"mesh_grid");
		} else if self.in_compute_body {
			let Some(compute) = &self.compute_stage_context else {
				return;
			};
			let context = self.hidden_context(function);
			let uses_simd_lane_id = context.uses_simd_lane_id;
			// A tile helper that writes an output or reads a tile value needs the kernel's imageblock and tile too.
			let uses_tile_context = self.tile_stage_context.is_some() && self.uses_tile_context(function);
			if !uses_simd_lane_id && !context.requires_resources && !uses_tile_context {
				return;
			}
			push(string, format_args!("uint3 "), &"gid");
			push(string, format_args!("uint "), &"thread_index");
			push(string, format_args!("uint3 "), &"threadgroup_position");
			if uses_simd_lane_id {
				push(string, format_args!("uint "), &"simd_lane_id");
			}
			if compute.has_push_constant {
				push(string, format_args!("constant PushConstant& "), &"push_constant");
			}
			if compute.has_resources {
				for set in 0..self.argument_sets.len() {
					if self.argument_sets[set].is_some() {
						push(string, format_args!("constant _set{set}& "), &SetArgument(set));
					}
				}
			}
			for workgroup in &compute.workgroups {
				let pointer = if workgroup.count.is_some() { "*" } else { "&" };
				push(
					string,
					format_args!("threadgroup {}{pointer} ", workgroup.msl_type),
					&Self::identifier(self.program.text(workgroup.name)),
				);
			}
			if self.tile_stage_context.is_some() {
				push(string, format_args!("{TILE_BLOCK_TYPE} "), &"tile_block");
				push(string, format_args!("uint2 "), &"output_extent");
			}
		} else if let Some(raster) = &self.raster_stage_context {
			if !raster.has_push_constant && !self.hidden_context(function).requires_resources {
				return;
			}
			if raster.has_push_constant {
				push(string, format_args!("constant PushConstant& "), &"push_constant");
			}
			if raster.has_resources {
				for set in 0..self.argument_sets.len() {
					if self.argument_sets[set].is_some() {
						push(string, format_args!("constant _set{set}& "), &SetArgument(set));
					}
				}
			}
			// A helper reads an input attachment through the value the entry point received, so every helper that
			// reads resources takes them all, the same way it takes every set.
			if raster.fragment {
				for attachment in &self.input_attachments {
					let besl::Nodes::Binding {
						name,
						r#type: besl::BindingTypes::InputAttachment { texels, .. },
						..
					} = self.program[attachment].node()
					else {
						continue;
					};
					push(
						string,
						format_args!("{} ", input_attachment_type(texels.is_some())),
						&crate::shader::generator::binding_global(self.program.text(*name)),
					);
				}
			}
		}
	}
}
