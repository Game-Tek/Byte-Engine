use super::*;

impl<'a> Compiler<'a> {
	pub(super) fn resolve_memory_access(
		&mut self,
		expression: &NodeId,
		access: RequiredAccess,
	) -> Result<ResolvedBufferAccess, VmError> {
		let (binding, selectors) = extract_access_chain(self.program, expression)?;

		let (slot, layout, runtime_element_type) = match self.program[binding].node() {
			Nodes::PushConstant { members } => {
				if access.requires_write() {
					return Err(VmError::UnsupportedAssignmentTarget {
						message: "Push constant members are read-only".to_string(),
					});
				}

				(PUSH_CONSTANT_SLOT, compile_buffer_layout(self.program, members)?, None)
			}
			node => match accessible_binding(self.program, node, access)? {
				(slot, BindingTypes::Buffer { members }) => (slot, compile_buffer_layout(self.program, members)?, None),
				(slot, BindingTypes::BufferArray { element, fixed }) => {
					let (layout, element_type) = compile_buffer_array_layout(self.program, element, fixed.as_ref())?;
					(slot, layout, Some(element_type))
				}
				(slot, _) => {
					return Err(VmError::UnsupportedDescriptor {
						slot,
						message: "Only buffer descriptors are supported".to_string(),
					});
				}
			},
		};

		self.claim_descriptor_layout(
			slot,
			if slot == PUSH_CONSTANT_SLOT {
				DescriptorLayout::PushConstant(layout.clone())
			} else {
				DescriptorLayout::Buffer(layout.clone())
			},
			"layout",
		)?;

		resolve_buffer_access(slot, &layout, runtime_element_type, &selectors)
	}

	pub(super) fn resolve_texture_slot(
		&mut self,
		expression: &NodeId,
		access: RequiredAccess,
	) -> Result<ResourceSlot, VmError> {
		let Ok(binding) = extract_binding_reference(self.program, expression) else {
			let value_type = self.infer_expression_type(expression, &ValueType::Texture2D)?;
			if !matches!(
				value_type,
				ValueType::Texture2D
					| ValueType::Texture3D
					| ValueType::TextureCube
					| ValueType::TextureCubeArray
					| ValueType::ArrayTexture2D
			) {
				return Err(VmError::mismatch("texture resource", value_type.name()));
			}
			let register = self.compile_value_expression(expression, &value_type)?;
			return Ok(dynamic_resource_slot(register));
		};

		let slot = match accessible_binding(self.program, self.program[binding].node(), access)? {
			(slot, BindingTypes::CombinedImageSampler { .. }) => slot,
			(slot, _) => {
				return Err(VmError::UnsupportedDescriptor {
					slot,
					message: "Only texture descriptors can be sampled or fetched".to_string(),
				});
			}
		};
		self.claim_descriptor_layout(slot, DescriptorLayout::Texture, "layout")?;
		Ok(slot)
	}

	/// Resolves the `InputAttachment` descriptor that `load` reads. The VM has no render pass, so a test binds the
	/// attachment's image as a texture, and `load` fetches the texel under the fragment's pixel.
	pub(super) fn resolve_input_attachment_slot(&mut self, expression: &NodeId) -> Result<ResourceSlot, VmError> {
		let binding = extract_binding_reference(self.program, expression)?;
		let slot = match accessible_binding(self.program, self.program[binding].node(), RequiredAccess::Read)? {
			(slot, BindingTypes::InputAttachment { .. }) => slot,
			(slot, _) => {
				return Err(VmError::UnsupportedDescriptor {
					slot,
					message: "Only input attachment descriptors can be read through `load`".to_string(),
				});
			}
		};
		self.claim_descriptor_layout(slot, DescriptorLayout::Texture, "layout")?;
		Ok(slot)
	}

	/// Resolves the `AccelerationStructure` descriptor that a ray query tests rays against.
	pub(super) fn resolve_acceleration_structure_slot(&mut self, expression: &NodeId) -> Result<ResourceSlot, VmError> {
		let binding = extract_binding_reference(self.program, expression)?;
		let slot = match accessible_binding(self.program, self.program[binding].node(), RequiredAccess::Read)? {
			(slot, BindingTypes::AccelerationStructure) => slot,
			(slot, _) => {
				return Err(VmError::UnsupportedDescriptor {
					slot,
					message: "Only acceleration structure descriptors can be traced".to_string(),
				});
			}
		};
		self.claim_descriptor_layout(slot, DescriptorLayout::AccelerationStructure, "layout")?;
		Ok(slot)
	}

	pub(super) fn resolve_image_slot(&mut self, expression: &NodeId, access: RequiredAccess) -> Result<ResourceSlot, VmError> {
		// `images[index]` selects one element of a storage-image array at execution, like a sampled-texture array.
		if let Some((binding, slot, count, index)) = resolve_image_array_access(self.program, expression)? {
			accessible_binding(self.program, self.program[binding].node(), access)?;
			// Every possible element occupies one flat host slot; only the selected resource is used at execution.
			for element in 0..count {
				self.claim_descriptor_layout(slot.offset(element as u32), DescriptorLayout::Image, "resource type")?;
			}
			let index = self.compile_value_expression(&index, &ValueType::U32)?;
			let register = self.emit_cold_to(|register| ColdInstruction::LoadResourceIndexed {
				register,
				slot,
				index,
				count,
				value_type: ValueType::Texture2D,
			});
			return Ok(dynamic_resource_slot(register));
		}
		let Ok(binding) = extract_binding_reference(self.program, expression) else {
			let value_type = self.infer_expression_type(expression, &ValueType::Texture2D)?;
			if value_type != ValueType::Texture2D {
				return Err(type_mismatch(&ValueType::Texture2D, &value_type));
			}
			let register = self.compile_value_expression(expression, &value_type)?;
			return Ok(dynamic_resource_slot(register));
		};

		let slot = match accessible_binding(self.program, self.program[binding].node(), access)? {
			(slot, BindingTypes::Image { .. }) => slot,
			(slot, _) => {
				return Err(VmError::UnsupportedDescriptor {
					slot,
					message: "Only image descriptors can be written through `write`".to_string(),
				});
			}
		};
		self.claim_descriptor_layout(slot, DescriptorLayout::Image, "layout")?;
		Ok(slot)
	}

	pub(super) fn resolve_output_access(&mut self, expression: &NodeId) -> Result<ResolvedStageOutput, VmError> {
		let (source, output_name) = match self.program[expression].node() {
			Nodes::Expression(Expressions::Member { source, name }) => (*source, *name),
			node => {
				return Err(VmError::UnsupportedExpression {
					message: format!("Expected an output member access, but found {}", describe_node(node)),
				});
			}
		};

		match self.program[source].node() {
			// The VM stores per-vertex and per-primitive mesh outputs alike, as plain arrays tests read back.
			Nodes::Output {
				name,
				format,
				location,
				count,
				per_vertex: _,
			} => {
				if *name != output_name {
					return Err(VmError::UnsupportedExpression {
						message: format!(
							"Only direct output assignment is supported for `{}`",
							self.program.text(output_name)
						),
					});
				}
				let output_name = self.program.text(output_name);
				let output = if crate::is_position_output(output_name) {
					StageValue::Position
				} else if crate::is_render_target_array_index_output(output_name) {
					StageValue::RenderTargetArrayIndex
				} else if crate::is_fragment_depth_output(output_name) {
					StageValue::FragmentDepth
				} else {
					StageValue::Output(*location)
				};
				let count = count.map_or(1, std::num::NonZeroUsize::get);
				if count > MAX_SHARED_ELEMENTS {
					return Err(VmError::StorageLimitExceeded {
						kind: "output",
						requested: count,
						limit: MAX_SHARED_ELEMENTS,
					});
				}
				Ok(ResolvedStageOutput {
					output,
					value_type: resolve_value_type(self.program, format)?,
					count,
				})
			}
			node => Err(VmError::UnsupportedExpression {
				message: format!("Expected an output interface, but found {}", describe_node(node)),
			}),
		}
	}

	/// Resolves one dynamically indexed mesh output-array write to the output and the expression of its index.
	pub(super) fn resolve_output_array_access(
		&mut self,
		expression: &NodeId,
	) -> Result<(ResolvedStageOutput, NodeId), VmError> {
		let (left, index_expression) = {
			let borrowed = &self.program[expression];
			let Nodes::Expression(Expressions::Accessor { left, right }) = borrowed.node() else {
				return Err(VmError::UnsupportedAssignmentTarget {
					message: "Expected an indexed output array".to_string(),
				});
			};
			(*left, *right)
		};
		Ok((self.resolve_output_access(&left)?, index_expression))
	}

	/// Resolves a read of a stage input to the input and its type.
	pub(super) fn resolve_input_access(&mut self, expression: &NodeId) -> Result<(StageValue, ValueType), VmError> {
		let (source, input_name) = match self.program[expression].node() {
			Nodes::Expression(Expressions::Member { source, name }) => (*source, *name),
			node => {
				return Err(VmError::UnsupportedExpression {
					message: format!("Expected an input member access, but found {}", describe_node(node)),
				});
			}
		};

		match self.program[source].node() {
			Nodes::Input {
				name, format, location, ..
			} => {
				if *name != input_name {
					return Err(VmError::UnsupportedExpression {
						message: format!(
							"Only direct input reads are supported for `{}`",
							self.program.text(input_name)
						),
					});
				}

				let input = match self.program.text(*name) {
					crate::VERTEX_INDEX_BUILTIN => StageValue::VertexIndex,
					crate::INSTANCE_INDEX_BUILTIN => StageValue::InstanceIndex,
					crate::PRIMITIVE_INDEX_BUILTIN => StageValue::PrimitiveIndex,
					_ => StageValue::Input(*location),
				};
				Ok((input, resolve_value_type(self.program, format)?))
			}
			node => Err(VmError::UnsupportedExpression {
				message: format!("Expected an input interface, but found {}", describe_node(node)),
			}),
		}
	}

	/// Records `layout` for `slot`, or rejects it when an earlier access gave the slot a different layout, so every
	/// access to one slot agrees on what it holds. `conflict` names what differs in the rejection message.
	pub(super) fn claim_descriptor_layout(
		&mut self,
		slot: ResourceSlot,
		layout: DescriptorLayout,
		conflict: &str,
	) -> Result<(), VmError> {
		match self.descriptor_layouts.get(&slot) {
			Some(existing) if *existing != layout => Err(VmError::UnsupportedDescriptor {
				slot,
				message: format!("Descriptor slot was reused with a different {conflict}"),
			}),
			Some(_) => Ok(()),
			None => {
				self.descriptor_layouts.insert(slot, layout);
				Ok(())
			}
		}
	}
}

/// Returns the slot and resource type of a binding node after checking that the binding allows `access`.
fn accessible_binding<'n>(
	program: &Program,
	node: &'n Nodes,
	access: RequiredAccess,
) -> Result<(ResourceSlot, &'n BindingTypes), VmError> {
	let Nodes::Binding(binding) = node else {
		return Err(VmError::UnsupportedExpression {
			message: format!("Expected a binding access, but found {}", describe_node(node)),
		});
	};
	let slot = placed_slot(program.text(binding.name), binding.placement)?;
	require_descriptor_access(slot, binding.read, binding.write, access)?;
	Ok((slot, &binding.r#type))
}

/// Resolves selectors rooted at either a fixed buffer member or a runtime buffer element.
fn resolve_buffer_access(
	slot: ResourceSlot,
	layout: &BufferLayout,
	runtime_element_type: Option<ValueType>,
	selectors: &[AccessSelector],
) -> Result<ResolvedBufferAccess, VmError> {
	let (mut resolved, mut current_stride, mut current_count, mut current_is_array) =
		if let Some(value_type) = runtime_element_type {
			let Some(AccessSelector::Index(index_expression)) = selectors.first() else {
				return Err(VmError::UnsupportedExpression {
					message: "Runtime-sized buffer access must select an element first".to_string(),
				});
			};
			(
				ResolvedBufferAccess {
					slot,
					offset: 0,
					stride: layout.size(),
					count: None,
					index_expression: Some(*index_expression),
					value_type,
				},
				layout.size(),
				1,
				false,
			)
		} else {
			let Some(AccessSelector::Member(member_name)) = selectors.first() else {
				return Err(VmError::UnsupportedExpression {
					message: "Buffer access must select a named member first".to_string(),
				});
			};
			let member = layout.member(member_name).ok_or_else(|| VmError::UnknownBufferMember {
				member: member_name.clone(),
			})?;
			(
				ResolvedBufferAccess {
					slot,
					offset: member.offset(),
					stride: member.value_type().size(),
					count: Some(member.count()),
					index_expression: None,
					value_type: member.value_type().clone(),
				},
				member.value_type().size(),
				member.count(),
				member.is_array,
			)
		};

	for selector in selectors.iter().skip(1) {
		match selector {
			AccessSelector::Index(index_expression) => {
				if resolved.index_expression.is_some() {
					return Err(VmError::UnsupportedExpression {
						message: "Buffer access cannot use more than one dynamic index".to_string(),
					});
				}
				// An array-valued struct field indexes its elements in place; non-array members cannot be indexed.
				if !current_is_array {
					if let Some(elements) = resolved.value_type.array_elements() {
						current_count = elements.len();
						resolved.value_type = elements[0].value_type().clone();
						current_stride = resolved.value_type.size();
					} else {
						return Err(VmError::UnsupportedExpression {
							message: format!(
								"Cannot index non-array buffer member of type `{}`. The most likely cause is indexing a scalar, vector, or non-array struct field. Remove the index or declare the member as an array.",
								resolved.value_type.name()
							),
						});
					}
				}
				resolved.stride = current_stride;
				resolved.count = Some(current_count);
				resolved.index_expression = Some(*index_expression);
				current_count = 1;
				current_is_array = false;
			}
			AccessSelector::Member(field_name) => {
				if current_count > 1 {
					return Err(VmError::UnsupportedExpression {
						message: "Buffer array requires an element index before member access".to_string(),
					});
				}
				let (field_offset, field_type, field_count, field_is_array) =
					aggregate_member_layout(&resolved.value_type, field_name)?;
				resolved.offset += field_offset;
				resolved.value_type = field_type;
				current_stride = resolved.value_type.size();
				current_count = field_count;
				current_is_array = field_is_array;
			}
		}
	}
	if current_count > 1 {
		return Err(VmError::UnsupportedExpression {
			message: "Buffer array requires an element index".to_string(),
		});
	}

	Ok(resolved)
}
