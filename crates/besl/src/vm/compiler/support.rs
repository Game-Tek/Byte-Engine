use super::super::data::buffer::MAX_BUFFER_BYTE_SIZE;
use super::super::*;

/// The deepest struct nesting the VM lays out, stopping deep chains from overflowing the stack.
const MAX_STRUCT_DEPTH: usize = 64;
/// The most flattened member-layout nodes one struct or buffer type can expand into, stopping exponential struct DAGs.
const MAX_STRUCT_LAYOUT_NODES: usize = 8192;
/// The most elements one descriptor array can declare in the VM.
const MAX_DESCRIPTOR_ARRAY_COUNT: u32 = 4096;
/// The most elements one workgroup, task-payload, or stage-output array can declare in the VM.
pub(in super::super) const MAX_SHARED_ELEMENTS: usize = 65_536;

/// Tracks remaining flattened member-layout nodes while compiling one struct or buffer layout.
struct LayoutBudget {
	remaining_nodes: usize,
}

impl LayoutBudget {
	const fn new() -> Self {
		Self {
			remaining_nodes: MAX_STRUCT_LAYOUT_NODES,
		}
	}

	fn consume(&mut self, count: usize) -> Result<(), VmError> {
		self.remaining_nodes = self.remaining_nodes.checked_sub(count).ok_or_else(|| {
			VmError::UnsupportedBufferLayout {
				message: format!(
					"Struct layout exceeds the VM limit of {MAX_STRUCT_LAYOUT_NODES} flattened fields. The most likely cause is an oversized nested array or exponentially composed structs. Reduce the struct nesting or array length."
				),
			}
		})?;
		Ok(())
	}
}

/// The `ResolvedBufferAccess` struct carries a validated packed-memory target into instruction lowering.
pub(super) struct ResolvedBufferAccess {
	pub(super) slot: ResourceSlot,
	pub(super) offset: usize,
	pub(super) stride: usize,
	/// `None` defers bounds to the byte length of the buffer bound at execution time.
	pub(super) count: Option<usize>,
	pub(super) index_expression: Option<NodeId>,
	pub(super) value_type: ValueType,
}

/// The `ResolvedStageOutput` struct is one stage output a statement assigns: which one, the type of its elements,
/// and how many it holds.
pub(super) struct ResolvedStageOutput {
	pub(super) output: StageValue,
	pub(super) value_type: ValueType,
	pub(super) count: usize,
}

/// Distinguishes workgroup-shared memory from mesh/task payload storage.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SharedStorageKind {
	Workgroup,
	TaskPayload,
}

/// The `ResolvedSharedAccess` struct carries one typed workgroup or task-payload reference into instruction lowering.
pub(super) struct ResolvedSharedAccess {
	pub(super) kind: SharedStorageKind,
	pub(super) name: String,
	pub(super) index_expression: Option<NodeId>,
	pub(super) count: usize,
	pub(super) value_type: ValueType,
}

/// Resolves a workgroup or task-payload reference without confusing it with descriptor-backed memory.
pub(super) fn resolve_shared_access(
	program: &Program,
	expression: &NodeId,
) -> Result<Option<ResolvedSharedAccess>, VmError> {
	let is_shared = |node: &Nodes| matches!(node, Nodes::Workgroup { .. } | Nodes::TaskPayload { .. });
	let (declaration, index_expression) = match program[expression].node() {
		Nodes::Expression(Expressions::Accessor { left, right }) => {
			let Some(declaration) = extract_declaration_reference(program, left, is_shared) else {
				return Ok(None);
			};
			(declaration, Some(*right))
		}
		_ => {
			let Some(declaration) = extract_declaration_reference(program, expression, is_shared) else {
				return Ok(None);
			};
			(declaration, None)
		}
	};
	match program[declaration].node() {
		Nodes::Workgroup {
			name,
			format,
			count: declared_count,
		} => {
			if index_expression.is_some() && declared_count.is_none() {
				return Ok(None);
			}
			let count = declared_count.map_or(1, |count| count.get());
			if count > MAX_SHARED_ELEMENTS {
				return Err(VmError::StorageLimitExceeded {
					kind: "workgroup",
					requested: count,
					limit: MAX_SHARED_ELEMENTS,
				});
			}
			Ok(Some(ResolvedSharedAccess {
				kind: SharedStorageKind::Workgroup,
				name: program.text(*name).to_string(),
				index_expression,
				count,
				value_type: resolve_value_type(program, format)?,
			}))
		}
		Nodes::TaskPayload { name, format, count } => {
			if index_expression.is_none() {
				return Ok(None);
			}
			let count = count.get();
			if count > MAX_SHARED_ELEMENTS {
				return Err(VmError::StorageLimitExceeded {
					kind: "task_payload",
					requested: count,
					limit: MAX_SHARED_ELEMENTS,
				});
			}
			Ok(Some(ResolvedSharedAccess {
				kind: SharedStorageKind::TaskPayload,
				name: program.text(*name).to_string(),
				index_expression,
				count,
				value_type: resolve_value_type(program, format)?,
			}))
		}
		_ => unreachable!(
			"Invalid resolved workgroup reference. The most likely cause is that workgroup reference extraction returned a different node kind."
		),
	}
}

/// Peels single-element expression groups and member wrappers around a declaration node matched by `matches`.
fn extract_declaration_reference(program: &Program, expression: &NodeId, matches: fn(&Nodes) -> bool) -> Option<NodeId> {
	match program[expression].node() {
		node if matches(node) => Some(*expression),
		Nodes::Expression(Expressions::Expression { elements }) if elements.len() == 1 => {
			extract_declaration_reference(program, &elements[0], matches)
		}
		Nodes::Expression(Expressions::Member { source, .. }) if matches(program[source].node()) => Some(*source),
		_ => None,
	}
}

/// The `FunctionParameter` struct links one lexical parameter identity to its portable VM value type.
pub(super) struct FunctionParameter {
	pub(super) node: NodeId,
	pub(super) value_type: ValueType,
}

/// The `FunctionSignature` struct supplies parameter, return, and body information while lowering function calls.
pub(super) struct FunctionSignature<'a> {
	pub(super) params: Vec<FunctionParameter>,
	pub(super) return_type: Option<ValueType>,
	pub(super) statements: &'a [NodeId],
}

#[derive(Clone, Copy)]
pub(super) enum RequiredAccess {
	Read,
	Write,
	ReadWrite,
	Any,
}

impl RequiredAccess {
	pub(super) const fn requires_read(self) -> bool {
		matches!(self, Self::Read | Self::ReadWrite)
	}

	pub(super) const fn requires_write(self) -> bool {
		matches!(self, Self::Write | Self::ReadWrite)
	}
}

/// Validates one binding's declared access at the shared descriptor-resolution seam.
pub(super) fn require_descriptor_access(
	slot: ResourceSlot,
	readable: bool,
	writable: bool,
	required: RequiredAccess,
) -> Result<(), VmError> {
	if required.requires_read() && !readable {
		return Err(VmError::DescriptorAccessDenied { slot, access: "read" });
	}
	if required.requires_write() && !writable {
		return Err(VmError::DescriptorAccessDenied { slot, access: "write" });
	}
	Ok(())
}

/// Checks that a value of type `found` is used where the type `expected` is required.
pub(super) fn require_type(expected: &ValueType, found: &ValueType) -> Result<(), VmError> {
	if expected == found {
		Ok(())
	} else {
		Err(VmError::mismatch(expected.name(), found.name()))
	}
}

/// Resolves untyped comparison literals from their typed peer and rejects incompatible operands before lowering.
pub(super) fn resolve_comparison_operand_types(
	program: &Program,
	left: &NodeId,
	right: &NodeId,
	mut left_type: ValueType,
	mut right_type: ValueType,
) -> Result<(ValueType, ValueType), VmError> {
	let left_is_literal = is_literal_expression(program, left);
	let right_is_literal = is_literal_expression(program, right);
	if left_is_literal && !right_is_literal {
		left_type = right_type.clone();
	} else if right_is_literal && !left_is_literal {
		right_type = left_type.clone();
	}

	if left_type != right_type {
		return Err(VmError::mismatch(left_type.name(), right_type.name()));
	}

	Ok((left_type, right_type))
}

pub(super) fn is_literal_expression(program: &Program, expression: &NodeId) -> bool {
	let borrowed = &program[expression];
	match borrowed.node() {
		Nodes::Expression(Expressions::Literal { .. }) => true,
		Nodes::Expression(Expressions::Expression { elements }) if elements.len() == 1 => {
			is_literal_expression(program, &elements[0])
		}
		_ => false,
	}
}

pub(super) fn extract_function_signature<'a>(
	program: &'a Program<'_>,
	function: &NodeId,
) -> Result<FunctionSignature<'a>, VmError> {
	let function_ref = &program[function];
	let (params, return_type, statements) = match function_ref.node() {
		Nodes::Function(function) => (
			function.params.as_slice(),
			function.return_type,
			function.statements.as_slice(),
		),
		node => {
			return Err(VmError::UnsupportedExpression {
				message: format!("Expected a function, but found {}", describe_node(node)),
			});
		}
	};

	if params.len() > usize::from(u8::MAX) {
		return Err(VmError::UnsupportedExpression {
			message: format!(
				"Function declares {} parameters, exceeding the VM limit of {}. The most likely cause is a function with too many parameters. Group related parameters into a struct.",
				params.len(),
				u8::MAX
			),
		});
	}

	let mut compiled_params = Vec::with_capacity(params.len());
	for &param in params {
		let param_ref = &program[param];
		let value_type = match param_ref.node() {
			Nodes::Parameter { r#type, .. } => resolve_value_type(program, r#type)?,
			node => {
				return Err(VmError::UnsupportedExpression {
					message: format!("Expected a parameter, but found {}", describe_node(node)),
				});
			}
		};
		compiled_params.push(FunctionParameter { node: param, value_type });
	}

	let return_type = resolve_function_return_type(program, &return_type)?;
	Ok(FunctionSignature {
		params: compiled_params,
		return_type,
		statements,
	})
}

pub(super) fn resolve_function_return_type(program: &Program, return_type: &NodeId) -> Result<Option<ValueType>, VmError> {
	if program.name(*return_type) == Some("void") {
		Ok(None)
	} else {
		Ok(Some(resolve_value_type(program, return_type)?))
	}
}

pub(super) fn resolve_callable_return_type(program: &Program, callable: &NodeId) -> Result<ValueType, VmError> {
	let callable_ref = &program[callable];
	match callable_ref.node() {
		Nodes::Struct { .. } => resolve_value_type(program, callable),
		Nodes::Intrinsic { r#return, .. } => {
			let return_type = *r#return;
			resolve_value_type(program, &return_type)
		}
		Nodes::Function(function) => {
			let return_type = function.return_type;
			resolve_function_return_type(program, &return_type)?.ok_or_else(|| VmError::UnsupportedExpression {
				message: "Void functions cannot be used as value expressions".to_string(),
			})
		}
		node => Err(VmError::UnsupportedExpression {
			message: format!("Expected a callable value, but found {}", describe_node(node)),
		}),
	}
}

pub(super) fn resolve_value_type(program: &Program, node: &NodeId) -> Result<ValueType, VmError> {
	let mut budget = LayoutBudget::new();
	resolve_value_type_bounded(program, node, 0, &mut budget)
}

fn resolve_value_type_bounded(
	program: &Program,
	node: &NodeId,
	depth: usize,
	budget: &mut LayoutBudget,
) -> Result<ValueType, VmError> {
	if depth > MAX_STRUCT_DEPTH {
		return Err(VmError::UnsupportedBufferLayout {
			message: format!(
				"Struct nesting exceeds the VM limit of {MAX_STRUCT_DEPTH} levels. The most likely cause is deeply nested or recursive structs. Flatten the struct hierarchy."
			),
		});
	}

	let node_ref = &program[node];
	let type_name = program.name(*node).unwrap_or("unknown");
	// Atomic storage types hold plain integers in VM memory.
	let builtin = match type_name {
		"atomicu32" => Some(ValueType::U32),
		"atomici32" => Some(ValueType::I32),
		name => ValueType::builtin(name),
	};
	if let Some(value_type) = builtin {
		return Ok(value_type);
	}

	let Nodes::Struct { fields, .. } = node_ref.node() else {
		return Err(VmError::UnsupportedType {
			type_name: type_name.to_string(),
		});
	};
	let (fields, size, alignment) = compile_member_layouts_bounded(program, fields, false, depth + 1, budget)?;
	Ok(ValueType::Struct(Box::new(StructLayout {
		name: type_name.to_string(),
		fields,
		size,
		alignment,
	})))
}

/// Returns the array aggregate of `count` packed `element`s, named and laid out the way the lexer resolves `T[N]`.
fn array_value_type(element: &ValueType, count: usize, budget: &mut LayoutBudget) -> Result<ValueType, VmError> {
	let max_length = crate::parser::MAX_ARRAY_LENGTH as usize;
	if count == 0 || count > max_length {
		return Err(VmError::UnsupportedBufferLayout {
			message: format!(
				"Struct array field length {count} is out of range (1..={max_length}). The most likely cause is an oversized fixed array inside a value struct. Use a smaller array or a top-level buffer array."
			),
		});
	}
	budget.consume(count)?;
	let element_size = element.size();
	let total_size = element_size
		.checked_mul(count)
		.filter(|&bytes| bytes <= MAX_BUFFER_BYTE_SIZE)
		.ok_or_else(|| VmError::UnsupportedBufferLayout {
			message: format!(
				"Struct array field `{}`[{count}] exceeds the VM layout limit of {MAX_BUFFER_BYTE_SIZE} bytes. The most likely cause is an oversized nested array. Use a smaller count.",
				element.name()
			),
		})?;
	let mut fields = Vec::with_capacity(count);
	for index in 0..count {
		let offset = index.checked_mul(element_size).ok_or_else(|| VmError::UnsupportedBufferLayout {
			message: "Struct array field offset overflows addressable CPU memory.".to_string(),
		})?;
		fields.push(BufferMemberLayout {
			name: format!("value_{index}"),
			offset,
			value_type: element.clone(),
			count: 1,
			is_array: false,
		});
	}
	Ok(ValueType::Struct(Box::new(StructLayout {
		name: format!("{}[{count}]", element.name()),
		fields,
		size: total_size,
		alignment: element.alignment(),
	})))
}

pub(super) fn is_resource_type(value_type: &ValueType) -> bool {
	matches!(
		value_type,
		ValueType::Texture2D
			| ValueType::Texture3D
			| ValueType::TextureCube
			| ValueType::TextureCubeArray
			| ValueType::ArrayTexture2D
	)
}

pub(super) fn compile_buffer_layout(program: &Program, members: &[NodeId]) -> Result<BufferLayout, VmError> {
	let (compiled_members, size, _) = compile_member_layouts(program, members, true)?;

	Ok(BufferLayout {
		members: compiled_members,
		size,
		element: None,
		element_count: None,
		array_member: None,
	})
}

/// Compiles the host-visible layout of one array-buffer element and, for a `fixed` array, its count and the name of
/// the member it was declared as.
///
/// Struct elements keep one layout member per field. Scalar and vector elements have no members; hosts address them
/// by index, as in [`crate::vm::Place`].
pub(super) fn compile_buffer_array_layout(
	program: &Program,
	element: &NodeId,
	fixed: Option<&crate::lexer::FixedArray>,
) -> Result<(BufferLayout, ValueType), VmError> {
	let unsupported = || VmError::UnsupportedBufferLayout {
		message:
			"Unsupported buffer array element. The most likely cause is that its type is empty, boolean, or a resource handle."
				.to_string(),
	};
	let value_type = resolve_value_type(program, element)?;
	let mut layout = match program[element].node() {
		Nodes::Struct { fields, .. } if matches!(value_type, ValueType::Struct(_)) => {
			compile_buffer_layout(program, fields)?
		}
		_ if is_resource_type(&value_type) || matches!(value_type, ValueType::Bool) => return Err(unsupported()),
		_ => BufferLayout::scalar_element(value_type.clone()),
	};
	if layout.size() == 0 {
		return Err(unsupported());
	}
	if let Some(fixed) = fixed {
		let count = fixed.count;
		// Validating the total here lets `Buffer::new` allocate fixed arrays without a fallible size.
		let total_bytes = layout.size().checked_mul(count.get()).ok_or_else(|| {
			VmError::UnsupportedBufferLayout {
				message: "Buffer array exceeds addressable CPU memory. The most likely cause is that its fixed element count is too large."
					.to_string(),
			}
		})?;
		if total_bytes > MAX_BUFFER_BYTE_SIZE {
			return Err(VmError::UnsupportedBufferLayout {
				message: format!(
					"Buffer array requires {total_bytes} bytes, exceeding the VM limit of {MAX_BUFFER_BYTE_SIZE} bytes. The most likely cause is an oversized fixed buffer array. Use a smaller count or a runtime buffer array `T[]`."
				),
			});
		}
		layout.element_count = Some(count.get());
		layout.array_member = Some(fixed.alias.clone());
	}
	Ok((layout, value_type))
}

/// Places `members` with the scalar layout the GPU backends use: each member starts on its type's alignment, and the
/// size is rounded up to the largest alignment. Returns the member layouts, the size, and that alignment.
pub(super) fn compile_member_layouts(
	program: &Program,
	members: &[NodeId],
	allow_array_members: bool,
) -> Result<(Vec<BufferMemberLayout>, usize, usize), VmError> {
	let mut budget = LayoutBudget::new();
	compile_member_layouts_bounded(program, members, allow_array_members, 0, &mut budget)
}

fn compile_member_layouts_bounded(
	program: &Program,
	members: &[NodeId],
	allow_array_members: bool,
	depth: usize,
	budget: &mut LayoutBudget,
) -> Result<(Vec<BufferMemberLayout>, usize, usize), VmError> {
	let mut offset: usize = 0;
	let mut alignment = 1;
	budget.consume(members.len())?;
	let mut compiled_members = Vec::with_capacity(members.len());
	for member in members {
		let member = &program[member];
		match member.node() {
			Nodes::Member { name, r#type, count } => {
				let name = program.text(*name);
				let mut value_type = resolve_value_type_bounded(program, r#type, depth, budget)?;
				if is_resource_type(&value_type) {
					return Err(VmError::UnsupportedBufferLayout {
						message: format!("Buffer member `{}` cannot contain resource handles", name),
					});
				}
				if value_type == ValueType::Bool {
					return Err(VmError::UnsupportedBufferLayout {
						message: format!(
							"Member `{name}` is an unpacked `bool`. The most likely cause is a program that was not linked with `besl::lex`, which packs `bool` members into bytes; link it with `besl::lex` or `besl::compile_to_besl`."
						),
					});
				}
				let declared_array = count.is_some();
				let mut count = count.map(std::num::NonZeroUsize::get).unwrap_or(1);
				let mut is_array = declared_array;
				// A struct value holds one `Value` per field, so a counted field of a nested struct becomes one array
				// value, the same `value_0`..`value_N` aggregate a `T[N]` type resolves to. Outer buffer layouts keep the
				// count, so buffer access indexes the elements in place.
				if count > 1 && !allow_array_members {
					value_type = array_value_type(&value_type, count, budget)?;
					count = 1;
					is_array = false;
				}
				offset = offset.checked_next_multiple_of(value_type.alignment()).ok_or_else(|| {
					VmError::UnsupportedBufferLayout {
						message: format!("Buffer member `{name}` alignment overflows addressable CPU memory"),
					}
				})?;
				alignment = alignment.max(value_type.alignment());
				let member_size = value_type
					.size()
					.checked_mul(count)
					.ok_or_else(|| VmError::UnsupportedBufferLayout {
						message: format!("Buffer member `{}` exceeds addressable CPU memory", name),
					})?;
				compiled_members.push(BufferMemberLayout {
					name: name.to_string(),
					offset,
					value_type: value_type.clone(),
					count,
					is_array,
				});
				offset = offset
					.checked_add(member_size)
					.ok_or_else(|| VmError::UnsupportedBufferLayout {
						message: format!("Buffer member `{}` exceeds addressable CPU memory", name),
					})?;
				if offset > MAX_BUFFER_BYTE_SIZE {
					return Err(VmError::UnsupportedBufferLayout {
						message: format!(
							"Buffer layout at member `{name}` exceeds the VM limit of {MAX_BUFFER_BYTE_SIZE} bytes. The most likely cause is an oversized array or struct. Lower the member array count or use a runtime buffer array `T[]`."
						),
					});
				}
			}
			node => {
				return Err(VmError::UnsupportedBufferLayout {
					message: format!("Unsupported buffer member node: {}", describe_node(node)),
				});
			}
		}
	}
	let total_size = offset
		.checked_next_multiple_of(alignment)
		.filter(|&size| size <= MAX_BUFFER_BYTE_SIZE)
		.ok_or_else(|| VmError::UnsupportedBufferLayout {
			message: format!(
				"Struct or buffer layout size exceeds the VM limit of {MAX_BUFFER_BYTE_SIZE} bytes. The most likely cause is an oversized array or deeply nested struct. Lower the array count."
			),
		})?;
	Ok((compiled_members, total_size, alignment))
}

pub(super) enum AccessSelector {
	Member(String),
	Index(NodeId),
}

pub(super) fn extract_access_chain(program: &Program, expression: &NodeId) -> Result<(NodeId, Vec<AccessSelector>), VmError> {
	let borrowed = &program[expression];
	match borrowed.node() {
		Nodes::Expression(Expressions::Expression { elements }) if elements.len() == 1 => {
			let inner = elements[0];
			extract_access_chain(program, &inner)
		}
		Nodes::Expression(Expressions::Accessor { left, right }) => {
			let left = *left;
			let selector = match program[right].node() {
				Nodes::Expression(Expressions::Member { name, .. }) => AccessSelector::Member(program.text(*name).to_string()),
				_ => AccessSelector::Index(*right),
			};
			let (binding, mut selectors) = extract_access_chain(program, &left)?;
			selectors.push(selector);
			Ok((binding, selectors))
		}
		Nodes::Expression(Expressions::Member { source, .. }) => {
			let source = *source;
			if matches!(program[source].node(), Nodes::Binding(_) | Nodes::PushConstant { .. }) {
				Ok((source, Vec::new()))
			} else {
				Err(VmError::UnsupportedExpression {
					message: "Accessor is not rooted in a buffer binding".to_string(),
				})
			}
		}
		Nodes::Binding(_) | Nodes::PushConstant { .. } => Ok((*expression, Vec::new())),
		node => Err(VmError::UnsupportedExpression {
			message: format!("Expected a buffer accessor, but found {}", describe_node(node)),
		}),
	}
}

pub(super) fn accessor_references_buffer(program: &Program, expression: &NodeId) -> bool {
	extract_access_chain(program, expression)
		.ok()
		.is_some_and(|(binding, _)| matches!(program[binding].node(), Nodes::Binding(_) | Nodes::PushConstant { .. }))
}

/// Checks that a descriptor array of `count` elements starting at `slot` fits in the flat resource slot range.
fn check_descriptor_array_range(slot: ResourceSlot, count: u32) -> Result<(), VmError> {
	if count == 0 || count > MAX_DESCRIPTOR_ARRAY_COUNT {
		return Err(VmError::UnsupportedDescriptor {
			slot,
			message: format!(
				"Descriptor array count {count} is out of range (1..={MAX_DESCRIPTOR_ARRAY_COUNT}). The most likely cause is an oversized `count` on a texture or image descriptor. Lower `count` to {MAX_DESCRIPTOR_ARRAY_COUNT} or less."
			),
		});
	}
	slot.slot()
		.checked_add(count - 1)
		.map(|_| ())
		.ok_or_else(|| VmError::UnsupportedDescriptor {
			slot,
			message: "The descriptor array exceeds the flat resource slot range".to_string(),
		})
}

/// Resolves one sampled-texture descriptor element using the binding's declared flat slot range.
pub(super) fn resolve_texture_array_access(
	program: &Program,
	expression: &NodeId,
) -> Result<Option<(ResourceSlot, usize, NodeId, ValueType)>, VmError> {
	let Nodes::Expression(Expressions::Accessor { left, right }) = program[expression].node() else {
		return Ok(None);
	};
	let Ok(binding) = extract_binding_reference(program, left) else {
		return Ok(None);
	};
	let Nodes::Binding(binding) = program[binding].node() else {
		return Ok(None);
	};
	let (BindingTypes::CombinedImageSampler { format, .. }, Some(count)) = (&binding.r#type, binding.count) else {
		return Ok(None);
	};
	let slot = placed_slot(program.text(binding.name), binding.placement)?;
	require_descriptor_access(slot, binding.read, binding.write, RequiredAccess::Read)?;
	check_descriptor_array_range(slot, count.get())?;
	let value_type = ValueType::builtin(if format.is_empty() { "Texture2D" } else { format.as_str() })
		.filter(is_resource_type)
		.ok_or_else(|| VmError::UnsupportedType {
			type_name: format.clone(),
		})?;
	Ok(Some((slot, count.get() as usize, *right, value_type)))
}

/// The most layers of one `StorageImageArray` the VM can address, enough for the six faces of a cube. The VM checks a
/// layer index against it, because it doesn't know the bound image's layer count when it compiles the shader.
const VM_IMAGE_LAYERS: u32 = 6;

/// Resolves one storage-image descriptor element, `images[index]`, using the binding's declared flat slot range.
pub(super) fn resolve_image_array_access(
	program: &Program,
	expression: &NodeId,
) -> Result<Option<(NodeId, ResourceSlot, usize, NodeId)>, VmError> {
	let Nodes::Expression(Expressions::Accessor { left, right }) = program[expression].node() else {
		return Ok(None);
	};
	let Ok(binding) = extract_binding_reference(program, left) else {
		return Ok(None);
	};
	let (slot, count) = match program[binding].node() {
		Nodes::Binding(binding) => match (&binding.r#type, binding.count) {
			(BindingTypes::Image { .. }, Some(count)) => {
				(placed_slot(program.text(binding.name), binding.placement)?, count.get())
			}
			// The VM holds each layer of a `StorageImageArray` as its own 2D image, at the binding's slot plus the layer.
			(
				BindingTypes::Image {
					shape: crate::ImageShape::Layered,
					..
				},
				None,
			) => (placed_slot(program.text(binding.name), binding.placement)?, VM_IMAGE_LAYERS),
			_ => return Ok(None),
		},
		_ => return Ok(None),
	};
	check_descriptor_array_range(slot, count)?;
	Ok(Some((binding, slot, count as usize, *right)))
}

pub(super) fn accessor_references_output(program: &Program, expression: &NodeId) -> bool {
	let borrowed = &program[expression];
	match borrowed.node() {
		Nodes::Expression(Expressions::Accessor { left, .. }) => crate::referenced_output(program, left).is_some(),
		_ => false,
	}
}

pub(super) fn extract_binding_reference(program: &Program, expression: &NodeId) -> Result<NodeId, VmError> {
	let borrowed = &program[expression];
	match borrowed.node() {
		Nodes::Binding(_) | Nodes::PushConstant { .. } => Ok(*expression),
		Nodes::Expression(Expressions::Member { source, .. }) => {
			let source = *source;

			match program[source].node() {
				Nodes::Binding(_) | Nodes::PushConstant { .. } => Ok(source),
				Nodes::Expression(Expressions::Member { .. }) => extract_binding_reference(program, &source),
				_ => Err(VmError::UnsupportedExpression {
					message: format!(
						"Only direct binding or push constant member access is supported, but found {}",
						describe_node(program[source].node())
					),
				}),
			}
		}
		node => Err(VmError::UnsupportedExpression {
			message: format!(
				"Expected a binding or push constant reference, but found {}",
				describe_node(node)
			),
		}),
	}
}

pub(super) fn extract_member_name(program: &Program, expression: &NodeId) -> Result<String, VmError> {
	let borrowed = &program[expression];
	match borrowed.node() {
		Nodes::Expression(Expressions::Member { name, .. }) => Ok(program.text(*name).to_string()),
		node => Err(VmError::UnsupportedExpression {
			message: format!("Expected a buffer member name, but found {}", describe_node(node)),
		}),
	}
}

fn vector_width(value_type: &ValueType) -> Option<usize> {
	match value_type {
		ValueType::Vec2U16 | ValueType::Vec2I | ValueType::Vec2U | ValueType::Vec2F16 | ValueType::Vec2F => Some(2),
		ValueType::Vec3U | ValueType::Vec3F16 | ValueType::Vec3F => Some(3),
		ValueType::Vec4U16 | ValueType::Vec4U | ValueType::Vec4F16 | ValueType::Vec4F => Some(4),
		_ => None,
	}
}

pub(super) fn aggregate_member(value_type: &ValueType, member_name: &str) -> Result<(usize, ValueType), VmError> {
	if let Some(width) = vector_width(value_type) {
		return vector_member(value_type, member_name, width);
	}
	match value_type {
		ValueType::Struct(layout) => layout
			.fields
			.iter()
			.enumerate()
			.find(|(_, field)| field.name() == member_name)
			.map(|(index, field)| (index, field.value_type().clone()))
			.ok_or_else(|| VmError::UnknownBufferMember {
				member: member_name.to_string(),
			}),
		ValueType::Mat4F => matrix_member(member_name, ValueType::Vec4F),
		ValueType::Mat4x3F => matrix_member(member_name, ValueType::Vec3F),
		_ => Err(VmError::UnsupportedExpression {
			message: format!("`{}` has no selectable members", value_type.name()),
		}),
	}
}

pub(super) fn array_element_type(value_type: &ValueType) -> Result<(ValueType, usize), VmError> {
	// An index selects one component of an arithmetic vector, as `words[i]` does in every shading language.
	if matches!(value_type, ValueType::Mat4F) {
		return Ok((ValueType::Vec4F, 4));
	}
	if matches!(value_type, ValueType::Mat4x3F) {
		return Ok((ValueType::Vec3F, 4));
	}
	if let (Some(width), Some(scalar)) = (vector_width(value_type), vector_scalar_type(value_type)) {
		return Ok((scalar, width));
	}
	let elements = value_type.array_elements().ok_or_else(|| VmError::UnsupportedExpression {
		message: format!("`{}` cannot be indexed as an array value", value_type.name()),
	})?;
	Ok((elements[0].value_type().clone(), elements.len()))
}

pub(super) fn aggregate_member_layout(
	value_type: &ValueType,
	member_name: &str,
) -> Result<(usize, ValueType, usize, bool), VmError> {
	let (index, field_type) = aggregate_member(value_type, member_name)?;
	let (offset, count, is_array) = match value_type {
		ValueType::Struct(layout) => (
			layout.fields[index].offset(),
			layout.fields[index].count(),
			layout.fields[index].is_array,
		),
		_ => (index * field_type.size(), 1, false),
	};
	Ok((offset, field_type, count, is_array))
}

pub(super) fn vector_member(
	value_type: &ValueType,
	member_name: &str,
	component_count: usize,
) -> Result<(usize, ValueType), VmError> {
	let index = component_index(member_name)
		.filter(|index| *index < component_count)
		.ok_or_else(|| VmError::UnsupportedExpression {
			message: format!("`{}` is not a component of `{}`", member_name, value_type.name()),
		})?;
	let scalar = vector_scalar_type(value_type).expect("Vector types have scalar components");
	Ok((index, scalar))
}

pub(super) fn matrix_member(member_name: &str, column_type: ValueType) -> Result<(usize, ValueType), VmError> {
	let index = component_index(member_name).ok_or_else(|| VmError::UnsupportedExpression {
		message: format!("`{}` is not a matrix column", member_name),
	})?;
	Ok((index, column_type))
}

pub(super) fn component_index(name: &str) -> Option<usize> {
	match name {
		"x" | "r" => Some(0),
		"y" | "g" => Some(1),
		"z" | "b" => Some(2),
		"w" | "a" => Some(3),
		_ => None,
	}
}

pub(super) fn resolve_referenced_value_type(program: &Program, source: &NodeId) -> Result<ValueType, VmError> {
	match program[source].node() {
		Nodes::Member { r#type, .. }
		| Nodes::Parameter { r#type, .. }
		| Nodes::Specialization { r#type, .. }
		| Nodes::Const { r#type, .. } => resolve_value_type(program, r#type),
		Nodes::Input { format, .. } | Nodes::Output { format, .. } => resolve_value_type(program, format),
		Nodes::Expression(Expressions::VariableDeclaration { r#type, .. }) => resolve_value_type(program, r#type),
		node => Err(VmError::UnsupportedExpression {
			message: format!("Cannot resolve a value type from {}", describe_node(node)),
		}),
	}
}

pub(super) fn describe_node(node: &Nodes) -> &'static str {
	match node {
		Nodes::Scope { .. } => "scope",
		Nodes::Use { .. } => "use declaration",
		Nodes::Layer(_) => "layer",
		Nodes::Signature { .. } => "signature",
		Nodes::Struct { .. } => "struct",
		Nodes::Member { .. } => "member",
		Nodes::Function(_) => "function",
		Nodes::Conditional(_) => "conditional",
		Nodes::When(_) => "match",
		Nodes::ForLoop { .. } => "for loop",
		Nodes::Specialization { .. } => "specialization",
		Nodes::Expression(_) => "expression",
		Nodes::Binding(_) => "binding",
		Nodes::PushConstant { .. } => "push constant",
		Nodes::Intrinsic { .. } => "intrinsic",
		Nodes::Input { .. } => "input",
		Nodes::Output { .. } => "output",
		Nodes::TaskPayload { .. } => "task payload",
		Nodes::Workgroup { .. } => "workgroup storage",
		Nodes::Parameter { .. } => "parameter",
		Nodes::Const { .. } => "const",
	}
}

/// Returns the slot of the first descriptor of binding `name`, from its placement among the program's sets.
pub(super) fn placed_slot(name: &str, placement: Option<crate::Placement>) -> Result<ResourceSlot, VmError> {
	placement.map(ResourceSlot::placed).ok_or_else(|| VmError::UnsupportedExpression {
		message: format!(
			"Descriptor `{name}` belongs to no descriptor set of the program. The most likely cause is a descriptor of a layer that `main` doesn't take. Take the layer as a parameter of `main`"
		),
	})
}
