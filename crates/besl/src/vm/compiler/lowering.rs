//! BESL analysis and lowering into executable VM instructions.

use rustc_hash::FxHashMap;

use super::super::*;
use super::support::*;
use crate::NodeMap;

mod calls;
mod expressions;
mod intrinsics;
mod resources;
mod statements;

/// Compiles one lexed program while keeping compiler implementation details behind this seam.
#[allow(clippy::mutable_key_type)]
pub(crate) fn compile(program: &Program, specializations: &SpecializationValues) -> Result<ExecutableProgram, VmError> {
	let main = program.get_main().ok_or(VmError::MissingMainFunction)?;
	let closest_hit_payload = closest_hit_payload(&extract_function_signature(program, &main)?)?;
	let main_bails = matches!(program[main].node(), crate::Nodes::Function(f) if f.bails);

	let function_nodes = program.reachable_functions(main);
	let mut function_ids = NodeMap::default();
	for (index, function) in function_nodes.iter().enumerate() {
		function_ids.insert(*function, index);
	}

	let mut descriptor_layouts = FxHashMap::default();
	let mut workgroup_names = Vec::new();
	let mut workgroup_slots = FxHashMap::default();
	let mut functions = Vec::with_capacity(function_nodes.len());
	for function in &function_nodes {
		functions.push(Compiler::compile_function(
			program,
			function,
			&function_ids,
			&mut descriptor_layouts,
			&mut workgroup_names,
			&mut workgroup_slots,
			specializations,
		)?);
	}

	// The lexer makes every `invoke` call in a program pass the same payload type, so the first call names it.
	let invoke_payload = functions
		.iter()
		.flat_map(|function| &function.cold_instructions)
		.find_map(|instruction| match instruction {
			ColdInstruction::RayTracing(RayTracingInstruction::Invoke { payload_type, .. }) => Some(payload_type.clone()),
			_ => None,
		});

	let mut descriptor_slots = FxHashMap::default();
	collect_descriptor_slots(program, &program.root(), &mut descriptor_slots);

	Ok(ExecutableProgram {
		descriptor_layouts,
		descriptor_slots,
		functions,
		main_function: function_ids[&main],
		closest_hit_payload,
		invoke_payload,
		main_bails,
		workgroup_names,
	})
}

/// Records the slot of every placed descriptor the program, or a layer under it, declares, by name.
///
/// Two layers may give a descriptor the same name, such as a scene set's read-only `vertex_positions` and the copy a
/// pass writes. The name then means the one in the later set, whatever order the layers' modules were attached in, so
/// what a name binds doesn't change when a module gains a `use`. Bind the other one by its slot.
fn collect_descriptor_slots(program: &Program, node: &NodeId, slots: &mut FxHashMap<String, ResourceSlot>) {
	let borrowed = &program[node];
	match borrowed.node() {
		Nodes::Scope { children, .. } => {
			for child in children {
				collect_descriptor_slots(program, child, slots);
			}
		}
		Nodes::Layer(layer) => {
			for child in &layer.members {
				collect_descriptor_slots(program, child, slots);
			}
		}
		Nodes::Binding(binding) => {
			let Some(placement) = binding.placement else {
				return;
			};
			let slot = ResourceSlot::placed(placement);
			let name = program.text(binding.name);
			match slots.get_mut(name) {
				Some(named) if named.set() <= slot.set() => *named = slot,
				Some(_) => {}
				None => {
					slots.insert(name.to_string(), slot);
				}
			}
		}
		_ => {}
	}
}

/// Returns the payload of a closest-hit `main`, which takes a payload struct and returns the same type, or `None` for
/// every other `main`, which takes nothing and returns nothing.
fn closest_hit_payload(signature: &FunctionSignature<'_>) -> Result<Option<ValueType>, VmError> {
	match (signature.params.as_slice(), &signature.return_type) {
		([], None) => Ok(None),
		([payload], Some(return_type @ ValueType::Struct(_))) if payload.value_type == *return_type => {
			Ok(Some(return_type.clone()))
		}
		([], Some(return_type)) => Err(VmError::UnsupportedMainSignature {
			message: format!("Main functions must return void, but found `{}`", return_type.name()),
		}),
		_ => Err(VmError::UnsupportedMainSignature {
			message: "Main functions with parameters are not supported, except a closest hit's payload".to_string(),
		}),
	}
}

/// Rejects malformed linked calls before any argument is indexed or lowered.
fn require_argument_count(arguments: &[NodeId], expected: usize) -> Result<(), VmError> {
	let found = arguments.len();
	if found != expected {
		return Err(VmError::CallArgumentMismatch { expected, found });
	}
	Ok(())
}

/// Resolves one parameter from the overload selected by BESL type checking.
fn resolve_intrinsic_parameter_type(program: &Program, intrinsic: &NodeId, index: usize) -> Result<ValueType, VmError> {
	let intrinsic_ref = &program[intrinsic];
	let Nodes::Intrinsic { elements, .. } = intrinsic_ref.node() else {
		return Err(VmError::UnsupportedExpression {
			message: format!("Expected an intrinsic, but found {}", describe_node(intrinsic_ref.node())),
		});
	};
	let parameter_type = elements
		.iter()
		.filter_map(|element| match program[element].node() {
			Nodes::Parameter { r#type, .. } => Some(*r#type),
			_ => None,
		})
		.nth(index)
		.ok_or(VmError::CallArgumentMismatch {
			expected: index + 1,
			found: index,
		})?;
	resolve_value_type(program, &parameter_type)
}

/// The deepest expression recursion the VM compiler accepts while lowering one function.
pub(super) const MAX_COMPILE_DEPTH: usize = 128;
/// The deepest chain of `const` references the VM compiler inlines before rejecting.
pub(super) const MAX_CONST_DEPTH: usize = 64;
/// The most expression-compilation steps one function may perform, stopping exponential `const` DAGs.
pub(super) const MAX_COMPILE_STEPS: usize = 100_000;

/// The `Compiler` struct lowers one BESL function into bounded register-machine instructions.
struct Compiler<'a> {
	/// The linked program whose nodes the compiler reads.
	program: &'a Program<'a>,
	function_ids: &'a NodeMap<usize>,
	specializations: &'a SpecializationValues,
	instructions: Vec<Instruction>,
	literals: Vec<Value>,
	call_args: Vec<u32>,
	buffer_accesses: Vec<BufferAccess>,
	cold_instructions: Vec<ColdInstruction>,
	/// Type of each register that backs a local variable or parameter (`None` for expression temporaries).
	register_types: Vec<Option<ValueType>>,
	locals_by_reference: NodeMap<usize>,
	return_type: Option<ValueType>,
	descriptor_layouts: &'a mut FxHashMap<ResourceSlot, DescriptorLayout>,
	workgroup_names: &'a mut Vec<String>,
	workgroup_slots: &'a mut FxHashMap<String, u32>,
	/// The jump placeholders of each open loop, innermost last.
	loops: Vec<LoopPatches>,
	/// Active expression recursion depth while compiling or inferring types.
	expression_depth: usize,
	/// Active `const` inlining depth.
	const_depth: usize,
	/// Remaining expression-lowering steps for this function.
	remaining_compile_steps: usize,
}

/// The `LoopPatches` struct collects the jumps that `continue` and `break` emit inside one open loop. The loop points
/// them at its update and its end once both are compiled.
#[derive(Default)]
struct LoopPatches {
	continues: Vec<usize>,
	breaks: Vec<usize>,
}

impl<'a> Compiler<'a> {
	/// Appends one compact 16-byte instruction.
	fn emit(&mut self, instruction: Instruction) {
		self.instructions.push(instruction);
	}

	/// Allocates a register, emits one compact instruction into it, and returns the register index.
	fn emit_to(&mut self, build: impl FnOnce(u32) -> Instruction) -> usize {
		let register = self.allocate_register();
		self.emit(build(register as u32));
		register
	}

	/// Appends one out-of-line cold instruction and emits its [`Instruction::Cold`] dispatch entry.
	fn emit_cold(&mut self, instruction: impl Into<ColdInstruction>) {
		let index = self.cold_instructions.len() as u32;
		self.cold_instructions.push(instruction.into());
		self.instructions.push(Instruction::Cold(index));
	}

	/// Allocates a register, emits one cold instruction into it, and returns the register index.
	fn emit_cold_to<I: Into<ColdInstruction>>(&mut self, build: impl FnOnce(usize) -> I) -> usize {
		let register = self.allocate_register();
		self.emit_cold(build(register));
		register
	}

	/// Emits a literal load, keeping common scalar literals inline in the 16-byte instruction stream.
	fn emit_literal(&mut self, value: Value) -> usize {
		match value {
			Value::F32(value) => self.emit_to(|dst| Instruction::LoadF32 { dst, value }),
			Value::U32(value) => self.emit_to(|dst| Instruction::LoadU32 { dst, value }),
			Value::I32(value) => self.emit_to(|dst| Instruction::LoadI32 { dst, value }),
			Value::Bool(value) => self.emit_to(|dst| Instruction::LoadBool { dst, value }),
			other => {
				let index = self.literals.len() as u32;
				self.literals.push(other);
				self.emit_to(|dst| Instruction::LoadLiteral { dst, index })
			}
		}
	}

	/// Emits a specialized arithmetic instruction when operand types are known hot scalar/vector forms, or generic
	/// [`Instruction::Arithmetic`] otherwise.
	fn emit_arithmetic(
		&mut self,
		op: ArithmeticOperator,
		left_type: &ValueType,
		right_type: &ValueType,
		left: usize,
		right: usize,
	) -> usize {
		let (left, right) = (left as u32, right as u32);
		self.emit_to(|dst| match (left_type, right_type, op) {
			(ValueType::F32, ValueType::F32, ArithmeticOperator::Add) => Instruction::F32Add { dst, left, right },
			(ValueType::F32, ValueType::F32, ArithmeticOperator::Subtract) => Instruction::F32Sub { dst, left, right },
			(ValueType::F32, ValueType::F32, ArithmeticOperator::Multiply) => Instruction::F32Mul { dst, left, right },
			(ValueType::F32, ValueType::F32, ArithmeticOperator::Divide) => Instruction::F32Div { dst, left, right },
			(ValueType::U32, ValueType::U32, ArithmeticOperator::Add) => Instruction::U32Add { dst, left, right },
			(ValueType::U32, ValueType::U32, ArithmeticOperator::Subtract) => Instruction::U32Sub { dst, left, right },
			(ValueType::U32, ValueType::U32, ArithmeticOperator::Multiply) => Instruction::U32Mul { dst, left, right },
			(ValueType::I32, ValueType::I32, ArithmeticOperator::Add) => Instruction::I32Add { dst, left, right },
			(ValueType::I32, ValueType::I32, ArithmeticOperator::Subtract) => Instruction::I32Sub { dst, left, right },
			(ValueType::Vec2F, ValueType::Vec2F, _) => Instruction::Vec2FArith { op, dst, left, right },
			(ValueType::Vec3F, ValueType::Vec3F, _) => Instruction::Vec3FArith { op, dst, left, right },
			(ValueType::Vec4F, ValueType::Vec4F, _) => Instruction::Vec4FArith { op, dst, left, right },
			_ => Instruction::Arithmetic { op, dst, left, right },
		})
	}

	/// Emits a specialized comparison instruction for hot scalar types, or generic [`Instruction::Compare`] otherwise.
	fn emit_compare(&mut self, op: ComparisonOperator, operand_type: &ValueType, left: usize, right: usize) -> usize {
		let (left, right) = (left as u32, right as u32);
		self.emit_to(|dst| match operand_type {
			ValueType::F32 => Instruction::F32Compare { op, dst, left, right },
			ValueType::U32 => Instruction::U32Compare { op, dst, left, right },
			ValueType::I32 => Instruction::I32Compare { op, dst, left, right },
			_ => Instruction::Compare { op, dst, left, right },
		})
	}

	/// Stores `src` into local register `local`, retargeting the previous instruction when `src` is a fresh temporary.
	fn emit_store_local(&mut self, local: usize, src: usize) {
		if local == src {
			return;
		}
		if self.register_types.get(src).is_some_and(Option::is_none)
			&& self
				.instructions
				.last_mut()
				.is_some_and(|instruction| instruction.retarget_dst(src as u32, local as u32))
		{
			return;
		}
		self.emit(Instruction::Move {
			dst: local as u32,
			src: src as u32,
		});
	}

	/// Appends `arguments` to the function's flat call-argument table and emits [`Instruction::Call`].
	fn emit_call(&mut self, dst: Option<usize>, function: usize, arguments: &[usize]) -> Result<(), VmError> {
		let args_start = u32::try_from(self.call_args.len()).map_err(|_| VmError::UnsupportedExpression {
			message: "Function call argument table exceeded the VM limit. The most likely cause is too many function calls in one function. Split the function into smaller helpers.".to_string(),
		})?;
		let args_len = u8::try_from(arguments.len()).map_err(|_| VmError::UnsupportedExpression {
			message: format!(
				"Function call passes {} arguments, exceeding the VM limit of {}. The most likely cause is a function with too many parameters. Group related parameters into a struct.",
				arguments.len(),
				u8::MAX
			),
		})?;
		self.call_args.extend(arguments.iter().map(|&reg| reg as u32));
		self.emit(Instruction::Call {
			dst: dst.map_or(NO_REGISTER, |reg| reg as u32),
			function: function as u32,
			args_start,
			args_len,
		});
		Ok(())
	}

	/// Returns the dense slot index for a workgroup variable `name`, assigning one on first use.
	fn workgroup_slot(&mut self, name: String) -> u32 {
		if let Some(&slot) = self.workgroup_slots.get(&name) {
			return slot;
		}
		let slot = u32::try_from(self.workgroup_names.len())
			.expect("A BESL program declares fewer than u32::MAX workgroup variables");
		self.workgroup_names.push(name.clone());
		self.workgroup_slots.insert(name, slot);
		slot
	}

	/// Compiles the `u32` element index of an indexed workgroup or buffer access, or nothing for a whole value.
	fn compile_index(&mut self, index: Option<&NodeId>) -> Result<Option<usize>, VmError> {
		index
			.map(|index| self.compile_value_expression(index, &ValueType::U32))
			.transpose()
	}

	#[allow(clippy::mutable_key_type)]
	fn compile_function(
		program: &'a Program<'a>,
		function: &NodeId,
		function_ids: &'a NodeMap<usize>,
		descriptor_layouts: &'a mut FxHashMap<ResourceSlot, DescriptorLayout>,
		workgroup_names: &'a mut Vec<String>,
		workgroup_slots: &'a mut FxHashMap<String, u32>,
		specializations: &'a SpecializationValues,
	) -> Result<ExecutableFunction, VmError> {
		let signature = extract_function_signature(program, function)?;
		let mut compiler = Self {
			program,
			function_ids,
			specializations,
			instructions: Vec::new(),
			literals: Vec::new(),
			call_args: Vec::new(),
			buffer_accesses: Vec::new(),
			cold_instructions: Vec::new(),
			register_types: Vec::new(),
			locals_by_reference: NodeMap::default(),
			return_type: signature.return_type.clone(),
			descriptor_layouts,
			workgroup_names,
			workgroup_slots,
			loops: Vec::new(),
			expression_depth: 0,
			const_depth: 0,
			remaining_compile_steps: MAX_COMPILE_STEPS,
		};

		// Parameters occupy registers `0..params.len()` so calls copy arguments directly into the callee's prefix.
		for param in &signature.params {
			let reg = compiler.allocate_register();
			compiler.register_types[reg] = Some(param.value_type.clone());
			compiler.locals_by_reference.insert(param.node, reg);
		}

		for statement in signature.statements {
			compiler.compile_statement(statement)?;
		}

		if compiler.return_type.is_none()
			&& !matches!(compiler.instructions.last(), Some(Instruction::Return { .. }))
		{
			compiler.emit(Instruction::Return { src: NO_REGISTER });
		}

		Ok(ExecutableFunction {
			instructions: compiler.instructions,
			literals: compiler.literals,
			call_args: compiler.call_args,
			buffer_accesses: compiler.buffer_accesses,
			cold_instructions: compiler.cold_instructions,
			register_count: compiler.register_types.len(),
			return_type: compiler.return_type,
		})
	}
}
