//! Bounded execution of compiled VM instructions against bound resources.

use super::*;

#[derive(Clone, Copy)]
enum CollectiveBehavior {
	Ignore,
	Suspend,
	Reject,
}

enum FrameOutcome {
	WorkgroupBarrier(usize),
	SubgroupCollective(usize),
	/// The frame reached the call at this instruction, which the scheduler runs as a frame of its own.
	Call(usize),
	Complete(Option<Value>),
}

/// Records how an instruction changes the active frame.
enum InstructionProgress {
	Advance,
	JumpTo(usize),
	Complete(Option<Value>),
	SuspendWorkgroupBarrier,
	SuspendSubgroupCollective,
	SuspendCall,
}

/// The `WorkgroupLane` struct gives the scheduler one resumable call stack and execution budget per invocation, so a
/// collective inside a called function suspends the lane like one in `main`.
struct WorkgroupLane<'a> {
	/// The frame that runs: `main`'s, or the innermost function's it called.
	frame: ExecutionFrame,
	/// The frames of the calls that wait for `frame` to return, `main`'s first. Each waits just past its call.
	callers: Vec<ExecutionFrame>,
	state: ExecutionState<'a>,
	status: WorkgroupLaneStatus,
}

/// The `WorkgroupLaneStatus` enum records where a VM invocation stopped between scheduler rounds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkgroupLaneStatus {
	Running,
	WorkgroupBarrier(usize),
	SubgroupCollective(usize),
	Complete,
}

/// Groups configured VM lanes by their workgroup-local subgroup index.
fn subgroup_lane_groups(lanes: &[Lane], subgroup_size: u32) -> Vec<Vec<usize>> {
	let mut groups: Vec<(u32, Vec<usize>)> = Vec::new();
	for (lane_index, lane) in lanes.iter().enumerate() {
		let subgroup_index = lane.thread_idx / subgroup_size;
		if let Some((_, lanes)) = groups.iter_mut().find(|(index, _)| *index == subgroup_index) {
			lanes.push(lane_index);
		} else {
			groups.push((subgroup_index, vec![lane_index]));
		}
	}
	groups.into_iter().map(|(_, lanes)| lanes).collect()
}

/// Returns the position of the member or element `selector` picks, checking an element index against its count.
fn select(registers: &[Option<Value>], selector: Selector) -> Result<usize, VmError> {
	match selector {
		Selector::Member(index) => Ok(index),
		Selector::Element { index, count } => {
			let index = expect_u32(register_ref(registers, index)?)? as usize;
			if index >= count {
				return Err(VmError::BufferArrayIndexOutOfBounds { index, count });
			}
			Ok(index)
		}
	}
}

/// Reads the element index of an indexed workgroup access from `index`, or `0` for a whole value.
fn optional_index(registers: &[Option<Value>], index: Option<usize>) -> Result<usize, VmError> {
	Ok(index
		.map(|index| expect_u32(register_ref(registers, index)?))
		.transpose()?
		.unwrap_or(0) as usize)
}

/// Returns the buffer, or push constant block, that `access` reads or writes, and the byte address of its value there.
/// An index is bounds-checked against the declared count, or for a runtime-sized array, the bound buffer's length.
fn buffer_address<'d>(
	registers: &[Option<Value>],
	descriptors: &'d mut DescriptorBindings<'_>,
	access: &BufferAccess,
) -> Result<(&'d mut Buffer, usize), VmError> {
	let buffer = if access.slot == PUSH_CONSTANT_SLOT {
		descriptors.push_constant_mut()?
	} else {
		descriptors.buffer_mut(access.slot)?
	};
	let Some(index) = access.index else {
		return Ok((buffer, access.offset));
	};
	// Layout gives every element at least one byte, so a runtime-sized array's stride is never zero.
	let count = access.count.unwrap_or_else(|| buffer.bytes().len() / access.stride);
	let index = read_buffer_array_index(registers, index, count)?;
	Ok((buffer, access.offset + access.stride * index))
}

impl ExecutableProgram {
	/// Runs `main` once as the first invocation of a dispatch, with the default limits.
	///
	/// Bind the program's resources to `descriptors` first. To choose the invocation's coordinates or limits, call
	/// [`Self::run_lane`]; to run invocations that wait for each other, call [`Self::run_workgroup`].
	pub fn run_main(&self, descriptors: &mut DescriptorBindings<'_>) -> Result<(), VmError> {
		self.run_lane(descriptors, &ExecutionConfig::default(), Lane::default())
	}

	/// Runs `main` once as the invocation `lane`, within the limits of `config`.
	///
	/// The invocation is a workgroup of its own: its workgroup storage starts empty, and its workgroup and subgroup
	/// collectives keep their place in the instruction order but wait for no peers.
	pub fn run_lane(
		&self,
		descriptors: &mut DescriptorBindings<'_>,
		config: &ExecutionConfig,
		lane: Lane,
	) -> Result<(), VmError> {
		descriptors.workgroup_state.begin_workgroup();
		self.run_entry(
			descriptors,
			&mut ExecutionState::new(config, lane),
			CollectiveBehavior::Ignore,
		)
	}

	/// Runs `main` as one ray generation invocation of a trace. Its `invoke` calls run the trace's hit groups.
	pub(super) fn run_ray_generation(
		&self,
		descriptors: &mut DescriptorBindings<'_>,
		config: &ExecutionConfig,
		trace: TraceContext<'_>,
	) -> Result<(), VmError> {
		let mut state = ExecutionState::new(config, Lane::default());
		state.trace = Some(trace);
		// A ray generation invocation has no peers, so collectives are errors instead of no-ops.
		self.run_entry(descriptors, &mut state, CollectiveBehavior::Reject)
	}

	/// Runs the parameterless `main` of one invocation to completion.
	fn run_entry(
		&self,
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
		collective_behavior: CollectiveBehavior,
	) -> Result<(), VmError> {
		self.reject_closest_hit_entry()?;
		state.enter_call()?;
		let mut frame = self.create_frame(descriptors, self.main_function, &[], &[])?;
		let outcome = self.execute_frame(&mut frame, descriptors, state, collective_behavior);
		descriptors.release_execution_frame(frame);
		state.leave_call();
		match outcome? {
			FrameOutcome::Complete(_) => Ok(()),
			FrameOutcome::WorkgroupBarrier(_) | FrameOutcome::SubgroupCollective(_) | FrameOutcome::Call(_) => unreachable!(
				"Unexpected suspended main frame. The most likely cause is that ignored or rejected shader collectives returned a scheduler-visible outcome."
			),
		}
	}

	/// Rejects running a closest hit as an entry point. Its `main` takes the payload that an `invoke` call passes.
	fn reject_closest_hit_entry(&self) -> Result<(), VmError> {
		match self.closest_hit_payload {
			Some(_) => Err(VmError::UnsupportedMainSignature {
				message: "A closest hit runs only through `invoke`".to_string(),
			}),
			None => Ok(()),
		}
	}

	/// Runs one task or compute workgroup: `main` once for each of `lanes`, within the limits of `config`, with
	/// synchronized collectives and shared workgroup storage.
	///
	/// Lanes run in slice order between collectives, which makes atomic compaction deterministic. Each lane keeps its
	/// own call stack, so a collective in a called function waits for its peers as one in `main` does; peers meet at the
	/// same instruction of the same function.
	pub fn run_workgroup(
		&self,
		descriptors: &mut DescriptorBindings<'_>,
		config: &ExecutionConfig,
		lanes: &[Lane],
	) -> Result<(), VmError> {
		if lanes.is_empty() {
			return Ok(());
		}
		self.reject_closest_hit_entry()?;
		let subgroup_size = config.subgroup_size;
		if subgroup_size == 0 || subgroup_size > 128 {
			return Err(VmError::InvalidSubgroupSize { size: subgroup_size });
		}
		let subgroups = subgroup_lane_groups(lanes, subgroup_size);

		descriptors.begin_workgroup();
		let mut running: Vec<WorkgroupLane<'_>> = Vec::with_capacity(lanes.len());
		for lane in lanes {
			// `main` takes no arguments, so its frame never fails to reset.
			running.push(WorkgroupLane {
				frame: self.create_frame(descriptors, self.main_function, &[], &[])?,
				callers: Vec::new(),
				state: ExecutionState::new(config, *lane),
				status: WorkgroupLaneStatus::Running,
			});
		}

		let result = (|| {
			for lane in &mut running {
				lane.state.enter_call()?;
			}
			loop {
				for lane in &mut running {
					if lane.status == WorkgroupLaneStatus::Running {
						self.run_workgroup_lane(lane, descriptors)?;
					}
				}

				if self.resume_ready_subgroups(&mut running, &subgroups, subgroup_size)? {
					continue;
				}
				if self.resume_workgroup_barrier(&mut running)? {
					continue;
				}
				if running.iter().all(|lane| lane.status == WorkgroupLaneStatus::Complete) {
					return Ok(());
				}

				return Err(VmError::UnsupportedStatement {
					message: "Workgroup execution stalled without a resolvable collective".to_string(),
				});
			}
		})();
		for lane in running {
			descriptors.release_execution_frame(lane.frame);
			for caller in lane.callers {
				descriptors.release_execution_frame(caller);
			}
		}
		result
	}

	/// Runs one lane of a workgroup until it reaches a collective or `main` returns, entering and leaving the
	/// functions it calls on its own call stack.
	fn run_workgroup_lane(&self, lane: &mut WorkgroupLane<'_>, descriptors: &mut DescriptorBindings<'_>) -> Result<(), VmError> {
		loop {
			match self.execute_frame(&mut lane.frame, descriptors, &mut lane.state, CollectiveBehavior::Suspend)? {
				FrameOutcome::WorkgroupBarrier(instruction_index) => {
					lane.status = WorkgroupLaneStatus::WorkgroupBarrier(instruction_index);
					return Ok(());
				}
				FrameOutcome::SubgroupCollective(instruction_index) => {
					lane.status = WorkgroupLaneStatus::SubgroupCollective(instruction_index);
					return Ok(());
				}
				FrameOutcome::Call(instruction_index) => {
					let Instruction::Control(ControlInstruction::Call { function, arguments, .. }) =
						&self.functions[lane.frame.function_index].instructions[instruction_index]
					else {
						unreachable!("A call suspension names its call instruction")
					};
					lane.state.enter_call()?;
					let callee = self.create_frame(descriptors, *function, arguments, &lane.frame.registers)?;
					// The caller resumes past its call once the callee returns.
					lane.frame.instruction_index = instruction_index + 1;
					lane.callers.push(std::mem::replace(&mut lane.frame, callee));
				}
				FrameOutcome::Complete(value) => {
					let Some(caller) = lane.callers.pop() else {
						lane.status = WorkgroupLaneStatus::Complete;
						return Ok(());
					};
					lane.state.leave_call();
					let callee = std::mem::replace(&mut lane.frame, caller);
					descriptors.release_execution_frame(callee);
					// A discard ends the whole invocation, as it does when calls run nested.
					if lane.state.discarded {
						lane.status = WorkgroupLaneStatus::Complete;
						return Ok(());
					}
					let Instruction::Control(ControlInstruction::Call { register, .. }) =
						&self.functions[lane.frame.function_index].instructions[lane.frame.instruction_index - 1]
					else {
						unreachable!("A caller waits just past its call instruction")
					};
					if let Some(register) = register {
						lane.frame.registers[*register] = value;
					}
				}
			}
		}
	}

	/// Resumes every subgroup whose active lanes reached the same collective instruction.
	fn resume_ready_subgroups(
		&self,
		lanes: &mut [WorkgroupLane<'_>],
		subgroups: &[Vec<usize>],
		subgroup_size: u32,
	) -> Result<bool, VmError> {
		let mut resumed = false;
		for subgroup in subgroups {
			let Some((first_lane, expected_instruction)) =
				subgroup.iter().find_map(|lane_index| match lanes[*lane_index].status {
					WorkgroupLaneStatus::SubgroupCollective(instruction_index) => Some((*lane_index, instruction_index)),
					_ => None,
				})
			else {
				continue;
			};

			for lane_index in subgroup {
				match lanes[*lane_index].status {
					WorkgroupLaneStatus::SubgroupCollective(found_instruction) if found_instruction == expected_instruction => {
					}
					WorkgroupLaneStatus::SubgroupCollective(found_instruction) => {
						return Err(VmError::DivergentSubgroupCollective {
							lane: *lane_index,
							expected_instruction,
							found_instruction: Some(found_instruction),
						});
					}
					WorkgroupLaneStatus::Complete | WorkgroupLaneStatus::Running | WorkgroupLaneStatus::WorkgroupBarrier(_) => {
						return Err(VmError::DivergentSubgroupCollective {
							lane: *lane_index,
							expected_instruction,
							found_instruction: None,
						});
					}
				}
			}

			self.resume_subgroup_collective(lanes, subgroup, first_lane, expected_instruction, subgroup_size)?;
			resumed = true;
		}
		Ok(resumed)
	}

	/// Resolves one collective after every active lane in its subgroup reached it.
	fn resume_subgroup_collective(
		&self,
		lanes: &mut [WorkgroupLane<'_>],
		subgroup: &[usize],
		first_lane: usize,
		instruction_index: usize,
		subgroup_size: u32,
	) -> Result<(), VmError> {
		let function_index = lanes[first_lane].frame.function_index;
		let instruction = &self.functions[function_index].instructions[instruction_index];

		for lane_index in subgroup {
			if lanes[*lane_index].frame.function_index != function_index
				|| lanes[*lane_index].frame.instruction_index != instruction_index
			{
				return Err(VmError::DivergentSubgroupCollective {
					lane: *lane_index,
					expected_instruction: instruction_index,
					found_instruction: Some(lanes[*lane_index].frame.instruction_index),
				});
			}
		}

		match instruction {
			Instruction::SubgroupBallot { register, predicate } => {
				let mut mask = [0; 4];
				for lane_index in subgroup {
					let predicate = expect_bool(register_ref(&lanes[*lane_index].frame.registers, *predicate)?)?;
					if predicate {
						let local_lane = lanes[*lane_index].state.lane.thread_idx % subgroup_size;
						mask[(local_lane / 32) as usize] |= 1 << (local_lane % 32);
					}
				}
				for lane_index in subgroup {
					lanes[*lane_index].frame.registers[*register] = Some(Value::Vec4U(mask));
				}
			}
			Instruction::SubgroupExclusiveCount { register, predicate } => {
				// Each lane counts the true predicates of the lanes whose local index is below its own.
				let mut passing = Vec::with_capacity(subgroup.len());
				for lane_index in subgroup {
					if expect_bool(register_ref(&lanes[*lane_index].frame.registers, *predicate)?)? {
						passing.push(lanes[*lane_index].state.lane.thread_idx % subgroup_size);
					}
				}
				for lane_index in subgroup {
					let local_lane = lanes[*lane_index].state.lane.thread_idx % subgroup_size;
					let count = passing.iter().filter(|passing_lane| **passing_lane < local_lane).count() as u32;
					lanes[*lane_index].frame.registers[*register] = Some(Value::U32(count));
				}
			}
			Instruction::SubgroupBroadcast {
				register,
				value,
				source_lane,
			} => {
				// Every lane must name the same source lane, so the first lane's choice is the reference.
				let expected_source_lane = expect_u32(register_ref(&lanes[first_lane].frame.registers, *source_lane)?)?;
				for lane_index in subgroup {
					let found = expect_u32(register_ref(&lanes[*lane_index].frame.registers, *source_lane)?)?;
					if found != expected_source_lane {
						return Err(VmError::DivergentSubgroupBroadcastLane {
							lane: *lane_index,
							expected: expected_source_lane,
							found,
						});
					}
				}
				// A source lane at or past the subgroup size matches no lane, so this also rejects out-of-range lanes.
				let source = subgroup
					.iter()
					.copied()
					.find(|lane_index| lanes[*lane_index].state.lane.thread_idx % subgroup_size == expected_source_lane)
					.ok_or(VmError::SubgroupBroadcastLaneOutOfRange {
						source_lane: expected_source_lane,
						subgroup_size,
					})?;
				let source_value = register_ref(&lanes[source].frame.registers, *value)?.clone();
				for lane_index in subgroup {
					store(&mut lanes[*lane_index].frame.registers[*register], &source_value);
				}
			}
			Instruction::SubgroupShuffleXor { register, value, mask } => {
				// Metal requires one mask for the whole SIMD-group, so the first lane's mask is the reference.
				let expected_mask = expect_u32(register_ref(&lanes[first_lane].frame.registers, *mask)?)?;
				for lane_index in subgroup {
					let found = expect_u32(register_ref(&lanes[*lane_index].frame.registers, *mask)?)?;
					if found != expected_mask {
						return Err(VmError::DivergentSubgroupShuffleMask {
							lane: *lane_index,
							expected: expected_mask,
							found,
						});
					}
				}
				// Lowering gives the result a register of its own, so writing one lane's result never changes the value
				// a later lane reads.
				for lane_index in subgroup {
					let source_lane = (lanes[*lane_index].state.lane.thread_idx % subgroup_size) ^ expected_mask;
					let source = subgroup
						.iter()
						.copied()
						.find(|candidate| lanes[*candidate].state.lane.thread_idx % subgroup_size == source_lane)
						.ok_or(VmError::SubgroupShuffleSourceInactive {
							lane: *lane_index,
							source_lane,
						})?;
					let shuffled = expect_f32(register_ref(&lanes[source].frame.registers, *value)?)?;
					lanes[*lane_index].frame.registers[*register] = Some(Value::F32(shuffled));
				}
			}
			_ => {
				return Err(VmError::UnsupportedStatement {
					message: "Expected a subgroup collective instruction".to_string(),
				});
			}
		}

		for lane_index in subgroup {
			lanes[*lane_index].frame.instruction_index += 1;
			lanes[*lane_index].status = WorkgroupLaneStatus::Running;
		}
		Ok(())
	}

	/// Resumes a workgroup only when every invocation reached the same barrier.
	fn resume_workgroup_barrier(&self, lanes: &mut [WorkgroupLane<'_>]) -> Result<bool, VmError> {
		let Some((expected_function, expected_instruction)) = lanes.iter().find_map(|lane| match lane.status {
			WorkgroupLaneStatus::WorkgroupBarrier(instruction_index) => Some((lane.frame.function_index, instruction_index)),
			_ => None,
		}) else {
			return Ok(false);
		};

		for (lane_index, lane) in lanes.iter().enumerate() {
			match lane.status {
				// Lanes meet at one barrier: the same instruction of the same function.
				WorkgroupLaneStatus::WorkgroupBarrier(found_instruction)
					if found_instruction == expected_instruction && lane.frame.function_index == expected_function => {}
				WorkgroupLaneStatus::WorkgroupBarrier(found_instruction) => {
					return Err(VmError::DivergentWorkgroupBarrier {
						lane: lane_index,
						expected_instruction,
						found_instruction: Some(found_instruction),
					});
				}
				WorkgroupLaneStatus::Complete | WorkgroupLaneStatus::Running | WorkgroupLaneStatus::SubgroupCollective(_) => {
					return Err(VmError::DivergentWorkgroupBarrier {
						lane: lane_index,
						expected_instruction,
						found_instruction: None,
					});
				}
			}
		}

		for lane in lanes {
			lane.status = WorkgroupLaneStatus::Running;
		}
		Ok(true)
	}

	/// Executes one nested function while sharing invocation limits and selecting how its collectives participate.
	fn execute_function(
		&self,
		function_index: usize,
		argument_registers: &[usize],
		caller_registers: &[Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
		collective_behavior: CollectiveBehavior,
	) -> Result<Option<Value>, VmError> {
		state.enter_call()?;
		let result = (|| {
			let mut frame = self.create_frame(descriptors, function_index, argument_registers, caller_registers)?;
			let outcome = self.execute_frame(&mut frame, descriptors, state, collective_behavior);
			descriptors.release_execution_frame(frame);
			match outcome? {
				FrameOutcome::Complete(value) => Ok(value),
				FrameOutcome::WorkgroupBarrier(_) | FrameOutcome::SubgroupCollective(_) | FrameOutcome::Call(_) => unreachable!(
					"Unexpected nested collective suspension. The most likely cause is that nested execution stopped rejecting shader collectives."
				),
			}
		})();
		state.leave_call();
		result
	}

	/// Reuses one retained frame for the function at `function_index`, populating its parameter locals from the
	/// caller registers that `arguments` names.
	fn create_frame(
		&self,
		descriptors: &mut DescriptorBindings<'_>,
		function_index: usize,
		arguments: &[usize],
		caller_registers: &[Option<Value>],
	) -> Result<ExecutionFrame, VmError> {
		let mut frame = descriptors.take_execution_frame();
		match frame.reset(function_index, &self.functions[function_index], arguments, caller_registers) {
			Ok(()) => Ok(frame),
			Err(error) => {
				descriptors.release_execution_frame(frame);
				Err(error)
			}
		}
	}

	/// Runs one function frame until it returns or reaches a scheduler-visible collective.
	fn execute_frame(
		&self,
		frame: &mut ExecutionFrame,
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
		collective_behavior: CollectiveBehavior,
	) -> Result<FrameOutcome, VmError> {
		let function = &self.functions[frame.function_index];

		while frame.instruction_index < function.instructions.len() {
			state.consume_instruction()?;
			let instruction = &function.instructions[frame.instruction_index];
			match self.execute_instruction(instruction, frame, descriptors, state, collective_behavior)? {
				InstructionProgress::Advance => frame.instruction_index += 1,
				InstructionProgress::JumpTo(target) => frame.instruction_index = target,
				InstructionProgress::Complete(value) => return Ok(FrameOutcome::Complete(value)),
				InstructionProgress::SuspendWorkgroupBarrier => {
					let barrier_instruction = frame.instruction_index;
					frame.instruction_index += 1;
					return Ok(FrameOutcome::WorkgroupBarrier(barrier_instruction));
				}
				InstructionProgress::SuspendSubgroupCollective => {
					return Ok(FrameOutcome::SubgroupCollective(frame.instruction_index));
				}
				// The scheduler runs the callee and moves this frame past the call when it returns.
				InstructionProgress::SuspendCall => return Ok(FrameOutcome::Call(frame.instruction_index)),
			}
		}

		match &function.return_type {
			Some(return_type) => Err(VmError::UnsupportedStatement {
				message: format!(
					"Function with return type `{}` ended without returning a value",
					return_type.name()
				),
			}),
			None => Ok(FrameOutcome::Complete(None)),
		}
	}

	/// Executes one instruction while leaving frame-progress transitions to [`Self::execute_frame`].
	fn execute_instruction(
		&self,
		instruction: &Instruction,
		frame: &mut ExecutionFrame,
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
		collective_behavior: CollectiveBehavior,
	) -> Result<InstructionProgress, VmError> {
		let registers = &mut frame.registers;
		match instruction {
			Instruction::Value(instruction) => {
				Self::execute_value_instruction(instruction, registers, &mut frame.constructor_values)?
			}
			Instruction::Numeric(instruction) => Self::execute_numeric_instruction(instruction, registers)?,
			Instruction::Local(instruction) => {
				Self::execute_local_instruction(instruction, registers, &mut frame.locals, state)?
			}
			Instruction::Workgroup(instruction) => {
				Self::execute_workgroup_instruction(instruction, registers, descriptors, state.config)?
			}
			Instruction::MeshOutput(instruction) => {
				Self::execute_mesh_output_instruction(instruction, registers, descriptors, state)?
			}
			Instruction::Buffer(instruction) => Self::execute_buffer_instruction(instruction, registers, descriptors)?,
			Instruction::Stage(instruction) => Self::execute_stage_instruction(instruction, registers, descriptors)?,
			Instruction::Texture(instruction) => Self::execute_texture_instruction(instruction, registers, descriptors)?,
			Instruction::Image(instruction) => {
				return Self::execute_image_instruction(instruction, registers, descriptors, state.config);
			}
			Instruction::Control(instruction) => {
				return self.execute_control_instruction(instruction, registers, descriptors, state, collective_behavior);
			}
			Instruction::RayTracing(instruction) => {
				Self::execute_ray_tracing_instruction(instruction, registers, descriptors, state)?
			}
			Instruction::SubgroupBallot { register, predicate } => {
				return Self::execute_subgroup_ballot(*register, *predicate, registers, collective_behavior);
			}
			Instruction::SubgroupExclusiveCount { register, .. } => {
				return Self::execute_subgroup_exclusive_count(*register, registers, collective_behavior);
			}
			Instruction::SubgroupBroadcast { .. } | Instruction::SubgroupShuffleXor { .. } => {
				return Self::execute_subgroup_exchange(collective_behavior);
			}
			Instruction::WorkgroupBarrier => return Self::execute_workgroup_barrier(collective_behavior),
		}
		Ok(InstructionProgress::Advance)
	}

	/// Executes instructions that construct or extract register values.
	fn execute_value_instruction(
		instruction: &ValueInstruction,
		registers: &mut [Option<Value>],
		constructor_values: &mut Vec<Value>,
	) -> Result<(), VmError> {
		match instruction {
			ValueInstruction::LoadLiteral { register, value } => store(&mut registers[*register], value),
			ValueInstruction::LoadResourceIndexed {
				register,
				slot,
				index,
				count,
				value_type,
			} => {
				let index = expect_u32(register_ref(registers, *index)?)? as usize;
				if index >= *count {
					return Err(VmError::DescriptorArrayIndexOutOfBounds {
						slot: *slot,
						index,
						count: *count,
					});
				}
				// Lowering validates the whole slot range, and the bounded index preserves that proof.
				registers[*register] = Some(Value::Resource {
					slot: slot.offset(index as u32),
					value_type: value_type.clone(),
				});
			}
			ValueInstruction::Construct {
				register,
				value_type,
				components,
			} => {
				// Constructors are frequent in shader code. Retain this frame-local scratch vector, and copy each component into
				// the one already there, instead of allocating per instruction.
				constructor_values.truncate(components.len());
				for (position, component) in components.iter().enumerate() {
					let value = register_ref(registers, *component)?;
					match constructor_values.get_mut(position) {
						Some(held) => held.clone_from(value),
						None => constructor_values.push(value.clone()),
					}
				}
				construct_into(&mut registers[*register], value_type, constructor_values)?;
			}
			ValueInstruction::Extract {
				register,
				source,
				selector,
				value_type,
			} => {
				let index = select(registers, *selector)?;
				if matches!(register_ref(registers, *source)?, Value::Struct { .. }) {
					copy_register(registers, *register, *source, |source| {
						struct_field(source, index, value_type)
					})?;
				} else {
					let source = register_ref(registers, *source)?;
					registers[*register] = Some(extract_value(source, index, value_type)?);
				}
			}
			ValueInstruction::Insert {
				register,
				source,
				selector,
				value,
			} => {
				let index = select(registers, *selector)?;
				copy_register(registers, *register, *source, |source| Ok(source))?;
				insert_register(registers, *register, index, *value)?;
			}
		}
		Ok(())
	}

	/// Executes arithmetic and scalar operations against frame registers.
	fn execute_numeric_instruction(instruction: &NumericInstruction, registers: &mut [Option<Value>]) -> Result<(), VmError> {
		match instruction {
			NumericInstruction::Arithmetic {
				register,
				operator,
				left,
				right,
			} => {
				let left = register_ref(registers, *left)?;
				let right = register_ref(registers, *right)?;
				registers[*register] = Some(apply_arithmetic(*operator, left, right)?);
			}
			NumericInstruction::Compare {
				register,
				operator,
				left,
				right,
			} => {
				let left = register_ref(registers, *left)?;
				let right = register_ref(registers, *right)?;
				registers[*register] = Some(apply_comparison(*operator, left, right)?);
			}
			NumericInstruction::DotProduct { register, left, right } => {
				let left = register_ref(registers, *left)?;
				let right = register_ref(registers, *right)?;
				registers[*register] = Some(apply_dot_product(left, right)?);
			}
			NumericInstruction::CrossProduct { register, left, right } => {
				let left = register_ref(registers, *left)?;
				let right = register_ref(registers, *right)?;
				registers[*register] = Some(apply_cross_product(left, right)?);
			}
			NumericInstruction::Length { register, value } => {
				let value = register_ref(registers, *value)?;
				registers[*register] = Some(apply_length(value)?);
			}
			NumericInstruction::Normalize { register, value } => {
				let value = register_ref(registers, *value)?;
				registers[*register] = Some(apply_normalize(value)?);
			}
			NumericInstruction::Reflect {
				register,
				incident,
				normal,
			} => {
				let incident = register_ref(registers, *incident)?;
				let normal = register_ref(registers, *normal)?;
				registers[*register] = Some(apply_reflect(incident, normal)?);
			}
			NumericInstruction::UnaryScalar {
				register,
				operator,
				value,
			} => {
				let value = register_ref(registers, *value)?;
				registers[*register] = Some(apply_scalar_unary(*operator, value)?);
			}
			NumericInstruction::FloatPredicate {
				register,
				predicate,
				value,
			} => {
				let value = register_ref(registers, *value)?;
				registers[*register] = Some(apply_float_predicate(*predicate, value)?);
			}
			NumericInstruction::RoundToVec2I { register, value } => {
				let value = expect_vec2f(register_ref(registers, *value)?)?;
				registers[*register] = Some(Value::Vec2I(value.map(|component| component.round() as i32)));
			}
			NumericInstruction::BinaryScalar {
				register,
				operator,
				left,
				right,
			} => {
				let left = register_ref(registers, *left)?;
				let right = register_ref(registers, *right)?;
				registers[*register] = Some(apply_scalar_binary(*operator, left, right)?);
			}
			NumericInstruction::TernaryScalar {
				register,
				operator,
				first,
				second,
				third,
			} => {
				let first = register_ref(registers, *first)?;
				let second = register_ref(registers, *second)?;
				let third = register_ref(registers, *third)?;
				registers[*register] = Some(apply_scalar_ternary(*operator, first, second, third)?);
			}
		}
		Ok(())
	}

	/// Executes local storage, invocation-coordinate, and non-suspending subgroup instructions.
	fn execute_local_instruction(
		instruction: &LocalInstruction,
		registers: &mut [Option<Value>],
		locals: &mut [Option<Value>],
		state: &ExecutionState<'_>,
	) -> Result<(), VmError> {
		match instruction {
			LocalInstruction::LoadLocal { register, local } => {
				let value = locals
					.get(*local)
					.and_then(Option::as_ref)
					.ok_or(VmError::UninitializedLocal { local: *local })?;
				store(&mut registers[*register], value);
			}
			LocalInstruction::StoreLocal { local, register } => {
				store(&mut locals[*local], register_ref(registers, *register)?);
			}
			LocalInstruction::LoadBuiltin { register, builtin } => registers[*register] = Some(builtin.value(state)?),
			LocalInstruction::SubgroupMask {
				register,
				operator,
				mask,
			} => {
				let mask = expect_vec4u(register_ref(registers, *mask)?)?;
				registers[*register] = Some(operator.apply(mask));
			}
			LocalInstruction::SubgroupBallotAndNot { register, mask, removed } => {
				let mask = expect_vec4u(register_ref(registers, *mask)?)?;
				let removed = expect_vec4u(register_ref(registers, *removed)?)?;
				registers[*register] = Some(Value::Vec4U(std::array::from_fn(|index| mask[index] & !removed[index])));
			}
		}
		Ok(())
	}

	/// Executes one subgroup ballot according to its scheduler behavior.
	fn execute_subgroup_ballot(
		register: usize,
		predicate: usize,
		registers: &mut [Option<Value>],
		collective_behavior: CollectiveBehavior,
	) -> Result<InstructionProgress, VmError> {
		match collective_behavior {
			CollectiveBehavior::Ignore => {
				let predicate = expect_bool(register_ref(registers, predicate)?)?;
				registers[register] = Some(Value::Vec4U([predicate as u32, 0, 0, 0]));
				Ok(InstructionProgress::Advance)
			}
			CollectiveBehavior::Suspend => Ok(InstructionProgress::SuspendSubgroupCollective),
			CollectiveBehavior::Reject => Err(VmError::UnsupportedStatement {
				message: "Subgroup collectives inside called functions cannot participate in workgroup rendezvous".to_string(),
			}),
		}
	}

	/// Counts no earlier lane for a lane that runs alone, or suspends or rejects the count like
	/// [`Self::execute_subgroup_ballot`].
	fn execute_subgroup_exclusive_count(
		register: usize,
		registers: &mut [Option<Value>],
		collective_behavior: CollectiveBehavior,
	) -> Result<InstructionProgress, VmError> {
		match collective_behavior {
			CollectiveBehavior::Ignore => {
				registers[register] = Some(Value::U32(0));
				Ok(InstructionProgress::Advance)
			}
			CollectiveBehavior::Suspend => Ok(InstructionProgress::SuspendSubgroupCollective),
			CollectiveBehavior::Reject => Err(VmError::UnsupportedStatement {
				message: "Subgroup collectives inside called functions cannot participate in workgroup rendezvous".to_string(),
			}),
		}
	}

	/// Rejects or suspends subgroup broadcasts and shuffles, which read peer lanes.
	fn execute_subgroup_exchange(collective_behavior: CollectiveBehavior) -> Result<InstructionProgress, VmError> {
		match collective_behavior {
			CollectiveBehavior::Ignore => Err(VmError::UnsupportedStatement {
				message: "Subgroup broadcasts and shuffles require run_workgroup so the VM can supply peer lanes".to_string(),
			}),
			CollectiveBehavior::Suspend => Ok(InstructionProgress::SuspendSubgroupCollective),
			CollectiveBehavior::Reject => Err(VmError::UnsupportedStatement {
				message: "Subgroup collectives inside called functions cannot participate in workgroup rendezvous".to_string(),
			}),
		}
	}

	/// Resolves one workgroup barrier according to its scheduler behavior.
	fn execute_workgroup_barrier(collective_behavior: CollectiveBehavior) -> Result<InstructionProgress, VmError> {
		match collective_behavior {
			// A single invocation has no peers to await, so ordinary execution preserves program order.
			CollectiveBehavior::Ignore => Ok(InstructionProgress::Advance),
			CollectiveBehavior::Suspend => Ok(InstructionProgress::SuspendWorkgroupBarrier),
			CollectiveBehavior::Reject => Err(VmError::UnsupportedStatement {
				message: "Workgroup barriers inside called functions cannot participate in workgroup rendezvous".to_string(),
			}),
		}
	}

	/// Executes task-payload and workgroup-storage instructions.
	fn execute_workgroup_instruction(
		instruction: &WorkgroupInstruction,
		registers: &mut [Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
		config: &ExecutionConfig,
	) -> Result<(), VmError> {
		match instruction {
			WorkgroupInstruction::LoadTaskPayload {
				register,
				name,
				index,
				count,
				value_type,
			} => {
				let index = read_buffer_array_index(registers, *index, *count)?;
				let value = descriptors.task_payload_value(name, index)?;
				if !value.matches_type(value_type) {
					return Err(VmError::mismatch(value_type.name(), value.value_type().name()));
				}
				registers[*register] = Some(value);
			}
			WorkgroupInstruction::StoreTaskPayload {
				name,
				index,
				count,
				value,
			} => {
				let index = expect_u32(register_ref(registers, *index)?)? as usize;
				let value = register_ref(registers, *value)?;
				descriptors
					.task_outputs_mut()?
					.write_payload(name, index, *count, value.clone())?;
			}
			WorkgroupInstruction::LoadWorkgroup {
				register,
				name,
				index,
				count,
			} => {
				let index = optional_index(registers, *index)?;
				registers[*register] = Some(descriptors.workgroup_state.load(name, index, *count)?);
			}
			WorkgroupInstruction::StoreWorkgroup {
				name,
				index,
				count,
				value,
			} => {
				let index = optional_index(registers, *index)?;
				let value = register_ref(registers, *value)?.clone();
				descriptors.workgroup_state.store(name, index, *count, value)?;
			}
			WorkgroupInstruction::AtomicWorkgroup {
				register,
				operation,
				name,
				index,
				count,
				value,
			} => {
				let index = optional_index(registers, *index)?;
				let value = register_ref(registers, *value)?;
				let previous = descriptors
					.workgroup_state
					.atomic_apply(name, index, *count, *operation, value)?;
				registers[*register] = Some(previous);
			}
			WorkgroupInstruction::AtomicCompareExchangeWorkgroup {
				register,
				name,
				index,
				count,
				expected,
				desired,
			} => {
				let index = optional_index(registers, *index)?;
				let expected = register_ref(registers, *expected)?;
				let desired = register_ref(registers, *desired)?;
				let previous = descriptors
					.workgroup_state
					.atomic_compare_exchange(name, index, *count, expected, desired)?;
				registers[*register] = Some(previous);
			}
			WorkgroupInstruction::SetTaskMeshOutputCount { count } => {
				let count = expect_u32(register_ref(registers, *count)?)?;
				if count > config.max_task_mesh_output_count {
					return Err(VmError::TaskMeshOutputCountLimitExceeded {
						requested: count,
						limit: config.max_task_mesh_output_count,
					});
				}
				descriptors.task_outputs_mut()?.set_mesh_output_count(count);
			}
		}
		Ok(())
	}

	/// Executes reads of the stage inputs the host set and writes of the stage outputs it reads back.
	fn execute_stage_instruction(
		instruction: &StageInstruction,
		registers: &mut [Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
	) -> Result<(), VmError> {
		match instruction {
			StageInstruction::LoadInput {
				register,
				input,
				value_type,
			} => {
				let value = descriptors.stage_input(*input)?;
				if !value.matches_type(value_type) {
					return Err(type_mismatch(value_type, &value.value_type()));
				}
				store(&mut registers[*register], value);
			}
			StageInstruction::StoreOutput {
				output,
				index,
				count,
				value,
			} => {
				let index = optional_index(registers, *index)?;
				descriptors.store_stage_output(*output, index, *count, register_ref(registers, *value)?)?;
			}
		}
		Ok(())
	}

	/// Executes mesh-output instructions against the bound output capture.
	fn execute_mesh_output_instruction(
		instruction: &MeshOutputInstruction,
		registers: &mut [Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
		state: &ExecutionState<'_>,
	) -> Result<(), VmError> {
		match instruction {
			MeshOutputInstruction::Counts {
				vertex_count,
				primitive_count,
			} => {
				let vertex_count = expect_u32(register_ref(registers, *vertex_count)?)?;
				let primitive_count = expect_u32(register_ref(registers, *primitive_count)?)?;
				descriptors.mesh_outputs_mut()?.set_counts(
					vertex_count,
					primitive_count,
					state.config.max_mesh_vertex_count,
					state.config.max_mesh_primitive_count,
					state.lane.thread_idx == 0,
				)?;
			}
			MeshOutputInstruction::VertexPosition { index, position } => {
				let index = expect_u32(register_ref(registers, *index)?)? as usize;
				let position = expect_vec4f(register_ref(registers, *position)?)?;
				let outputs = descriptors.mesh_outputs_mut()?;
				let count = outputs.vertex_positions.len();
				let destination = outputs
					.vertex_positions
					.get_mut(index)
					.ok_or(VmError::MeshOutputIndexOutOfBounds {
						kind: "vertex",
						index,
						count,
					})?;
				*destination = position;
			}
			MeshOutputInstruction::Triangle { index, triangle } => {
				let index = expect_u32(register_ref(registers, *index)?)? as usize;
				let triangle = expect_vec3u(register_ref(registers, *triangle)?)?;
				let outputs = descriptors.mesh_outputs_mut()?;
				let count = outputs.triangles.len();
				let destination = outputs.triangles.get_mut(index).ok_or(VmError::MeshOutputIndexOutOfBounds {
					kind: "primitive",
					index,
					count,
				})?;
				*destination = triangle;
			}
			MeshOutputInstruction::PrimitiveRenderTargetArrayIndex { index, array_index } => {
				let index = expect_u32(register_ref(registers, *index)?)? as usize;
				let array_index = expect_u32(register_ref(registers, *array_index)?)?;
				let outputs = descriptors.mesh_outputs_mut()?;
				let count = outputs.render_target_array_indices.len();
				let destination =
					outputs
						.render_target_array_indices
						.get_mut(index)
						.ok_or(VmError::MeshOutputIndexOutOfBounds {
							kind: "primitive",
							index,
							count,
						})?;
				*destination = array_index;
			}
		}
		Ok(())
	}

	/// Executes reads, writes, and atomics against bound buffers.
	fn execute_buffer_instruction(
		instruction: &BufferInstruction,
		registers: &mut [Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
	) -> Result<(), VmError> {
		match instruction {
			BufferInstruction::Load { register, access } => {
				let (buffer, address) = buffer_address(registers, descriptors, access)?;
				registers[*register] = Some(buffer.read_value(address, &access.value_type)?);
			}
			BufferInstruction::Store { access, register } => {
				let (buffer, address) = buffer_address(registers, descriptors, access)?;
				buffer.write_value(address, &access.value_type, register_ref(registers, *register)?)?;
			}
			BufferInstruction::Atomic {
				register,
				operation,
				access,
				value,
			} => {
				let (buffer, address) = buffer_address(registers, descriptors, access)?;
				let previous = buffer.read_value(address, &access.value_type)?;
				let replacement = apply_atomic_operation(*operation, &previous, register_ref(registers, *value)?)?;
				buffer.write_value(address, &access.value_type, &replacement)?;
				registers[*register] = Some(previous);
			}
			BufferInstruction::AtomicCompareExchange {
				register,
				access,
				expected,
				desired,
			} => {
				let (buffer, address) = buffer_address(registers, descriptors, access)?;
				let previous = buffer.read_value(address, &access.value_type)?;
				if previous == *register_ref(registers, *expected)? {
					buffer.write_value(address, &access.value_type, register_ref(registers, *desired)?)?;
				}
				registers[*register] = Some(previous);
			}
		}
		Ok(())
	}

	/// Executes texture fetch, sample, and size instructions.
	fn execute_texture_instruction(
		instruction: &TextureInstruction,
		registers: &mut [Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
	) -> Result<(), VmError> {
		match instruction {
			TextureInstruction::FetchTexture {
				register,
				slot,
				coord,
				layer,
				unsigned,
			} => {
				let coord = expect_vec2u(register_ref(registers, *coord)?)?;
				let layer = optional_index(registers, *layer)? as u32;
				let slot = resolve_resource_slot(*slot, registers)?;
				let texture = descriptors.texture_mut(slot)?;
				registers[*register] = Some(if *unsigned {
					texture.fetch_unsigned(coord)?
				} else {
					texture.fetch_layer(coord, layer)?
				});
			}
			TextureInstruction::GatherTexture {
				register,
				slot,
				uv,
				layer,
				unsigned,
			} => {
				let uv = expect_vec2f(register_ref(registers, *uv)?)?;
				let layer = optional_index(registers, *layer)? as u32;
				let slot = resolve_resource_slot(*slot, registers)?;
				let texture = descriptors.texture_mut(slot)?;
				registers[*register] = Some(if *unsigned {
					texture.gather_unsigned(uv)?
				} else {
					texture.gather(uv, layer)?
				});
			}
			TextureInstruction::SampleTexture {
				register,
				slot,
				uv,
				layer,
				lod,
				sampler: fixed,
				unsigned,
			} => {
				let uv = expect_vec2f(register_ref(registers, *uv)?)?;
				let slot = resolve_resource_slot(*slot, registers)?;
				let (texture, sampler) = descriptors.texture_and_sampler_mut(slot)?;
				let sampler = fixed.unwrap_or(sampler);
				let lod = lod.map(|lod| expect_f32(register_ref(registers, lod)?)).transpose()?;
				let layer = optional_index(registers, *layer)? as u32;
				registers[*register] = Some(if *unsigned {
					texture.sample_unsigned(uv, lod.unwrap_or(0.0), sampler)?
				} else {
					texture.sample(uv, layer, lod.unwrap_or(0.0), sampler)?
				});
			}
			TextureInstruction::SampleTexture3D {
				register,
				slot,
				uvw,
				unsigned,
			} => {
				let uvw = expect_vec3f(register_ref(registers, *uvw)?)?;
				let slot = resolve_resource_slot(*slot, registers)?;
				let texture = descriptors.texture_mut(slot)?;
				registers[*register] = Some(if *unsigned {
					texture.sample_3d_unsigned(uvw)?
				} else {
					texture.sample_3d(uvw)?
				});
			}
			TextureInstruction::TextureSize { register, slot } => {
				let slot = resolve_resource_slot(*slot, registers)?;
				let texture = descriptors.texture_mut(slot)?;
				registers[*register] = Some(Value::Vec2U([texture.width, texture.height]));
			}
		}
		Ok(())
	}

	/// Executes image reads, writes, atomics, and guard termination.
	fn execute_image_instruction(
		instruction: &ImageInstruction,
		registers: &mut [Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
		config: &ExecutionConfig,
	) -> Result<InstructionProgress, VmError> {
		match instruction {
			ImageInstruction::ImageSize { register, slot } => {
				let slot = resolve_resource_slot(*slot, registers)?;
				let image = descriptors.image_mut(slot)?;
				registers[*register] = Some(Value::Vec2U([image.width, image.height]));
			}
			ImageInstruction::LoadImage { register, slot, coord } => {
				let coord = expect_vec2u(register_ref(registers, *coord)?)?;
				let slot = resolve_resource_slot(*slot, registers)?;
				registers[*register] = Some(Value::Vec4F(descriptors.image_mut(slot)?.fetch(coord)?));
			}
			ImageInstruction::LoadImageU32 { register, slot, coord } => {
				let coord = expect_vec2u(register_ref(registers, *coord)?)?;
				let slot = resolve_resource_slot(*slot, registers)?;
				registers[*register] = Some(Value::U32(descriptors.image_mut(slot)?.fetch_u32(coord)?));
			}
			ImageInstruction::GuardImageBounds { slot, coord } => {
				let coord = expect_vec2u(register_ref(registers, *coord)?)?;
				let slot = resolve_resource_slot(*slot, registers)?;
				if !descriptors.image_mut(slot)?.contains_2d(coord) {
					return Ok(InstructionProgress::Complete(None));
				}
			}
			ImageInstruction::ImageAtomic {
				operation,
				register,
				slot,
				coord,
				value,
			} => {
				let coord = expect_vec2u(register_ref(registers, *coord)?)?;
				let value = expect_u32(register_ref(registers, *value)?)?;
				let slot = resolve_resource_slot(*slot, registers)?;
				let previous = descriptors.image_mut(slot)?.atomic(*operation, coord, value)?;
				registers[*register] = Some(Value::U32(previous));
			}
			ImageInstruction::WriteImage { slot, coord, value } => {
				let coord = expect_vec2u(register_ref(registers, *coord)?)?;
				let value = expect_vec4f(register_ref(registers, *value)?)?;
				let slot = resolve_resource_slot(*slot, registers)?;
				descriptors.image_mut(slot)?.write(coord, value)?;
			}
			ImageInstruction::WriteImageU32 { slot, coord, value } => {
				let coord = expect_vec2u(register_ref(registers, *coord)?)?;
				let value = expect_u32(register_ref(registers, *value)?)?;
				let slot = resolve_resource_slot(*slot, registers)?;
				descriptors.image_mut(slot)?.write_u32(coord, value)?;
			}
			ImageInstruction::WriteTileOutput { slot, coord, value } => {
				let coord = expect_vec2u(register_ref(registers, *coord)?)?;
				let tile = config.tile.ok_or(VmError::TileInputUnavailable { name: "write" })?;
				// A tile function holds only its own tile, so a write anywhere else is a shader bug, not a no-op.
				let origin = [tile.position[0] * tile.size, tile.position[1] * tile.size];
				if (0..2).any(|axis| coord[axis] < origin[axis] || coord[axis] - origin[axis] >= tile.size) {
					return Err(VmError::TileWriteOutsideTile {
						pixel: coord,
						tile: tile.position,
						size: tile.size,
					});
				}
				// Pixels of an edge tile past the outputs' extent are not stored.
				if coord[0] >= tile.extent[0] || coord[1] >= tile.extent[1] {
					return Ok(InstructionProgress::Advance);
				}
				let value = expect_vec4f(register_ref(registers, *value)?)?;
				descriptors.image_mut(*slot)?.write(coord, value)?;
			}
		}
		Ok(InstructionProgress::Advance)
	}

	/// Executes ray queries and `invoke` calls.
	fn execute_ray_tracing_instruction(
		instruction: &RayTracingInstruction,
		registers: &mut [Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
	) -> Result<(), VmError> {
		match instruction {
			RayTracingInstruction::Intersect {
				register,
				slot,
				ray,
				hit_type,
			} => {
				let ray = read_ray(registers, ray)?;
				let hit = descriptors.acceleration_structure(*slot)?.intersect(&ray);
				registers[*register] = Some(hit.to_value(hit_type));
			}
			RayTracingInstruction::TraceOcclusion { register, slot, ray } => {
				let ray = read_ray(registers, ray)?;
				let occluded = descriptors.acceleration_structure(*slot)?.occludes(&ray);
				registers[*register] = Some(Value::Bool(occluded));
			}
			RayTracingInstruction::Invoke {
				register, hit, payload, ..
			} => {
				let payload = Self::invoke(*hit, *payload, registers, descriptors, state)?;
				registers[*register] = Some(payload);
			}
		}
		Ok(())
	}

	/// Runs the closest hit that the trace's shader binding table names for a hit's record, with the payload in the
	/// `payload` register, and returns the payload it returns. A miss runs nothing and returns the payload unchanged.
	fn invoke(
		hit: usize,
		payload: usize,
		registers: &[Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
	) -> Result<Value, VmError> {
		// Closest hits share the state of the invocation that runs them, so a set hit marks a closest hit.
		let Some(trace) = state.trace.filter(|_| state.hit.is_none()) else {
			return Err(VmError::InvokeOutsideRayGeneration);
		};
		let hit = RayHit::from_value(register_ref(registers, hit)?)?;
		if hit.is_miss() {
			return Ok(register_ref(registers, payload)?.clone());
		}
		let hit_group = trace.records.get(hit.record as usize).ok_or(VmError::RecordOutOfRange {
			record: hit.record,
			count: trace.records.len(),
		})?;
		// `RayTracingPipeline::trace_rays` checked that every record names one of its hit groups.
		let closest_hit = &trace.hit_groups[*hit_group as usize];
		state.hit = Some(hit);
		let returned = closest_hit.execute_function(
			closest_hit.main_function,
			&[payload],
			registers,
			descriptors,
			state,
			CollectiveBehavior::Reject,
		);
		state.hit = None;
		// Compilation makes a closest hit's main return its payload on every path, and ray tracing invocations can't
		// discard, so the closest hit always returns a value.
		Ok(returned?.expect("A closest hit's main returns its payload"))
	}

	/// Executes control-flow, discard, call, and return instructions.
	fn execute_control_instruction(
		&self,
		instruction: &ControlInstruction,
		registers: &mut [Option<Value>],
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
		collective_behavior: CollectiveBehavior,
	) -> Result<InstructionProgress, VmError> {
		match instruction {
			ControlInstruction::JumpIfZero { register, target } => {
				let value = register_ref(registers, *register)?;
				if is_zero_value(value)? {
					Ok(InstructionProgress::JumpTo(*target))
				} else {
					Ok(InstructionProgress::Advance)
				}
			}
			ControlInstruction::Jump { target } => Ok(InstructionProgress::JumpTo(*target)),
			ControlInstruction::Switch {
				register,
				cases,
				default,
			} => {
				let label = switch_label(register_ref(registers, *register)?)?;
				let target = cases
					.binary_search_by_key(&label, |&(case, _)| case)
					.map_or(*default, |case| cases[case].1);
				Ok(InstructionProgress::JumpTo(target))
			}
			ControlInstruction::Discard => {
				// Only fragment shaders discard, and a ray tracing invocation is never one.
				if state.trace.is_some() {
					return Err(VmError::DiscardInRayTracing);
				}
				state.discarded = true;
				Ok(InstructionProgress::Complete(None))
			}
			ControlInstruction::Call {
				register,
				function,
				arguments,
			} => {
				// A scheduled lane runs the callee on its own call stack, so collectives inside it can suspend the lane.
				// Ordinary invocations ignore collectives, and ray tracing invocations reject them, at any depth.
				if let CollectiveBehavior::Suspend = collective_behavior {
					return Ok(InstructionProgress::SuspendCall);
				}
				let value = self.execute_function(*function, arguments, registers, descriptors, state, collective_behavior)?;
				if state.discarded {
					return Ok(InstructionProgress::Complete(None));
				}
				if let Some(register) = register {
					registers[*register] = value;
				}
				Ok(InstructionProgress::Advance)
			}
			// The frame ends here, so the returned value moves out of its register instead of being copied.
			ControlInstruction::Return { register } => match register {
				Some(register) => Ok(InstructionProgress::Complete(Some(
					registers
						.get_mut(*register)
						.and_then(Option::take)
						.ok_or(VmError::UninitializedRegister { register: *register })?,
				))),
				None => Ok(InstructionProgress::Complete(None)),
			},
		}
	}
}

impl InvocationBuiltin {
	/// Reads this builtin from the coordinates of the state's lane, or from the launch point or hit of a
	/// ray tracing invocation. Launch values exist only in ray generation invocations, and hit values only in the
	/// closest hits they invoke.
	fn value(self, state: &ExecutionState<'_>) -> Result<Value, VmError> {
		let (config, lane) = (state.config, state.lane);
		let unavailable = || VmError::RayTracingInputUnavailable { name: self.name() };
		let launch = || state.trace.filter(|_| state.hit.is_none()).ok_or_else(unavailable);
		let hit = || state.hit.ok_or_else(unavailable);
		let tile_unavailable = || VmError::TileInputUnavailable { name: self.name() };
		Ok(match self {
			InvocationBuiltin::ThreadIdx => Value::U32(lane.thread_idx),
			InvocationBuiltin::ThreadPosition => Value::U32(lane.thread_position),
			InvocationBuiltin::ThreadId => Value::Vec2U(lane.thread_id),
			InvocationBuiltin::ThreadLayer => Value::U32(lane.thread_layer),
			InvocationBuiltin::ThreadgroupPosition => Value::U32(lane.threadgroup_position),
			InvocationBuiltin::SubgroupLaneIndex => Value::U32(lane.thread_idx % config.subgroup_size),
			InvocationBuiltin::OutputExtent => Value::Vec2U(config.tile.ok_or_else(tile_unavailable)?.extent),
			InvocationBuiltin::LaunchIndex => Value::Vec3U(launch()?.launch_index),
			InvocationBuiltin::LaunchSize => Value::Vec3U(launch()?.launch_size),
			InvocationBuiltin::HitDistance => Value::F32(hit()?.distance),
			InvocationBuiltin::HitCustomIndex => Value::U32(hit()?.custom_index),
			InvocationBuiltin::HitGeometryIndex => Value::U32(hit()?.geometry_index),
			InvocationBuiltin::HitPrimitiveIndex => Value::U32(hit()?.primitive_index),
			InvocationBuiltin::HitBarycentrics => Value::Vec2F(hit()?.barycentrics),
			InvocationBuiltin::RayOrigin => Value::Vec3F(hit()?.origin),
			InvocationBuiltin::RayDirection => Value::Vec3F(hit()?.direction),
		})
	}
}

/// Reads a ray query's operands from their registers and checks its interval.
fn read_ray(registers: &[Option<Value>], operands: &RayOperands) -> Result<Ray, VmError> {
	let f32_operand = |register| match register_ref(registers, register)? {
		&Value::F32(value) => Ok(value),
		value => Err(type_mismatch(&ValueType::F32, &value.value_type())),
	};
	let vec3f_operand = |register| match register_ref(registers, register)? {
		&Value::Vec3F(value) => Ok(value),
		value => Err(type_mismatch(&ValueType::Vec3F, &value.value_type())),
	};
	Ray::new(
		expect_u32(register_ref(registers, operands.mask)?)?,
		vec3f_operand(operands.origin)?,
		vec3f_operand(operands.direction)?,
		f32_operand(operands.t_min)?,
		f32_operand(operands.t_max)?,
	)
}

impl SubgroupMaskOperator {
	/// Reduces one 128-lane ballot mask to the scalar this operator names.
	fn apply(self, mask: [u32; 4]) -> Value {
		match self {
			SubgroupMaskOperator::Any => Value::Bool(mask.into_iter().any(|word| word != 0)),
			SubgroupMaskOperator::FindLsb => Value::U32(
				mask.into_iter()
					.enumerate()
					.find_map(|(word_index, word)| (word != 0).then(|| word_index as u32 * 32 + word.trailing_zeros()))
					.unwrap_or(u32::MAX),
			),
			SubgroupMaskOperator::Count => Value::U32(mask.into_iter().map(u32::count_ones).sum()),
		}
	}
}
