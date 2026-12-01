//! Bounded execution of compiled VM instructions against bound resources.

use super::super::*;

#[derive(Clone, Copy)]
enum CollectiveBehavior {
	Ignore,
	Suspend,
	Reject,
}

enum FrameOutcome {
	WorkgroupBarrier(usize),
	SubgroupCollective(usize),
	ScreenDerivative(usize),
	Complete(Option<Value>),
}

/// Records how a cold instruction changes the active frame.
enum ColdProgress {
	Advance,
	JumpTo(usize),
	ReturnVoid,
	Discard,
	SuspendWorkgroupBarrier,
	SuspendSubgroupCollective,
	SuspendScreenDerivative,
}

/// The `WorkgroupLane` struct gives the scheduler one resumable frame and execution budget per invocation.
struct WorkgroupLane<'a> {
	frame: ExecutionFrame,
	state: ExecutionState<'a>,
	status: WorkgroupLaneStatus,
}

/// The `WorkgroupLaneStatus` enum records where a VM invocation stopped between scheduler rounds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkgroupLaneStatus {
	Running,
	WorkgroupBarrier(usize),
	SubgroupCollective(usize),
	ScreenDerivative(usize),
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

/// Groups configured VM lanes into 2x2 pixel quads by `[thread_id.x / 2, thread_id.y / 2]`.
fn quad_lane_groups(lanes: &[Lane]) -> Vec<Vec<usize>> {
	let mut groups: Vec<([u32; 2], Vec<usize>)> = Vec::new();
	for (lane_index, lane) in lanes.iter().enumerate() {
		let quad_id = [lane.thread_id[0] / 2, lane.thread_id[1] / 2];
		if let Some((_, lanes)) = groups.iter_mut().find(|(id, _)| *id == quad_id) {
			lanes.push(lane_index);
		} else {
			groups.push((quad_id, vec![lane_index]));
		}
	}
	groups.into_iter().map(|(_, lanes)| lanes).collect()
}

/// Returns the position of the member or element `selector` picks, checking an element index against its count.
fn select_slot(registers: &[SlotValue], large_values: &[Value], selector: Selector) -> Result<usize, VmError> {
	match selector {
		Selector::Member(index) => Ok(index),
		Selector::Element { index, count } => {
			let index = read_slot(registers, index)?.expect_u32(large_values, index)? as usize;
			if index >= count {
				return Err(VmError::BufferArrayIndexOutOfBounds { index, count });
			}
			Ok(index)
		}
	}
}

/// Reads the element index of an indexed workgroup access from `index`, or `0` for a whole value.
fn optional_slot_index(registers: &[SlotValue], large_values: &[Value], index: Option<usize>) -> Result<usize, VmError> {
	Ok(index
		.map(|index| read_slot(registers, index)?.expect_u32(large_values, index))
		.transpose()?
		.unwrap_or(0) as usize)
}

/// Returns the buffer, or push constant block, that `access` reads or writes, and the byte address of its value there.
/// An index is bounds-checked against the declared count, or for a runtime-sized array, the bound buffer's length.
#[inline]
fn buffer_address<'d>(
	registers: &[SlotValue],
	large_values: &[Value],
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
	let index = read_slot_array_index(registers, large_values, index, count)?;
	Ok((buffer, access.offset + access.stride * index))
}

#[inline]
fn apply_float_vec<const N: usize>(op: ArithmeticOperator, left: [f32; N], right: [f32; N]) -> Result<[f32; N], VmError> {
	let out = match op {
		ArithmeticOperator::Add => std::array::from_fn(|i| left[i] + right[i]),
		ArithmeticOperator::Subtract => std::array::from_fn(|i| left[i] - right[i]),
		ArithmeticOperator::Multiply => std::array::from_fn(|i| left[i] * right[i]),
		ArithmeticOperator::Divide => std::array::from_fn(|i| left[i] / right[i]),
		ArithmeticOperator::Modulo => std::array::from_fn(|i| left[i] % right[i]),
		_ => return Err(VmError::mismatch("integer operands", ValueType::F32.name())),
	};
	Ok(out)
}

#[inline]
fn compare_ord<T: PartialOrd>(op: ComparisonOperator, left: T, right: T) -> bool {
	match op {
		ComparisonOperator::Equal => left == right,
		ComparisonOperator::NotEqual => left != right,
		ComparisonOperator::LessThan => left < right,
		ComparisonOperator::GreaterThan => left > right,
		ComparisonOperator::LessThanOrEqual => left <= right,
		ComparisonOperator::GreaterThanOrEqual => left >= right,
	}
}

#[cold]
#[inline(never)]
fn instruction_limit_error(limit: usize) -> VmError {
	VmError::InstructionLimitExceeded { limit }
}

#[cold]
#[inline(never)]
fn call_depth_error(limit: usize) -> VmError {
	VmError::CallDepthLimitExceeded { limit }
}

#[cold]
#[inline(never)]
fn binary_slot_mismatch(
	registers: &[SlotValue],
	large_values: &[Value],
	base: usize,
	left: u32,
	right: u32,
	expected: &ValueType,
) -> VmError {
	let left_slot = registers[base + left as usize];
	if matches!(left_slot, SlotValue::Uninit) {
		return VmError::UninitializedRegister { register: left as usize };
	}
	let right_slot = registers[base + right as usize];
	if matches!(right_slot, SlotValue::Uninit) {
		return VmError::UninitializedRegister { register: right as usize };
	}
	let left_type = left_slot.value_type(large_values);
	if left_type != *expected {
		return type_mismatch(expected, &left_type);
	}
	type_mismatch(expected, &right_slot.value_type(large_values))
}

#[cold]
#[inline(never)]
fn extract_vector_error(index: usize, found: SlotValue, large_values: &[Value]) -> VmError {
	VmError::UnsupportedExpression {
		message: format!("Member index {index} is invalid for `{}`", found.value_type(large_values).name()),
	}
}

/// Evaluates a cold unary `Value` operation on `registers[src]` and writes the result to `registers[dst]`.
#[cold]
#[inline(never)]
fn eval_unary_value(
	registers: &mut [SlotValue],
	large_values: &mut Vec<Value>,
	dst: usize,
	src: usize,
	apply: impl FnOnce(&Value) -> Result<Value, VmError>,
) -> Result<(), VmError> {
	let value = read_slot(registers, src)?.to_value(large_values, src)?;
	SlotValue::write_owned(&mut registers[dst], apply(&value)?, large_values);
	Ok(())
}

/// Evaluates a cold binary `Value` operation on `registers[left]` and `registers[right]`, writing to `registers[dst]`.
#[cold]
#[inline(never)]
fn eval_binary_value(
	registers: &mut [SlotValue],
	large_values: &mut Vec<Value>,
	dst: usize,
	left: usize,
	right: usize,
	apply: impl FnOnce(&Value, &Value) -> Result<Value, VmError>,
) -> Result<(), VmError> {
	let lv = read_slot(registers, left)?.to_value(large_values, left)?;
	let rv = read_slot(registers, right)?.to_value(large_values, right)?;
	SlotValue::write_owned(&mut registers[dst], apply(&lv, &rv)?, large_values);
	Ok(())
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
	pub(in super::super) fn run_ray_generation(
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
		let mut frame = descriptors.take_execution_frame();
		frame.reset_entry(self.main_function, &self.functions[self.main_function]);
		let outcome = self.execute_frame(&mut frame, descriptors, state, collective_behavior);
		descriptors.release_execution_frame(frame);
		state.leave_call();
		match outcome? {
			FrameOutcome::Complete(_) => Ok(()),
			FrameOutcome::WorkgroupBarrier(_)
			| FrameOutcome::SubgroupCollective(_)
			| FrameOutcome::ScreenDerivative(_) => unreachable!(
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
	/// call stack across a rendezvous, so a collective in a called function waits for its peers as one in `main` does;
	/// peers meet at the same instruction of the same function.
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
		let quads = quad_lane_groups(lanes);

		descriptors.begin_workgroup();
		let mut running: Vec<WorkgroupLane<'_>> = Vec::with_capacity(lanes.len());
		let main_fn = &self.functions[self.main_function];
		for lane in lanes {
			let mut frame = descriptors.take_execution_frame();
			frame.reset_entry(self.main_function, main_fn);
			running.push(WorkgroupLane {
				frame,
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
					if lane.status != WorkgroupLaneStatus::Running {
						continue;
					}
					match self.execute_frame(&mut lane.frame, descriptors, &mut lane.state, CollectiveBehavior::Suspend)? {
						FrameOutcome::WorkgroupBarrier(instruction_index) => {
							lane.status = WorkgroupLaneStatus::WorkgroupBarrier(instruction_index);
						}
						FrameOutcome::SubgroupCollective(instruction_index) => {
							lane.status = WorkgroupLaneStatus::SubgroupCollective(instruction_index);
						}
						FrameOutcome::ScreenDerivative(instruction_index) => {
							lane.status = WorkgroupLaneStatus::ScreenDerivative(instruction_index);
						}
						FrameOutcome::Complete(_) => lane.status = WorkgroupLaneStatus::Complete,
					}
				}

				if self.resume_ready_subgroups(&mut running, &subgroups, subgroup_size)? {
					continue;
				}
				if self.resume_ready_quads(&mut running, &quads)? {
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
		}
		result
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
					WorkgroupLaneStatus::Complete
					| WorkgroupLaneStatus::Running
					| WorkgroupLaneStatus::WorkgroupBarrier(_)
					| WorkgroupLaneStatus::ScreenDerivative(_) => {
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
		let function = &self.functions[function_index];
		let Instruction::Cold(cold_index) = function.instructions[instruction_index] else {
			return Err(VmError::UnsupportedStatement {
				message: "Expected a subgroup collective instruction".to_string(),
			});
		};
		let instruction = &function.cold_instructions[cold_index as usize];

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
			ColdInstruction::SubgroupBallot { register, predicate } => {
				let mut mask = [0; 4];
				for lane_index in subgroup {
					let lane = &lanes[*lane_index];
					let predicate = read_slot(&lane.frame.registers[lane.frame.base..], *predicate)?
						.expect_bool(&lane.frame.large_values, *predicate)?;
					if predicate {
						let local_lane = lane.state.lane.thread_idx % subgroup_size;
						mask[(local_lane / 32) as usize] |= 1 << (local_lane % 32);
					}
				}
				for lane_index in subgroup {
					lanes[*lane_index].frame.registers[lanes[*lane_index].frame.base + *register] = SlotValue::Vec4U(mask);
				}
			}
			ColdInstruction::SubgroupExclusiveCount { register, predicate } => {
				// Each lane counts the true predicates of the lanes whose local index is below its own.
				let mut passing = [0u32; 4];
				for lane_index in subgroup {
					let lane = &lanes[*lane_index];
					if read_slot(&lane.frame.registers[lane.frame.base..], *predicate)?
						.expect_bool(&lane.frame.large_values, *predicate)?
					{
						let local_lane = lane.state.lane.thread_idx % subgroup_size;
						passing[(local_lane / 32) as usize] |= 1 << (local_lane % 32);
					}
				}
				for lane_index in subgroup {
					let local_lane = lanes[*lane_index].state.lane.thread_idx % subgroup_size;
					let word = (local_lane / 32) as usize;
					let count = passing[..word].iter().map(|bits| bits.count_ones()).sum::<u32>()
						+ (passing[word] & ((1u32 << (local_lane % 32)) - 1)).count_ones();
					let frame = &mut lanes[*lane_index].frame;
					frame.registers[frame.base + *register] = SlotValue::U32(count);
				}
			}
			ColdInstruction::SubgroupBroadcast {
				register,
				value,
				source_lane,
			} => {
				// Every lane must name the same source lane, so the first lane's choice is the reference.
				let first = &lanes[first_lane];
				let expected_source_lane = read_slot(&first.frame.registers[first.frame.base..], *source_lane)?
					.expect_u32(&first.frame.large_values, *source_lane)?;
				for lane_index in subgroup {
					let lane = &lanes[*lane_index];
					let found = read_slot(&lane.frame.registers[lane.frame.base..], *source_lane)?
						.expect_u32(&lane.frame.large_values, *source_lane)?;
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
				let source_slot = read_slot(&lanes[source].frame.registers[lanes[source].frame.base..], *value)?;
				if let SlotValue::Large(src_idx) = source_slot {
					let source_value = lanes[source].frame.large_values[src_idx as usize].clone();
					for lane_index in subgroup {
						let frame = &mut lanes[*lane_index].frame;
						SlotValue::write_ref(&mut frame.registers[frame.base + *register], &source_value, &mut frame.large_values);
					}
				} else {
					for lane_index in subgroup {
						lanes[*lane_index].frame.registers[lanes[*lane_index].frame.base + *register] = source_slot;
					}
				}
			}
			ColdInstruction::SubgroupShuffleXor { register, value, mask } => {
				// Metal requires one mask for the whole SIMD-group, so the first lane's mask is the reference.
				let first = &lanes[first_lane];
				let expected_mask =
					read_slot(&first.frame.registers[first.frame.base..], *mask)?.expect_u32(&first.frame.large_values, *mask)?;
				for lane_index in subgroup {
					let lane = &lanes[*lane_index];
					let found = read_slot(&lane.frame.registers[lane.frame.base..], *mask)?.expect_u32(&lane.frame.large_values, *mask)?;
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
					let shuffled = read_slot(&lanes[source].frame.registers[lanes[source].frame.base..], *value)?
						.expect_f32(&lanes[source].frame.large_values, *value)?;
					lanes[*lane_index].frame.registers[lanes[*lane_index].frame.base + *register] = SlotValue::F32(shuffled);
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

	/// Resumes every 2x2 pixel quad whose active lanes reached the same screen-derivative instruction.
	fn resume_ready_quads(&self, lanes: &mut [WorkgroupLane<'_>], quads: &[Vec<usize>]) -> Result<bool, VmError> {
		let mut resumed = false;
		for quad in quads {
			let Some((first_lane, expected_instruction)) =
				quad.iter().find_map(|lane_index| match lanes[*lane_index].status {
					WorkgroupLaneStatus::ScreenDerivative(instruction_index) => Some((*lane_index, instruction_index)),
					_ => None,
				})
			else {
				continue;
			};

			for lane_index in quad {
				match lanes[*lane_index].status {
					WorkgroupLaneStatus::ScreenDerivative(found_instruction)
						if found_instruction == expected_instruction => {}
					WorkgroupLaneStatus::ScreenDerivative(found_instruction) => {
						return Err(VmError::DivergentScreenDerivative {
							lane: *lane_index,
							expected_instruction,
							found_instruction: Some(found_instruction),
						});
					}
					WorkgroupLaneStatus::Complete
					| WorkgroupLaneStatus::Running
					| WorkgroupLaneStatus::WorkgroupBarrier(_)
					| WorkgroupLaneStatus::SubgroupCollective(_) => {
						return Err(VmError::DivergentScreenDerivative {
							lane: *lane_index,
							expected_instruction,
							found_instruction: None,
						});
					}
				}
			}

			self.resume_quad_derivative(lanes, quad, first_lane, expected_instruction)?;
			resumed = true;
		}
		Ok(resumed)
	}

	/// Resolves one `dfdx`, `dfdy`, or `fwidth` instruction across every lane in a 2x2 pixel quad.
	fn resume_quad_derivative(
		&self,
		lanes: &mut [WorkgroupLane<'_>],
		quad: &[usize],
		first_lane: usize,
		instruction_index: usize,
	) -> Result<(), VmError> {
		let function_index = lanes[first_lane].frame.function_index;
		let function = &self.functions[function_index];
		let Instruction::Cold(cold_index) = function.instructions[instruction_index] else {
			return Err(VmError::UnsupportedStatement {
				message: "Expected a screen derivative instruction".to_string(),
			});
		};
		let ColdInstruction::ScreenDerivative { register, value, kind } = &function.cold_instructions[cold_index as usize]
		else {
			return Err(VmError::UnsupportedStatement {
				message: "Expected a screen derivative instruction".to_string(),
			});
		};

		for lane_index in quad {
			if lanes[*lane_index].frame.function_index != function_index
				|| lanes[*lane_index].frame.instruction_index != instruction_index
			{
				return Err(VmError::DivergentScreenDerivative {
					lane: *lane_index,
					expected_instruction: instruction_index,
					found_instruction: Some(lanes[*lane_index].frame.instruction_index),
				});
			}
		}

		// Snapshot every lane's input value before writing any destination register so peer lookups never alias.
		let mut samples: Vec<([u32; 2], Value)> = Vec::with_capacity(quad.len());
		for &lane_index in quad {
			let lane = &lanes[lane_index];
			let sample = read_slot(&lane.frame.registers[lane.frame.base..], *value)?
				.to_value(&lane.frame.large_values, *value)?;
			samples.push((lane.state.lane.thread_id, sample));
		}

		for (sample_idx, &lane_index) in quad.iter().enumerate() {
			let (coord, own_value) = &samples[sample_idx];
			let find = |target: [u32; 2]| samples.iter().find_map(|(c, v)| (*c == target).then_some(v));
			let axis_difference = |a: [u32; 2], b: [u32; 2]| match (find(a), find(b)) {
				(Some(first), Some(second)) => apply_arithmetic(ArithmeticOperator::Subtract, second, first),
				_ => map_float_value(own_value, |_| 0.0),
			};
			let derivative = match kind {
				ScreenDerivativeKind::Dfdx => axis_difference([coord[0] & !1, coord[1]], [coord[0] | 1, coord[1]])?,
				ScreenDerivativeKind::Dfdy => axis_difference([coord[0], coord[1] & !1], [coord[0], coord[1] | 1])?,
				ScreenDerivativeKind::Fwidth => {
					let dx = axis_difference([coord[0] & !1, coord[1]], [coord[0] | 1, coord[1]])?;
					let dy = axis_difference([coord[0], coord[1] & !1], [coord[0], coord[1] | 1])?;
					let abs_dx = map_float_value(&dx, f32::abs)?;
					let abs_dy = map_float_value(&dy, f32::abs)?;
					apply_arithmetic(ArithmeticOperator::Add, &abs_dx, &abs_dy)?
				}
			};
			let frame = &mut lanes[lane_index].frame;
			SlotValue::write_ref(
				&mut frame.registers[frame.base + *register],
				&derivative,
				&mut frame.large_values,
			);
			frame.instruction_index += 1;
			lanes[lane_index].status = WorkgroupLaneStatus::Running;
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
				WorkgroupLaneStatus::Complete
				| WorkgroupLaneStatus::Running
				| WorkgroupLaneStatus::SubgroupCollective(_)
				| WorkgroupLaneStatus::ScreenDerivative(_) => {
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

	/// Executes one closest-hit entry point on a separate program during ray-tracing `invoke`.
	fn execute_closest_hit(
		&self,
		payload: &Value,
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
	) -> Result<Option<Value>, VmError> {
		state.enter_call()?;
		let mut frame = descriptors.take_execution_frame();
		frame.reset_with_value(self.main_function, &self.functions[self.main_function], payload);
		let outcome = self.execute_frame(&mut frame, descriptors, state, CollectiveBehavior::Reject);
		descriptors.release_execution_frame(frame);
		state.leave_call();
		match outcome? {
			FrameOutcome::Complete(value) => Ok(value),
			FrameOutcome::WorkgroupBarrier(_)
			| FrameOutcome::SubgroupCollective(_)
			| FrameOutcome::ScreenDerivative(_) => unreachable!(
				"Unexpected nested collective suspension. The most likely cause is that nested execution stopped rejecting shader collectives."
			),
		}
	}

	/// Runs one function frame (and any nested calls within this program) until it returns or reaches a
	/// scheduler-visible collective.
	#[allow(clippy::too_many_lines)]
	fn execute_frame(
		&self,
		frame: &mut ExecutionFrame,
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
		collective_behavior: CollectiveBehavior,
	) -> Result<FrameOutcome, VmError> {
		let mut function_index = frame.function_index;
		let mut pc = frame.instruction_index;
		let mut base: usize = frame.base;
		let mut remaining = state.remaining_instructions;
		let mut call_depth = state.call_depth;
		let call_depth_limit = state.config.call_depth_limit;
		let mut function = &self.functions[function_index];
		let mut instructions = function.instructions.as_slice();

		macro_rules! pop_caller {
			($caller:ident) => {{
				call_depth -= 1;
				function_index = $caller.function_index;
				function = &self.functions[function_index];
				instructions = function.instructions.as_slice();
				base = $caller.base;
				pc = $caller.return_pc;
			}};
		}

		loop {
			if pc >= instructions.len() {
				if let Some(return_type) = &function.return_type {
					return Err(VmError::UnsupportedStatement {
						message: format!(
							"Function with return type `{}` ended without returning a value",
							return_type.name()
						),
					});
				}
				if let Some(caller) = frame.call_stack.pop() {
					pop_caller!(caller);
					continue;
				}
				state.remaining_instructions = remaining;
				state.call_depth = call_depth;
				frame.instruction_index = pc;
				return Ok(FrameOutcome::Complete(None));
			}

			if remaining == 0 {
				return Err(instruction_limit_error(state.config.instruction_limit));
			}
			remaining -= 1;
			let instruction = instructions[pc];
			pc += 1;

			macro_rules! binary_op {
				($variant:ident, $dst:expr, $left:expr, $right:expr, |$a:ident, $b:ident| $result:expr) => {{
					let (SlotValue::$variant($a), SlotValue::$variant($b)) =
						(frame.registers[base + $left as usize], frame.registers[base + $right as usize])
					else {
						return Err(binary_slot_mismatch(
							&frame.registers,
							&frame.large_values,
							base,
							$left,
							$right,
							&ValueType::$variant,
						));
					};
					frame.registers[base + $dst as usize] = $result;
				}};
			}

			match instruction {
				Instruction::LoadF32 { dst, value } => frame.registers[base + dst as usize] = SlotValue::F32(value),
				Instruction::LoadU32 { dst, value } => frame.registers[base + dst as usize] = SlotValue::U32(value),
				Instruction::LoadI32 { dst, value } => frame.registers[base + dst as usize] = SlotValue::I32(value),
				Instruction::LoadBool { dst, value } => frame.registers[base + dst as usize] = SlotValue::Bool(value),
				Instruction::LoadLiteral { dst, index } => SlotValue::write_ref(
					&mut frame.registers[base + dst as usize],
					&function.literals[index as usize],
					&mut frame.large_values,
				),
				Instruction::Move { dst, src } => SlotValue::copy_slot(
					&mut frame.registers,
					&mut frame.large_values,
					base + dst as usize,
					base + src as usize,
				)?,
				Instruction::F32Add { dst, left, right } => binary_op!(F32, dst, left, right, |a, b| SlotValue::F32(a + b)),
				Instruction::F32Sub { dst, left, right } => binary_op!(F32, dst, left, right, |a, b| SlotValue::F32(a - b)),
				Instruction::F32Mul { dst, left, right } => binary_op!(F32, dst, left, right, |a, b| SlotValue::F32(a * b)),
				Instruction::F32Div { dst, left, right } => binary_op!(F32, dst, left, right, |a, b| SlotValue::F32(a / b)),
				Instruction::U32Add { dst, left, right } => {
					binary_op!(U32, dst, left, right, |a, b| SlotValue::U32(a.wrapping_add(b)))
				}
				Instruction::U32Sub { dst, left, right } => {
					binary_op!(U32, dst, left, right, |a, b| SlotValue::U32(a.wrapping_sub(b)))
				}
				Instruction::U32Mul { dst, left, right } => {
					binary_op!(U32, dst, left, right, |a, b| SlotValue::U32(a.wrapping_mul(b)))
				}
				Instruction::I32Add { dst, left, right } => {
					binary_op!(I32, dst, left, right, |a, b| SlotValue::I32(a.wrapping_add(b)))
				}
				Instruction::I32Sub { dst, left, right } => {
					binary_op!(I32, dst, left, right, |a, b| SlotValue::I32(a.wrapping_sub(b)))
				}
				Instruction::Vec2FArith { op, dst, left, right } => {
					binary_op!(Vec2F, dst, left, right, |a, b| SlotValue::Vec2F(apply_float_vec(op, a, b)?))
				}
				Instruction::Vec3FArith { op, dst, left, right } => {
					binary_op!(Vec3F, dst, left, right, |a, b| SlotValue::Vec3F(apply_float_vec(op, a, b)?))
				}
				Instruction::Vec4FArith { op, dst, left, right } => {
					binary_op!(Vec4F, dst, left, right, |a, b| SlotValue::Vec4F(apply_float_vec(op, a, b)?))
				}
				Instruction::Arithmetic { op, dst, left, right } => Self::execute_generic_arithmetic(
					op,
					base + dst as usize,
					base + left as usize,
					base + right as usize,
					&mut frame.registers,
					&mut frame.large_values,
				)?,
				Instruction::F32Compare { op, dst, left, right } => {
					binary_op!(F32, dst, left, right, |a, b| SlotValue::Bool(compare_ord(op, a, b)))
				}
				Instruction::U32Compare { op, dst, left, right } => {
					binary_op!(U32, dst, left, right, |a, b| SlotValue::Bool(compare_ord(op, a, b)))
				}
				Instruction::I32Compare { op, dst, left, right } => {
					binary_op!(I32, dst, left, right, |a, b| SlotValue::Bool(compare_ord(op, a, b)))
				}
				Instruction::Compare { op, dst, left, right } => eval_binary_value(
					&mut frame.registers[base..],
					&mut frame.large_values,
					dst as usize,
					left as usize,
					right as usize,
					|l, r| apply_comparison(op, l, r),
				)?,
				Instruction::UnaryScalar { op, dst, src } => Self::execute_unary_scalar(
					op,
					base + dst as usize,
					base + src as usize,
					&mut frame.registers,
					&mut frame.large_values,
				)?,
				Instruction::BinaryScalar { op, dst, left, right } => Self::execute_binary_scalar(
					op,
					base + dst as usize,
					base + left as usize,
					base + right as usize,
					&mut frame.registers,
					&mut frame.large_values,
				)?,
				Instruction::DotProduct { dst, left, right } => {
					frame.registers[base + dst as usize] =
						match (frame.registers[base + left as usize], frame.registers[base + right as usize]) {
							(SlotValue::Vec2F(a), SlotValue::Vec2F(b)) => SlotValue::F32(dot_product(a, b)),
							(SlotValue::Vec3F(a), SlotValue::Vec3F(b)) => SlotValue::F32(dot_product(a, b)),
							(SlotValue::Vec4F(a), SlotValue::Vec4F(b)) => SlotValue::F32(dot_product(a, b)),
							_ => {
								eval_binary_value(
									&mut frame.registers[base..],
									&mut frame.large_values,
									dst as usize,
									left as usize,
									right as usize,
									apply_dot_product,
								)?;
								continue;
							}
						};
				}
				Instruction::ExtractVector { dst, src, index } => {
					let idx = index as usize;
					frame.registers[base + dst as usize] = match frame.registers[base + src as usize] {
						SlotValue::Vec2F(v) => SlotValue::F32(v[idx]),
						SlotValue::Vec3F(v) => SlotValue::F32(v[idx]),
						SlotValue::Vec4F(v) => SlotValue::F32(v[idx]),
						SlotValue::Vec2U(v) => SlotValue::U32(v[idx]),
						SlotValue::Vec3U(v) => SlotValue::U32(v[idx]),
						SlotValue::Vec4U(v) => SlotValue::U32(v[idx]),
						SlotValue::Vec2I(v) => SlotValue::I32(v[idx]),
						SlotValue::Vec2F16(v) => SlotValue::F16(v[idx]),
						SlotValue::Vec3F16(v) => SlotValue::F16(v[idx]),
						SlotValue::Vec4F16(v) => SlotValue::F16(v[idx]),
						SlotValue::Vec2U16(v) => SlotValue::U16(v[idx]),
						SlotValue::Vec4U16(v) => SlotValue::U16(v[idx]),
						other => return Err(extract_vector_error(idx, other, &frame.large_values)),
					};
				}
				Instruction::Jump { target } => pc = target as usize,
				Instruction::JumpIfZero { cond, target } => {
					if frame.registers[base + cond as usize].is_zero(&frame.large_values, cond as usize)? {
						pc = target as usize;
					}
				}
				Instruction::Call {
					dst,
					function: callee_idx,
					args_start,
					args_len,
				} => {
					if call_depth >= call_depth_limit {
						return Err(call_depth_error(call_depth_limit));
					}
					call_depth += 1;
					let callee_index = callee_idx as usize;
					let callee = &self.functions[callee_index];
					let callee_base = base + function.register_count;
					let required = callee_base + callee.register_count;
					if frame.registers.len() < required {
						frame.registers.resize(required, SlotValue::Uninit);
					}
					let start = args_start as usize;
					for (param_idx, &arg_reg) in function.call_args[start..start + args_len as usize].iter().enumerate() {
						SlotValue::copy_slot(
							&mut frame.registers,
							&mut frame.large_values,
							callee_base + param_idx,
							base + arg_reg as usize,
						)?;
					}
					frame.call_stack.push(CallReturn {
						function_index,
						return_pc: pc,
						base,
						dst,
					});
					function_index = callee_index;
					function = callee;
					instructions = function.instructions.as_slice();
					base = callee_base;
					pc = 0;
				}
				Instruction::Return { src } => {
					if let Some(caller) = frame.call_stack.pop() {
						if caller.dst != NO_REGISTER {
							SlotValue::copy_slot(
								&mut frame.registers,
								&mut frame.large_values,
								caller.base + caller.dst as usize,
								base + src as usize,
							)?;
						}
						pop_caller!(caller);
					} else {
						state.remaining_instructions = remaining;
						state.call_depth = call_depth;
						frame.instruction_index = pc;
						let value = (src != NO_REGISTER)
							.then(|| frame.registers[base + src as usize].to_value(&frame.large_values, src as usize))
							.transpose()?;
						return Ok(FrameOutcome::Complete(value));
					}
				}
				Instruction::BufferLoad { dst, access } => {
					let access = &function.buffer_accesses[access as usize];
					let (buffer, address) =
						buffer_address(&frame.registers[base..], &frame.large_values, descriptors, access)?;
					buffer.read_slot(
						address,
						&access.value_type,
						&mut frame.large_values,
						&mut frame.registers[base + dst as usize],
					)?;
				}
				Instruction::BufferStore { src, access } => {
					let access = &function.buffer_accesses[access as usize];
					let local_regs = &frame.registers[base..];
					let value = read_slot(local_regs, src as usize)?;
					let (buffer, address) = buffer_address(local_regs, &frame.large_values, descriptors, access)?;
					buffer.write_slot(address, &access.value_type, value, &frame.large_values)?;
				}
				Instruction::Cold(cold_index) => {
					state.remaining_instructions = remaining;
					state.call_depth = call_depth;
					// A collective in a called function suspends the lane like one in `main`, since the frame keeps the
					// call stack across the rendezvous.
					let progress = Self::execute_cold_instruction(
						&function.cold_instructions[cold_index as usize],
						frame,
						base,
						descriptors,
						state,
						collective_behavior,
					)?;
					remaining = state.remaining_instructions;
					call_depth = state.call_depth;
					match progress {
						ColdProgress::Advance => {}
						ColdProgress::JumpTo(target) => pc = target,
						ColdProgress::ReturnVoid => {
							if let Some(caller) = frame.call_stack.pop() {
								pop_caller!(caller);
							} else {
								frame.instruction_index = pc;
								return Ok(FrameOutcome::Complete(None));
							}
						}
						ColdProgress::Discard => {
							call_depth -= frame.call_stack.len();
							frame.call_stack.clear();
							state.call_depth = call_depth;
							frame.instruction_index = pc;
							return Ok(FrameOutcome::Complete(None));
						}
						// A lane can suspend inside a called function: it keeps that function and its register window, and
						// its callers wait on the call stack.
						ColdProgress::SuspendWorkgroupBarrier => {
							frame.function_index = function_index;
							frame.base = base;
							frame.instruction_index = pc;
							return Ok(FrameOutcome::WorkgroupBarrier(pc - 1));
						}
						ColdProgress::SuspendSubgroupCollective => {
							frame.function_index = function_index;
							frame.base = base;
							frame.instruction_index = pc - 1;
							return Ok(FrameOutcome::SubgroupCollective(pc - 1));
						}
						ColdProgress::SuspendScreenDerivative => {
							frame.function_index = function_index;
							frame.base = base;
							frame.instruction_index = pc - 1;
							return Ok(FrameOutcome::ScreenDerivative(pc - 1));
						}
					}
				}
			}
		}
	}

	/// Executes generic arithmetic (scalar/vector broadcasts, matrices, integers, f16).
	#[inline(never)]
	fn execute_generic_arithmetic(
		op: ArithmeticOperator,
		dst: usize,
		left: usize,
		right: usize,
		registers: &mut [SlotValue],
		large_values: &mut Vec<Value>,
	) -> Result<(), VmError> {
		// Fast path for float vector/scalar broadcasts, which are common in shaders.
		let fast = match (registers[left], registers[right]) {
			(SlotValue::Vec2F(v), SlotValue::F32(s)) => Some(SlotValue::Vec2F(apply_float_vec(op, v, [s; 2])?)),
			(SlotValue::Vec3F(v), SlotValue::F32(s)) => Some(SlotValue::Vec3F(apply_float_vec(op, v, [s; 3])?)),
			(SlotValue::Vec4F(v), SlotValue::F32(s)) => Some(SlotValue::Vec4F(apply_float_vec(op, v, [s; 4])?)),
			(SlotValue::F32(s), SlotValue::Vec2F(v)) => Some(SlotValue::Vec2F(apply_float_vec(op, [s; 2], v)?)),
			(SlotValue::F32(s), SlotValue::Vec3F(v)) => Some(SlotValue::Vec3F(apply_float_vec(op, [s; 3], v)?)),
			(SlotValue::F32(s), SlotValue::Vec4F(v)) => Some(SlotValue::Vec4F(apply_float_vec(op, [s; 4], v)?)),
			_ => None,
		};
		if let Some(value) = fast {
			registers[dst] = value;
			return Ok(());
		}
		eval_binary_value(registers, large_values, dst, left, right, |l, r| apply_arithmetic(op, l, r))
	}

	/// Executes unary scalar and vector operations, with inline fast paths for common conversions and `f32`/`bool` ops.
	#[inline]
	fn execute_unary_scalar(
		op: ScalarUnaryOperator,
		dst: usize,
		src: usize,
		registers: &mut [SlotValue],
		large_values: &mut Vec<Value>,
	) -> Result<(), VmError> {
		let fast = match (op, registers[src]) {
			(ScalarUnaryOperator::FromU32ToF32, SlotValue::U32(v)) => Some(SlotValue::F32(v as f32)),
			(ScalarUnaryOperator::FromI32ToF32, SlotValue::I32(v)) => Some(SlotValue::F32(v as f32)),
			(ScalarUnaryOperator::FromF32ToU32, SlotValue::F32(v)) => Some(SlotValue::U32(v as u32)),
			(ScalarUnaryOperator::FromI32ToU32, SlotValue::I32(v)) => Some(SlotValue::U32(v as u32)),
			(ScalarUnaryOperator::LogicalNot, SlotValue::Bool(v)) => Some(SlotValue::Bool(!v)),
			(ScalarUnaryOperator::Negate, SlotValue::F32(v)) => Some(SlotValue::F32(-v)),
			(ScalarUnaryOperator::Negate, SlotValue::I32(v)) => Some(SlotValue::I32(v.wrapping_neg())),
			(ScalarUnaryOperator::Abs, SlotValue::F32(v)) => Some(SlotValue::F32(v.abs())),
			(ScalarUnaryOperator::Sqrt, SlotValue::F32(v)) => Some(SlotValue::F32(v.sqrt())),
			(ScalarUnaryOperator::Floor, SlotValue::F32(v)) => Some(SlotValue::F32(v.floor())),
			(ScalarUnaryOperator::Ceil, SlotValue::F32(v)) => Some(SlotValue::F32(v.ceil())),
			(ScalarUnaryOperator::Fract, SlotValue::F32(v)) => Some(SlotValue::F32(v - v.floor())),
			_ => None,
		};
		if let Some(value) = fast {
			registers[dst] = value;
			return Ok(());
		}
		eval_unary_value(registers, large_values, dst, src, |v| apply_scalar_unary(op, v))
	}

	/// Executes binary scalar and vector operations (`min`, `max`, `pow`, `step`, `atan2`).
	#[inline]
	fn execute_binary_scalar(
		op: ScalarBinaryOperator,
		dst: usize,
		left: usize,
		right: usize,
		registers: &mut [SlotValue],
		large_values: &mut Vec<Value>,
	) -> Result<(), VmError> {
		let fast = match (op, registers[left], registers[right]) {
			(ScalarBinaryOperator::Min, SlotValue::F32(a), SlotValue::F32(b)) => Some(SlotValue::F32(a.min(b))),
			(ScalarBinaryOperator::Max, SlotValue::F32(a), SlotValue::F32(b)) => Some(SlotValue::F32(a.max(b))),
			(ScalarBinaryOperator::Min, SlotValue::U32(a), SlotValue::U32(b)) => Some(SlotValue::U32(a.min(b))),
			(ScalarBinaryOperator::Max, SlotValue::U32(a), SlotValue::U32(b)) => Some(SlotValue::U32(a.max(b))),
			(ScalarBinaryOperator::Min, SlotValue::I32(a), SlotValue::I32(b)) => Some(SlotValue::I32(a.min(b))),
			(ScalarBinaryOperator::Max, SlotValue::I32(a), SlotValue::I32(b)) => Some(SlotValue::I32(a.max(b))),
			_ => None,
		};
		if let Some(value) = fast {
			registers[dst] = value;
			return Ok(());
		}
		eval_binary_value(registers, large_values, dst, left, right, |l, r| apply_scalar_binary(op, l, r))
	}

	/// Executes one out-of-line [`ColdInstruction`]. Kept out of line so [`Self::execute_frame`] stays compact in I-cache.
	#[inline(never)]
	#[allow(clippy::too_many_lines)]
	fn execute_cold_instruction(
		instruction: &ColdInstruction,
		frame: &mut ExecutionFrame,
		base: usize,
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
		collective_behavior: CollectiveBehavior,
	) -> Result<ColdProgress, VmError> {
		let registers = &mut frame.registers[base..];
		let large_values = &mut frame.large_values;

		match instruction {
			ColdInstruction::LoadResourceIndexed {
				register,
				slot,
				index,
				count,
				value_type,
			} => {
				let index = read_slot(registers, *index)?.expect_u32(large_values, *index)? as usize;
				if index >= *count {
					return Err(VmError::DescriptorArrayIndexOutOfBounds {
						slot: *slot,
						index,
						count: *count,
					});
				}
				SlotValue::write_owned(
					&mut registers[*register],
					Value::Resource {
						slot: slot.offset(index as u32),
						value_type: value_type.clone(),
					},
					large_values,
				);
			}
			ColdInstruction::Construct {
				register,
				value_type,
				components,
			} => {
				frame.constructor_values.clear();
				for &component in components {
					frame
						.constructor_values
						.push(read_slot(registers, component)?.to_value(large_values, component)?);
				}
				if let (ValueType::Struct { .. }, SlotValue::Large(dst_idx)) = (value_type, registers[*register]) {
					let mut held = Some(std::mem::replace(&mut large_values[dst_idx as usize], Value::Bool(false)));
					let result = construct_into(&mut held, value_type, &mut frame.constructor_values);
					if let Some(v) = held {
						large_values[dst_idx as usize] = v;
					}
					result?;
				} else {
					let constructed = construct_value(value_type, &frame.constructor_values)?;
					SlotValue::write_owned(&mut registers[*register], constructed, large_values);
				}
			}
			ColdInstruction::Extract {
				register,
				source,
				selector,
				value_type,
			} => {
				let index = select_slot(registers, large_values, *selector)?;
				let extracted = match read_slot(registers, *source)? {
					SlotValue::Large(src_idx) => extract_value(&large_values[src_idx as usize], index, value_type)?,
					src => extract_value(&src.to_value(large_values, *source)?, index, value_type)?,
				};
				SlotValue::write_owned(&mut registers[*register], extracted, large_values);
			}
			ColdInstruction::Insert {
				register,
				source,
				selector,
				value,
			} => {
				let index = select_slot(registers, large_values, *selector)?;
				let member = read_slot(registers, *value)?.to_value(large_values, *value)?;
				SlotValue::copy_slot(registers, large_values, *register, *source)?;
				if let SlotValue::Large(dst_idx) = registers[*register] {
					insert_value(&mut large_values[dst_idx as usize], index, &member)?;
				} else {
					let mut aggregate = read_slot(registers, *register)?.to_value(large_values, *register)?;
					insert_value(&mut aggregate, index, &member)?;
					SlotValue::write_owned(&mut registers[*register], aggregate, large_values);
				}
			}
			ColdInstruction::CrossProduct { register, left, right } => {
				eval_binary_value(registers, large_values, *register, *left, *right, apply_cross_product)?;
			}
			ColdInstruction::Length { register, value } => {
				eval_unary_value(registers, large_values, *register, *value, apply_length)?;
			}
			ColdInstruction::Normalize { register, value } => {
				eval_unary_value(registers, large_values, *register, *value, apply_normalize)?;
			}
			ColdInstruction::Reflect {
				register,
				incident,
				normal,
			} => {
				eval_binary_value(registers, large_values, *register, *incident, *normal, apply_reflect)?;
			}
			ColdInstruction::FloatPredicate {
				register,
				predicate,
				value,
			} => {
				eval_unary_value(registers, large_values, *register, *value, |v| {
					apply_float_predicate(*predicate, v)
				})?;
			}
			ColdInstruction::RoundToVec2I { register, value } => {
				let v = read_slot(registers, *value)?.expect_vec2f(large_values, *value)?;
				registers[*register] = SlotValue::Vec2I(v.map(|component| component.round() as i32));
			}
			ColdInstruction::TernaryScalar {
				register,
				operator,
				first,
				second,
				third,
			} => {
				let a = read_slot(registers, *first)?.to_value(large_values, *first)?;
				let b = read_slot(registers, *second)?.to_value(large_values, *second)?;
				let c = read_slot(registers, *third)?.to_value(large_values, *third)?;
				SlotValue::write_owned(
					&mut registers[*register],
					apply_scalar_ternary(*operator, &a, &b, &c)?,
					large_values,
				);
			}
			ColdInstruction::LoadBuiltin { register, builtin } => {
				SlotValue::write_owned(&mut registers[*register], builtin.value(state)?, large_values);
			}
			ColdInstruction::SubgroupMask {
				register,
				operator,
				mask,
			} => {
				let mask = read_slot(registers, *mask)?.expect_vec4u(large_values, *mask)?;
				SlotValue::write_owned(&mut registers[*register], operator.apply(mask), large_values);
			}
			ColdInstruction::SubgroupBallotAndNot { register, mask, removed } => {
				let mask = read_slot(registers, *mask)?.expect_vec4u(large_values, *mask)?;
				let removed = read_slot(registers, *removed)?.expect_vec4u(large_values, *removed)?;
				registers[*register] = SlotValue::Vec4U(std::array::from_fn(|index| mask[index] & !removed[index]));
			}
			ColdInstruction::Workgroup(instruction) => {
				Self::execute_workgroup_instruction(instruction, registers, large_values, descriptors, state.config)?;
			}
			ColdInstruction::MeshOutput(instruction) => {
				Self::execute_mesh_output_instruction(instruction, registers, large_values, descriptors, state)?;
			}
			ColdInstruction::BufferAtomic {
				register,
				operation,
				access,
				value,
			} => {
				let operand = read_slot(registers, *value)?.to_value(large_values, *value)?;
				let (buffer, address) = buffer_address(registers, large_values, descriptors, access)?;
				let previous = buffer.read_value(address, &access.value_type)?;
				let replacement = apply_atomic_operation(*operation, &previous, &operand)?;
				buffer.write_value(address, &access.value_type, &replacement)?;
				SlotValue::write_owned(&mut registers[*register], previous, large_values);
			}
			ColdInstruction::BufferAtomicCompareExchange {
				register,
				access,
				expected,
				desired,
			} => {
				let expected_val = read_slot(registers, *expected)?.to_value(large_values, *expected)?;
				let desired_val = read_slot(registers, *desired)?.to_value(large_values, *desired)?;
				let (buffer, address) = buffer_address(registers, large_values, descriptors, access)?;
				let previous = buffer.read_value(address, &access.value_type)?;
				if previous == expected_val {
					buffer.write_value(address, &access.value_type, &desired_val)?;
				}
				SlotValue::write_owned(&mut registers[*register], previous, large_values);
			}
			ColdInstruction::Stage(instruction) => {
				Self::execute_stage_instruction(instruction, registers, large_values, descriptors)?;
			}
			ColdInstruction::Texture(instruction) => {
				Self::execute_texture_instruction(instruction, registers, large_values, descriptors)?;
			}
			ColdInstruction::Image(instruction) => {
				return Self::execute_image_instruction(instruction, registers, large_values, descriptors, state.config);
			}
			ColdInstruction::Switch {
				register,
				cases,
				default,
			} => {
				let value = read_slot(registers, *register)?.to_value(large_values, *register)?;
				let label = switch_label(&value)?;
				let target = cases
					.binary_search_by_key(&label, |&(case, _)| case)
					.map_or(*default, |case| cases[case].1);
				return Ok(ColdProgress::JumpTo(target));
			}
			ColdInstruction::Discard => {
				// Only fragment shaders discard, and a ray tracing invocation is never one.
				if state.trace.is_some() {
					return Err(VmError::DiscardInRayTracing);
				}
				state.discarded = true;
				return Ok(ColdProgress::Discard);
			}
			ColdInstruction::RayTracing(instruction) => {
				Self::execute_ray_tracing_instruction(instruction, registers, large_values, descriptors, state)?;
			}
			ColdInstruction::SubgroupBallot { register, predicate } => {
				return match collective_behavior {
					CollectiveBehavior::Ignore => {
						let predicate = read_slot(registers, *predicate)?.expect_bool(large_values, *predicate)?;
						registers[*register] = SlotValue::Vec4U([predicate as u32, 0, 0, 0]);
						Ok(ColdProgress::Advance)
					}
					CollectiveBehavior::Suspend => Ok(ColdProgress::SuspendSubgroupCollective),
					CollectiveBehavior::Reject => Err(VmError::UnsupportedStatement {
						message: "Subgroup collectives inside called functions cannot participate in workgroup rendezvous"
							.to_string(),
					}),
				};
			}
			ColdInstruction::SubgroupExclusiveCount { register, .. } => {
				return match collective_behavior {
					CollectiveBehavior::Ignore => {
						registers[*register] = SlotValue::U32(0);
						Ok(ColdProgress::Advance)
					}
					CollectiveBehavior::Suspend => Ok(ColdProgress::SuspendSubgroupCollective),
					CollectiveBehavior::Reject => Err(VmError::UnsupportedStatement {
						message: "Subgroup collectives inside called functions cannot participate in workgroup rendezvous"
							.to_string(),
					}),
				};
			}
			ColdInstruction::SubgroupBroadcast { .. } | ColdInstruction::SubgroupShuffleXor { .. } => {
				return match collective_behavior {
					CollectiveBehavior::Ignore => Err(VmError::UnsupportedStatement {
						message: "Subgroup broadcasts and shuffles require run_workgroup so the VM can supply peer lanes"
							.to_string(),
					}),
					CollectiveBehavior::Suspend => Ok(ColdProgress::SuspendSubgroupCollective),
					CollectiveBehavior::Reject => Err(VmError::UnsupportedStatement {
						message: "Subgroup collectives inside called functions cannot participate in workgroup rendezvous"
							.to_string(),
					}),
				};
			}
			ColdInstruction::ScreenDerivative { register, value, .. } => {
				return match collective_behavior {
					CollectiveBehavior::Suspend => Ok(ColdProgress::SuspendScreenDerivative),
					CollectiveBehavior::Ignore | CollectiveBehavior::Reject => {
						let input = read_slot(registers, *value)?.to_value(large_values, *value)?;
						let zero = map_float_value(&input, |_| 0.0)?;
						SlotValue::write_ref(&mut registers[*register], &zero, large_values);
						Ok(ColdProgress::Advance)
					}
				};
			}
			ColdInstruction::WorkgroupBarrier => {
				return match collective_behavior {
					CollectiveBehavior::Ignore => Ok(ColdProgress::Advance),
					CollectiveBehavior::Suspend => Ok(ColdProgress::SuspendWorkgroupBarrier),
					CollectiveBehavior::Reject => Err(VmError::UnsupportedStatement {
						message: "Workgroup barriers inside called functions cannot participate in workgroup rendezvous".to_string(),
					}),
				};
			}
		}
		Ok(ColdProgress::Advance)
	}

	/// Executes task-payload and workgroup-storage instructions.
	fn execute_workgroup_instruction(
		instruction: &WorkgroupInstruction,
		registers: &mut [SlotValue],
		large_values: &mut Vec<Value>,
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
				let index = read_slot_array_index(registers, large_values, *index, *count)?;
				let value = descriptors.task_payload_value(name, index)?;
				if !value.matches_type(value_type) {
					return Err(VmError::mismatch(value_type.name(), value.value_type().name()));
				}
				SlotValue::write_owned(&mut registers[*register], value, large_values);
			}
			WorkgroupInstruction::StoreTaskPayload {
				name,
				index,
				count,
				value,
			} => {
				let index = read_slot(registers, *index)?.expect_u32(large_values, *index)? as usize;
				let value = read_slot(registers, *value)?.to_value(large_values, *value)?;
				descriptors.task_outputs_mut()?.write_payload(name, index, *count, value)?;
			}
			WorkgroupInstruction::LoadWorkgroup {
				register,
				name,
				index,
				count,
			} => {
				let index = optional_slot_index(registers, large_values, *index)?;
				let value = descriptors.workgroup_state.load(name, index, *count)?;
				SlotValue::write_owned(&mut registers[*register], value, large_values);
			}
			WorkgroupInstruction::StoreWorkgroup {
				name,
				index,
				count,
				value,
			} => {
				let index = optional_slot_index(registers, large_values, *index)?;
				let value = read_slot(registers, *value)?.to_value(large_values, *value)?;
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
				let index = optional_slot_index(registers, large_values, *index)?;
				let value = read_slot(registers, *value)?.to_value(large_values, *value)?;
				let previous = descriptors
					.workgroup_state
					.atomic_apply(name, index, *count, *operation, &value)?;
				SlotValue::write_owned(&mut registers[*register], previous, large_values);
			}
			WorkgroupInstruction::AtomicCompareExchangeWorkgroup {
				register,
				name,
				index,
				count,
				expected,
				desired,
			} => {
				let index = optional_slot_index(registers, large_values, *index)?;
				let expected = read_slot(registers, *expected)?.to_value(large_values, *expected)?;
				let desired = read_slot(registers, *desired)?.to_value(large_values, *desired)?;
				let previous = descriptors
					.workgroup_state
					.atomic_compare_exchange(name, index, *count, &expected, &desired)?;
				SlotValue::write_owned(&mut registers[*register], previous, large_values);
			}
			WorkgroupInstruction::SetTaskMeshOutputCount { count } => {
				let count = read_slot(registers, *count)?.expect_u32(large_values, *count)?;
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
		registers: &mut [SlotValue],
		large_values: &mut Vec<Value>,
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
				SlotValue::write_ref(&mut registers[*register], value, large_values);
			}
			StageInstruction::StoreOutput {
				output,
				index,
				count,
				value,
			} => {
				let index = optional_slot_index(registers, large_values, *index)?;
				let value = read_slot(registers, *value)?.to_value(large_values, *value)?;
				descriptors.store_stage_output(*output, index, *count, &value)?;
			}
		}
		Ok(())
	}

	/// Executes mesh-output instructions against the bound output capture.
	fn execute_mesh_output_instruction(
		instruction: &MeshOutputInstruction,
		registers: &[SlotValue],
		large_values: &[Value],
		descriptors: &mut DescriptorBindings<'_>,
		state: &ExecutionState<'_>,
	) -> Result<(), VmError> {
		let u32_reg = |reg| read_slot(registers, reg)?.expect_u32(large_values, reg);
		match *instruction {
			MeshOutputInstruction::Counts {
				vertex_count,
				primitive_count,
			} => descriptors.mesh_outputs_mut()?.set_counts(
				u32_reg(vertex_count)?,
				u32_reg(primitive_count)?,
				state.config.max_mesh_vertex_count,
				state.config.max_mesh_primitive_count,
				state.lane.thread_idx == 0,
			),
			MeshOutputInstruction::VertexPosition { index, position } => {
				let position = read_slot(registers, position)?.expect_vec4f(large_values, position)?;
				descriptors.mesh_outputs_mut()?.write_vertex_position(u32_reg(index)? as usize, position)
			}
			MeshOutputInstruction::Triangle { index, triangle } => {
				let triangle = read_slot(registers, triangle)?.expect_vec3u(large_values, triangle)?;
				descriptors.mesh_outputs_mut()?.write_triangle(u32_reg(index)? as usize, triangle)
			}
			MeshOutputInstruction::PrimitiveRenderTargetArrayIndex { index, array_index } => {
				descriptors
					.mesh_outputs_mut()?
					.write_render_target_array_index(u32_reg(index)? as usize, u32_reg(array_index)?)
			}
		}
	}

	/// Executes texture fetch, sample, and size instructions.
	fn execute_texture_instruction(
		instruction: &TextureInstruction,
		registers: &mut [SlotValue],
		large_values: &mut Vec<Value>,
		descriptors: &mut DescriptorBindings<'_>,
	) -> Result<(), VmError> {
		let (register, value) = match *instruction {
			TextureInstruction::FetchTexture {
				register,
				slot,
				coord,
				layer,
				unsigned,
			} => {
				let coord = read_slot(registers, coord)?.expect_vec2u(large_values, coord)?;
				let layer = optional_slot_index(registers, large_values, layer)? as u32;
				let texture = descriptors.texture_mut(resolve_slot_resource(slot, registers, large_values)?)?;
				(
					register,
					if unsigned { texture.fetch_unsigned(coord)? } else { texture.fetch_layer(coord, layer)? },
				)
			}
			TextureInstruction::GatherTexture {
				register,
				slot,
				uv,
				layer,
				unsigned,
			} => {
				let uv = read_slot(registers, uv)?.expect_vec2f(large_values, uv)?;
				let layer = optional_slot_index(registers, large_values, layer)? as u32;
				let texture = descriptors.texture_mut(resolve_slot_resource(slot, registers, large_values)?)?;
				(
					register,
					if unsigned { texture.gather_unsigned(uv)? } else { texture.gather(uv, layer)? },
				)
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
				let uv = read_slot(registers, uv)?.expect_vec2f(large_values, uv)?;
				let lod = lod.map(|r| read_slot(registers, r)?.expect_f32(large_values, r)).transpose()?.unwrap_or(0.0);
				let layer = optional_slot_index(registers, large_values, layer)? as u32;
				let (texture, sampler) = descriptors.texture_and_sampler_mut(resolve_slot_resource(slot, registers, large_values)?)?;
				let sampler = fixed.unwrap_or(sampler);
				(
					register,
					if unsigned { texture.sample_unsigned(uv, lod, sampler)? } else { texture.sample(uv, layer, lod, sampler)? },
				)
			}
			TextureInstruction::SampleTexture3D {
				register,
				slot,
				uvw,
				unsigned,
			} => {
				let uvw = read_slot(registers, uvw)?.expect_vec3f(large_values, uvw)?;
				let texture = descriptors.texture_mut(resolve_slot_resource(slot, registers, large_values)?)?;
				(
					register,
					if unsigned { texture.sample_3d_unsigned(uvw)? } else { texture.sample_3d(uvw)? },
				)
			}
			TextureInstruction::TextureSize { register, slot } => {
				let texture = descriptors.texture_mut(resolve_slot_resource(slot, registers, large_values)?)?;
				registers[register] = SlotValue::Vec2U([texture.width, texture.height]);
				return Ok(());
			}
		};
		SlotValue::write_owned(&mut registers[register], value, large_values);
		Ok(())
	}

	/// Executes image reads, writes, atomics, and guard termination.
	fn execute_image_instruction(
		instruction: &ImageInstruction,
		registers: &mut [SlotValue],
		large_values: &[Value],
		descriptors: &mut DescriptorBindings<'_>,
		config: &ExecutionConfig,
	) -> Result<ColdProgress, VmError> {
		let coord_reg = |registers: &[SlotValue], r| read_slot(registers, r)?.expect_vec2u(large_values, r);
		match *instruction {
			ImageInstruction::ImageSize { register, slot } => {
				let image = descriptors.image_mut(resolve_slot_resource(slot, registers, large_values)?)?;
				registers[register] = SlotValue::Vec2U([image.width, image.height]);
			}
			ImageInstruction::LoadImage { register, slot, coord } => {
				let coord = coord_reg(registers, coord)?;
				let image = descriptors.image_mut(resolve_slot_resource(slot, registers, large_values)?)?;
				registers[register] = SlotValue::Vec4F(image.fetch(coord)?);
			}
			ImageInstruction::LoadImageU32 { register, slot, coord } => {
				let coord = coord_reg(registers, coord)?;
				let image = descriptors.image_mut(resolve_slot_resource(slot, registers, large_values)?)?;
				registers[register] = SlotValue::U32(image.fetch_u32(coord)?);
			}
			ImageInstruction::GuardImageBounds { slot, coord } => {
				let coord = coord_reg(registers, coord)?;
				if !descriptors.image_mut(resolve_slot_resource(slot, registers, large_values)?)?.contains_2d(coord) {
					return Ok(ColdProgress::ReturnVoid);
				}
			}
			ImageInstruction::ImageAtomic {
				operation,
				register,
				slot,
				coord,
				value,
			} => {
				let coord = coord_reg(registers, coord)?;
				let value = read_slot(registers, value)?.expect_u32(large_values, value)?;
				let image = descriptors.image_mut(resolve_slot_resource(slot, registers, large_values)?)?;
				registers[register] = SlotValue::U32(image.atomic(operation, coord, value)?);
			}
			ImageInstruction::WriteImage { slot, coord, value } => {
				let coord = coord_reg(registers, coord)?;
				let value = read_slot(registers, value)?.expect_vec4f(large_values, value)?;
				descriptors.image_mut(resolve_slot_resource(slot, registers, large_values)?)?.write(coord, value)?;
			}
			ImageInstruction::WriteImageU32 { slot, coord, value } => {
				let coord = coord_reg(registers, coord)?;
				let value = read_slot(registers, value)?.expect_u32(large_values, value)?;
				descriptors.image_mut(resolve_slot_resource(slot, registers, large_values)?)?.write_u32(coord, value)?;
			}
			ImageInstruction::WriteTileOutput { slot, coord, value } => {
				let coord = coord_reg(registers, coord)?;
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
					return Ok(ColdProgress::Advance);
				}
				let value = read_slot(registers, value)?.expect_vec4f(large_values, value)?;
				descriptors.image_mut(slot)?.write(coord, value)?;
			}
		}
		Ok(ColdProgress::Advance)
	}

	/// Executes ray queries and `invoke` calls.
	fn execute_ray_tracing_instruction(
		instruction: &RayTracingInstruction,
		registers: &mut [SlotValue],
		large_values: &mut Vec<Value>,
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
				let ray = read_ray_slot(registers, large_values, ray)?;
				let hit = descriptors.acceleration_structure(*slot)?.intersect(&ray);
				SlotValue::write_owned(&mut registers[*register], hit.to_value(hit_type), large_values);
			}
			RayTracingInstruction::TraceOcclusion { register, slot, ray } => {
				let ray = read_ray_slot(registers, large_values, ray)?;
				let occluded = descriptors.acceleration_structure(*slot)?.occludes(&ray);
				registers[*register] = SlotValue::Bool(occluded);
			}
			RayTracingInstruction::Invoke {
				register, hit, payload, ..
			} => {
				let payload = Self::invoke(*hit, *payload, registers, large_values, descriptors, state)?;
				SlotValue::write_owned(&mut registers[*register], payload, large_values);
			}
		}
		Ok(())
	}

	/// Runs the closest hit that the trace's shader binding table names for a hit's record, with the payload in the
	/// `payload` register, and returns the payload it returns. A miss runs nothing and returns the payload unchanged.
	fn invoke(
		hit: usize,
		payload: usize,
		registers: &[SlotValue],
		large_values: &[Value],
		descriptors: &mut DescriptorBindings<'_>,
		state: &mut ExecutionState<'_>,
	) -> Result<Value, VmError> {
		// Closest hits share the state of the invocation that runs them, so a set hit marks a closest hit.
		let Some(trace) = state.trace.filter(|_| state.hit.is_none()) else {
			return Err(VmError::InvokeOutsideRayGeneration);
		};
		let hit_value = read_slot(registers, hit)?.to_value(large_values, hit)?;
		let hit = RayHit::from_value(&hit_value)?;
		let payload_value = read_slot(registers, payload)?.to_value(large_values, payload)?;
		if hit.is_miss() {
			return Ok(payload_value);
		}
		let hit_group = trace.records.get(hit.record as usize).ok_or(VmError::RecordOutOfRange {
			record: hit.record,
			count: trace.records.len(),
		})?;
		// `RayTracingPipeline::trace_rays` checked that every record names one of its hit groups.
		let closest_hit = &trace.hit_groups[*hit_group as usize];
		state.hit = Some(hit);
		let returned = closest_hit.execute_closest_hit(&payload_value, descriptors, state);
		state.hit = None;
		// Compilation makes a closest hit's main return its payload on every path, and ray tracing invocations can't
		// discard, so the closest hit always returns a value.
		Ok(returned?.expect("A closest hit's main returns its payload"))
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
fn read_ray_slot(registers: &[SlotValue], large_values: &[Value], operands: &RayOperands) -> Result<Ray, VmError> {
	Ray::new(
		read_slot(registers, operands.mask)?.expect_u32(large_values, operands.mask)?,
		read_slot(registers, operands.origin)?.expect_vec3f(large_values, operands.origin)?,
		read_slot(registers, operands.direction)?.expect_vec3f(large_values, operands.direction)?,
		read_slot(registers, operands.t_min)?.expect_f32(large_values, operands.t_min)?,
		read_slot(registers, operands.t_max)?.expect_f32(large_values, operands.t_max)?,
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
