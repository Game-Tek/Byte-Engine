//! Compiled program metadata and bounded invocation configuration.

use rustc_hash::FxHashMap;

use super::super::*;

/// The `SpecializationValues` struct supplies host-selected values for BESL specialization declarations.
#[derive(Clone, Debug, Default)]
pub struct SpecializationValues {
	values: FxHashMap<String, Value>,
}

impl SpecializationValues {
	/// Creates an empty specialization map for programs that use only defaults or no specializations.
	pub fn new() -> Self {
		Self::default()
	}

	/// Supplies one named specialization value before compiling an executable program.
	pub fn set(&mut self, name: impl Into<String>, value: Value) -> Option<Value> {
		self.values.insert(name.into(), value)
	}

	/// Returns a previously supplied specialization value by declaration name.
	pub fn get(&self, name: &str) -> Option<&Value> {
		self.values.get(name)
	}
}

/// The `ExecutionConfig` struct bounds a VM run and describes what every lane of its workgroup shares.
///
/// Start from [`ExecutionConfig::default`] and set the fields a test cares about. Pass it with the [`Lane`] of each
/// invocation to [`ExecutableProgram::run_lane`] or [`ExecutableProgram::run_workgroup`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionConfig {
	/// Instructions each lane's call tree may run, so a runaway shader fails instead of hanging.
	pub instruction_limit: usize,
	/// Nested BESL function calls each lane may make.
	pub call_depth_limit: usize,
	/// Vertices a mesh invocation may request.
	pub max_mesh_vertex_count: u32,
	/// Primitives a mesh invocation may request.
	pub max_mesh_primitive_count: u32,
	/// Mesh workgroups a task invocation may request.
	pub max_task_mesh_output_count: u32,
	/// Lanes that take part in one subgroup collective, from 1 to 128.
	pub subgroup_size: u32,
	/// The tile the lanes run in, when they run a tile stage.
	///
	/// `output_extent()` reads its outputs' extent, and a `write` to an output fails outside it.
	pub tile: Option<TileInvocation>,
}

/// The `TileInvocation` struct places a tile-stage workgroup in its tile, so the VM can check that its lanes write
/// their outputs only inside that tile, as a Metal tile function must.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileInvocation {
	/// Pixels along each edge of a tile.
	pub size: u32,
	/// The tile's position in the grid of tiles.
	pub position: [u32; 2],
	/// The size of the stage's outputs. Writes past it are dropped.
	pub extent: [u32; 2],
}

impl Default for ExecutionConfig {
	fn default() -> Self {
		Self {
			instruction_limit: 1_000_000,
			call_depth_limit: 64,
			max_mesh_vertex_count: 256,
			max_mesh_primitive_count: 256,
			max_task_mesh_output_count: 256,
			subgroup_size: 32,
			tile: None,
		}
	}
}

/// The `Lane` struct gives one invocation the coordinates its shader reads, such as `thread_id()`.
///
/// Start from [`Lane::default`], the first invocation of a dispatch, and set the coordinates the shader reads. Pass
/// one to [`ExecutableProgram::run_lane`], or one per invocation to [`ExecutableProgram::run_workgroup`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lane {
	/// The invocation's two-dimensional coordinate in the dispatched grid, which `thread_id()` reads.
	pub thread_id: [u32; 2],
	/// The invocation's third grid coordinate, such as the cube face it fills, which `thread_layer()` reads.
	pub thread_layer: u32,
	/// The invocation's index in its workgroup, which `thread_idx()` reads. It also places the lane in its subgroup.
	pub thread_idx: u32,
	/// A task invocation's scalar position in the dispatched grid, which `thread_position()` reads.
	pub thread_position: u32,
	/// The position of a mesh invocation's workgroup, which `threadgroup_position()` reads.
	pub threadgroup_position: u32,
}

/// The `ExecutionState` struct shares invocation limits and coordinates across nested VM calls.
pub(in super::super) struct ExecutionState<'a> {
	pub(in super::super) config: &'a ExecutionConfig,
	pub(in super::super) lane: Lane,
	pub(in super::super) remaining_instructions: usize,
	pub(in super::super) call_depth: usize,
	/// The trace that a ray generation invocation belongs to. The closest hits it invokes share it.
	pub(in super::super) trace: Option<TraceContext<'a>>,
	/// The hit that the running closest hit shades, while an `invoke` call runs one.
	pub(in super::super) hit: Option<RayHit>,
}

impl<'a> ExecutionState<'a> {
	pub(in super::super) fn new(config: &'a ExecutionConfig, lane: Lane) -> Self {
		Self {
			config,
			lane,
			remaining_instructions: config.instruction_limit,
			call_depth: 0,
			trace: None,
			hit: None,
		}
	}

	pub(in super::super) fn enter_call(&mut self) -> Result<(), VmError> {
		if self.call_depth >= self.config.call_depth_limit {
			return Err(VmError::CallDepthLimitExceeded {
				limit: self.config.call_depth_limit,
			});
		}
		self.call_depth += 1;
		Ok(())
	}

	pub(in super::super) fn leave_call(&mut self) {
		self.call_depth -= 1;
	}
}

/// The `ExecutableProgram` struct provides a reusable host-side execution form for one lexed BESL program.
pub struct ExecutableProgram {
	pub(in super::super) descriptor_layouts: FxHashMap<ResourceSlot, DescriptorLayout>,
	/// The slot of every descriptor the program places in a set, by the name the program gives it.
	pub(in super::super) descriptor_slots: FxHashMap<String, ResourceSlot>,
	pub(in super::super) functions: Vec<ExecutableFunction>,
	pub(in super::super) main_function: usize,
	/// The payload of a closest hit, whose `main` takes and returns it. `None` for every other program.
	pub(in super::super) closest_hit_payload: Option<ValueType>,
	/// The payload that the program's `invoke` calls pass, if it calls `invoke`.
	pub(in super::super) invoke_payload: Option<ValueType>,
	/// Whether `main` returns `| ()`, which only a fragment shader may, so a ray tracing pipeline rejects it.
	pub(in super::super) main_bails: bool,
	/// Names of workgroup-shared variables indexed by dense compile-time slot, used for error messages.
	pub(in super::super) workgroup_names: Vec<String>,
}

impl std::fmt::Debug for ExecutableProgram {
	/// Summarizes the program, so `Result::expect_err` can report one that compiled when a test expected it not to.
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("ExecutableProgram")
			.field("functions", &self.functions.len())
			.field("descriptor_slots", &self.descriptor_slots)
			.finish_non_exhaustive()
	}
}

/// The `ExecutableFunction` struct isolates one compiled BESL call target for bounded VM execution.
pub(in super::super) struct ExecutableFunction {
	pub(in super::super) instructions: Vec<Instruction>,
	pub(in super::super) literals: Vec<Value>,
	pub(in super::super) call_args: Vec<u32>,
	pub(in super::super) buffer_accesses: Vec<BufferAccess>,
	pub(in super::super) cold_instructions: Vec<ColdInstruction>,
	pub(in super::super) register_count: usize,
	pub(in super::super) return_type: Option<ValueType>,
}

/// The `CallReturn` struct records one suspended caller frame on an [`ExecutionFrame`]'s iterative call stack.
#[derive(Clone, Copy)]
pub(in super::super) struct CallReturn {
	pub(in super::super) function_index: usize,
	pub(in super::super) return_pc: usize,
	pub(in super::super) base: usize,
	pub(in super::super) dst: u32,
}

/// The `ExecutionFrame` struct retains reusable flat register storage and call-stack state for one VM invocation.
#[derive(Default)]
pub(in super::super) struct ExecutionFrame {
	/// The function that runs, which is a callee of `main` while `call_stack` holds callers.
	pub(in super::super) function_index: usize,
	/// Where the running function's registers start in `registers`. A lane that suspends inside a called function
	/// resumes in that function's window.
	pub(in super::super) base: usize,
	pub(in super::super) registers: Vec<SlotValue>,
	pub(in super::super) large_values: Vec<Value>,
	pub(in super::super) constructor_values: Vec<Value>,
	pub(in super::super) call_stack: Vec<CallReturn>,
	pub(in super::super) instruction_index: usize,
}

impl ExecutionFrame {
	/// Prepares retained register storage for `function` at base 0 without shrinking or reallocating after its first use.
	#[inline]
	pub(in super::super) fn reset_entry(&mut self, function_index: usize, function: &ExecutableFunction) {
		self.function_index = function_index;
		self.base = 0;
		self.instruction_index = 0;
		self.call_stack.clear();
		if self.large_values.len() > self.registers.len().max(16) * 2 {
			self.large_values.clear();
		}
		if self.registers.len() < function.register_count {
			self.registers.resize(function.register_count, SlotValue::Uninit);
		}
		self.registers[..function.register_count].fill(SlotValue::Uninit);
	}

	/// Prepares retained register storage for `function` with one host-supplied argument value (used by ray-tracing `invoke`).
	pub(in super::super) fn reset_with_value(
		&mut self,
		function_index: usize,
		function: &ExecutableFunction,
		argument: &Value,
	) {
		self.reset_entry(function_index, function);
		SlotValue::write_ref(&mut self.registers[0], argument, &mut self.large_values);
	}
}

impl ExecutableProgram {
	/// Compiles a lexed BESL program into a runnable VM program.
	#[allow(clippy::mutable_key_type)]
	pub fn compile(program: &Program) -> Result<Self, VmError> {
		Self::compile_with_specializations(program, &SpecializationValues::new())
	}

	/// Compiles a lexed BESL program using host-provided specialization values.
	#[allow(clippy::mutable_key_type)]
	pub fn compile_with_specializations(program: &Program, specializations: &SpecializationValues) -> Result<Self, VmError> {
		compiler::compile(program, specializations)
	}

	/// Creates the empty bindings a run of this program reads its resources from.
	///
	/// Next, bind each resource by the name the shader gives its descriptor, with the `bind_*` methods of
	/// [`DescriptorBindings`], and pass the bindings to [`Self::run_main`].
	pub fn bindings(&self) -> DescriptorBindings<'_> {
		DescriptorBindings::new(&self.descriptor_slots)
	}

	/// Returns the slot of `descriptor`, or `None` when the program declares no descriptor of that name in its sets.
	/// For an array, a name alone is the slot of its first element.
	pub fn slot<'d>(&self, descriptor: impl Into<Descriptor<'d>>) -> Option<ResourceSlot> {
		descriptor.into().slot(&self.descriptor_slots).ok()
	}

	/// Allocates the zeroed buffer that the shader reads at `descriptor`, with every element of a fixed-size array.
	///
	/// Next, fill it with [`Buffer::write`] and bind it with [`DescriptorBindings::bind_buffer`].
	///
	/// # Panics
	///
	/// Panics when the program reads no buffer at `descriptor`.
	pub fn buffer<'d>(&self, descriptor: impl Into<Descriptor<'d>>) -> Buffer {
		Buffer::new(self.expect_buffer_layout(descriptor.into()).clone())
	}

	/// Allocates `element_count` zeroed elements of the runtime array the shader reads at `descriptor`, such as
	/// `instances: Instance[]`.
	///
	/// # Panics
	///
	/// Panics when the program reads no buffer at `descriptor`, or when the elements don't fit in memory.
	pub fn array_buffer<'d>(&self, descriptor: impl Into<Descriptor<'d>>, element_count: usize) -> Buffer {
		let descriptor = descriptor.into();
		Buffer::new_array(self.expect_buffer_layout(descriptor).clone(), element_count).unwrap_or_else(|error| {
			panic!(
				"Failed to allocate {element_count} elements for the buffer at {descriptor:?}: {error} Use an element count the test needs."
			)
		})
	}

	/// Allocates the zeroed push constant block the program reads.
	///
	/// Next, bind it with [`DescriptorBindings::bind_push_constant`].
	///
	/// # Panics
	///
	/// Panics when the program reads no push constant.
	pub fn push_constant_buffer(&self) -> Buffer {
		Buffer::new(
			self.push_constant_layout()
				.expect(
					"The program has no push constant layout. The most likely cause is a shader that declares no push constant or never reads it. Bind a push constant only for a shader that reads one.",
				)
				.clone(),
		)
	}

	fn expect_buffer_layout(&self, descriptor: Descriptor<'_>) -> &BufferLayout {
		self.buffer_layout(descriptor).unwrap_or_else(|| {
			panic!(
				"The program has no buffer layout at {descriptor:?}. The most likely cause is a misspelled name, another kind of descriptor, or a buffer the shader never reads. Use the name of a buffer the shader reads."
			)
		})
	}

	/// Returns the layout of the buffer the shader reads at `descriptor`, or `None` when the program reads no buffer
	/// there. Stage inputs and outputs are values of [`DescriptorBindings`], not buffers.
	pub fn buffer_layout<'d>(&self, descriptor: impl Into<Descriptor<'d>>) -> Option<&BufferLayout> {
		let slot = self.slot(descriptor)?;
		match self.descriptor_layouts.get(&slot) {
			Some(DescriptorLayout::Buffer(layout)) => Some(layout),
			_ => None,
		}
	}

	pub fn push_constant_layout(&self) -> Option<&BufferLayout> {
		self.descriptor_layouts.values().find_map(|layout| match layout {
			DescriptorLayout::PushConstant(layout) => Some(layout),
			_ => None,
		})
	}
}

impl ExecutableProgram {
	/// Fails unless this program can start a ray tracing pipeline: a closest-hit shader can't.
	pub(in super::super) fn check_ray_generation(&self) -> Result<(), VmError> {
		if self.closest_hit_payload.is_some() {
			return Err(VmError::NotARayGenerationShader);
		}
		if self.main_bails {
			return Err(VmError::BailingRayTracingMain { hit_group: None });
		}
		Ok(())
	}

	/// Fails unless this program can be hit group `hit_group`'s closest hit under `ray_generation`: a closest-hit
	/// shader that traces no rays and, when `ray_generation` invokes hits, receives the payload it passes.
	pub(in super::super) fn check_closest_hit(&self, hit_group: usize, ray_generation: &ExecutableProgram) -> Result<(), VmError> {
		let Some(payload) = &self.closest_hit_payload else {
			return Err(VmError::NotAClosestHitShader { hit_group });
		};
		if self.main_bails {
			return Err(VmError::BailingRayTracingMain {
				hit_group: Some(hit_group),
			});
		}
		let traces_rays = self
			.functions
			.iter()
			.flat_map(|function| &function.cold_instructions)
			.any(|instruction| matches!(instruction, ColdInstruction::RayTracing(_)));
		if traces_rays {
			return Err(VmError::RayTracingInClosestHit { hit_group });
		}
		if let Some(expected) = &ray_generation.invoke_payload
			&& expected != payload
		{
			return Err(VmError::PayloadMismatch {
				hit_group,
				expected: expected.name().to_string(),
				found: payload.name().to_string(),
			});
		}
		Ok(())
	}

	/// Adds the slot of every descriptor this program declares to `slots`, or fails when a name already sits at another
	/// slot, because the programs of one pipeline read one set of bound resources.
	pub(in super::super) fn place_descriptors_in(&self, slots: &mut FxHashMap<String, ResourceSlot>) -> Result<(), VmError> {
		for (name, slot) in &self.descriptor_slots {
			match slots.get(name) {
				Some(placed) if placed != slot => return Err(VmError::ConflictingDescriptorSlots { name: name.clone() }),
				Some(_) => {}
				None => {
					slots.insert(name.clone(), *slot);
				}
			}
		}
		Ok(())
	}
}
