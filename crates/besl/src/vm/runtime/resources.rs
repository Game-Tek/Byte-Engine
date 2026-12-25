//! Invocation-scoped descriptor bindings and shared shader-stage capture state.

use rustc_hash::FxHashMap;

use super::super::*;

enum DescriptorBinding<'a> {
	Buffer(&'a mut Buffer),
	Texture { texture: &'a mut Texture, sampler: Sampler },
	Image(&'a mut Texture),
	AccelerationStructure(&'a AccelerationStructure),
}

impl DescriptorBinding<'_> {
	const fn kind(&self) -> &'static str {
		match self {
			Self::Buffer(_) => "buffer",
			Self::Texture { .. } => "texture",
			Self::Image(_) => "image",
			Self::AccelerationStructure(_) => "acceleration structure",
		}
	}

	fn type_mismatch(&self, slot: ResourceSlot, expected: &'static str) -> VmError {
		VmError::DescriptorTypeMismatch {
			slot,
			expected,
			found: self.kind(),
		}
	}
}

/// The `Descriptor` enum says which descriptor a resource is bound at, so a test names it as the shader does.
///
/// A name converts, and so does a name with an index for one element of a descriptor array: `"views"` and
/// `("textures", 2)`. A [`ResourceSlot`] converts too, for a slot the host already looked up. Pass one to the `bind_*`
/// methods of [`DescriptorBindings`] or to [`ExecutableProgram::buffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Descriptor<'a> {
	/// The descriptor at this slot.
	Slot(ResourceSlot),
	/// The descriptor the program declares under this name, or the first element of a descriptor array. When layers
	/// in several sets declare the name, it means the one in the last of those sets.
	Name(&'a str),
	/// Element `1` of the descriptor array the program declares under name `0`.
	Element(&'a str, u32),
}

impl<'a> Descriptor<'a> {
	/// Returns the descriptor's slot among `slots`, the slots of the descriptors a program declares by name, or the
	/// name `slots` doesn't hold.
	pub(in super::super) fn slot(self, slots: &FxHashMap<String, ResourceSlot>) -> Result<ResourceSlot, &'a str> {
		let named = |name| slots.get(name).copied().ok_or(name);
		match self {
			Descriptor::Slot(slot) => Ok(slot),
			Descriptor::Name(name) => named(name),
			Descriptor::Element(name, index) => Ok(named(name)?.offset(index)),
		}
	}
}

impl From<ResourceSlot> for Descriptor<'_> {
	fn from(slot: ResourceSlot) -> Self {
		Descriptor::Slot(slot)
	}
}

impl<'a> From<&'a str> for Descriptor<'a> {
	fn from(name: &'a str) -> Self {
		Descriptor::Name(name)
	}
}

impl<'a> From<(&'a str, u32)> for Descriptor<'a> {
	fn from((name, index): (&'a str, u32)) -> Self {
		Descriptor::Element(name, index)
	}
}

/// The `MeshOutputs` struct captures mesh-stage rasterization outputs for VM assertions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshOutputs {
	vertex_count: u32,
	primitive_count: u32,
	vertex_positions: Vec<[f32; 4]>,
	triangles: Vec<[u32; 3]>,
	render_target_array_indices: Vec<u32>,
}

/// Writes `value` into the declared output slot `index` of `kind`, or fails when the shader declared fewer of them.
fn write_slot<T>(slots: &mut [T], kind: &'static str, index: usize, value: T) -> Result<(), VmError> {
	let count = slots.len();
	let destination = slots.get_mut(index).ok_or(VmError::MeshOutputIndexOutOfBounds { kind, index, count })?;
	*destination = value;
	Ok(())
}

impl MeshOutputs {
	/// Creates an empty capture that can be bound before a mesh shader invocation.
	pub fn new() -> Self {
		Self::default()
	}

	/// Returns the vertex count declared by the most recent mesh invocation.
	pub const fn vertex_count(&self) -> u32 {
		self.vertex_count
	}

	/// Returns the primitive count declared by the most recent mesh invocation.
	pub const fn primitive_count(&self) -> u32 {
		self.primitive_count
	}

	/// Returns one captured mesh vertex position when the shader wrote that declared slot.
	pub fn vertex_position(&self, index: usize) -> Option<[f32; 4]> {
		self.vertex_positions.get(index).copied()
	}

	/// Returns one captured mesh triangle when the shader wrote that declared slot.
	pub fn triangle(&self, index: usize) -> Option<[u32; 3]> {
		self.triangles.get(index).copied()
	}

	/// Returns the render-target array layer selected for one declared primitive.
	pub fn render_target_array_index(&self, index: usize) -> Option<u32> {
		self.render_target_array_indices.get(index).copied()
	}

	/// Writes the position of the declared vertex `index`, or fails when the shader declared fewer vertices.
	pub(in super::super) fn write_vertex_position(&mut self, index: usize, position: [f32; 4]) -> Result<(), VmError> {
		write_slot(&mut self.vertex_positions, "vertex", index, position)
	}

	/// Writes the triangle of the declared primitive `index`, or fails when the shader declared fewer primitives.
	pub(in super::super) fn write_triangle(&mut self, index: usize, triangle: [u32; 3]) -> Result<(), VmError> {
		write_slot(&mut self.triangles, "primitive", index, triangle)
	}

	/// Writes the render-target array layer of the declared primitive `index`, or fails when the shader declared fewer
	/// primitives.
	pub(in super::super) fn write_render_target_array_index(&mut self, index: usize, array_index: u32) -> Result<(), VmError> {
		write_slot(&mut self.render_target_array_indices, "primitive", index, array_index)
	}

	/// Prepares mesh output ranges after validating shader-controlled counts.
	pub(in super::super) fn set_counts(
		&mut self,
		vertex_count: u32,
		primitive_count: u32,
		max_vertex_count: u32,
		max_primitive_count: u32,
		clear: bool,
	) -> Result<(), VmError> {
		if vertex_count > max_vertex_count {
			return Err(VmError::MeshOutputCountLimitExceeded {
				kind: "vertex",
				requested: vertex_count,
				limit: max_vertex_count,
			});
		}
		if primitive_count > max_primitive_count {
			return Err(VmError::MeshOutputCountLimitExceeded {
				kind: "primitive",
				requested: primitive_count,
				limit: max_primitive_count,
			});
		}

		if clear {
			self.begin_invocation();
		}
		self.vertex_count = vertex_count;
		self.primitive_count = primitive_count;
		self.vertex_positions.resize(vertex_count as usize, [0.0; 4]);
		self.triangles.resize(primitive_count as usize, [0; 3]);
		self.render_target_array_indices.resize(primitive_count as usize, 0);
		Ok(())
	}

	pub(in super::super) fn begin_invocation(&mut self) {
		// The first lane clears the shared capture once; later workgroup lanes retain earlier lane writes.
		self.vertex_positions.fill([0.0; 4]);
		self.triangles.fill([0; 3]);
		self.render_target_array_indices.fill(0);
	}
}

/// Resizes `values` to `count` empty slots after validating `count` against `MAX_SHARED_ELEMENTS` and reserving
/// fallibly so oversized declarations never abort the host process.
fn resize_shared_slots(values: &mut Vec<Option<Value>>, kind: &'static str, count: usize) -> Result<(), VmError> {
	let limit = super::super::compiler::MAX_SHARED_ELEMENTS;
	if count > limit {
		return Err(VmError::StorageLimitExceeded {
			kind,
			requested: count,
			limit,
		});
	}
	if values.len() != count {
		values.clear();
		values
			.try_reserve_exact(count)
			.map_err(|_| VmError::StorageLimitExceeded {
				kind,
				requested: count,
				limit,
			})?;
		values.resize(count, None);
	}
	Ok(())
}

/// Returns element `index` of a named `count`-element array in `storage`, allocating or resizing when needed.
fn named_element<'a>(
	storage: &'a mut FxHashMap<String, Vec<Option<Value>>>,
	kind: &'static str,
	name: &str,
	index: usize,
	count: usize,
) -> Result<&'a mut Option<Value>, VmError> {
	let values = if let Some(values) = storage.get_mut(name) {
		values
	} else {
		storage.entry(name.to_string()).or_default()
	};
	resize_shared_slots(values, kind, count)?;
	Ok(&mut values[index])
}

/// The `TaskOutputs` struct captures task-stage mesh dispatch counts and payload values for VM assertions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TaskOutputs {
	mesh_output_count: Option<u32>,
	payloads: FxHashMap<String, Vec<Option<Value>>>,
}

impl TaskOutputs {
	/// Creates an empty capture that can be bound before a task shader invocation.
	pub fn new() -> Self {
		Self::default()
	}

	/// Returns the mesh workgroup count declared by the task invocation, if it declared one.
	pub const fn mesh_output_count(&self) -> Option<u32> {
		self.mesh_output_count
	}

	/// Returns one task-payload value when the shader wrote the requested declared element.
	pub fn payload_value(&self, name: &str, index: usize) -> Option<&Value> {
		self.payloads.get(name)?.get(index)?.as_ref()
	}

	/// Records the mesh workgroup count. Every mesh workgroup reads the whole payload, as on the GPU, so words past the
	/// count keep what the workgroup wrote; [`Self::begin_workgroup`] clears them between workgroups.
	pub(in super::super) fn set_mesh_output_count(&mut self, count: u32) {
		self.mesh_output_count = Some(count);
	}

	/// Clears shader-authored values while retaining the capture's allocated payload storage.
	pub(in super::super) fn begin_workgroup(&mut self) {
		self.mesh_output_count = None;
		for payload in self.payloads.values_mut() {
			payload.fill(None);
		}
	}

	/// Writes one declared task-payload element while preserving earlier lane writes in the same capture.
	pub(in super::super) fn write_payload(&mut self, name: &str, index: usize, count: usize, value: Value) -> Result<(), VmError> {
		if index >= count {
			return Err(VmError::TaskPayloadOutputIndexOutOfBounds {
				name: name.to_string(),
				index,
				count,
			});
		}
		*named_element(&mut self.payloads, "task_payload", name, index, count)? = Some(value);
		Ok(())
	}
}

/// The `WorkgroupState` struct holds the `workgroup` variables the lanes of one workgroup share, indexed by dense
/// compile-time slot.
///
/// [`DescriptorBindings`] owns one and clears it when a run starts, so a workgroup never reads what an earlier one
/// stored.
#[derive(Default)]
pub(in super::super) struct WorkgroupState {
	values: Vec<Vec<Option<Value>>>,
}

impl WorkgroupState {
	/// Clears values from the previous workgroup while retaining its allocated slot storage.
	#[inline]
	pub(in super::super) fn begin_workgroup(&mut self) {
		for values in &mut self.values {
			values.fill(None);
		}
	}

	fn element(&mut self, slot: u32, name: &str, index: usize, count: usize) -> Result<&mut Option<Value>, VmError> {
		if index >= count {
			return Err(VmError::WorkgroupIndexOutOfBounds {
				name: name.to_string(),
				index,
				count,
			});
		}
		let slot = slot as usize;
		if slot >= self.values.len() {
			self.values.resize_with(slot + 1, Vec::new);
		}
		let values = &mut self.values[slot];
		resize_shared_slots(values, "workgroup", count)?;
		Ok(&mut values[index])
	}

	/// Returns the element an earlier instruction initialized, for a load or an atomic.
	fn initialized(&mut self, slot: u32, name: &str, index: usize, count: usize) -> Result<&mut Value, VmError> {
		self.element(slot, name, index, count)?
			.as_mut()
			.ok_or_else(|| VmError::UninitializedWorkgroupValue { name: name.to_string() })
	}

	/// Loads one value initialized by an earlier instruction of the running workgroup.
	pub(in super::super) fn load(&mut self, slot: u32, name: &str, index: usize, count: usize) -> Result<Value, VmError> {
		self.initialized(slot, name, index, count).cloned()
	}

	/// Replaces one workgroup value.
	pub(in super::super) fn store(
		&mut self,
		slot: u32,
		name: &str,
		index: usize,
		count: usize,
		value: Value,
	) -> Result<(), VmError> {
		*self.element(slot, name, index, count)? = Some(value);
		Ok(())
	}

	/// Applies one relaxed integer read-modify-write operation to a shared scalar or array element.
	pub(in super::super) fn atomic_apply(
		&mut self,
		slot: u32,
		name: &str,
		index: usize,
		count: usize,
		operation: AtomicOperation,
		value: &Value,
	) -> Result<Value, VmError> {
		let stored = self.initialized(slot, name, index, count)?;
		let previous = stored.clone();
		*stored = apply_atomic_operation(operation, &previous, value)?;
		Ok(previous)
	}

	/// Replaces one shared integer only when it still matches the expected value.
	pub(in super::super) fn atomic_compare_exchange(
		&mut self,
		slot: u32,
		name: &str,
		index: usize,
		count: usize,
		expected: &Value,
		desired: &Value,
	) -> Result<Value, VmError> {
		let stored = self.initialized(slot, name, index, count)?;
		let previous = stored.clone();
		if previous == *expected {
			stored.clone_from(desired);
		}
		Ok(previous)
	}
}

/// The `DescriptorBindings` struct provides invocation-scoped host resources and reusable execution storage to a compiled BESL program.
///
/// Create one with [`ExecutableProgram::bindings`], or [`RayTracingPipeline::bindings`] for a pipeline, and bind
/// each resource at the [`Descriptor`] the shader reads it from, by the name the shader gives it. Then run the
/// program with [`ExecutableProgram::run_main`] or [`ExecutableProgram::run_workgroup`]. Reuse one binding set for
/// sequential invocations to retain the VM's register and local storage.
///
/// The bindings borrow each resource only until the last run that uses them, so read a buffer or texture back right
/// after the run; there's no need to drop the bindings or scope them first.
pub struct DescriptorBindings<'a> {
	/// The slot of every descriptor the bindings' program, or pipeline, declares by name.
	slots: &'a FxHashMap<String, ResourceSlot>,
	// VM fixtures bind only a few resources, then query them for every instruction. Sorted dense storage avoids hashes and bounds lookups for larger binding sets.
	bindings: Vec<(ResourceSlot, DescriptorBinding<'a>)>,
	push_constant: Option<&'a mut Buffer>,
	mesh_outputs: Option<&'a mut MeshOutputs>,
	task_outputs: Option<&'a mut TaskOutputs>,
	/// The `workgroup` variables the lanes of the running workgroup share, emptied when a run starts.
	pub(in super::super) workgroup_state: WorkgroupState,
	task_payloads: FxHashMap<String, Vec<Value>>,
	/// The elements of each stage input the host set and each stage output a run wrote. A stage has a handful, so a
	/// scan finds one. Outputs keep what earlier runs wrote, so the lanes of a mesh stage fill one set between them.
	stage_values: Vec<(StageValue, Vec<Option<Value>>)>,
	// Frames belong to one mutable binding set, so sequential invocations can reuse their register and local storage safely.
	execution_frames: Vec<ExecutionFrame>,
}

impl<'a> DescriptorBindings<'a> {
	/// Creates empty bindings that resolve descriptor names with `slots`.
	pub(in super::super) fn new(slots: &'a FxHashMap<String, ResourceSlot>) -> Self {
		Self {
			slots,
			bindings: Vec::new(),
			push_constant: None,
			mesh_outputs: None,
			task_outputs: None,
			workgroup_state: WorkgroupState::default(),
			task_payloads: FxHashMap::default(),
			stage_values: Vec::new(),
			execution_frames: Vec::new(),
		}
	}

	/// Binds the buffer the shader reads at `descriptor`. Allocate it with [`ExecutableProgram::buffer`].
	///
	/// # Panics
	///
	/// Panics when the program declares no descriptor of that name, as every `bind_*` method does.
	#[track_caller]
	pub fn bind_buffer<'d>(&mut self, descriptor: impl Into<Descriptor<'d>>, buffer: &'a mut Buffer) {
		self.bind_descriptor(descriptor.into(), DescriptorBinding::Buffer(buffer));
	}

	/// Binds a sampled texture before calling [`ExecutableProgram::run_main`].
	///
	/// Bind element `index` of a descriptor array at `(name, index)`.
	#[track_caller]
	pub fn bind_texture<'d>(&mut self, descriptor: impl Into<Descriptor<'d>>, texture: &'a mut Texture) {
		self.bind_texture_with_sampler(descriptor, texture, Sampler::default());
	}

	/// Binds one combined texture and sampler for deterministic sampling behavior.
	#[track_caller]
	pub fn bind_texture_with_sampler<'d>(
		&mut self,
		descriptor: impl Into<Descriptor<'d>>,
		texture: &'a mut Texture,
		sampler: Sampler,
	) {
		self.bind_descriptor(descriptor.into(), DescriptorBinding::Texture { texture, sampler });
	}

	/// Binds the storage image the shader reads or writes at `descriptor`.
	#[track_caller]
	pub fn bind_image<'d>(&mut self, descriptor: impl Into<Descriptor<'d>>, image: &'a mut Texture) {
		self.bind_descriptor(descriptor.into(), DescriptorBinding::Image(image));
	}

	/// Binds the image a tile stage writes as its output at `location`.
	///
	/// The outputs of the other stages are values: read them with [`Self::output`] after the run.
	pub fn bind_output_image(&mut self, location: u8, image: &'a mut Texture) {
		self.bind_descriptor(Descriptor::Slot(output_slot(location)), DescriptorBinding::Image(image));
	}

	/// Binds the scene that `intersect` and `trace_occlusion` test rays against, at an `AccelerationStructure`
	/// descriptor.
	#[track_caller]
	pub fn bind_acceleration_structure<'d>(&mut self, descriptor: impl Into<Descriptor<'d>>, scene: &'a AccelerationStructure) {
		self.bind_descriptor(descriptor.into(), DescriptorBinding::AccelerationStructure(scene));
	}

	pub fn bind_push_constant(&mut self, push_constant: &'a mut Buffer) {
		self.push_constant = Some(push_constant);
	}

	/// Binds the capture used by mesh output-count, position, and triangle intrinsics.
	pub fn bind_mesh_outputs(&mut self, mesh_outputs: &'a mut MeshOutputs) {
		self.mesh_outputs = Some(mesh_outputs);
	}

	/// Binds the capture used by task payload writes and the task mesh-output-count intrinsic.
	pub fn bind_task_outputs(&mut self, task_outputs: &'a mut TaskOutputs) {
		self.task_outputs = Some(task_outputs);
	}

	/// Binds the authored values produced for one named task-payload array before a mesh-stage invocation.
	///
	/// Values are copied into invocation-owned storage so callers may use arrays and other temporary iterators.
	pub fn bind_task_payload(&mut self, name: impl Into<String>, values: impl IntoIterator<Item = Value>) {
		self.task_payloads.insert(name.into(), values.into_iter().collect());
	}

	/// Supplies the value the shader reads from the stage input at `location`, for every run until it's set again.
	///
	/// A run fails if it reads an input that wasn't set, or one set to a value of another type. It ignores an input
	/// the shader never reads.
	pub fn set_input(&mut self, location: u8, value: Value) {
		self.set_stage_input(StageValue::Input(location), value);
	}

	/// Supplies the `vertex_index` the shader reads from its stage input.
	pub fn set_vertex_index(&mut self, index: u32) {
		self.set_stage_input(StageValue::VertexIndex, Value::U32(index));
	}

	/// Supplies the `instance_index` the shader reads from its stage input.
	pub fn set_instance_index(&mut self, index: u32) {
		self.set_stage_input(StageValue::InstanceIndex, Value::U32(index));
	}

	/// Supplies the `primitive_index` a fragment shader reads from its stage input.
	pub fn set_primitive_index(&mut self, index: u32) {
		self.set_stage_input(StageValue::PrimitiveIndex, Value::U32(index));
	}

	/// Returns the value a run wrote to the stage output at `location`, or `None` when no run wrote it.
	///
	/// For an output array, such as a mesh stage's per-primitive output, call [`Self::output_element`].
	pub fn output(&self, location: u8) -> Option<Value> {
		self.output_element(location, 0)
	}

	/// Returns element `index` of the output array at `location`, or `None` when no run wrote that element.
	pub fn output_element(&self, location: u8, index: usize) -> Option<Value> {
		self.stage_value(StageValue::Output(location), index).cloned()
	}

	/// Returns the position a run of a vertex shader returned, or `None` when no run returned one.
	pub fn position(&self) -> Option<[f32; 4]> {
		self.stage_value(StageValue::Position, 0)?.try_into().ok()
	}

	/// Returns the `render_target_array_index` a run of a vertex shader returned, or `None` when no run returned one.
	pub fn render_target_array_index(&self) -> Option<u32> {
		self.stage_value(StageValue::RenderTargetArrayIndex, 0)?.try_into().ok()
	}

	/// Returns the `depth` a run of a fragment shader returned, or `None` when no run returned one.
	pub fn fragment_depth(&self) -> Option<f32> {
		self.stage_value(StageValue::FragmentDepth, 0)?.try_into().ok()
	}

	fn set_stage_input(&mut self, input: StageValue, value: Value) {
		let elements = self
			.stage_elements(input, 1)
			.expect("A single stage input element always fits within the VM storage limit");
		elements[0] = Some(value);
	}

	fn stage_value(&self, value: StageValue, index: usize) -> Option<&Value> {
		let (_, elements) = self.stage_values.iter().find(|(held, _)| *held == value)?;
		elements.get(index)?.as_ref()
	}

	/// Returns the `count` elements kept for `value`, starting them unwritten when the stage value is new or held
	/// another number of elements.
	fn stage_elements(&mut self, value: StageValue, count: usize) -> Result<&mut Vec<Option<Value>>, VmError> {
		let position = match self.stage_values.iter().position(|(held, _)| *held == value) {
			Some(position) => position,
			None => {
				self.stage_values.push((value, Vec::new()));
				self.stage_values.len() - 1
			}
		};
		let elements = &mut self.stage_values[position].1;
		resize_shared_slots(elements, "output", count)?;
		Ok(elements)
	}

	/// Returns the stage input the host set, for a shader that reads it.
	pub(in super::super) fn stage_input(&self, input: StageValue) -> Result<&Value, VmError> {
		self.stage_value(input, 0)
			.ok_or_else(|| VmError::MissingStageInput { input: input.describe() })
	}

	/// Stores `value` in element `index` of a stage output of `count` elements, keeping the other elements earlier
	/// lanes and runs wrote.
	pub(in super::super) fn store_stage_output(
		&mut self,
		output: StageValue,
		index: usize,
		count: usize,
		value: &Value,
	) -> Result<(), VmError> {
		if index >= count {
			return Err(VmError::BufferArrayIndexOutOfBounds { index, count });
		}
		match &mut self.stage_elements(output, count)?[index] {
			Some(held) => held.clone_from(value),
			slot => *slot = Some(value.clone()),
		}
		Ok(())
	}

	#[track_caller]
	fn bind_descriptor(&mut self, descriptor: Descriptor<'_>, binding: DescriptorBinding<'a>) {
		let slot = descriptor.slot(self.slots).unwrap_or_else(|name| {
			panic!(
				"The program declares no descriptor named `{name}` in its sets. The most likely cause is a misspelled descriptor name or a layer `main` doesn't take. Bind at a name the shader, or one of the layers its `main` takes, declares."
			)
		});
		match self.bindings.binary_search_by_key(&slot, |(bound_slot, _)| *bound_slot) {
			Ok(index) => self.bindings[index].1 = binding,
			Err(index) => self.bindings.insert(index, (slot, binding)),
		}
	}

	fn descriptor_mut(&mut self, slot: ResourceSlot) -> Result<&mut DescriptorBinding<'a>, VmError> {
		let index = if self.bindings.len() <= 8 {
			self.bindings
				.iter()
				.position(|(bound_slot, _)| *bound_slot == slot)
				.ok_or(VmError::UnboundDescriptor { slot })?
		} else {
			self.bindings
				.binary_search_by_key(&slot, |(bound_slot, _)| *bound_slot)
				.map_err(|_| VmError::UnboundDescriptor { slot })?
		};
		Ok(&mut self.bindings[index].1)
	}

	pub(in super::super) fn buffer_mut(&mut self, slot: ResourceSlot) -> Result<&mut Buffer, VmError> {
		match self.descriptor_mut(slot)? {
			DescriptorBinding::Buffer(buffer) => Ok(&mut **buffer),
			descriptor => Err(descriptor.type_mismatch(slot, "buffer")),
		}
	}

	pub(in super::super) fn texture_mut(&mut self, slot: ResourceSlot) -> Result<&mut Texture, VmError> {
		match self.descriptor_mut(slot)? {
			DescriptorBinding::Texture { texture, .. } => Ok(&mut **texture),
			descriptor => Err(descriptor.type_mismatch(slot, "texture")),
		}
	}

	pub(in super::super) fn texture_and_sampler_mut(&mut self, slot: ResourceSlot) -> Result<(&mut Texture, Sampler), VmError> {
		match self.descriptor_mut(slot)? {
			DescriptorBinding::Texture { texture, sampler } => Ok((&mut **texture, *sampler)),
			descriptor => Err(descriptor.type_mismatch(slot, "texture")),
		}
	}

	pub(in super::super) fn image_mut(&mut self, slot: ResourceSlot) -> Result<&mut Texture, VmError> {
		match self.descriptor_mut(slot)? {
			DescriptorBinding::Image(image) => Ok(&mut **image),
			descriptor => Err(descriptor.type_mismatch(slot, "image")),
		}
	}

	/// Returns the scene bound at `slot`. The scene outlives the bindings, so the reference doesn't borrow them.
	pub(in super::super) fn acceleration_structure(&mut self, slot: ResourceSlot) -> Result<&'a AccelerationStructure, VmError> {
		match self.descriptor_mut(slot)? {
			DescriptorBinding::AccelerationStructure(scene) => Ok(*scene),
			descriptor => Err(descriptor.type_mismatch(slot, "acceleration structure")),
		}
	}

	pub(in super::super) fn push_constant_mut(&mut self) -> Result<&mut Buffer, VmError> {
		self.push_constant.as_deref_mut().ok_or(VmError::MissingPushConstant)
	}

	pub(in super::super) fn mesh_outputs_mut(&mut self) -> Result<&mut MeshOutputs, VmError> {
		self.mesh_outputs.as_deref_mut().ok_or(VmError::MissingMeshOutputs)
	}

	pub(in super::super) fn task_outputs_mut(&mut self) -> Result<&mut TaskOutputs, VmError> {
		self.task_outputs.as_deref_mut().ok_or(VmError::MissingTaskOutputs)
	}

	/// Starts a fresh task or compute workgroup without reallocating reusable capture storage.
	pub(in super::super) fn begin_workgroup(&mut self) {
		if let Some(task_outputs) = self.task_outputs.as_deref_mut() {
			task_outputs.begin_workgroup();
		}
		self.workgroup_state.begin_workgroup();
	}

	/// Borrows one cached frame or creates an empty one for a newly reached call depth.
	pub(in super::super) fn take_execution_frame(&mut self) -> ExecutionFrame {
		self.execution_frames.pop().unwrap_or_default()
	}

	/// Retains a completed frame so the next sequential invocation can reuse its allocations.
	pub(in super::super) fn release_execution_frame(&mut self, frame: ExecutionFrame) {
		self.execution_frames.push(frame);
	}

	/// Reads one task-payload element: from the payload a mesh shader was handed, or else the element the running
	/// task workgroup wrote, which a task shader may read back.
	pub(in super::super) fn task_payload_value(&self, name: &str, index: usize) -> Result<Value, VmError> {
		let Some(values) = self.task_payloads.get(name) else {
			return self
				.task_outputs
				.as_deref()
				.and_then(|outputs| outputs.payload_value(name, index))
				.cloned()
				.ok_or_else(|| VmError::MissingTaskPayload { name: name.to_string() });
		};
		values
			.get(index)
			.cloned()
			.ok_or_else(|| VmError::TaskPayloadIndexOutOfBounds {
				name: name.to_string(),
				index,
				count: values.len(),
			})
	}
}
