//! Error types and diagnostics for VM compilation and execution.

use super::ResourceSlot;

#[derive(Debug, PartialEq, Eq)]
pub enum VmError {
	MissingMainFunction,
	UnsupportedMainSignature {
		message: String,
	},
	UnsupportedType {
		type_name: String,
	},
	UnsupportedStatement {
		message: String,
	},
	UnsupportedAssignmentTarget {
		message: String,
	},
	UnsupportedExpression {
		message: String,
	},
	UnsupportedBufferLayout {
		message: String,
	},
	UnsupportedDescriptor {
		slot: ResourceSlot,
		message: String,
	},
	DescriptorAccessDenied {
		slot: ResourceSlot,
		access: &'static str,
	},
	DescriptorArrayIndexOutOfBounds {
		slot: ResourceSlot,
		index: usize,
		count: usize,
	},
	DescriptorTypeMismatch {
		slot: ResourceSlot,
		expected: &'static str,
		found: &'static str,
	},
	/// The shader read a stage input, named as a test names it, that the host never set.
	MissingStageInput {
		input: String,
	},
	UnknownBufferMember {
		member: String,
	},
	UnboundDescriptor {
		slot: ResourceSlot,
	},
	/// Two programs of a ray tracing pipeline declare a descriptor of one name at different slots.
	ConflictingDescriptorSlots {
		name: String,
	},
	MissingPushConstant,
	MissingMeshOutputs,
	MissingTaskOutputs,
	UninitializedWorkgroupValue {
		name: String,
	},
	WorkgroupIndexOutOfBounds {
		name: String,
		index: usize,
		count: usize,
	},
	MissingTaskPayload {
		name: String,
	},
	TaskPayloadIndexOutOfBounds {
		name: String,
		index: usize,
		count: usize,
	},
	TaskPayloadOutputIndexOutOfBounds {
		name: String,
		index: usize,
		count: usize,
	},
	MeshOutputIndexOutOfBounds {
		kind: &'static str,
		index: usize,
		count: usize,
	},
	MeshOutputCountLimitExceeded {
		kind: &'static str,
		requested: u32,
		limit: u32,
	},
	TaskMeshOutputCountLimitExceeded {
		requested: u32,
		limit: u32,
	},
	DivergentWorkgroupBarrier {
		lane: usize,
		expected_instruction: usize,
		found_instruction: Option<usize>,
	},
	InvalidSubgroupSize {
		size: u32,
	},
	DivergentSubgroupCollective {
		lane: usize,
		expected_instruction: usize,
		found_instruction: Option<usize>,
	},
	DivergentScreenDerivative {
		lane: usize,
		expected_instruction: usize,
		found_instruction: Option<usize>,
	},
	DivergentSubgroupBroadcastLane {
		lane: usize,
		expected: u32,
		found: u32,
	},
	SubgroupBroadcastLaneOutOfRange {
		source_lane: u32,
		subgroup_size: u32,
	},
	DivergentSubgroupShuffleMask {
		lane: usize,
		expected: u32,
		found: u32,
	},
	SubgroupShuffleSourceInactive {
		lane: usize,
		source_lane: u32,
	},
	MissingSpecialization {
		name: String,
	},
	InstructionLimitExceeded {
		limit: usize,
	},
	CallDepthLimitExceeded {
		limit: usize,
	},
	CallArgumentMismatch {
		expected: usize,
		found: usize,
	},
	BufferAccessOutOfBounds {
		offset: usize,
		size: usize,
		buffer_size: usize,
	},
	BufferArrayIndexOutOfBounds {
		index: usize,
		count: usize,
	},
	TextureAccessOutOfBounds {
		x: u32,
		y: u32,
		z: u32,
		width: u32,
		height: u32,
		depth: u32,
	},
	InvalidTextureDimensions {
		width: u32,
		height: u32,
		depth: u32,
	},
	TextureTexelCountOverflow {
		width: u32,
		height: u32,
		depth: u32,
	},
	TextureFormatMismatch {
		expected: &'static str,
		found: &'static str,
	},
	InvalidLiteral {
		value: String,
		value_type: String,
	},
	ArithmeticError {
		message: String,
	},
	TypeMismatch {
		expected: String,
		found: String,
	},
	UninitializedRegister {
		register: usize,
	},
	UninitializedLocal {
		local: usize,
	},
	InvalidRayInterval {
		t_min: String,
		t_max: String,
	},
	InvokeOutsideRayGeneration,
	RecordOutOfRange {
		record: u32,
		count: usize,
	},
	HitGroupOutOfRange {
		record: usize,
		hit_group: u32,
		count: usize,
	},
	PayloadMismatch {
		hit_group: usize,
		expected: String,
		found: String,
	},
	NotAClosestHitShader {
		hit_group: usize,
	},
	NotARayGenerationShader,
	RayTracingInputUnavailable {
		name: &'static str,
	},
	/// A tile value or an output write ran in an invocation that isn't part of a tile stage.
	TileInputUnavailable {
		name: &'static str,
	},
	/// A tile stage wrote an output outside the tile it runs in.
	TileWriteOutsideTile {
		pixel: [u32; 2],
		tile: [u32; 2],
		size: u32,
	},
	RayTracingInClosestHit {
		hit_group: usize,
	},
	/// A ray tracing pipeline's program whose `main` returns `| ()`. `hit_group` is `None` for the ray generation
	/// program.
	BailingRayTracingMain {
		hit_group: Option<usize>,
	},
}

impl VmError {
	/// Reports that a value described by `found` was used where one described by `expected` is required.
	pub(crate) fn mismatch(expected: impl Into<String>, found: impl Into<String>) -> Self {
		Self::TypeMismatch {
			expected: expected.into(),
			found: found.into(),
		}
	}
}

impl std::fmt::Display for VmError {
	// Keep every error variant's complete user-facing diagnostic in the exhaustive Display match.
	#[allow(clippy::too_many_lines)]
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			VmError::MissingMainFunction => {
				write!(
					f,
					"Missing main function. The most likely cause is that the lexed BESL program does not define `main`."
				)
			}
			VmError::UnsupportedMainSignature { message } => write!(
				f,
				"Unsupported main signature: {}. The most likely cause is that the VM accepts `main: fn () -> void`, and a closest hit's `main: fn (payload: P) -> P`, which runs only through `invoke`.",
				message
			),
			VmError::UnsupportedType { type_name } => write!(
				f,
				"Unsupported type `{}`. The most likely cause is that the BESL type has no portable VM value or resource representation.",
				type_name
			),
			VmError::UnsupportedStatement { message } => write!(
				f,
				"Unsupported statement. {}. The most likely cause is that this statement form has not been lowered into VM control-flow or side-effect instructions.",
				message
			),
			VmError::UnsupportedAssignmentTarget { message } => write!(
				f,
				"Unsupported assignment target. {}. The most likely cause is that the target is not a writable local, buffer member, output, or image operation.",
				message
			),
			VmError::UnsupportedExpression { message } => write!(
				f,
				"Unsupported expression. {}. The most likely cause is that this BESL syntax or operand-type combination has no VM lowering yet.",
				message
			),
			VmError::UnsupportedBufferLayout { message } => write!(
				f,
				"Unsupported buffer layout. {}. The most likely cause is that a member cannot be represented in the VM's packed CPU buffer layout.",
				message
			),
			VmError::UnsupportedDescriptor { slot, message } => write!(
				f,
				"Unsupported resource at slot {}. {}. The most likely cause is a resource-kind mismatch, incompatible reused slot, or unsupported resource access.",
				slot.slot(),
				message
			),
			VmError::DescriptorAccessDenied { slot, access } => write!(
				f,
				"Resource access denied at slot {}. The most likely cause is that the BESL resource was not declared with `{}` access.",
				slot.slot(),
				access
			),
			VmError::DescriptorArrayIndexOutOfBounds { slot, index, count } => write!(
				f,
				"Resource array index {index} is outside slot {}'s {count} elements. The most likely cause is that the shader selected an index beyond the descriptor's declared count.",
				slot.slot(),
			),
			VmError::DescriptorTypeMismatch { slot, expected, found } => write!(
				f,
				"Resource type mismatch at slot {}: expected `{}` but found `{}`. The most likely cause is that the host bound a different resource kind than the compiled BESL program requires.",
				slot.slot(),
				expected,
				found
			),
			VmError::MissingStageInput { input } => write!(
				f,
				"The shader read stage value `{input}`, which was never set. The most likely cause is a test that sets fewer inputs than the stage reads. Set it with `DescriptorBindings::set_input`, or the `set_*_index` method of a builtin, before the run."
			),
			VmError::UnknownBufferMember { member } => write!(
				f,
				"Unknown buffer member `{}`. The most likely cause is that the BESL accessor does not match the bound buffer layout.",
				member
			),
			VmError::UnboundDescriptor { slot } => write!(
				f,
				"Unbound resource at slot {}. The most likely cause is that no resource was bound into the slot before execution.",
				slot.slot()
			),
			VmError::ConflictingDescriptorSlots { name } => write!(
				f,
				"The pipeline's programs place descriptor `{name}` at different slots. The most likely cause is hit shaders that don't share the ray generation shader's layers. Declare the descriptor in a layer every program of the pipeline takes."
			),
			VmError::MissingPushConstant => write!(
				f,
				"Missing push constant binding. The most likely cause is that the BESL program reads `push_constant` but the host did not bind any push constant data before execution."
			),
			VmError::MissingMeshOutputs => write!(
				f,
				"Missing mesh output capture. The most likely cause is that the BESL mesh shader ran without binding `MeshOutputs`."
			),
			VmError::MissingTaskOutputs => write!(
				f,
				"Missing task output capture. The most likely cause is that the BESL task shader ran without binding `TaskOutputs`."
			),
			VmError::UninitializedWorkgroupValue { name } => write!(
				f,
				"Uninitialized workgroup value `{name}`. The most likely cause is that the BESL shader loaded workgroup storage before one invocation initialized it."
			),
			VmError::WorkgroupIndexOutOfBounds { name, index, count } => write!(
				f,
				"Workgroup index {index} is out of bounds for `{name}` with {count} elements. The most likely cause is that a BESL invocation indexed shared storage outside its declared length."
			),
			VmError::MissingTaskPayload { name } => write!(
				f,
				"Missing task payload `{name}`. The most likely cause is that a BESL mesh shader read a task-payload array that the host did not bind before execution, or that a task shader read an element before it wrote it."
			),
			VmError::TaskPayloadIndexOutOfBounds { name, index, count } => write!(
				f,
				"Task payload `{name}` index {index} exceeds {count} bound elements. The most likely cause is that the host supplied fewer task-payload values than the mesh shader reads."
			),
			VmError::TaskPayloadOutputIndexOutOfBounds { name, index, count } => write!(
				f,
				"Task payload output `{name}` index {index} exceeds {count} declared elements. The most likely cause is that the task shader wrote beyond its payload declaration."
			),
			VmError::MeshOutputIndexOutOfBounds { kind, index, count } => write!(
				f,
				"Mesh {kind} output index {index} exceeds {count} declared outputs. The most likely cause is that the shader wrote beyond the counts supplied to `set_mesh_output_counts`."
			),
			VmError::MeshOutputCountLimitExceeded { kind, requested, limit } => write!(
				f,
				"Mesh {kind} output count {requested} exceeds the configured limit of {limit}. The most likely cause is that the shader requested more mesh output storage than the host allows."
			),
			VmError::TaskMeshOutputCountLimitExceeded { requested, limit } => write!(
				f,
				"Task mesh output count {requested} exceeds the configured limit of {limit}. The most likely cause is that the shader requested more mesh workgroups than the host allows."
			),
			VmError::DivergentWorkgroupBarrier {
				lane,
				expected_instruction,
				found_instruction,
			} => match found_instruction {
				Some(found_instruction) => write!(
					f,
					"Divergent workgroup barrier in lane {lane}: expected instruction {expected_instruction} but found {found_instruction}. The most likely cause is that workgroup invocations reached different barriers in the same synchronization phase."
				),
				None => write!(
					f,
					"Divergent workgroup barrier in lane {lane}: expected instruction {expected_instruction} but the lane completed. The most likely cause is that task control flow skipped a barrier reached by peer invocations."
				),
			},
			VmError::InvalidSubgroupSize { size } => write!(
				f,
				"Invalid subgroup size {size}. The most likely cause is that `ExecutionConfig::subgroup_size` is zero or more than 128 subgroup lanes."
			),
			VmError::DivergentSubgroupCollective {
				lane,
				expected_instruction,
				found_instruction,
			} => match found_instruction {
				Some(found_instruction) => write!(
					f,
					"Divergent subgroup collective in lane {lane}: expected instruction {expected_instruction} but found {found_instruction}. The most likely cause is that subgroup lanes reached different collective operations in the same synchronization phase."
				),
				None => write!(
					f,
					"Divergent subgroup collective in lane {lane}: expected instruction {expected_instruction} but the lane completed. The most likely cause is that subgroup control flow skipped a collective reached by peer lanes."
				),
			},
			VmError::DivergentScreenDerivative {
				lane,
				expected_instruction,
				found_instruction,
			} => match found_instruction {
				Some(found_instruction) => write!(
					f,
					"Divergent screen derivative in lane {lane}: expected instruction {expected_instruction} but found {found_instruction}. The most likely cause is calling `dfdx`, `dfdy`, or `fwidth` inside non-uniform control flow where lanes of a 2x2 pixel quad took different branches."
				),
				None => write!(
					f,
					"Divergent screen derivative in lane {lane}: expected instruction {expected_instruction} but the lane completed. The most likely cause is calling `dfdx`, `dfdy`, or `fwidth` after a peer lane in the same 2x2 pixel quad returned or discarded."
				),
			},
			VmError::DivergentSubgroupBroadcastLane { lane, expected, found } => write!(
				f,
				"Divergent subgroup broadcast lane in lane {lane}: expected source {expected} but found {found}. The most likely cause is that subgroup lanes selected different broadcast sources."
			),
			VmError::SubgroupBroadcastLaneOutOfRange {
				source_lane,
				subgroup_size,
			} => write!(
				f,
				"Subgroup broadcast source lane {source_lane} is outside subgroup size {subgroup_size}. The most likely cause is that the shader selected a lane that is not active in this subgroup."
			),
			VmError::DivergentSubgroupShuffleMask { lane, expected, found } => write!(
				f,
				"Divergent subgroup shuffle mask in lane {lane}: expected {expected} but found {found}. The most likely cause is that subgroup lanes passed different masks to the same shuffle."
			),
			VmError::SubgroupShuffleSourceInactive { lane, source_lane } => write!(
				f,
				"Subgroup shuffle in lane {lane} reads lane {source_lane}, which is not active in this subgroup. The most likely cause is a mask that reaches past the subgroup's active lanes."
			),
			VmError::MissingSpecialization { name } => write!(
				f,
				"Missing specialization `{}`. The most likely cause is that the host did not provide a value for a specialization used by the BESL program.",
				name
			),
			VmError::InstructionLimitExceeded { limit } => write!(
				f,
				"VM instruction limit {} exceeded. The most likely cause is that the BESL program contains an unbounded loop or needs a larger explicit execution budget.",
				limit
			),
			VmError::CallDepthLimitExceeded { limit } => write!(
				f,
				"VM call-depth limit {} exceeded. The most likely cause is that the BESL program recurses without reaching a base case.",
				limit
			),
			VmError::CallArgumentMismatch { expected, found } => write!(
				f,
				"Function call argument mismatch: expected {} arguments but found {}. The most likely cause is that the BESL function call does not match the declared parameter list.",
				expected, found
			),
			VmError::BufferAccessOutOfBounds {
				offset,
				size,
				buffer_size,
			} => write!(
				f,
				"Buffer access out of bounds at byte {} for {} bytes in a {} byte buffer. The most likely cause is that the bound buffer does not match the compiled BESL buffer layout.",
				offset, size, buffer_size
			),
			VmError::BufferArrayIndexOutOfBounds { index, count } => write!(
				f,
				"Buffer array index {} is out of bounds for {} elements. The most likely cause is that the BESL program indexed a buffer array member outside its declared length.",
				index, count
			),
			VmError::TextureAccessOutOfBounds {
				x,
				y,
				z,
				width,
				height,
				depth,
			} => write!(
				f,
				"Texture access out of bounds at ({}, {}, {}) in a {}x{}x{} texture. The most likely cause is that the BESL program fetched a texel outside the bound texture dimensions.",
				x, y, z, width, height, depth
			),
			VmError::InvalidTextureDimensions { width, height, depth } => write!(
				f,
				"Invalid texture dimensions {}x{}x{}. The most likely cause is that the host created a texture with a zero dimension.",
				width, height, depth
			),
			VmError::TextureTexelCountOverflow { width, height, depth } => write!(
				f,
				"Texture dimensions {}x{}x{} are too large. The most likely cause is that their texel count exceeds addressable CPU memory.",
				width, height, depth
			),
			VmError::TextureFormatMismatch { expected, found } => write!(
				f,
				"Texture format mismatch: expected `{}` but found `{}`. The most likely cause is that the same CPU texture was used for incompatible float and integer shader operations.",
				expected, found
			),
			VmError::InvalidLiteral { value, value_type } => write!(
				f,
				"Invalid literal `{}` for `{}`. The most likely cause is that the literal cannot be parsed as the target BESL scalar type.",
				value, value_type
			),
			VmError::ArithmeticError { message } => write!(
				f,
				"Invalid arithmetic operation. {}. The most likely cause is that the BESL program evaluated an unsupported numeric operation such as division or modulo by zero.",
				message
			),
			VmError::TypeMismatch { expected, found } => write!(
				f,
				"Type mismatch: expected `{}` but found `{}`. The most likely cause is that the BESL assignment mixes incompatible scalar types.",
				expected, found
			),
			VmError::UninitializedRegister { register } => write!(
				f,
				"Uninitialized register {}. The most likely cause is that the VM tried to use a register before any instruction wrote a value into it.",
				register
			),
			VmError::UninitializedLocal { local } => write!(
				f,
				"Uninitialized local {}. The most likely cause is that the BESL program read a local variable before assigning a value to it.",
				local
			),
			VmError::InvalidRayInterval { t_min, t_max } => write!(
				f,
				"Ray query interval from {t_min} to {t_max} is invalid. The most likely cause is a negative or NaN `t_min`, or a `t_max` below `t_min`, for which the GPU result is undefined. Pass a `t_min` of zero or more and a `t_max` of `t_min` or more."
			),
			VmError::InvokeOutsideRayGeneration => write!(
				f,
				"`invoke` ran outside a ray generation shader. The most likely cause is a compute or closest-hit shader that calls `invoke`, which only a ray generation shader traced with `RayTracingPipeline::trace_rays` can call. Move the call to the pipeline's ray generation shader."
			),
			VmError::RecordOutOfRange { record, count } => write!(
				f,
				"Hit record {record} is outside the shader binding table's {count} records. The most likely cause is an instance hit group offset or geometry index that reaches past the table, which the GPU doesn't check. Write a record for every geometry the scene's instances reach, or lower the instance's hit group offset."
			),
			VmError::HitGroupOutOfRange {
				record,
				hit_group,
				count,
			} => write!(
				f,
				"Shader binding table record {record} names hit group {hit_group}, but the pipeline has {count}. The most likely cause is a table written for another pipeline. Name only hit groups below {count}."
			),
			VmError::PayloadMismatch {
				hit_group,
				expected,
				found,
			} => write!(
				f,
				"Hit group {hit_group} takes payload `{found}`, but the ray generation shader passes `{expected}` to `invoke`. The most likely cause is a payload struct whose name, members, or member order differs between the shaders. Declare the payload once, in a module that every shader of the pipeline uses."
			),
			VmError::NotAClosestHitShader { hit_group } => write!(
				f,
				"Hit group {hit_group} isn't a closest-hit shader. The most likely cause is a program whose `main` doesn't take and return a payload. Give the hit group a `main` of the form `main: fn (input: StageInput, payload: P) -> P`."
			),
			VmError::NotARayGenerationShader => write!(
				f,
				"The ray generation program is a closest-hit shader. The most likely cause is that the programs passed to `RayTracingPipeline::new` are swapped. Pass the program whose `main` takes no payload first."
			),
			VmError::RayTracingInputUnavailable { name } => write!(
				f,
				"`{name}` has no value in this invocation. The most likely cause is a shader that reads a ray tracing input in another stage. Read launch values only in ray generation shaders, and hit values only in the closest hits that `invoke` runs."
			),
			VmError::TileInputUnavailable { name } => write!(
				f,
				"`{name}` has no value in this invocation. The most likely cause is a test that runs a tile shader without a tile. Set `ExecutionConfig::tile` for the run."
			),
			VmError::TileWriteOutsideTile { pixel, tile, size } => write!(
				f,
				"A tile shader wrote pixel ({}, {}) outside its {size}x{size} tile at ({}, {}). The most likely cause is a pixel computed from another tile's position or the wrong `workgroup` in the shader's `.besl.bead` file. Write only pixels of the tile that the invocation's workgroup covers, and size `workgroup` so the threads of one tile cover it.",
				pixel[0], pixel[1], tile[0], tile[1]
			),
			VmError::RayTracingInClosestHit { hit_group } => write!(
				f,
				"The closest hit of hit group {hit_group} calls `invoke`, `intersect`, or `trace_occlusion`. The most likely cause is a closest hit that traces rays itself, which closest-hit shaders can't do. Return what the hit needs in the payload, and trace those rays from the ray generation shader."
			),
			VmError::BailingRayTracingMain { hit_group } => {
				match hit_group {
					Some(hit_group) => write!(f, "The closest hit of hit group {hit_group} ")?,
					None => f.write_str("The ray generation shader ")?,
				}
				f.write_str("returns `| ()` from `main`. The most likely cause is a fragment shader's bail-out in a ray tracing shader, where only fragment shaders can bail out. Remove `| ()`, and return the payload unchanged to leave a hit unshaded.")
			}
		}
	}
}

impl std::error::Error for VmError {}
