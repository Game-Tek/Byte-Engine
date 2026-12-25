//! Error types and diagnostics for VM compilation and execution.

use super::ResourceSlot;

macro_rules! vm_error_fmt {
	($f:ident, $msg:literal) => {
		write!($f, $msg)
	};
	($f:ident, ($($arg:tt)+)) => {
		write!($f, $($arg)+)
	};
	($f:ident, { |$fmt:ident| $body:expr }) => {{
		let $fmt = $f;
		$body
	}};
}

macro_rules! define_vm_errors {
	(
		$(
			$(#[$meta:meta])*
			$variant:ident $({ $($field:ident: $ty:ty),* $(,)? })? => $fmt:tt
		),* $(,)?
	) => {
		#[derive(Debug, PartialEq, Eq)]
		pub enum VmError {
			$(
				$(#[$meta])*
				$variant $({ $($field: $ty),* })?,
			)*
		}

		impl std::fmt::Display for VmError {
			fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
				match self {
					$(
						Self::$variant $({ $($field),* })? => vm_error_fmt!(formatter, $fmt),
					)*
				}
			}
		}
	};
}

fn fmt_divergent(
	f: &mut std::fmt::Formatter<'_>,
	kind: &str,
	lane: usize,
	expected: usize,
	found: Option<usize>,
	(mismatch_cause, completed_cause): (&str, &str),
) -> std::fmt::Result {
	match found {
		Some(found) => write!(
			f,
			"Divergent {kind} in lane {lane}: expected instruction {expected} but found {found}. The most likely cause is {mismatch_cause}."
		),
		None => write!(
			f,
			"Divergent {kind} in lane {lane}: expected instruction {expected} but the lane completed. The most likely cause is {completed_cause}."
		),
	}
}

fn fmt_bailing_rt_main(f: &mut std::fmt::Formatter<'_>, hit_group: Option<usize>) -> std::fmt::Result {
	match hit_group {
		Some(hit_group) => write!(f, "The closest hit of hit group {hit_group} ")?,
		None => f.write_str("The ray generation shader ")?,
	}
	f.write_str("returns `| ()` from `main`. The most likely cause is a fragment shader's bail-out in a ray tracing shader, where only fragment shaders can bail out. Remove `| ()`, and return the payload unchanged to leave a hit unshaded.")
}

define_vm_errors! {
	MissingMainFunction => "Missing main function. The most likely cause is that the lexed BESL program does not define `main`.",
	UnsupportedMainSignature { message: String } => "Unsupported main signature: {message}. The most likely cause is that the VM accepts `main: fn () -> void`, and a closest hit's `main: fn (payload: P) -> P`, which runs only through `invoke`.",
	UnsupportedType { type_name: String } => "Unsupported type `{type_name}`. The most likely cause is that the BESL type has no portable VM value or resource representation.",
	UnsupportedStatement { message: String } => "Unsupported statement. {message}. The most likely cause is that this statement form has not been lowered into VM control-flow or side-effect instructions.",
	UnsupportedAssignmentTarget { message: String } => "Unsupported assignment target. {message}. The most likely cause is that the target is not a writable local, buffer member, output, or image operation.",
	UnsupportedExpression { message: String } => "Unsupported expression. {message}. The most likely cause is that this BESL syntax or operand-type combination has no VM lowering yet.",
	UnsupportedBufferLayout { message: String } => "Unsupported buffer layout. {message}. The most likely cause is that a member cannot be represented in the VM's packed CPU buffer layout.",
	UnsupportedDescriptor { slot: ResourceSlot, message: String } => (
		"Unsupported resource at slot {}. {message}. The most likely cause is a resource-kind mismatch, incompatible reused slot, or unsupported resource access.",
		slot.slot()
	),
	DescriptorAccessDenied { slot: ResourceSlot, access: &'static str } => (
		"Resource access denied at slot {}. The most likely cause is that the BESL resource was not declared with `{access}` access.",
		slot.slot()
	),
	DescriptorArrayIndexOutOfBounds { slot: ResourceSlot, index: usize, count: usize } => (
		"Resource array index {index} is outside slot {}'s {count} elements. The most likely cause is that the shader selected an index beyond the descriptor's declared count.",
		slot.slot()
	),
	DescriptorTypeMismatch { slot: ResourceSlot, expected: &'static str, found: &'static str } => (
		"Resource type mismatch at slot {}: expected `{expected}` but found `{found}`. The most likely cause is that the host bound a different resource kind than the compiled BESL program requires.",
		slot.slot()
	),
	/// The shader read a stage input, named as a test names it, that the host never set.
	MissingStageInput { input: String } => "The shader read stage value `{input}`, which was never set. The most likely cause is a test that sets fewer inputs than the stage reads. Set it with `DescriptorBindings::set_input`, or the `set_*_index` method of a builtin, before the run.",
	UnknownBufferMember { member: String } => "Unknown buffer member `{member}`. The most likely cause is that the BESL accessor does not match the bound buffer layout.",
	UnboundDescriptor { slot: ResourceSlot } => (
		"Unbound resource at slot {}. The most likely cause is that no resource was bound into the slot before execution.",
		slot.slot()
	),
	/// Two programs of a ray tracing pipeline declare a descriptor of one name at different slots.
	ConflictingDescriptorSlots { name: String } => "The pipeline's programs place descriptor `{name}` at different slots. The most likely cause is hit shaders that don't share the ray generation shader's layers. Declare the descriptor in a layer every program of the pipeline takes.",
	MissingPushConstant => "Missing push constant binding. The most likely cause is that the BESL program reads `push_constant` but the host did not bind any push constant data before execution.",
	MissingMeshOutputs => "Missing mesh output capture. The most likely cause is that the BESL mesh shader ran without binding `MeshOutputs`.",
	MissingTaskOutputs => "Missing task output capture. The most likely cause is that the BESL task shader ran without binding `TaskOutputs`.",
	UninitializedWorkgroupValue { name: String } => "Uninitialized workgroup value `{name}`. The most likely cause is that the BESL shader loaded workgroup storage before one invocation initialized it.",
	WorkgroupIndexOutOfBounds { name: String, index: usize, count: usize } => "Workgroup index {index} is out of bounds for `{name}` with {count} elements. The most likely cause is that a BESL invocation indexed shared storage outside its declared length.",
	MissingTaskPayload { name: String } => "Missing task payload `{name}`. The most likely cause is that a BESL mesh shader read a task-payload array that the host did not bind before execution, or that a task shader read an element before it wrote it.",
	TaskPayloadIndexOutOfBounds { name: String, index: usize, count: usize } => "Task payload `{name}` index {index} exceeds {count} bound elements. The most likely cause is that the host supplied fewer task-payload values than the mesh shader reads.",
	TaskPayloadOutputIndexOutOfBounds { name: String, index: usize, count: usize } => "Task payload output `{name}` index {index} exceeds {count} declared elements. The most likely cause is that the task shader wrote beyond its payload declaration.",
	MeshOutputIndexOutOfBounds { kind: &'static str, index: usize, count: usize } => "Mesh {kind} output index {index} exceeds {count} declared outputs. The most likely cause is that the shader wrote beyond the counts supplied to `set_mesh_output_counts`.",
	MeshOutputCountLimitExceeded { kind: &'static str, requested: u32, limit: u32 } => "Mesh {kind} output count {requested} exceeds the configured limit of {limit}. The most likely cause is that the shader requested more mesh output storage than the host allows.",
	TaskMeshOutputCountLimitExceeded { requested: u32, limit: u32 } => "Task mesh output count {requested} exceeds the configured limit of {limit}. The most likely cause is that the shader requested more mesh workgroups than the host allows.",
	StorageLimitExceeded { kind: &'static str, requested: usize, limit: usize } => "VM {kind} storage count {requested} exceeds the limit of {limit}. The most likely cause is an oversized workgroup, task payload, or stage output declaration. Lower the declared element count.",
	DivergentWorkgroupBarrier { lane: usize, expected_instruction: usize, found_instruction: Option<usize> } => { |f|
		fmt_divergent(
			f,
			"workgroup barrier",
			*lane,
			*expected_instruction,
			*found_instruction,
			(
				"that workgroup invocations reached different barriers in the same synchronization phase",
				"that task control flow skipped a barrier reached by peer invocations",
			),
		)
	},
	InvalidSubgroupSize { size: u32 } => "Invalid subgroup size {size}. The most likely cause is that `ExecutionConfig::subgroup_size` is zero or more than 128 subgroup lanes.",
	DivergentSubgroupCollective { lane: usize, expected_instruction: usize, found_instruction: Option<usize> } => { |f|
		fmt_divergent(
			f,
			"subgroup collective",
			*lane,
			*expected_instruction,
			*found_instruction,
			(
				"that subgroup lanes reached different collective operations in the same synchronization phase",
				"that subgroup control flow skipped a collective reached by peer lanes",
			),
		)
	},
	DivergentScreenDerivative { lane: usize, expected_instruction: usize, found_instruction: Option<usize> } => { |f|
		fmt_divergent(
			f,
			"screen derivative",
			*lane,
			*expected_instruction,
			*found_instruction,
			(
				"calling `dfdx`, `dfdy`, or `fwidth` inside non-uniform control flow where lanes of a 2x2 pixel quad took different branches",
				"calling `dfdx`, `dfdy`, or `fwidth` after a peer lane in the same 2x2 pixel quad returned or discarded",
			),
		)
	},
	DivergentSubgroupBroadcastLane { lane: usize, expected: u32, found: u32 } => "Divergent subgroup broadcast lane in lane {lane}: expected source {expected} but found {found}. The most likely cause is that subgroup lanes selected different broadcast sources.",
	SubgroupBroadcastLaneOutOfRange { source_lane: u32, subgroup_size: u32 } => "Subgroup broadcast source lane {source_lane} is outside subgroup size {subgroup_size}. The most likely cause is that the shader selected a lane that is not active in this subgroup.",
	DivergentSubgroupShuffleMask { lane: usize, expected: u32, found: u32 } => "Divergent subgroup shuffle mask in lane {lane}: expected {expected} but found {found}. The most likely cause is that subgroup lanes passed different masks to the same shuffle.",
	SubgroupShuffleSourceInactive { lane: usize, source_lane: u32 } => "Subgroup shuffle in lane {lane} reads lane {source_lane}, which is not active in this subgroup. The most likely cause is a mask that reaches past the subgroup's active lanes.",
	MissingSpecialization { name: String } => "Missing specialization `{name}`. The most likely cause is that the host did not provide a value for a specialization used by the BESL program.",
	InstructionLimitExceeded { limit: usize } => "VM instruction limit {limit} exceeded. The most likely cause is that the BESL program contains an unbounded loop or needs a larger explicit execution budget.",
	CallDepthLimitExceeded { limit: usize } => "VM call-depth limit {limit} exceeded. The most likely cause is that the BESL program recurses without reaching a base case.",
	CallArgumentMismatch { expected: usize, found: usize } => "Function call argument mismatch: expected {expected} arguments but found {found}. The most likely cause is that the BESL function call does not match the declared parameter list.",
	BufferAccessOutOfBounds { offset: usize, size: usize, buffer_size: usize } => "Buffer access out of bounds at byte {offset} for {size} bytes in a {buffer_size} byte buffer. The most likely cause is that the bound buffer does not match the compiled BESL buffer layout.",
	BufferArrayIndexOutOfBounds { index: usize, count: usize } => "Buffer array index {index} is out of bounds for {count} elements. The most likely cause is that the BESL program indexed a buffer array member outside its declared length.",
	TextureAccessOutOfBounds { x: u32, y: u32, z: u32, width: u32, height: u32, depth: u32 } => "Texture access out of bounds at ({x}, {y}, {z}) in a {width}x{height}x{depth} texture. The most likely cause is that the BESL program fetched a texel outside the bound texture dimensions.",
	InvalidTextureDimensions { width: u32, height: u32, depth: u32 } => "Invalid texture dimensions {width}x{height}x{depth}. The most likely cause is that the host created a texture with a zero dimension.",
	TextureTexelCountOverflow { width: u32, height: u32, depth: u32 } => "Texture dimensions {width}x{height}x{depth} are too large. The most likely cause is that their texel count exceeds addressable CPU memory.",
	TextureFormatMismatch { expected: &'static str, found: &'static str } => "Texture format mismatch: expected `{expected}` but found `{found}`. The most likely cause is that the same CPU texture was used for incompatible float and integer shader operations.",
	InvalidLiteral { value: String, value_type: String } => "Invalid literal `{value}` for `{value_type}`. The most likely cause is that the literal cannot be parsed as the target BESL scalar type.",
	ArithmeticError { message: String } => "Invalid arithmetic operation. {message}. The most likely cause is that the BESL program evaluated an unsupported numeric operation such as division or modulo by zero.",
	TypeMismatch { expected: String, found: String } => "Type mismatch: expected `{expected}` but found `{found}`. The most likely cause is that the BESL assignment mixes incompatible scalar types.",
	UninitializedRegister { register: usize } => "Uninitialized register {register}. The most likely cause is that the VM tried to use a register before any instruction wrote a value into it.",
	UninitializedLocal { local: usize } => "Uninitialized local {local}. The most likely cause is that the BESL program read a local variable before assigning a value to it.",
	InvalidRayInterval { t_min: String, t_max: String } => "Ray query interval from {t_min} to {t_max} is invalid. The most likely cause is a negative or NaN `t_min`, or a `t_max` below `t_min`, for which the GPU result is undefined. Pass a `t_min` of zero or more and a `t_max` of `t_min` or more.",
	InvokeOutsideRayGeneration => "`invoke` ran outside a ray generation shader. The most likely cause is a compute or closest-hit shader that calls `invoke`, which only a ray generation shader traced with `RayTracingPipeline::trace_rays` can call. Move the call to the pipeline's ray generation shader.",
	RecordOutOfRange { record: u32, count: usize } => "Hit record {record} is outside the shader binding table's {count} records. The most likely cause is an instance hit group offset or geometry index that reaches past the table, which the GPU doesn't check. Write a record for every geometry the scene's instances reach, or lower the instance's hit group offset.",
	HitGroupOutOfRange { record: usize, hit_group: u32, count: usize } => "Shader binding table record {record} names hit group {hit_group}, but the pipeline has {count}. The most likely cause is a table written for another pipeline. Name only hit groups below {count}.",
	PayloadMismatch { hit_group: usize, expected: String, found: String } => "Hit group {hit_group} takes payload `{found}`, but the ray generation shader passes `{expected}` to `invoke`. The most likely cause is a payload struct whose name, members, or member order differs between the shaders. Declare the payload once, in a module that every shader of the pipeline uses.",
	NotAClosestHitShader { hit_group: usize } => "Hit group {hit_group} isn't a closest-hit shader. The most likely cause is a program whose `main` doesn't take and return a payload. Give the hit group a `main` of the form `main: fn (input: StageInput, payload: P) -> P`.",
	NotARayGenerationShader => "The ray generation program is a closest-hit shader. The most likely cause is that the programs passed to `RayTracingPipeline::new` are swapped. Pass the program whose `main` takes no payload first.",
	RayTracingInputUnavailable { name: &'static str } => "`{name}` has no value in this invocation. The most likely cause is a shader that reads a ray tracing input in another stage. Read launch values only in ray generation shaders, and hit values only in the closest hits that `invoke` runs.",
	/// A tile value or an output write ran in an invocation that isn't part of a tile stage.
	TileInputUnavailable { name: &'static str } => "`{name}` has no value in this invocation. The most likely cause is a test that runs a tile shader without a tile. Set `ExecutionConfig::tile` for the run.",
	/// A tile stage wrote an output outside the tile it runs in.
	TileWriteOutsideTile { pixel: [u32; 2], tile: [u32; 2], size: u32 } => (
		"A tile shader wrote pixel ({}, {}) outside its {size}x{size} tile at ({}, {}). The most likely cause is a pixel computed from another tile's position or the wrong `workgroup` in the shader's `.besl.bead` file. Write only pixels of the tile that the invocation's workgroup covers, and size `workgroup` so the threads of one tile cover it.",
		pixel[0],
		pixel[1],
		tile[0],
		tile[1]
	),
	RayTracingInClosestHit { hit_group: usize } => "The closest hit of hit group {hit_group} calls `invoke`, `intersect`, or `trace_occlusion`. The most likely cause is a closest hit that traces rays itself, which closest-hit shaders can't do. Return what the hit needs in the payload, and trace those rays from the ray generation shader.",
	/// A ray tracing pipeline's program whose `main` returns `| ()`. `hit_group` is `None` for the ray generation
	/// program.
	BailingRayTracingMain { hit_group: Option<usize> } => { |f| fmt_bailing_rt_main(f, *hit_group) },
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

impl std::error::Error for VmError {}
