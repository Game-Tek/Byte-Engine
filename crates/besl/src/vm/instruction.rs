//! Private instruction and operator types shared by lowering and execution.

use super::{ResourceSlot, Sampler, StageValue, Value, ValueType};

/// The `Instruction` enum is one VM operation. Lowering pushes it and execution dispatches it by group, so each
/// group handler can match its own sub-enum exhaustively.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Instruction {
	Value(ValueInstruction),
	Numeric(NumericInstruction),
	Local(LocalInstruction),
	Workgroup(WorkgroupInstruction),
	MeshOutput(MeshOutputInstruction),
	Buffer(BufferInstruction),
	Stage(StageInstruction),
	Texture(TextureInstruction),
	Image(ImageInstruction),
	Control(ControlInstruction),
	RayTracing(RayTracingInstruction),
	/// Builds a ballot mask from every subgroup lane's `predicate`. Under workgroup scheduling it suspends the lane
	/// until the whole subgroup arrives.
	SubgroupBallot {
		register: usize,
		predicate: usize,
	},
	/// Counts the subgroup lanes below the reading lane whose `predicate` is true. It suspends like
	/// [`Self::SubgroupBallot`].
	SubgroupExclusiveCount {
		register: usize,
		predicate: usize,
	},
	/// Copies the `u32` or `f32` in `value` from the subgroup lane selected by `source_lane`.
	SubgroupBroadcast {
		register: usize,
		value: usize,
		source_lane: usize,
	},
	/// Copies the `f32` in `value` from the subgroup lane whose index is the reading lane's index XOR `mask`.
	SubgroupShuffleXor {
		register: usize,
		value: usize,
		mask: usize,
	},
	WorkgroupBarrier,
}

/// The `StageInstruction` enum reads a stage's inputs and writes its outputs, which
/// [`DescriptorBindings`](super::DescriptorBindings) keeps as values.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum StageInstruction {
	/// Loads the input the host set, which must hold a `value_type`.
	LoadInput {
		register: usize,
		input: StageValue,
		value_type: ValueType,
	},
	/// Stores `value` in element `index` of an output of `count` elements, or in the only element of a plain output.
	StoreOutput {
		output: StageValue,
		index: Option<usize>,
		count: usize,
		value: usize,
	},
}

/// Lets lowering emit any instruction group directly, through `impl Into<Instruction>`.
macro_rules! instruction_groups {
	($($group:ident => $variant:ident),+ $(,)?) => {
		$(impl From<$group> for Instruction {
			fn from(instruction: $group) -> Self {
				Self::$variant(instruction)
			}
		})+
	};
}

instruction_groups!(
	ValueInstruction => Value,
	NumericInstruction => Numeric,
	LocalInstruction => Local,
	WorkgroupInstruction => Workgroup,
	MeshOutputInstruction => MeshOutput,
	BufferInstruction => Buffer,
	StageInstruction => Stage,
	TextureInstruction => Texture,
	ImageInstruction => Image,
	ControlInstruction => Control,
	RayTracingInstruction => RayTracing,
);

/// The `ValueInstruction` enum groups the instructions that load literals and resource handles, or build and take
/// apart aggregate register values.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum ValueInstruction {
	LoadLiteral {
		register: usize,
		value: Value,
	},
	LoadResourceIndexed {
		register: usize,
		slot: ResourceSlot,
		index: usize,
		count: usize,
		value_type: ValueType,
	},
	Construct {
		register: usize,
		value_type: ValueType,
		components: Vec<usize>,
	},
	/// Copies the member or element of `source` that `selector` picks.
	Extract {
		register: usize,
		source: usize,
		selector: Selector,
		value_type: ValueType,
	},
	/// Copies `source` with the member or element that `selector` picks replaced by `value`, the inverse of `Extract`.
	Insert {
		register: usize,
		source: usize,
		selector: Selector,
		value: usize,
	},
}

/// The `Selector` enum picks the member or element of an aggregate value that an extract or insert reads or replaces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Selector {
	/// The member or component at a fixed position.
	Member(usize),
	/// The element whose index the `index` register holds, among `count` elements.
	Element { index: usize, count: usize },
}

/// The `NumericInstruction` enum groups the pure arithmetic, comparison, and math-library instructions. Each reads its
/// operand registers and writes one result register.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum NumericInstruction {
	Arithmetic {
		register: usize,
		operator: ArithmeticOperator,
		left: usize,
		right: usize,
	},
	Compare {
		register: usize,
		operator: ComparisonOperator,
		left: usize,
		right: usize,
	},
	DotProduct {
		register: usize,
		left: usize,
		right: usize,
	},
	CrossProduct {
		register: usize,
		left: usize,
		right: usize,
	},
	Length {
		register: usize,
		value: usize,
	},
	Normalize {
		register: usize,
		value: usize,
	},
	Reflect {
		register: usize,
		incident: usize,
		normal: usize,
	},
	UnaryScalar {
		register: usize,
		operator: ScalarUnaryOperator,
		value: usize,
	},
	FloatPredicate {
		register: usize,
		predicate: FloatPredicate,
		value: usize,
	},
	RoundToVec2I {
		register: usize,
		value: usize,
	},
	BinaryScalar {
		register: usize,
		operator: ScalarBinaryOperator,
		left: usize,
		right: usize,
	},
	TernaryScalar {
		register: usize,
		operator: ScalarTernaryOperator,
		first: usize,
		second: usize,
		third: usize,
	},
}

/// The `LocalInstruction` enum groups the frame-local storage, invocation builtin, and non-suspending subgroup mask
/// instructions.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum LocalInstruction {
	LoadLocal {
		register: usize,
		local: usize,
	},
	StoreLocal {
		local: usize,
		register: usize,
	},
	/// Writes one invocation builtin, such as the thread index, into `register`.
	LoadBuiltin {
		register: usize,
		builtin: InvocationBuiltin,
	},
	/// Reduces the ballot `mask` to one scalar with `operator`.
	SubgroupMask {
		register: usize,
		operator: SubgroupMaskOperator,
		mask: usize,
	},
	SubgroupBallotAndNot {
		register: usize,
		mask: usize,
		removed: usize,
	},
}

/// The `WorkgroupInstruction` enum groups the task-payload and workgroup-shared storage instructions.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum WorkgroupInstruction {
	LoadTaskPayload {
		register: usize,
		name: String,
		index: usize,
		count: usize,
		value_type: ValueType,
	},
	StoreTaskPayload {
		name: String,
		index: usize,
		count: usize,
		value: usize,
	},
	LoadWorkgroup {
		register: usize,
		name: String,
		index: Option<usize>,
		count: usize,
	},
	StoreWorkgroup {
		name: String,
		index: Option<usize>,
		count: usize,
		value: usize,
	},
	AtomicWorkgroup {
		register: usize,
		operation: AtomicOperation,
		name: String,
		index: Option<usize>,
		count: usize,
		value: usize,
	},
	AtomicCompareExchangeWorkgroup {
		register: usize,
		name: String,
		index: Option<usize>,
		count: usize,
		expected: usize,
		desired: usize,
	},
	SetTaskMeshOutputCount {
		count: usize,
	},
}

/// The `MeshOutputInstruction` enum groups the instructions that write the bound mesh-shader output capture. Each
/// variant names the output it sets.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum MeshOutputInstruction {
	Counts { vertex_count: usize, primitive_count: usize },
	VertexPosition { index: usize, position: usize },
	Triangle { index: usize, triangle: usize },
	PrimitiveRenderTargetArrayIndex { index: usize, array_index: usize },
}

/// The `BufferAccess` struct locates the value a buffer instruction reads or writes: `offset` bytes into the buffer
/// bound at `slot`, plus `stride` bytes for each element of the index in the `index` register, when it has one.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct BufferAccess {
	pub(super) slot: ResourceSlot,
	pub(super) offset: usize,
	pub(super) stride: usize,
	/// The number of elements an index selects from, or `None` for the length of the buffer bound at execution.
	pub(super) count: Option<usize>,
	pub(super) index: Option<usize>,
	pub(super) value_type: ValueType,
}

/// The `BufferInstruction` enum groups the reads, writes, and atomics against bound buffers and push constants.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum BufferInstruction {
	Load {
		register: usize,
		access: BufferAccess,
	},
	Store {
		access: BufferAccess,
		register: usize,
	},
	Atomic {
		register: usize,
		operation: AtomicOperation,
		access: BufferAccess,
		value: usize,
	},
	AtomicCompareExchange {
		register: usize,
		access: BufferAccess,
		expected: usize,
		desired: usize,
	},
}

/// The `TextureInstruction` enum groups the fetch, sample, and size queries against bound textures.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum TextureInstruction {
	/// Fetches one texel of mip zero, from layer zero or from the layer in `layer`.
	FetchTexture {
		register: usize,
		slot: ResourceSlot,
		coord: usize,
		layer: Option<usize>,
		/// Whether the descriptor is an integer texture, whose reads give a `vec4u` with the texel in `x`. Every
		/// texture instruction with this member reads it the same way.
		unsigned: bool,
	},
	/// Reads the first channel of the four texels around a normalized UV in mip zero, in GPU gather order.
	GatherTexture {
		register: usize,
		slot: ResourceSlot,
		uv: usize,
		layer: Option<usize>,
		unsigned: bool,
	},
	SampleTexture {
		register: usize,
		slot: ResourceSlot,
		uv: usize,
		layer: Option<usize>,
		lod: Option<usize>,
		/// The sampler the shader fixes, through a `sampler` declaration or a downsample intrinsic, which replaces the
		/// bound one. `None` reads through the bound sampler.
		sampler: Option<Sampler>,
		unsigned: bool,
	},
	SampleTexture3D {
		register: usize,
		slot: ResourceSlot,
		uvw: usize,
		unsigned: bool,
	},
	TextureSize {
		register: usize,
		slot: ResourceSlot,
	},
}

/// The `ImageInstruction` enum groups the reads, writes, atomics, and bounds guards against bound storage images.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum ImageInstruction {
	ImageSize {
		register: usize,
		slot: ResourceSlot,
	},
	LoadImage {
		register: usize,
		slot: ResourceSlot,
		coord: usize,
	},
	LoadImageU32 {
		register: usize,
		slot: ResourceSlot,
		coord: usize,
	},
	GuardImageBounds {
		slot: ResourceSlot,
		coord: usize,
	},
	/// Applies `operation` to an unsigned storage-image texel and writes the texel's previous value to `register`.
	ImageAtomic {
		operation: AtomicOperation,
		register: usize,
		slot: ResourceSlot,
		coord: usize,
		value: usize,
	},
	WriteImage {
		slot: ResourceSlot,
		coord: usize,
		value: usize,
	},
	/// Writes an unsigned texel of a storage image.
	WriteImageU32 {
		slot: ResourceSlot,
		coord: usize,
		value: usize,
	},
	/// Writes a tile stage's output, bound as an image at its output slot, at a pixel inside the invocation's tile.
	WriteTileOutput {
		slot: ResourceSlot,
		coord: usize,
		value: usize,
	},
}

/// The `ControlInstruction` enum groups the instructions that move the frame's instruction pointer, call functions, or
/// end the frame.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum ControlInstruction {
	JumpIfZero {
		register: usize,
		target: usize,
	},
	Jump {
		target: usize,
	},
	/// Jumps to the target of the case whose label equals the scalar in `register`, or to `default`.
	/// Labels are the value's 32-bit pattern, sorted for binary search. Lowers a BESL `match`.
	Switch {
		register: usize,
		cases: Box<[(u32, usize)]>,
		default: usize,
	},
	Discard,
	Call {
		register: Option<usize>,
		function: usize,
		arguments: Vec<usize>,
	},
	Return {
		register: Option<usize>,
	},
}

/// The `RayTracingInstruction` enum groups the ray queries and the `invoke` calls of ray tracing shaders.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum RayTracingInstruction {
	/// Writes the nearest hit along a ray through the acceleration structure at `slot`, or a miss, as a `Hit` value of
	/// `hit_type`.
	Intersect {
		register: usize,
		slot: ResourceSlot,
		ray: RayOperands,
		hit_type: ValueType,
	},
	/// Writes whether any triangle lies along a ray through the acceleration structure at `slot`.
	TraceOcclusion {
		register: usize,
		slot: ResourceSlot,
		ray: RayOperands,
	},
	/// Runs the closest hit of the `hit` register's record with the `payload` register, and writes the payload it
	/// returns. A miss writes the payload unchanged. `payload_type` is the payload struct, which pipeline creation
	/// matches against the closest hits.
	Invoke {
		register: usize,
		hit: usize,
		payload: usize,
		payload_type: ValueType,
	},
}

/// The `RayOperands` struct names the registers that hold a ray query's mask, ray, and interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RayOperands {
	pub(super) mask: usize,
	pub(super) origin: usize,
	pub(super) direction: usize,
	pub(super) t_min: usize,
	pub(super) t_max: usize,
}

/// The `InvocationBuiltin` enum names the per-invocation values a shader can read: coordinates from its
/// [`ExecutionConfig`](super::ExecutionConfig), and the launch point or hit of a ray tracing invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InvocationBuiltin {
	ThreadIdx,
	ThreadPosition,
	ThreadId,
	ThreadLayer,
	ThreadgroupPosition,
	SubgroupLaneIndex,
	OutputExtent,
	LaunchIndex,
	LaunchSize,
	HitDistance,
	HitCustomIndex,
	HitGeometryIndex,
	HitPrimitiveIndex,
	HitBarycentrics,
	RayOrigin,
	RayDirection,
}

impl InvocationBuiltin {
	/// Names this builtin the way BESL source calls it.
	pub(super) const fn name(self) -> &'static str {
		match self {
			InvocationBuiltin::ThreadIdx => "thread_idx",
			InvocationBuiltin::ThreadPosition => "thread_position",
			InvocationBuiltin::ThreadId => "thread_id",
			InvocationBuiltin::ThreadLayer => "thread_layer",
			InvocationBuiltin::ThreadgroupPosition => "threadgroup_position",
			InvocationBuiltin::SubgroupLaneIndex => "subgroup_lane_index",
			InvocationBuiltin::OutputExtent => "output_extent",
			InvocationBuiltin::LaunchIndex => "launch_index",
			InvocationBuiltin::LaunchSize => "launch_size",
			InvocationBuiltin::HitDistance => "hit_distance",
			InvocationBuiltin::HitCustomIndex => "hit_custom_index",
			InvocationBuiltin::HitGeometryIndex => "hit_geometry_index",
			InvocationBuiltin::HitPrimitiveIndex => "hit_primitive_index",
			InvocationBuiltin::HitBarycentrics => "hit_barycentrics",
			InvocationBuiltin::RayOrigin => "ray_origin",
			InvocationBuiltin::RayDirection => "ray_direction",
		}
	}

	/// Returns the builtin that a zero-argument intrinsic call named `name` reads, if it reads one.
	pub(super) fn from_name(name: &str) -> Option<Self> {
		const ALL: [InvocationBuiltin; 16] = [
			InvocationBuiltin::ThreadIdx,
			InvocationBuiltin::ThreadPosition,
			InvocationBuiltin::ThreadId,
			InvocationBuiltin::ThreadLayer,
			InvocationBuiltin::ThreadgroupPosition,
			InvocationBuiltin::SubgroupLaneIndex,
			InvocationBuiltin::OutputExtent,
			InvocationBuiltin::LaunchIndex,
			InvocationBuiltin::LaunchSize,
			InvocationBuiltin::HitDistance,
			InvocationBuiltin::HitCustomIndex,
			InvocationBuiltin::HitGeometryIndex,
			InvocationBuiltin::HitPrimitiveIndex,
			InvocationBuiltin::HitBarycentrics,
			InvocationBuiltin::RayOrigin,
			InvocationBuiltin::RayDirection,
		];
		ALL.into_iter().find(|builtin| builtin.name() == name)
	}
}

/// The `SubgroupMaskOperator` enum names the scalar reductions of a subgroup ballot mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SubgroupMaskOperator {
	/// Whether any lane bit is set.
	Any,
	/// The index of the lowest set lane bit, or `u32::MAX` when no bit is set.
	FindLsb,
	/// The number of set lane bits.
	Count,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ArithmeticOperator {
	Add,
	Subtract,
	Multiply,
	Divide,
	Modulo,
	ShiftLeft,
	ShiftRight,
	BitwiseAnd,
	BitwiseOr,
	BitwiseXor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ComparisonOperator {
	Equal,
	NotEqual,
	LessThan,
	GreaterThan,
	LessThanOrEqual,
	GreaterThanOrEqual,
}

/// The `AtomicOperation` enum identifies one relaxed read-modify-write operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AtomicOperation {
	Exchange,
	Add,
	Subtract,
	Min,
	Max,
	And,
	Or,
	Xor,
}

/// The `FloatPredicate` enum identifies one IEEE floating-point classification query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FloatPredicate {
	Nan,
	Infinite,
	Finite,
	Normal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScalarUnaryOperator {
	Abs,
	/// -1, 0, or 1 by the value's sign. Both zeros give zero and a NaN stays a NaN.
	Sign,
	Sqrt,
	Exp,
	/// 2 raised to the value.
	Exp2,
	Sin,
	Cos,
	Tan,
	Asin,
	Floor,
	Ceil,
	Round,
	Fract,
	Radians,
	InverseSqrt,
	Log2,
	Fwidth,
	/// The index of the lowest set bit of a `u32`, or `u32::MAX` when no bit is set.
	FindLsb,
	/// The number of set bits of a `u32`.
	BitCount,
	/// The bits of an `f32`, unchanged, as a `u32`.
	FloatBitsToUint,
	/// The `f32` whose bits are a `u32`'s, unchanged.
	UintBitsToFloat,
	/// `-value`. Integers wrap, so negating an unsigned value gives its two's complement.
	Negate,
	/// `!value` of a `bool`.
	LogicalNot,
	/// `~value` of an integer scalar or vector.
	BitwiseNot,
	FromF16ToF32,
	FromU32ToF32,
	FromI32ToF32,
	FromF32ToF16,
	FromU32ToF16,
	FromI32ToF16,
	FromF32ToU32,
	FromF16ToU32,
	FromU8ToU32,
	FromU16ToU32,
	FromU32ToU16,
	FromU32ToU8,
	FromI32ToU32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScalarBinaryOperator {
	Min,
	Max,
	Pow,
	Step,
	Atan2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScalarTernaryOperator {
	Smoothstep,
	Mix,
	Clamp,
	Fma,
}
