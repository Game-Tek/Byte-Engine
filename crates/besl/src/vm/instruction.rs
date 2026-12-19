//! Private instruction and operator types shared by lowering and execution.

use super::{
	ArithmeticOperator, AtomicOperation, ComparisonOperator, FloatPredicate, ResourceSlot, Sampler, ScalarBinaryOperator,
	ScalarTernaryOperator, ScalarUnaryOperator, StageValue, ValueType,
};

/// Sentinel register index indicating no destination or no return value.
pub(super) const NO_REGISTER: u32 = u32::MAX;

/// The `Instruction` enum is one compact 16-byte VM operation stored densely in [`ExecutableFunction::instructions`].
/// Hot scalar, vector, control-flow, call, and buffer operations execute inline; rare or wide operations delegate
/// through [`Instruction::Cold`] into [`ExecutableFunction::cold_instructions`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Instruction {
	LoadF32 { dst: u32, value: f32 },
	LoadU32 { dst: u32, value: u32 },
	LoadI32 { dst: u32, value: i32 },
	LoadBool { dst: u32, value: bool },
	/// Loads a non-inline literal from [`ExecutableFunction::literals`].
	LoadLiteral { dst: u32, index: u32 },
	/// Copies register `src` into register `dst`.
	Move { dst: u32, src: u32 },

	// Specialized scalar arithmetic for the dominant shader types.
	F32Add { dst: u32, left: u32, right: u32 },
	F32Sub { dst: u32, left: u32, right: u32 },
	F32Mul { dst: u32, left: u32, right: u32 },
	F32Div { dst: u32, left: u32, right: u32 },
	U32Add { dst: u32, left: u32, right: u32 },
	U32Sub { dst: u32, left: u32, right: u32 },
	U32Mul { dst: u32, left: u32, right: u32 },
	I32Add { dst: u32, left: u32, right: u32 },
	I32Sub { dst: u32, left: u32, right: u32 },

	// Specialized float-vector arithmetic (elementwise or scalar broadcast).
	Vec2FArith {
		op: ArithmeticOperator,
		dst: u32,
		left: u32,
		right: u32,
	},
	Vec3FArith {
		op: ArithmeticOperator,
		dst: u32,
		left: u32,
		right: u32,
	},
	Vec4FArith {
		op: ArithmeticOperator,
		dst: u32,
		left: u32,
		right: u32,
	},
	/// Generic arithmetic fallback for remaining scalar, vector, broadcast, and matrix types.
	Arithmetic {
		op: ArithmeticOperator,
		dst: u32,
		left: u32,
		right: u32,
	},

	// Specialized and generic comparisons.
	F32Compare {
		op: ComparisonOperator,
		dst: u32,
		left: u32,
		right: u32,
	},
	U32Compare {
		op: ComparisonOperator,
		dst: u32,
		left: u32,
		right: u32,
	},
	I32Compare {
		op: ComparisonOperator,
		dst: u32,
		left: u32,
		right: u32,
	},
	Compare {
		op: ComparisonOperator,
		dst: u32,
		left: u32,
		right: u32,
	},

	UnaryScalar {
		op: ScalarUnaryOperator,
		dst: u32,
		src: u32,
	},
	BinaryScalar {
		op: ScalarBinaryOperator,
		dst: u32,
		left: u32,
		right: u32,
	},
	DotProduct { dst: u32, left: u32, right: u32 },

	/// Extracts a fixed component `index` from a vector register without needing a runtime type check.
	ExtractVector { dst: u32, src: u32, index: u8 },

	Jump { target: u32 },
	JumpIfZero { cond: u32, target: u32 },
	/// Calls `function` with `args_len` caller registers stored at `args_start` in [`ExecutableFunction::call_args`].
	Call {
		dst: u32,
		function: u32,
		args_start: u32,
		args_len: u8,
	},
	/// Returns `src` (or void when `src == NO_REGISTER`).
	Return { src: u32 },

	/// Loads from [`ExecutableFunction::buffer_accesses`][`access`] into `dst`.
	BufferLoad { dst: u32, access: u32 },
	/// Stores `src` into [`ExecutableFunction::buffer_accesses`][`access`].
	BufferStore { src: u32, access: u32 },

	/// Executes [`ExecutableFunction::cold_instructions`][`0`].
	Cold(u32),
}

const _: () = assert!(size_of::<Instruction>() <= 16);

impl Instruction {
	/// If this instruction writes a single destination register `expected`, retargets it to `new_dst` and returns `true`.
	pub(super) fn retarget_dst(&mut self, expected: u32, new_dst: u32) -> bool {
		let dst = match self {
			Instruction::LoadF32 { dst, .. }
			| Instruction::LoadU32 { dst, .. }
			| Instruction::LoadI32 { dst, .. }
			| Instruction::LoadBool { dst, .. }
			| Instruction::LoadLiteral { dst, .. }
			| Instruction::Move { dst, .. }
			| Instruction::F32Add { dst, .. }
			| Instruction::F32Sub { dst, .. }
			| Instruction::F32Mul { dst, .. }
			| Instruction::F32Div { dst, .. }
			| Instruction::U32Add { dst, .. }
			| Instruction::U32Sub { dst, .. }
			| Instruction::U32Mul { dst, .. }
			| Instruction::I32Add { dst, .. }
			| Instruction::I32Sub { dst, .. }
			| Instruction::Vec2FArith { dst, .. }
			| Instruction::Vec3FArith { dst, .. }
			| Instruction::Vec4FArith { dst, .. }
			| Instruction::Arithmetic { dst, .. }
			| Instruction::F32Compare { dst, .. }
			| Instruction::U32Compare { dst, .. }
			| Instruction::I32Compare { dst, .. }
			| Instruction::Compare { dst, .. }
			| Instruction::UnaryScalar { dst, .. }
			| Instruction::BinaryScalar { dst, .. }
			| Instruction::DotProduct { dst, .. }
			| Instruction::ExtractVector { dst, .. }
			| Instruction::BufferLoad { dst, .. } => dst,
			Instruction::Call { dst, .. } if *dst != NO_REGISTER => dst,
			Instruction::Call { .. }
			| Instruction::Jump { .. }
			| Instruction::JumpIfZero { .. }
			| Instruction::Return { .. }
			| Instruction::BufferStore { .. }
			| Instruction::Cold(_) => return false,
		};
		if *dst == expected {
			*dst = new_dst;
			true
		} else {
			false
		}
	}
}

/// The `ScreenDerivativeKind` enum selects which 2x2 pixel quad derivative a fragment invocation evaluates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScreenDerivativeKind {
	/// Horizontal finite difference across the 2x2 pixel quad: `v(x | 1, y) - v(x & !1, y)`.
	Dfdx,
	/// Vertical finite difference across the 2x2 pixel quad: `v(x, y | 1) - v(x, y & !1)`.
	Dfdy,
	/// Manhattan derivative magnitude across the 2x2 pixel quad: `|dfdx(v)| + |dfdy(v)|`.
	Fwidth,
}

/// The `ColdInstruction` enum holds infrequent or wide VM operations out-of-line from the 16-byte [`Instruction`] stream.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum ColdInstruction {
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
	FloatPredicate {
		register: usize,
		predicate: FloatPredicate,
		value: usize,
	},
	RoundToVec2I {
		register: usize,
		value: usize,
	},
	TernaryScalar {
		register: usize,
		operator: ScalarTernaryOperator,
		first: usize,
		second: usize,
		third: usize,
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
	Workgroup(WorkgroupInstruction),
	MeshOutput(MeshOutputInstruction),
	BufferAtomic {
		register: usize,
		operation: AtomicOperation,
		access: BufferAccess,
		value: usize,
	},
	BufferAtomicCompareExchange {
		register: usize,
		access: BufferAccess,
		expected: usize,
		desired: usize,
	},
	Stage(StageInstruction),
	Texture(TextureInstruction),
	Image(ImageInstruction),
	/// Jumps to the target of the case whose label equals the scalar in `register`, or to `default`.
	/// Labels are the value's 32-bit pattern, sorted for binary search. Lowers a BESL `when` on an integer.
	Switch {
		register: usize,
		cases: Box<[(u32, usize)]>,
		default: usize,
	},
	/// `return ();`: ends the invocation without its outputs, unwinding every caller.
	Bail,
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
	/// Evaluates a 2x2 pixel quad derivative (`dfdx`, `dfdy`, or `fwidth`) across peer lanes in `run_workgroup`,
	/// or returns zero in single-lane execution.
	ScreenDerivative {
		register: usize,
		value: usize,
		kind: ScreenDerivativeKind,
	},
	WorkgroupBarrier,
}

/// Lets lowering emit any cold instruction group directly through `impl Into<ColdInstruction>`.
macro_rules! cold_instruction_groups {
	($($group:ident => $variant:ident),+ $(,)?) => {
		$(impl From<$group> for ColdInstruction {
			fn from(instruction: $group) -> Self {
				Self::$variant(instruction)
			}
		})+
	};
}

cold_instruction_groups!(
	WorkgroupInstruction => Workgroup,
	MeshOutputInstruction => MeshOutput,
	StageInstruction => Stage,
	TextureInstruction => Texture,
	ImageInstruction => Image,
	RayTracingInstruction => RayTracing,
);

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

/// The `Selector` enum picks the member or element of an aggregate value that an extract or insert reads or replaces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Selector {
	/// The member or component at a fixed position.
	Member(usize),
	/// The element whose index the `index` register holds, among `count` elements.
	Element { index: usize, count: usize },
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
	/// Writes the width, height, and depth of a `StorageImage3D` to `register`.
	VolumeSize {
		register: usize,
		slot: ResourceSlot,
	},
	/// Loads the texel of a `StorageImage3D` at the `vec3u` in `coord`.
	LoadVolume {
		register: usize,
		slot: ResourceSlot,
		coord: usize,
	},
	/// Writes the texel of a `StorageImage3D` at the `vec3u` in `coord`.
	WriteVolume {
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
	/// Pairs each [`InvocationBuiltin`] with its BESL intrinsic name so both lookup directions stay in lockstep.
	const ALL: [(Self, &'static str); 16] = [
		(Self::ThreadIdx, "thread_idx"),
		(Self::ThreadPosition, "thread_position"),
		(Self::ThreadId, "thread_id"),
		(Self::ThreadLayer, "thread_layer"),
		(Self::ThreadgroupPosition, "threadgroup_position"),
		(Self::SubgroupLaneIndex, "subgroup_lane_index"),
		(Self::OutputExtent, "output_extent"),
		(Self::LaunchIndex, "launch_index"),
		(Self::LaunchSize, "launch_size"),
		(Self::HitDistance, "hit_distance"),
		(Self::HitCustomIndex, "hit_custom_index"),
		(Self::HitGeometryIndex, "hit_geometry_index"),
		(Self::HitPrimitiveIndex, "hit_primitive_index"),
		(Self::HitBarycentrics, "hit_barycentrics"),
		(Self::RayOrigin, "ray_origin"),
		(Self::RayDirection, "ray_direction"),
	];

	/// Names this builtin the way BESL source calls it.
	pub(super) fn name(self) -> &'static str {
		Self::ALL
			.into_iter()
			.find_map(|(builtin, name)| (builtin == self).then_some(name))
			.expect("Every InvocationBuiltin has a Self::ALL entry")
	}

	/// Returns the builtin that a zero-argument intrinsic call named `name` reads, if it reads one.
	pub(super) fn from_name(name: &str) -> Option<Self> {
		Self::ALL
			.into_iter()
			.find_map(|(builtin, builtin_name)| (builtin_name == name).then_some(builtin))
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
