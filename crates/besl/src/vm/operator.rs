//! The operators of numeric and atomic instructions, which values apply and instructions name.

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
