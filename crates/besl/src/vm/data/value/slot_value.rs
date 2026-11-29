//! Compact `Copy` register-slot values backed by a frame-local pool for large aggregates.

use super::*;

/// Generates [`SlotValue`] and its conversions to/from [`Value`] and [`ValueType`] from one canonical list of inline
/// scalar and vector variants, keeping every conversion in lockstep.
macro_rules! define_slot_value {
	($($variant:ident($ty:ty)),+ $(,)?) => {
		/// The `SlotValue` enum stores one VM register value inline for all scalars and vectors, keeping register slots
		/// small (`Copy`, no `Drop`) while spilling matrices, resource handles, and structs into a frame-local `Vec<Value>`.
		#[derive(Clone, Copy, Debug)]
		pub(crate) enum SlotValue {
			Uninit,
			$($variant($ty),)+
			/// Index into `ExecutionFrame::large_values` for `Mat4F`, `Mat4x3F`, `Resource`, and `Struct`.
			Large(u32),
		}

		impl SlotValue {
			/// Stores an owned `Value` into `slot`, reusing the `large_values` entry if `slot` already holds a `Large` value.
			#[inline]
			pub(crate) fn write_owned(slot: &mut Self, value: Value, large_values: &mut Vec<Value>) {
				*slot = match value {
					$(Value::$variant(v) => Self::$variant(v),)+
					large => return Self::write_large_owned(slot, large, large_values),
				};
			}

			/// Copies a borrowed `Value` into `slot`, reusing `large_values` and any existing `Struct` buffers via `clone_from`.
			#[inline]
			pub(crate) fn write_ref(slot: &mut Self, value: &Value, large_values: &mut Vec<Value>) {
				*slot = match value {
					$(&Value::$variant(v) => Self::$variant(v),)+
					large => return Self::write_large_ref(slot, large, large_values),
				};
			}

			/// Converts this slot into an owned [`Value`], cloning from `large_values` when `Large`.
			pub(crate) fn to_value(self, large_values: &[Value], register: usize) -> Result<Value, VmError> {
				Ok(match self {
					Self::Uninit => return Err(VmError::UninitializedRegister { register }),
					$(Self::$variant(v) => Value::$variant(v),)+
					Self::Large(index) => large_values[index as usize].clone(),
				})
			}

			/// Returns the [`ValueType`] of this slot for error reporting.
			#[cold]
			pub(crate) fn value_type(self, large_values: &[Value]) -> ValueType {
				match self {
					Self::Uninit => ValueType::Bool,
					$(Self::$variant(_) => ValueType::$variant,)+
					Self::Large(index) => large_values[index as usize].value_type(),
				}
			}
		}
	};
}

define_slot_value!(
	Bool(bool),
	U8(u8),
	U16(u16),
	U32(u32),
	I32(i32),
	F16(f16),
	F32(f32),
	Vec2U16([u16; 2]),
	Vec4U16([u16; 4]),
	Vec2I([i32; 2]),
	Vec2U([u32; 2]),
	Vec3U([u32; 3]),
	Vec4U([u32; 4]),
	Vec2F16([f16; 2]),
	Vec3F16([f16; 3]),
	Vec4F16([f16; 4]),
	Vec2F([f32; 2]),
	Vec3F([f32; 3]),
	Vec4F([f32; 4]),
);

const _: () = assert!(size_of::<SlotValue>() <= 20);

macro_rules! expect_slot {
	($($name:ident => $variant:ident($ty:ty)),+ $(,)?) => {
		impl SlotValue {
			$(
				#[inline]
				pub(crate) fn $name(self, large_values: &[Value], register: usize) -> Result<$ty, VmError> {
					match self {
						Self::$variant(v) => Ok(v),
						Self::Uninit => Err(VmError::UninitializedRegister { register }),
						other => Err(slot_type_mismatch(&ValueType::$variant, other, large_values)),
					}
				}
			)+
		}
	};
}

expect_slot!(
	expect_bool => Bool(bool),
	expect_u32 => U32(u32),
	expect_f32 => F32(f32),
	expect_vec2u => Vec2U([u32; 2]),
	expect_vec3u => Vec3U([u32; 3]),
	expect_vec4u => Vec4U([u32; 4]),
	expect_vec2f => Vec2F([f32; 2]),
	expect_vec3f => Vec3F([f32; 3]),
	expect_vec4f => Vec4F([f32; 4]),
);

impl SlotValue {
	#[cold]
	#[inline(never)]
	fn write_large_owned(slot: &mut Self, value: Value, large_values: &mut Vec<Value>) {
		if let Self::Large(index) = *slot {
			large_values[index as usize] = value;
		} else {
			*slot = Self::Large(large_values.len() as u32);
			large_values.push(value);
		}
	}

	#[cold]
	#[inline(never)]
	fn write_large_ref(slot: &mut Self, value: &Value, large_values: &mut Vec<Value>) {
		if let Self::Large(index) = *slot {
			large_values[index as usize].clone_from(value);
		} else {
			*slot = Self::Large(large_values.len() as u32);
			large_values.push(value.clone());
		}
	}

	/// Copies register `src` into register `dst`. Inline values are a direct copy; `Large` values copy into `dst`'s
	/// own `large_values` entry so mutating one never aliases the other.
	#[inline]
	pub(crate) fn copy_slot(
		registers: &mut [Self],
		large_values: &mut Vec<Value>,
		dst: usize,
		src: usize,
	) -> Result<(), VmError> {
		match read_slot(registers, src)? {
			Self::Large(src_index) => copy_large_slot(registers, large_values, dst, src, src_index),
			inline => registers[dst] = inline,
		}
		Ok(())
	}

	#[inline]
	pub(crate) fn is_zero(self, large_values: &[Value], register: usize) -> Result<bool, VmError> {
		match self {
			Self::Bool(v) => Ok(!v),
			Self::U32(v) => Ok(v == 0),
			Self::I32(v) => Ok(v == 0),
			Self::F16(v) => Ok(v == f16::from_f32(0.0)),
			Self::F32(v) => Ok(v == 0.0),
			Self::Uninit => Err(VmError::UninitializedRegister { register }),
			other => Err(non_scalar_slot_condition(other, large_values)),
		}
	}
}

#[cold]
#[inline(never)]
fn copy_large_slot(registers: &mut [SlotValue], large_values: &mut Vec<Value>, dst: usize, src: usize, src_index: u32) {
	if dst == src {
		return;
	}
	if let SlotValue::Large(dst_index) = registers[dst] {
		if dst_index != src_index {
			let (dst_idx, src_idx) = (dst_index as usize, src_index as usize);
			if dst_idx < src_idx {
				let (low, high) = large_values.split_at_mut(src_idx);
				low[dst_idx].clone_from(&high[0]);
			} else {
				let (low, high) = large_values.split_at_mut(dst_idx);
				high[0].clone_from(&low[src_idx]);
			}
		}
	} else {
		let cloned = large_values[src_index as usize].clone();
		registers[dst] = SlotValue::Large(large_values.len() as u32);
		large_values.push(cloned);
	}
}

#[cold]
#[inline(never)]
pub(crate) fn slot_type_mismatch(expected: &ValueType, found: SlotValue, large_values: &[Value]) -> VmError {
	type_mismatch(expected, &found.value_type(large_values))
}

#[cold]
#[inline(never)]
fn non_scalar_slot_condition(value: SlotValue, large_values: &[Value]) -> VmError {
	VmError::mismatch("u32, i32, f16, or f32", value.value_type(large_values).name())
}

/// Reads register `register` from `registers`, returning [`VmError::UninitializedRegister`] if out of range or `Uninit`.
#[inline]
pub(crate) fn read_slot(registers: &[SlotValue], register: usize) -> Result<SlotValue, VmError> {
	match registers.get(register).copied() {
		Some(SlotValue::Uninit) | None => Err(VmError::UninitializedRegister { register }),
		Some(value) => Ok(value),
	}
}

/// Resolves a dynamic resource slot from `registers` and `large_values`.
#[inline]
pub(crate) fn resolve_slot_resource(
	slot: ResourceSlot,
	registers: &[SlotValue],
	large_values: &[Value],
) -> Result<ResourceSlot, VmError> {
	if !slot.is_dynamic_resource() {
		return Ok(slot);
	}
	match read_slot(registers, slot.slot() as usize)? {
		SlotValue::Large(index) => match &large_values[index as usize] {
			Value::Resource { slot, .. } => Ok(*slot),
			value => Err(VmError::mismatch("resource handle", value.value_type().name())),
		},
		other => Err(VmError::mismatch("resource handle", other.value_type(large_values).name())),
	}
}

/// Reads a `u32` buffer array index from `register` and bounds-checks it against `count`.
#[inline]
pub(crate) fn read_slot_array_index(
	registers: &[SlotValue],
	large_values: &[Value],
	register: usize,
	count: usize,
) -> Result<usize, VmError> {
	let index = read_slot(registers, register)?.expect_u32(large_values, register)? as usize;
	if index >= count {
		return Err(VmError::BufferArrayIndexOutOfBounds { index, count });
	}
	Ok(index)
}
