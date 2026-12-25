//! CPU buffer storage that implements VM packed-memory layouts.

use super::super::*;
use super::value::read_lanes;

/// The most steps a [`Place`] holds: an element, a member, an element of it, and the fields of nested structs.
const MAX_PLACE_STEPS: usize = 8;

/// One step of a [`Place`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step<'a> {
	Member(&'a str),
	Element(usize),
}

/// The `Place` struct names one value inside a [`Buffer`], the way a shader expression names it after the binding, so
/// a test reads and writes the value the shader does.
///
/// Start from a member name or an element index and chain the rest. For the shader's `result.count`, the place is
/// `"count"`; for `items.items[1].value`, `Place::from("items").at(1).member("value")`; and for element 3 of a
/// runtime array `instances[3].sprite_id`, `Place::from(3).member("sprite_id")`. A member name or an index alone
/// converts, so the first two steps need no `Place`.
///
/// Next, pass the place to [`Buffer::read`], [`Buffer::read_as`], or [`Buffer::write`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place<'a> {
	steps: [Step<'a>; MAX_PLACE_STEPS],
	/// The steps taken, which exceeds `MAX_PLACE_STEPS` for a place too deep to hold.
	len: usize,
}

impl<'a> Place<'a> {
	const fn start(step: Step<'a>) -> Self {
		Self {
			steps: [step; MAX_PLACE_STEPS],
			len: 1,
		}
	}

	/// Steps into member or struct field `name` of the place.
	pub const fn member(self, name: &'a str) -> Self {
		self.step(Step::Member(name))
	}

	/// Steps into element `index` of the place, an array member.
	pub const fn at(self, index: usize) -> Self {
		self.step(Step::Element(index))
	}

	const fn step(mut self, step: Step<'a>) -> Self {
		if self.len < MAX_PLACE_STEPS {
			self.steps[self.len] = step;
		}
		// Counting a step that didn't fit lets `Buffer` report the place instead of reading a shorter one.
		self.len += 1;
		self
	}
}

impl<'a> From<&'a str> for Place<'a> {
	/// Names member `name` of a buffer.
	fn from(name: &'a str) -> Self {
		Self::start(Step::Member(name))
	}
}

impl From<usize> for Place<'_> {
	/// Names element `index` of an array buffer.
	fn from(index: usize) -> Self {
		Self::start(Step::Element(index))
	}
}

/// The largest CPU buffer the VM will lay out or allocate (64 MiB), enough for every engine buffer while stopping
/// multi-gigabyte OOM allocations.
pub(in super::super) const MAX_BUFFER_BYTE_SIZE: usize = 64 * 1024 * 1024;

/// The `Buffer` struct provides mutable CPU storage for binding structured host data to a VM invocation.
#[derive(Debug)]
pub struct Buffer {
	layout: BufferLayout,
	data: Vec<u8>,
}

impl Buffer {
	/// Allocates one buffer value, or every element of a fixed-size array buffer.
	pub fn new(layout: BufferLayout) -> Self {
		let element_count = layout.element_count.unwrap_or(1);
		Self::new_array(layout, element_count)
			.expect("Invalid VM buffer size. The most likely cause is a layout that skipped compile-time size validation.")
	}

	/// Allocates contiguous storage for `element_count` instances of one runtime buffer element layout.
	///
	/// Next, initialize its elements with [`Self::write`] before binding the buffer.
	pub(in super::super) fn new_array(layout: BufferLayout, element_count: usize) -> Result<Self, VmError> {
		let byte_count = layout
			.size()
			.checked_mul(element_count)
			.filter(|&bytes| bytes <= MAX_BUFFER_BYTE_SIZE)
			.ok_or_else(|| VmError::UnsupportedBufferLayout {
				message: format!(
					"Buffer storage exceeds the VM limit of {MAX_BUFFER_BYTE_SIZE} bytes. The most likely cause is an oversized buffer or element count. Use a smaller element count."
				),
			})?;
		let mut data = Vec::new();
		data.try_reserve_exact(byte_count).map_err(|_| VmError::UnsupportedBufferLayout {
			message: format!(
				"Failed to allocate {byte_count} bytes for VM buffer storage. The most likely cause is insufficient memory for the requested buffer size. Use a smaller buffer."
			),
		})?;
		data.resize(byte_count, 0);
		Ok(Self { layout, data })
	}

	pub fn bytes(&self) -> &[u8] {
		&self.data
	}

	/// Overwrites the buffer's raw storage with `bytes`, checking that the length matches the buffer's byte size.
	pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), VmError> {
		if bytes.len() != self.data.len() {
			return Err(VmError::UnsupportedBufferLayout {
				message: format!(
					"Expected {} bytes for VM buffer, received {}",
					self.data.len(),
					bytes.len()
				),
			});
		}
		self.data.copy_from_slice(bytes);
		Ok(())
	}

	/// Reads the value at `place`.
	///
	/// To get the value as a Rust type, such as `u32` or `[f32; 4]`, call [`Self::read_as`].
	pub fn read<'p>(&self, place: impl Into<Place<'p>>) -> Result<Value, VmError> {
		let (offset, value_type) = self.resolve(&place.into())?;
		self.read_value(offset, value_type)
	}

	/// Reads the value at `place` as `T`, the Rust type of its BESL type: a scalar, or an array of scalars for a
	/// vector or matrix.
	pub fn read_as<'p, T: TryFrom<Value, Error = VmError>>(&self, place: impl Into<Place<'p>>) -> Result<T, VmError> {
		self.read(place)?.try_into()
	}

	/// Writes `value` at `place`. The value must have the type the layout gives the place.
	pub fn write<'p>(&mut self, place: impl Into<Place<'p>>, value: Value) -> Result<(), VmError> {
		let (offset, value_type) = self.resolve(&place.into())?;
		let value_type = value_type.clone();
		self.write_value(offset, &value_type, &value)
	}

	/// Returns the byte offset and type of the value `place` names, walking the layout one step at a time.
	fn resolve(&self, place: &Place<'_>) -> Result<(usize, &ValueType), VmError> {
		let invalid = |message: String| VmError::UnsupportedBufferLayout { message };
		if place.len > MAX_PLACE_STEPS {
			return Err(invalid(format!(
				"A place of {} steps is deeper than the {MAX_PLACE_STEPS} a buffer layout can nest",
				place.len
			)));
		}
		let mut steps = place.steps[..place.len].iter().copied().peekable();

		// A buffer whose only member is a fixed array is an array buffer. The shader still names that member, so
		// a place may too.
		if let (Some(alias), Some(Step::Member(name))) = (self.layout.array_member.as_deref(), steps.peek())
			&& alias == *name
		{
			steps.next();
		}

		// The element of an array buffer. A buffer that isn't an array holds its members at offset zero.
		let element = match steps.peek() {
			Some(Step::Element(index)) => {
				let offset = self.array_element_offset(*index)?;
				steps.next();
				Some(offset)
			}
			_ => None,
		};
		let mut offset = element.unwrap_or(0);
		let mut value_type = match &self.layout.element {
			// A scalar or vector element is a value by itself, and nothing but its index names it.
			Some(value_type) if element.is_some() => value_type,
			Some(_) => {
				return Err(invalid(
					"An array of scalars or vectors requires an element index".to_string(),
				));
			}
			None => {
				let Some(Step::Member(name)) = steps.next() else {
					return Err(invalid(
						"The place stops at a whole struct or steps into an element that isn't an array. Name one of its members"
							.to_string(),
					));
				};
				let member = self.member_layout(name)?;
				match steps.peek() {
					Some(Step::Element(index)) => {
						offset += member.element_offset(*index)?;
						steps.next();
					}
					_ if member.count() != 1 => {
						return Err(invalid(format!("Array member `{name}` requires an element index")));
					}
					_ => offset += member.offset(),
				}
				member.value_type()
			}
		};

		// The fields of nested structs. An array field of a nested struct is an array value whose fields are its
		// elements, `value_0` first, so an element step selects one of those fields.
		for step in steps {
			let field = match step {
				Step::Member(name) => value_type.field(name).ok_or_else(|| VmError::UnknownBufferMember {
					member: format!("{}.{name}", value_type.name()),
				})?,
				Step::Element(index) => {
					let elements = value_type.array_elements().ok_or_else(|| {
						invalid(format!(
							"A `{}` has no elements to index. Index only array members, array fields, and array buffers",
							value_type.name()
						))
					})?;
					elements.get(index).ok_or(VmError::BufferArrayIndexOutOfBounds {
						index,
						count: elements.len(),
					})?
				}
			};
			offset += field.offset();
			value_type = field.value_type();
		}
		Ok((offset, value_type))
	}

	/// Reads a value at `offset` directly into `dst` without constructing an intermediate [`Value`] for scalars and vectors.
	#[inline]
	pub(in super::super) fn read_slot(
		&self,
		offset: usize,
		value_type: &ValueType,
		large_values: &mut Vec<Value>,
		dst: &mut SlotValue,
	) -> Result<(), VmError> {
		let bytes = self.read_bytes(offset, value_type.size())?;
		macro_rules! read_inline {
			(scalars: [$($s:ident => $st:ty),+], vecs: [$($v:ident),+]) => {
				match value_type {
					$(ValueType::$s => SlotValue::$s(<$st>::from_ne(bytes)),)+
					$(ValueType::$v => SlotValue::$v(read_lanes(bytes)),)+
					_ => {
						let value = self.read_value(offset, value_type)?;
						SlotValue::write_owned(dst, value, large_values);
						return Ok(());
					}
				}
			};
		}
		*dst = read_inline!(
			scalars: [U8 => u8, U16 => u16, U32 => u32, I32 => i32, F16 => f16, F32 => f32],
			vecs: [Vec2U16, Vec4U16, Vec2I, Vec2U, Vec3U, Vec4U, Vec2F16, Vec3F16, Vec4F16, Vec2F, Vec3F, Vec4F]
		);
		Ok(())
	}

	/// Writes a [`SlotValue`] at `offset` directly without constructing an intermediate [`Value`] for scalars and vectors.
	#[inline]
	pub(in super::super) fn write_slot(
		&mut self,
		offset: usize,
		value_type: &ValueType,
		value: SlotValue,
		large_values: &[Value],
	) -> Result<(), VmError> {
		macro_rules! write_inline {
			(scalars: [$($s:ident),+], vecs: [$($v:ident),+]) => {
				match (value, value_type) {
					$((SlotValue::$s(v), ValueType::$s) => write_lanes(self, offset, &[v]),)+
					$((SlotValue::$v(v), ValueType::$v) => write_lanes(self, offset, &v),)+
					(SlotValue::Large(index), _) => self.write_value(offset, value_type, &large_values[index as usize]),
					(SlotValue::Uninit, _) => Err(VmError::UninitializedRegister { register: 0 }),
					(other, _) => Err(VmError::mismatch(value_type.name(), other.value_type(large_values).name())),
				}
			};
		}
		write_inline!(
			scalars: [U8, U16, U32, I32, F16, F32],
			vecs: [Vec2U16, Vec4U16, Vec2I, Vec2U, Vec3U, Vec4U, Vec2F16, Vec3F16, Vec4F16, Vec2F, Vec3F, Vec4F]
		)
	}

	pub(in super::super) fn read_value(&self, offset: usize, value_type: &ValueType) -> Result<Value, VmError> {
		let bytes = self.read_bytes(offset, value_type.size())?;
		macro_rules! read_packed {
			(scalars: [$($s:ident => $st:ty),+], vecs: [$($v:ident),+]) => {
				match value_type {
					$(ValueType::$s => Value::$s(<$st>::from_ne(bytes)),)+
					$(ValueType::$v => Value::$v(read_lanes(bytes)),)+
					ValueType::Struct(layout) => {
						// Mapping the field slice keeps the iterator's exact length, so the fields read straight into one
						// allocation. Reads have no side effects, so the first failure is returned after the remaining fields.
						let mut error = None;
						let values = layout
							.fields
							.iter()
							.map(|field| {
								self.read_value(offset + field.offset(), field.value_type())
									.unwrap_or_else(|failure| {
										error.get_or_insert(failure);
										Value::Bool(false)
									})
							})
							.collect();
						if let Some(error) = error {
							return Err(error);
						}
						Value::Struct {
							value_type: value_type.clone(),
							fields: values,
						}
					}
					// A linked program packs `bool` members into bytes, so no layout holds one.
					_ => {
						return Err(VmError::UnsupportedBufferLayout {
							message: format!("A `{}` can't be stored in CPU buffer memory", value_type.name()),
						});
					}
				}
			};
		}
		Ok(read_packed!(
			scalars: [U8 => u8, U16 => u16, U32 => u32, I32 => i32, F16 => f16, F32 => f32],
			vecs: [Vec2U16, Vec4U16, Vec2I, Vec2U, Vec3U, Vec4U, Vec2F16, Vec3F16, Vec4F16, Vec2F, Vec3F, Vec4F, Mat4F, Mat4x3F]
		))
	}

	pub(in super::super) fn write_value(&mut self, offset: usize, value_type: &ValueType, value: &Value) -> Result<(), VmError> {
		if !value.matches_type(value_type) {
			return Err(VmError::mismatch(value_type.name(), value.value_type().name()));
		}
		macro_rules! write_packed {
			(scalars: [$($s:ident),+], vecs: [$($v:ident),+]) => {
				match value {
					$(Value::$s(v) => write_lanes(self, offset, std::slice::from_ref(v)),)+
					$(Value::$v(v) => write_lanes(self, offset, v),)+
					Value::Bool(_) | Value::Resource { .. } => Err(VmError::UnsupportedBufferLayout {
						message: format!("A `{}` can't be written into CPU buffer memory", value_type.name()),
					}),
					Value::Struct { fields, .. } => {
						let ValueType::Struct(layout) = value_type else {
							unreachable!("Struct values are validated before writing")
						};
						for (field, field_layout) in fields.iter().zip(&layout.fields) {
							self.write_value(offset + field_layout.offset(), field_layout.value_type(), field)?;
						}
						Ok(())
					}
				}
			};
		}
		write_packed!(
			scalars: [U8, U16, U32, I32, F16, F32],
			vecs: [Vec2U16, Vec4U16, Vec2I, Vec2U, Vec3U, Vec4U, Vec2F16, Vec3F16, Vec4F16, Vec2F, Vec3F, Vec4F, Mat4F, Mat4x3F]
		)
	}

	fn read_bytes(&self, offset: usize, size: usize) -> Result<&[u8], VmError> {
		self.data.get(offset..offset + size).ok_or(VmError::BufferAccessOutOfBounds {
			offset,
			size,
			buffer_size: self.data.len(),
		})
	}

	/// Borrows `size` writable bytes at `offset`, or reports the out-of-bounds access.
	pub(in super::super) fn bytes_mut(&mut self, offset: usize, size: usize) -> Result<&mut [u8], VmError> {
		let buffer_size = self.data.len();
		self.data
			.get_mut(offset..offset + size)
			.ok_or(VmError::BufferAccessOutOfBounds {
				offset,
				size,
				buffer_size,
			})
	}

	fn member_layout(&self, member_name: &str) -> Result<&BufferMemberLayout, VmError> {
		self.layout.member(member_name).ok_or_else(|| VmError::UnknownBufferMember {
			member: member_name.to_string(),
		})
	}

	fn array_element_offset(&self, index: usize) -> Result<usize, VmError> {
		let count = self.data.len().checked_div(self.layout.size()).unwrap_or(0);
		if index >= count {
			return Err(VmError::BufferArrayIndexOutOfBounds { index, count });
		}
		Ok(self.layout.size() * index)
	}
}

/// Encodes packed lanes at `offset` after checking the whole destination range once.
fn write_lanes<T: Scalar>(buffer: &mut Buffer, offset: usize, values: &[T]) -> Result<(), VmError> {
	let bytes = buffer.bytes_mut(offset, values.len() * T::SIZE)?;
	for (chunk, value) in bytes.chunks_exact_mut(T::SIZE).zip(values) {
		value.to_ne(chunk);
	}
	Ok(())
}
