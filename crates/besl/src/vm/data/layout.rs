//! VM value types and packed-memory layout contracts.

use super::super::*;

/// The `StructLayout` struct describes the name, fields, size, and alignment of a struct [`ValueType`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructLayout {
	pub(in super::super) name: String,
	pub(in super::super) fields: Vec<BufferMemberLayout>,
	/// The struct's size, rounded up to `alignment`.
	pub(in super::super) size: usize,
	/// The largest alignment of the struct's fields.
	pub(in super::super) alignment: usize,
}

/// The `ValueType` enum describes portable BESL values and resource handles used by VM layouts and registers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueType {
	Bool,
	U8,
	U16,
	U32,
	I32,
	F16,
	F32,
	Vec2U16,
	Vec4U16,
	Vec2I,
	Vec3U,
	Vec2U,
	Vec4U,
	Vec2F16,
	Vec3F16,
	Vec4F16,
	Vec2F,
	Vec3F,
	Vec4F,
	Mat4F,
	Mat4x3F,
	Texture2D,
	Texture3D,
	TextureCube,
	TextureCubeArray,
	ArrayTexture2D,
	Struct(Box<StructLayout>),
}

/// Pairs each fieldless [`ValueType`] with its BESL type name. [`ValueType::name`] and [`ValueType::builtin`] both
/// read it, so the two directions cannot drift apart. Add new built-in value types here.
const BUILTIN_VALUE_TYPES: [(&str, ValueType); 26] = [
	("bool", ValueType::Bool),
	("u8", ValueType::U8),
	("u16", ValueType::U16),
	("u32", ValueType::U32),
	("i32", ValueType::I32),
	("f16", ValueType::F16),
	("f32", ValueType::F32),
	("vec2u16", ValueType::Vec2U16),
	("vec4u16", ValueType::Vec4U16),
	("vec2i", ValueType::Vec2I),
	("vec3u", ValueType::Vec3U),
	("vec2u", ValueType::Vec2U),
	("vec4u", ValueType::Vec4U),
	("vec2f16", ValueType::Vec2F16),
	("vec3f16", ValueType::Vec3F16),
	("vec4f16", ValueType::Vec4F16),
	("vec2f", ValueType::Vec2F),
	("vec3f", ValueType::Vec3F),
	("vec4f", ValueType::Vec4F),
	("mat4f", ValueType::Mat4F),
	("mat4x3f", ValueType::Mat4x3F),
	("Texture2D", ValueType::Texture2D),
	("Texture3D", ValueType::Texture3D),
	("TextureCube", ValueType::TextureCube),
	("TextureCubeArray", ValueType::TextureCubeArray),
	("ArrayTexture2D", ValueType::ArrayTexture2D),
];

impl ValueType {
	pub fn size(&self) -> usize {
		match self {
			ValueType::Bool => 1,
			ValueType::U8 => 1,
			ValueType::U16 => 2,
			ValueType::F16 => 2,
			ValueType::U32 | ValueType::I32 | ValueType::F32 => 4,
			ValueType::Vec2U16 => 4,
			ValueType::Vec4U16 => 8,
			ValueType::Vec2I => 8,
			ValueType::Vec2U | ValueType::Vec2F => 8,
			ValueType::Vec3U => 12,
			ValueType::Vec4U | ValueType::Vec4F => 16,
			ValueType::Vec2F16 => 4,
			ValueType::Vec3F16 => 6,
			ValueType::Vec4F16 => 8,
			ValueType::Vec3F => 12,
			ValueType::Mat4F => 64,
			ValueType::Mat4x3F => 48,
			ValueType::Texture2D
			| ValueType::Texture3D
			| ValueType::TextureCube
			| ValueType::TextureCubeArray
			| ValueType::ArrayTexture2D => 0,
			ValueType::Struct(layout) => layout.size,
		}
	}

	/// The byte boundary a value of this type starts on in buffer memory: the alignment of its scalar component, as
	/// the scalar layout that every GPU backend uses for buffers places it.
	pub fn alignment(&self) -> usize {
		match self {
			ValueType::Bool | ValueType::U8 => 1,
			ValueType::U16
			| ValueType::F16
			| ValueType::Vec2U16
			| ValueType::Vec4U16
			| ValueType::Vec2F16
			| ValueType::Vec3F16
			| ValueType::Vec4F16 => 2,
			ValueType::U32
			| ValueType::I32
			| ValueType::F32
			| ValueType::Vec2I
			| ValueType::Vec2U
			| ValueType::Vec3U
			| ValueType::Vec4U
			| ValueType::Vec2F
			| ValueType::Vec3F
			| ValueType::Vec4F
			| ValueType::Mat4F
			| ValueType::Mat4x3F => 4,
			ValueType::Texture2D
			| ValueType::Texture3D
			| ValueType::TextureCube
			| ValueType::TextureCubeArray
			| ValueType::ArrayTexture2D => 1,
			ValueType::Struct(layout) => layout.alignment,
		}
	}

	/// Names this type the way BESL source spells it.
	pub(in super::super) fn name(&self) -> &str {
		match self {
			ValueType::Struct(layout) => &layout.name,
			builtin => {
				BUILTIN_VALUE_TYPES
					.iter()
					.find(|(_, value_type)| value_type == builtin)
					.expect("Every fieldless ValueType has a BUILTIN_VALUE_TYPES entry")
					.0
			}
		}
	}

	/// Resolves a built-in BESL type name, or returns `None` for struct and unknown names.
	pub(in super::super) fn builtin(name: &str) -> Option<Self> {
		BUILTIN_VALUE_TYPES
			.iter()
			.find(|(builtin_name, _)| *builtin_name == name)
			.map(|(_, value_type)| value_type.clone())
	}

	/// Returns the elements of an array value, the `value_0`..`value_N` struct a `T[N]` type resolves to, or `None` for
	/// any other type.
	pub(in super::super) fn array_elements(&self) -> Option<&[BufferMemberLayout]> {
		let ValueType::Struct(layout) = self else {
			return None;
		};
		let fields = &layout.fields;
		let first = fields.first()?;
		fields
			.iter()
			.enumerate()
			.all(|(position, field)| {
				field.name().strip_prefix("value_").and_then(|suffix| suffix.parse::<usize>().ok()) == Some(position)
					&& field.value_type() == first.value_type()
			})
			.then_some(fields.as_slice())
	}

	pub(in super::super) fn field(&self, name: &str) -> Option<&BufferMemberLayout> {
		match self {
			ValueType::Struct(layout) => layout.fields.iter().find(|field| field.name() == name),
			_ => None,
		}
	}
}

/// The `BufferMemberLayout` struct defines how host code addresses one named member in packed VM memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferMemberLayout {
	pub(in super::super) name: String,
	pub(in super::super) offset: usize,
	pub(in super::super) value_type: ValueType,
	pub(in super::super) count: usize,
	pub(in super::super) is_array: bool,
}

impl BufferMemberLayout {
	pub fn name(&self) -> &str {
		&self.name
	}

	pub const fn offset(&self) -> usize {
		self.offset
	}

	pub fn value_type(&self) -> &ValueType {
		&self.value_type
	}

	pub const fn count(&self) -> usize {
		self.count
	}

	pub(super) fn element_offset(&self, index: usize) -> Result<usize, VmError> {
		if index >= self.count {
			return Err(VmError::BufferArrayIndexOutOfBounds {
				index,
				count: self.count,
			});
		}
		self.value_type
			.size()
			.checked_mul(index)
			.and_then(|delta| self.offset.checked_add(delta))
			.ok_or_else(|| VmError::UnsupportedBufferLayout {
				message: "Buffer element offset overflows addressable CPU memory. The most likely cause is an oversized array index or stride. Use a smaller index.".to_string(),
			})
	}
}

/// The `BufferLayout` struct provides the host-visible packed memory contract for one VM buffer binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferLayout {
	pub(in super::super) members: Vec<BufferMemberLayout>,
	pub(in super::super) size: usize,
	/// The element type of a scalar or vector array, such as `u16[]`, which has no named members.
	pub(in super::super) element: Option<ValueType>,
	/// Elements a fixed-size array buffer holds. [`super::super::Buffer::new`] allocates this many; runtime arrays use
	/// [`super::super::Buffer::new_array`].
	pub(in super::super) element_count: Option<usize>,
	/// The name of the lone fixed-array member a buffer declared before linking made it an array buffer, so
	/// [`super::super::Place`] accepts the name the shader still uses.
	pub(in super::super) array_member: Option<String>,
}

impl BufferLayout {
	/// Describes one element of a scalar or vector runtime array.
	pub(in super::super) fn scalar_element(value_type: ValueType) -> Self {
		Self {
			members: Vec::new(),
			size: value_type.size(),
			element: Some(value_type),
			element_count: None,
			array_member: None,
		}
	}

	pub fn members(&self) -> &[BufferMemberLayout] {
		&self.members
	}

	pub const fn size(&self) -> usize {
		self.size
	}

	pub(in super::super) fn member(&self, name: &str) -> Option<&BufferMemberLayout> {
		self.members.iter().find(|member| member.name == name)
	}
}

/// The `DescriptorLayout` enum stores the VM resource layout required by one descriptor slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DescriptorLayout {
	Buffer(BufferLayout),
	Texture,
	Image,
	PushConstant(BufferLayout),
	/// A top-level acceleration structure, bound with
	/// [`DescriptorBindings::bind_acceleration_structure`](super::super::DescriptorBindings::bind_acceleration_structure).
	AccelerationStructure,
}
