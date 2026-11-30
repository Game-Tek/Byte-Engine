//! The byte size and alignment each shader backend gives BESL storage types, which reflection, byte-window checks and
//! push-constant checks all measure layouts with.

/// The `StorageLayoutTarget` enum identifies the storage rules used by the active shader backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StorageLayoutTarget {
	Hlsl,
	Msl,
	GlslScalar,
}

impl StorageLayoutTarget {
	/// Selects the layout model that matches the backend compiled for this target.
	pub(super) const fn current() -> Self {
		if cfg!(target_vendor = "apple") {
			Self::Msl
		} else if cfg!(target_os = "windows") {
			Self::Hlsl
		} else {
			Self::GlslScalar
		}
	}
}

/// The `StorageLayout` struct records the byte size and alignment of one emitted shader type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StorageLayout {
	pub(super) size: usize,
	pub(super) alignment: usize,
}

/// Computes the aligned layout of all members in one emitted storage struct.
pub(super) fn reflected_storage_members_layout(
	program: &besl::Program,
	members: &[besl::NodeId],
	target: StorageLayoutTarget,
	visiting: &mut besl::NodeSet,
) -> Result<StorageLayout, String> {
	let mut size = 0usize;
	let mut alignment = 1usize;
	for member in members {
		let member = &program[member];
		let besl::Nodes::Member { name, r#type, count } = member.node() else {
			return Err(
				"Unsupported storage-buffer member. The most likely cause is that a buffer layout contains a node other than a named member."
					.to_string(),
			);
		};
		let element = if target == StorageLayoutTarget::Hlsl && count.is_some() && program.name(*r#type) == Some("u8") {
			// DX12 declares a `u8` array member as a `uint` array, one 32-bit word per element.
			StorageLayout { size: 4, alignment: 4 }
		} else {
			reflected_storage_type_layout(program, r#type, target, visiting)?
		};
		let member_alignment = element.alignment;
		let element_stride = checked_align_up(element.size, member_alignment)?;
		let count = count.map(std::num::NonZeroUsize::get).unwrap_or(1);
		let member_size = element_stride.checked_mul(count).ok_or_else(|| {
			format!(
				"Storage-buffer member '{name}' is too large. The most likely cause is that its fixed array count overflows the reflected layout.",
				name = program.text(*name),
			)
		})?;
		size = checked_align_up(size, member_alignment)?;
		size = size.checked_add(member_size).ok_or_else(|| {
			format!(
				"Storage-buffer layout overflows at member '{name}'. The most likely cause is that the reflected members exceed addressable memory.",
				name = program.text(*name),
			)
		})?;
		alignment = alignment.max(member_alignment);
	}
	Ok(StorageLayout {
		size: checked_align_up(size, alignment)?,
		alignment,
	})
}

/// Returns the emitted storage layout for one BESL value type.
pub(super) fn reflected_storage_type_layout(
	program: &besl::Program,
	r#type: &besl::NodeId,
	target: StorageLayoutTarget,
	visiting: &mut besl::NodeSet,
) -> Result<StorageLayout, String> {
	let type_borrow = &program[r#type];
	let type_name = program.name(*r#type).unwrap_or("unknown");
	if let Some(layout) = primitive_storage_layout(type_name, target) {
		return Ok(layout);
	}

	let fields = match type_borrow.node() {
		besl::Nodes::Struct { fields, .. } if !fields.is_empty() => fields.clone(),
		_ => {
			return Err(format!(
				"Unsupported storage-buffer type '{type_name}'. The most likely cause is that the binding contains a resource handle or a type without a packed storage representation."
			));
		}
	};
	let type_name = type_name.to_string();

	if !visiting.insert(*r#type) {
		return Err(format!(
			"Recursive storage-buffer type '{type_name}'. The most likely cause is that a shader struct contains itself."
		));
	}
	let layout = reflected_storage_members_layout(program, &fields, target, visiting);
	visiting.remove(*r#type);
	layout
}

/// Returns the backend layout for one built-in BESL storage type.
pub(super) fn primitive_storage_layout(type_name: &str, target: StorageLayoutTarget) -> Option<StorageLayout> {
	let (size, alignment) = match (target, type_name) {
		// Metal keeps its native column alignment for matrices other than `mat4x3f`.
		(StorageLayoutTarget::Msl, "mat2f") => (16, 8),
		(StorageLayoutTarget::Msl, "mat3f") => (48, 16),
		(StorageLayoutTarget::Msl, "mat4f") => (64, 16),
		// Every other type has one layout on every backend. Metal stores vectors as packed types, native u16 values keep
		// their two-byte object representation and scalar alignment, and DX12 stores single `u8` members in 2-byte
		// windows (see `byte_windows`). A linked program has no `bool` members: they are packed into `u8` members.
		(_, "u8") => (1, 1),
		(_, "u16" | "f16") => (2, 2),
		(_, "u32" | "atomicu32" | "i32" | "atomici32" | "f32") => (4, 4),
		(_, "vec2u16" | "vec2f16") => (4, 2),
		(_, "vec3f16") => (6, 2),
		(_, "vec4u16" | "vec4f16") => (8, 2),
		(_, "vec2i" | "vec2u" | "vec2f") => (8, 4),
		(_, "vec3u" | "vec3f") => (12, 4),
		(_, "vec4u" | "vec4f") => (16, 4),
		(_, "mat2f") => (16, 4),
		(_, "mat3f") => (36, 4),
		(_, "mat4f") => (64, 4),
		// Metal expressions use a native float4x3, but buffer storage lowers to four packed_float3 columns.
		(_, "mat4x3f") => (48, 4),
		_ => return None,
	};
	Some(StorageLayout { size, alignment })
}

/// Rounds a reflected byte offset up without allowing arithmetic overflow.
pub(super) fn checked_align_up(value: usize, alignment: usize) -> Result<usize, String> {
	let remainder = value % alignment;
	if remainder == 0 {
		return Ok(value);
	}
	value.checked_add(alignment - remainder).ok_or_else(|| {
		"Storage-buffer alignment overflow. The most likely cause is that the reflected layout exceeds addressable memory."
			.to_string()
	})
}
