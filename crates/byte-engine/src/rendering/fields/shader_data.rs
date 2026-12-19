//! CPU mirrors of the field table and of what an update shader is told. Field order and sizes match `FieldRecord` and
//! `FieldTable` in `assets/rendering/layouts/field_records.besl`, and `FieldUpdate` in
//! `assets/rendering/layouts/field_update.besl`.

use ghi::pod::Mat4x3f;

use super::slots::MAX_FIELDS;

/// The `FieldRecord` struct is one slot of the field table: where the field's box is, and whether a field holds the
/// slot at all.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FieldRecord {
	/// Maps a world position into the field's box as the cube from -0.5 to 0.5.
	pub(crate) world_to_box: Mat4x3f,
	/// `1` while a field holds the slot.
	pub(crate) bound: u32,
	pub(crate) _padding: [u32; 3],
}

impl FieldRecord {
	/// Returns the record of a field whose box `box_to_world` maps the cube from -0.5 to 0.5 onto.
	pub(crate) fn bound(box_to_world: math::Matrix) -> Self {
		Self {
			world_to_box: math::inverse(box_to_world).into(),
			bound: 1,
			_padding: [0; 3],
		}
	}
}

/// The `FieldTable` struct is every slot's record, uploaded each frame.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FieldTable {
	pub(crate) fields: [FieldRecord; MAX_FIELDS],
}

/// The `FieldUpdateData` struct is what one field's update shader is told each frame.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FieldUpdateData {
	/// Maps the field's box, the cube from -0.5 to 0.5, into the world.
	pub(crate) box_to_world: Mat4x3f,
	/// The field's texels along its box's axes; a field one texel deep has its width and height first.
	pub(crate) extent: [u32; 3],
	/// The seconds the frame clock has counted since the application started.
	pub(crate) time: f32,
	/// The seconds since the field was last updated, or 0 the first time.
	pub(crate) delta_time: f32,
	pub(crate) _padding: [u32; 3],
	/// The vectors the application gave the field.
	pub(crate) inputs: [[f32; 4]; 4],
}
