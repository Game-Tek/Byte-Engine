//! What a shader reads through the `Fields` layer, and what an update shader is told, run on the BESL VM against the
//! data the renderer uploads.

use besl::vm::{Texture, Value};
use maths_rs::mat::{MatScale as _, MatTranslate as _};

use super::shader_data::{FieldRecord, FieldTable, FieldUpdateData};
use super::slots::MAX_FIELDS_PER_KIND;
use crate::rendering::shaders::shader_vm_test::{
	assert_rgba_close, compile_source, config, empty_image, rgba, run_at, write_pod,
};

/// Reads the field in the slot `query.w` at the world position `query.xyz` and stores what it read.
const READER: &str = "
use ::byte_engine::rendering::layouts::fields::*;

Query: struct {
	query: vec4f,
}

query: descriptor<{ type: Query, binding: 0, access: read, memory: constant }>;
result: descriptor<{ type: StorageImage<rgba16f>, binding: 1, access: write }>;

main: fn (fields: Fields) -> void {
	let value: vec4f = field_vector(fields, u32(query.query.w), vec3f(query.query.x, query.query.y, query.query.z));
	write(result, vec2u(0, 0), value);
}
";

/// A box 4 wide, 2 high, and 8 deep, centered on (10, 1, 0).
fn box_to_world() -> math::Matrix {
	math::Matrix::from_translation(maths_rs::Vec3f::new(10.0, 1.0, 0.0))
		* math::Matrix::from_scale(maths_rs::Vec3f::new(4.0, 2.0, 8.0))
}

/// Returns what the reader reads from `slot` at `position`. Slot 0 holds a 2 x 2 plane and the first volume slot a
/// 2 x 2 x 2 volume, both in the box of [`box_to_world`]; each texel holds its own coordinate.
fn read(slot: u32, position: [f32; 3]) -> [f32; 4] {
	let program = compile_source(READER);

	let mut records: FieldTable = bytemuck::Zeroable::zeroed();
	records.fields[0] = FieldRecord::bound(box_to_world());
	records.fields[MAX_FIELDS_PER_KIND] = FieldRecord::bound(box_to_world());
	let mut table = program.buffer("field_table");
	write_pod(&mut table, &records);

	let mut plane = Texture::from_texels(
		2,
		2,
		&[
			[0.0, 0.0, 0.0, 1.0],
			[1.0, 0.0, 0.0, 1.0],
			[0.0, 0.0, 1.0, 1.0],
			[1.0, 0.0, 1.0, 1.0],
		],
	);
	let mut volume = Texture::new_3d(2, 2, 2).expect("volume fixture");
	for index in 0..8 {
		let cell = [index % 2, index / 2 % 2, index / 4];
		volume
			.write_3d(cell, [cell[0] as f32, cell[1] as f32, cell[2] as f32, 1.0])
			.expect("volume cell");
	}

	let mut query = program.buffer("query");
	query
		.write("query", Value::Vec4F([position[0], position[1], position[2], slot as f32]))
		.expect("query layout");
	let mut result = empty_image(1, 1);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("field_table", &mut table);
	descriptors.bind_texture(("fields_2d", 0), &mut plane);
	descriptors.bind_texture(("fields_3d", 0), &mut volume);
	descriptors.bind_buffer("query", &mut query);
	descriptors.bind_image("result", &mut result);
	run_at(&program, &mut descriptors, [0, 0]);
	rgba(&result, [0, 0])
}

const VOLUME: u32 = MAX_FIELDS_PER_KIND as u32;

#[test]
fn a_volume_is_read_where_the_world_position_lies_in_its_box() {
	// The box's center is halfway between every pair of texels.
	assert_rgba_close(read(VOLUME, [10.0, 1.0, 0.0]), [0.5, 0.5, 0.5, 1.0], 1e-4);
	// Three quarters along each axis is the center of the far texel.
	assert_rgba_close(read(VOLUME, [11.0, 1.5, 2.0]), [1.0, 1.0, 1.0, 1.0], 1e-4);
	assert_rgba_close(read(VOLUME, [9.0, 0.5, -2.0]), [0.0, 0.0, 0.0, 1.0], 1e-4);
}

#[test]
fn a_plane_spans_x_and_z_and_is_constant_along_y() {
	let low = read(0, [11.0, 0.1, 2.0]);
	let high = read(0, [11.0, 1.9, 2.0]);
	assert_rgba_close(low, [1.0, 0.0, 1.0, 1.0], 1e-4);
	assert_rgba_close(high, low, 1e-6);
	// Along z only the image's second axis changes.
	assert_rgba_close(read(0, [11.0, 1.0, -2.0]), [1.0, 0.0, 0.0, 1.0], 1e-4);
}

#[test]
fn a_position_on_a_face_reads_the_edge_texel_and_one_outside_reads_zero() {
	assert_rgba_close(read(VOLUME, [12.0, 1.0, 0.0]), [1.0, 0.5, 0.5, 1.0], 1e-4);
	assert_rgba_close(read(VOLUME, [12.01, 1.0, 0.0]), [0.0; 4], 0.0);
	assert_rgba_close(read(0, [10.0, 2.01, 0.0]), [0.0; 4], 0.0);
}

#[test]
fn a_slot_without_a_field_reads_zero() {
	// A slot of the table no field holds, and the slot of a name no field has.
	assert_rgba_close(read(1, [10.0, 1.0, 0.0]), [0.0; 4], 0.0);
	assert_rgba_close(read(u32::MAX, [10.0, 1.0, 0.0]), [0.0; 4], 0.0);
}

/// Updates a 3D field: each texel takes its own world position, and in `w` what last frame held there plus the
/// second input's `y` and the step.
const VOLUME_UPDATE: &str = "
use ::byte_engine::rendering::layouts::field_update::*;

update: descriptor<{ type: FieldUpdate, binding: 0, access: read }>;
previous: descriptor<{ type: Texture3D, binding: 1, access: read }>;
field: descriptor<{ type: StorageImage3D<rgba16f>, binding: 2, access: write }>;

main: fn (input: StageInput) -> void {
	let cell: vec3u = vec3u(input.thread_id.x, input.thread_id.y, input.thread_layer);
	let position: vec3f = field_cell_position(update.box_to_world, update.extent, cell);
	let last: vec4f = texture_lod(previous, field_cell_coordinate(update.extent, cell));
	write(field, cell, vec4f(position.x, position.y, position.z, last.w + update.inputs[1].y + update.delta_time));
}
";

/// Updates a 2D field the same way.
const PLANE_UPDATE: &str = "
use ::byte_engine::rendering::layouts::field_update::*;

update: descriptor<{ type: FieldUpdate, binding: 0, access: read }>;
previous: descriptor<{ type: Texture2D, binding: 1, access: read }>;
field: descriptor<{ type: StorageImage<rgba16f>, binding: 2, access: write }>;

main: fn (input: StageInput) -> void {
	let texel: vec2u = input.thread_id;
	let position: vec3f = field_texel_position(update.box_to_world, update.extent, texel);
	let last: vec4f = texture_lod(previous, field_texel_coordinate(update.extent, texel), 0.0);
	write(field, texel, vec4f(position.x, position.y, position.z, last.w + update.inputs[1].y + update.delta_time));
}
";

/// What the renderer tells the update shader of a field of `extent` in the box of [`box_to_world`].
fn update_data(extent: [u32; 3]) -> FieldUpdateData {
	FieldUpdateData {
		box_to_world: box_to_world().into(),
		extent,
		time: 3.0,
		delta_time: 0.25,
		_padding: [0; 3],
		inputs: [[0.0; 4], [0.0, 2.0, 0.0, 0.0], [0.0; 4], [0.0; 4]],
	}
}

#[test]
fn a_volume_update_is_told_each_texels_world_position_and_reads_last_frame_there() {
	let program = compile_source(VOLUME_UPDATE);
	let mut update = program.buffer("update");
	write_pod(&mut update, &update_data([2, 2, 2]));
	let mut previous = Texture::new_3d(2, 2, 2).expect("volume fixture");
	previous.write_3d([1, 0, 1], [0.0, 0.0, 0.0, 10.0]).expect("volume cell");
	let mut field = Texture::new_3d(2, 2, 2).expect("volume fixture");

	let mut descriptors = program.bindings();
	descriptors.bind_buffer("update", &mut update);
	descriptors.bind_texture("previous", &mut previous);
	descriptors.bind_image("field", &mut field);
	let lane = besl::vm::Lane {
		thread_id: [1, 0],
		thread_layer: 1,
		..Default::default()
	};
	program.run_lane(&mut descriptors, &config(), lane).expect("volume update");

	// Texel (1, 0, 1) of 2 x 2 x 2 is a quarter of the box from its center along each axis.
	assert_rgba_close(
		field.fetch_3d([1, 0, 1]).expect("written cell"),
		[11.0, 0.5, 2.0, 12.25],
		1e-4,
	);
}

#[test]
fn a_plane_update_is_told_each_texels_world_position_halfway_up_the_box() {
	let program = compile_source(PLANE_UPDATE);
	let mut update = program.buffer("update");
	write_pod(&mut update, &update_data([2, 2, 1]));
	let mut previous = Texture::from_texels(2, 2, &[[0.0; 4], [0.0, 0.0, 0.0, 10.0], [0.0; 4], [0.0; 4]]);
	let mut field = empty_image(2, 2);

	let mut descriptors = program.bindings();
	descriptors.bind_buffer("update", &mut update);
	descriptors.bind_texture("previous", &mut previous);
	descriptors.bind_image("field", &mut field);
	run_at(&program, &mut descriptors, [1, 0]);

	// The image's second axis runs along the box's z.
	assert_rgba_close(rgba(&field, [1, 0]), [11.0, 1.0, -2.0, 12.25], 1e-4);
}

#[test]
fn validated_field_texel_count_rejects_zero_overflow_and_oversized_extents() {
	use utils::Extent;

	use super::validated_field_texel_count;

	assert_eq!(validated_field_texel_count(Extent::cube(0, 16, 1)), None);
	assert_eq!(validated_field_texel_count(Extent::cube(16, 0, 1)), None);
	assert_eq!(validated_field_texel_count(Extent::cube(u32::MAX, u32::MAX, u32::MAX)), None);
	// Exceeds the 64M-texel cap (1024^3 = 1G texels).
	assert_eq!(validated_field_texel_count(Extent::cube(1024, 1024, 1024)), None);
	assert_eq!(validated_field_texel_count(Extent::cube(64, 64, 16)), Some(65_536));
	assert_eq!(validated_field_texel_count(Extent::rectangle(32, 32)), Some(1_024));
}
