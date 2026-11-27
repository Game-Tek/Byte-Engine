//! The displacement pass's compute entry point, which the displacement shader splices its arms into.
//!
//! Each thread moves one vertex of one displaced instance. It reads the vertex's rest position and normal in object
//! space, places them in the world under the names `DisplacementStage` lowers `displacement` against, runs the arm of
//! the push constant's `displacement_arm`, and writes the rest position plus the offset, turned back into object space,
//! into the instance's own range. The generator inserts the arms' `match` at [`DISPLACEMENT_ARMS_POSITION`], right
//! after `displacement` starts at zero.

/// The displacement pass's entry point.
///
/// `previous` is a [`super::super::super::super::geometry::displacement::DisplacementPrevious`]: where the vertex's previous position
/// comes from. A skinned instance's rest vertices are in its own range already, so its `source_vertex_base` equals
/// its `destination_vertex_base`, and the pass copies no normal.
pub(crate) const DISPLACEMENT_SOURCE: &str = r#"
displacement_main: fn (input: StageInput) -> void {
	let local_vertex_index: u32 = input.thread_id.x;
	if (local_vertex_index >= push_constant.vertex_count) {
		return;
	}
	let mesh: Mesh = scene.meshes[push_constant.instance_index];
	let material_word: u32 = mesh.material;
	let material_index: u32 = material_word & MESH_MATERIAL_MASK;
	let source_vertex_index: u32 = push_constant.source_vertex_base + local_vertex_index;
	let destination_vertex_index: u32 = push_constant.destination_vertex_base + local_vertex_index;
	let object_position: vec3f = vertices.vertex_positions[source_vertex_index];
	let encoded_normal: vec2u16 = vertices.vertex_normals[source_vertex_index];
	let rest_position: vec3f = mesh.model * vec4f(object_position.x, object_position.y, object_position.z, 1.0);
	let rest_normal: vec3f = normalize(transform_normal(mesh.model[0], mesh.model[1], mesh.model[2], decode_octahedral_normal(encoded_normal)));
	let vertex_uv: vec2f = vec2f(scene.vertex_uvs[source_vertex_index]);
	let displacement: vec3f = vec3f(0.0, 0.0, 0.0);
	let moved_position: vec3f = object_position + object_offset(mesh.model, displacement);
	// `DisplacementPrevious::FromRange` keeps the position the last frame moved the vertex to, and `IsCurrent` the
	// moved one, so a first frame shows no motion. `FromSkinning` leaves what skinning kept.
	if (push_constant.previous == 1) {
		vertices.previous_vertex_positions[destination_vertex_index] = vertices.vertex_positions[destination_vertex_index];
	}
	if (push_constant.previous == 2) {
		vertices.previous_vertex_positions[destination_vertex_index] = moved_position;
	}
	if (push_constant.source_vertex_base != push_constant.destination_vertex_base) {
		vertices.vertex_normals[destination_vertex_index] = encoded_normal;
	}
	vertices.vertex_positions[destination_vertex_index] = moved_position;
}
"#;

/// How many statements of [`DISPLACEMENT_SOURCE`] come before the arms: everything up to and including the
/// declaration of `displacement`.
pub(crate) const DISPLACEMENT_ARMS_POSITION: usize = 13;

/// Turns a world-space offset into the object space of an instance placed by `model`, through the inverse of the
/// model's linear part. Positions are stored in object space, and the instance's model places them again.
pub(crate) const OBJECT_OFFSET_SOURCE: &str = r#"
object_offset: fn (model: mat4x3f, offset: vec3f) -> vec3f {
	// The rows of the inverse are the cross products of the other two columns, over the determinant.
	let row0: vec3f = cross(model[1], model[2]);
	let row1: vec3f = cross(model[2], model[0]);
	let row2: vec3f = cross(model[0], model[1]);
	let determinant: f32 = dot(model[0], row0);
	if (abs(determinant) > 0.00000001) {
		return vec3f(dot(row0, offset), dot(row1, offset), dot(row2, offset)) / determinant;
	}
	// A flattened instance shows no offset along its missing axis, so it keeps its rest shape.
	return vec3f(0.0, 0.0, 0.0);
}
"#;
