//! The displacement pass's compute entry point, which the displacement shader splices its arms into.
//!
//! One dispatch moves every displaced instance. Each workgroup moves one chunk of `DISPLACEMENT_CHUNK_VERTICES`
//! vertices, and finds the instance the chunk belongs to through the frame's chunk table. Each thread moves one
//! vertex: it reads the vertex's rest position and normal in object space, places them in the world under the names
//! `DisplacementStage` lowers `displacement` against, runs the arm of the instance's `displacement_arm`, and writes the
//! rest position plus the offset, turned back into object space, into the instance's own range. The generator inserts
//! the arms' `when` at [`DISPLACEMENT_ARMS_POSITION`], right after `displacement` starts at zero.

/// The displacement pass's entry point.
///
/// `previous` is a [`super::super::super::super::geometry::displacement::DisplacementPrevious`]: where the vertex's previous position
/// comes from. A skinned instance's rest vertices are in its own range already, so its `source_vertex_base` equals
/// its `destination_vertex_base`, and the pass copies no normal.
pub(crate) const DISPLACEMENT_SOURCE: &str = r#"
displacement_main: fn (input: StageInput) -> void {
	// Rows of the grid hold `DISPLACEMENT_CHUNKS_PER_ROW` chunks, and the last row ends past the frame's chunks.
	let chunk: u32 = input.thread_id.y * DISPLACEMENT_CHUNKS_PER_ROW + input.thread_id.x / DISPLACEMENT_CHUNK_VERTICES;
	when chunk >= push_constant.chunk_count {
		true => {
			return;
		}
		false => {}
	}
	// Every thread of the workgroup reads the same entry and record.
	let dispatch: DisplacementDispatch = vertices.displacement_dispatches.values[vertices.displacement_chunks.values[chunk]];
	// The instance's last chunk ends past its vertices.
	let local_vertex_index: u32 = (chunk - dispatch.first_chunk) * DISPLACEMENT_CHUNK_VERTICES + input.thread_idx;
	when local_vertex_index >= dispatch.vertex_count {
		true => {
			return;
		}
		false => {}
	}
	let mesh_instance: MeshInstance = scene.mesh_instances[dispatch.instance_index];
	let material_word: u32 = mesh_instance.material;
	let material_index: u32 = material_word & MESH_INSTANCE_MATERIAL_MASK;
	let source_vertex_index: u32 = dispatch.source_vertex_base + local_vertex_index;
	let destination_vertex_index: u32 = dispatch.destination_vertex_base + local_vertex_index;
	let object_position: vec3f = vertices.vertex_positions[source_vertex_index];
	let encoded_normal: vec2u16 = vertices.vertex_normals[source_vertex_index];
	let rest_position: vec3f = mesh_instance.model * vec4f(object_position.x, object_position.y, object_position.z, 1.0);
	let rest_normal: vec3f = normalize(transform_normal(mesh_instance.model[0], mesh_instance.model[1], mesh_instance.model[2], decode_octahedral_normal(encoded_normal)));
	let vertex_uv: vec2f = vec2f(scene.vertex_uvs[source_vertex_index]);
	let displacement: vec3f = vec3f(0.0, 0.0, 0.0);
	let offset: vec3f = object_offset(mesh_instance.model, displacement);
	let moved_position: vec3f = object_position + offset;
	// `DisplacementPrevious::FromSkinning` (0) updates the delta skinning wrote (`P_prev - S_curr`) by subtracting
	// `offset` so it equals `P_prev - P_curr`. `FromRange` (1) diffs against the last frame's moved position in the
	// range, and `IsCurrent` (2) writes zero delta so a first frame shows no motion.
	when dispatch.previous == 0 {
		true => {
			let skinned_delta: vec3f = vec3f(vertices.previous_vertex_deltas[destination_vertex_index]);
			vertices.previous_vertex_deltas[destination_vertex_index] = encode_vertex_delta(skinned_delta - offset);
		}
		false => {}
	}
	when dispatch.previous == 1 {
		true => {
			vertices.previous_vertex_deltas[destination_vertex_index] =
				encode_vertex_delta(vertices.vertex_positions[destination_vertex_index] - moved_position);
		}
		false => {}
	}
	when dispatch.previous == 2 {
		true => {
			vertices.previous_vertex_deltas[destination_vertex_index] = vec3f16(0.0, 0.0, 0.0);
		}
		false => {}
	}
	when dispatch.source_vertex_base != dispatch.destination_vertex_base {
		true => {
			vertices.vertex_normals[destination_vertex_index] = encoded_normal;
		}
		false => {}
	}
	vertices.vertex_positions[destination_vertex_index] = moved_position;
}
"#;

/// How many statements of [`DISPLACEMENT_SOURCE`] come before the arms: everything up to and including the
/// declaration of `displacement`.
pub(crate) const DISPLACEMENT_ARMS_POSITION: usize = 16;

/// Turns a world-space offset into the object space of an instance placed by `model`, through the inverse of the
/// model's linear part. Positions are stored in object space, and the instance's model places them again.
pub(crate) const OBJECT_OFFSET_SOURCE: &str = r#"
object_offset: fn (model: mat4x3f, offset: vec3f) -> vec3f {
	// The rows of the inverse are the cross products of the other two columns, over the determinant.
	let row0: vec3f = cross(model[1], model[2]);
	let row1: vec3f = cross(model[2], model[0]);
	let row2: vec3f = cross(model[0], model[1]);
	let determinant: f32 = dot(model[0], row0);
	when abs(determinant) > 0.00000001 {
		true => {
			return vec3f(dot(row0, offset), dot(row1, offset), dot(row2, offset)) / determinant;
		}
		false => {}
	}
	// A flattened instance shows no offset along its missing axis, so it keeps its rest shape.
	return vec3f(0.0, 0.0, 0.0);
}
"#;
