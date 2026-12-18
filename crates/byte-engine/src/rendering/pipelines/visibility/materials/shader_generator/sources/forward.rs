//! The sources that start a transparent shader drawn forward: a fragment shader of the transparent phase's second
//! draw, which `forward-mesh.besl` feeds. They define, from the rasterized surface, the names the visibility buffer's
//! reconstruction prefix defines in material evaluation, so the material arms and the lighting suffix read the same
//! names in both.

/// Starts the forward fragment shader: its pixel, the instance its triangle belongs to, and the arm key of the
/// instance's material. [`super::super::VisibilityShaderGenerator::uber_program`] renames it `main` and appends the
/// rest of the shader to it.
pub(crate) const MATERIAL_FORWARD_FRAGMENT_SOURCE: &str = r#"
material_forward_fragment: fn (
	input: StageInput,
	// The mesh stage writes each vertex's world position, normal, and UV, and each triangle's instance.
	pipeline_input: interface {
		instance: primitive<u32>,
		normal: vec3f,
		uv: vec2f16,
		world_position: vec3f,
	},
) -> void {
	let pixel_coordinates: vec2u = input.pixel;
	let image_extent: vec2u = image_size(material_evaluation.reactive_map);
	let instance_index: u32 = pipeline_input.instance;
	let mesh_instance: MeshInstance = scene.mesh_instances[instance_index];
	let material_arm: u32 = scene.material_evaluations.evaluation_indices[mesh_instance.material & MESH_INSTANCE_MATERIAL_MASK];
}
"#;

/// Defines the surface at the fragment from what the rasterizer interpolated, under the names
/// [`super::material::MATERIAL_EVALUATION_PREFIX_SOURCE`] gives them.
///
/// The derivatives are the differences a 2 x 2 quad gives. Like the compute prefix's, `position_derivative_y` steps one
/// pixel up, toward growing normalized device y, while `dfdy` steps one pixel down the window.
pub(crate) const MATERIAL_FORWARD_PREFIX_SOURCE: &str = r#"
material_forward_prefix: fn () -> void {
	// Materials of one slot run the same program and differ only in the textures they bind, so the texture slots come
	// from the pixel's own material.
	let material: Material = scene.materials.materials[mesh_instance.material & MESH_INSTANCE_MATERIAL_MASK];
	let world_space_vertex_position: vec3f = pipeline_input.world_position;
	let position_derivative_x: vec3f = dfdx(world_space_vertex_position);
	let position_derivative_y: vec3f = vec3f(0.0, 0.0, 0.0) - dfdy(world_space_vertex_position);
	let nc: vec2f = make_raster_ndc_from_pixel_coordinates(pixel_coordinates, image_extent);
	let ndc_step_x: f32 = 2.0 / f32(image_extent.x);
	let ndc_step_y: f32 = 2.0 / f32(image_extent.y);
	// The clip w of the surface, which lighting reads as its view depth.
	let view_projection: mat4f = scene.views.views[push_constant.camera_view].view_projection;
	let clip_position: vec4f = view_projection * vec4f(
		world_space_vertex_position.x,
		world_space_vertex_position.y,
		world_space_vertex_position.z,
		1.0
	);
	let perspective_w: f32 = clip_position.w;
	let inverse_w_at_pixel: f32 = 1.0 / perspective_w;
	// Interpolation shortens the vertex normals between vertices.
	let N: vec3f = normalize(pipeline_input.normal);
	let camera_position: vec3f = scene.views.views[push_constant.camera_view].inverse_view * vec4f(0.0, 0.0, 0.0, 1.0);
	let V: vec3f = normalize(camera_position - world_space_vertex_position);
	// Reflection visibility and ray offsets follow the triangle plane, pointed toward the camera.
	let geometric_normal: vec3f = normalize(cross(position_derivative_x, position_derivative_y));
	when dot(geometric_normal, V) < 0.0 {
		true => {
			geometric_normal = geometric_normal * (0.0 - 1.0);
		}
		false => {}
	}
	when scene.primitive_lods[mesh_instance.level & MESH_INSTANCE_LEVEL_MASK].face_normals != 0 {
		true => {
			N = geometric_normal;
		}
		false => {}
	}
	// Only double-sided materials rasterize back faces, so only they need the check. The derivatives lie in the
	// triangle's plane, which is all `facing_normal` needs of its two vectors.
	when (mesh_instance.level & MESH_INSTANCE_FLAG_DOUBLE_SIDED) != 0 {
		true => {
			N = facing_normal(N, V, position_derivative_x, position_derivative_y);
		}
		false => {}
	}
	let V_material: vec3f16 = vec3f16(V);
	let base_normal: vec3f16 = vec3f16(N);
}
"#;

/// Reads the interpolated texture coordinates and their quad differences, under the names
/// [`super::material::MATERIAL_EVALUATION_UV_SOURCE`] gives them.
pub(crate) const MATERIAL_FORWARD_UV_SOURCE: &str = r#"
material_forward_uv: fn () -> void {
	let vertex_uv: vec2f = vec2f(pipeline_input.uv);
	// A jittered frame scales the differences down to read one texture level finer. The tangent frame only reads
	// their directions, which the scale keeps.
	let texture_footprint: f32 = scene.frame.texture_footprint;
	let uv_derivative_x: vec2f = dfdx(vertex_uv) * texture_footprint;
	let uv_derivative_y: vec2f = (vec2f(0.0, 0.0) - dfdy(vertex_uv)) * texture_footprint;
}
"#;
