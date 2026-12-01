//! The BESL of `deferred` material evaluation: the statements that start and end a surface shader, the lighting
//! shader's G-buffer reads, and the packings both share. The rendering reference's deferred G-buffer specifies the
//! attachments; [`super::super::ast::deferred_gbuffer_outputs`] declares them.

/// Folds a unit vector onto the octahedron's two coordinates, each in `[-1, 1]`, after Cigolle et al., "A Survey of
/// Efficient Representations for Independent Unit Vectors" (2014). `decode_octahedral_normal` unfolds the same mapping.
pub(crate) const GBUFFER_ENCODE_OCTAHEDRAL_SOURCE: &str = r#"
gbuffer_encode_octahedral: fn (normal: vec3f) -> vec2f {
	let projected: vec3f = normal / (abs(normal.x) + abs(normal.y) + abs(normal.z));
	if (projected.z < 0.0) {
		// The lower hemisphere folds over the diagonals onto the outer triangles of the square.
		return vec2f(
			(1.0 - abs(projected.y)) * (step(0.0, projected.x) * 2.0 - 1.0),
			(1.0 - abs(projected.x)) * (step(0.0, projected.y) * 2.0 - 1.0)
		);
	}
	return vec2f(projected.x, projected.y);
}
"#;

/// Packs a unit vector as two 12-bit octahedral coordinates in bits 0-23 and `value`, a share from 0 to 1, as eight
/// bits in bits 24-31, the layout of the G-buffer's normal attachments.
pub(crate) const GBUFFER_PACK_NORMAL_SOURCE: &str = r#"
gbuffer_pack_normal: fn (normal: vec3f, value: f32) -> u32 {
	let octahedral: vec2f = gbuffer_encode_octahedral(normal) * 0.5 + vec2f(0.5, 0.5);
	let x: u32 = u32(round(clamp(octahedral.x, 0.0, 1.0) * 4095.0));
	let y: u32 = u32(round(clamp(octahedral.y, 0.0, 1.0) * 4095.0));
	let byte: u32 = u32(round(clamp(value, 0.0, 1.0) * 255.0));
	return x | (y << 12) | (byte << 24);
}
"#;

/// Unpacks the unit vector [`GBUFFER_PACK_NORMAL_SOURCE`] packed.
pub(crate) const GBUFFER_UNPACK_NORMAL_SOURCE: &str = r#"
gbuffer_unpack_normal: fn (packed: u32) -> vec3f {
	let octahedral: vec2f = vec2f(f32(packed & 4095), f32((packed >> 12) & 4095)) * (2.0 / 4095.0) - vec2f(1.0, 1.0);
	let normal_z: f32 = 1.0 - abs(octahedral.x) - abs(octahedral.y);
	let fold: f32 = max(0.0 - normal_z, 0.0);
	return normalize(vec3f(
		octahedral.x - (step(0.0, octahedral.x) * 2.0 - 1.0) * fold,
		octahedral.y - (step(0.0, octahedral.y) * 2.0 - 1.0) * fold,
		normal_z
	));
}
"#;

/// Unpacks the eight-bit share [`GBUFFER_PACK_NORMAL_SOURCE`] packed beside a normal.
pub(crate) const GBUFFER_UNPACK_SHARE_SOURCE: &str = r#"
gbuffer_unpack_share: fn (packed: u32) -> f32 {
	return f32(packed >> 24) / 255.0;
}
"#;

/// Packs non-negative light as `RGB9E5`, after the `EXT_texture_shared_exponent` OpenGL extension: three 9-bit
/// mantissas in bits 0-26 and a 5-bit exponent biased by 15 in bits 27-31, the layout of the G-buffer's lightmap light.
pub(crate) const GBUFFER_PACK_SHARED_EXPONENT_SOURCE: &str = r#"
gbuffer_pack_shared_exponent: fn (light: vec3f) -> u32 {
	let red: f32 = clamp(light.x, 0.0, 65408.0);
	let green: f32 = clamp(light.y, 0.0, 65408.0);
	let blue: f32 = clamp(light.z, 0.0, 65408.0);
	let largest: f32 = max(max(red, green), blue);
	// The extension's shared exponent, `max(-B - 1, floor(log2(largest))) + 1 + B` with B = 15. The floor keeps log2's
	// argument positive for black light.
	let exponent: f32 = max(0.0 - 16.0, floor(log2(max(largest, 0.0000000001)))) + 16.0;
	let scale: f32 = exp2(exponent - 24.0);
	// Rounding can carry the largest mantissa to 512, which takes the next exponent.
	if (floor(largest / scale + 0.5) >= 512.0) {
		exponent = exponent + 1.0;
		scale = scale * 2.0;
	}
	let red_mantissa: u32 = u32(floor(red / scale + 0.5));
	let green_mantissa: u32 = u32(floor(green / scale + 0.5));
	let blue_mantissa: u32 = u32(floor(blue / scale + 0.5));
	return red_mantissa | (green_mantissa << 9) | (blue_mantissa << 18) | (u32(exponent) << 27);
}
"#;

/// Unpacks the light [`GBUFFER_PACK_SHARED_EXPONENT_SOURCE`] packed.
pub(crate) const GBUFFER_UNPACK_SHARED_EXPONENT_SOURCE: &str = r#"
gbuffer_unpack_shared_exponent: fn (packed: u32) -> vec3f {
	let scale: f32 = exp2(f32(packed >> 27) - 24.0);
	return vec3f(f32(packed & 511) * scale, f32((packed >> 9) & 511) * scale, f32((packed >> 18) & 511) * scale);
}
"#;

/// Returns how far the surface moves from `position` to the pixel whose normalized device coordinates are `neighbor`:
/// where that pixel's ray crosses the plane through `position` with normal `plane_normal`, after Igehy, "Tracing Ray
/// Differentials" (1999). The ray runs from the neighbor's point on the near plane, at depth 1, through its point at
/// `depth`, so the same code serves perspective and orthographic views.
pub(crate) const GBUFFER_POSITION_DERIVATIVE_SOURCE: &str = r#"
gbuffer_position_derivative: fn (
	inverse_view_projection: mat4f,
	neighbor: vec2f,
	depth: f32,
	position: vec3f,
	plane_normal: vec3f
) -> vec3f {
	let near: vec4f = inverse_view_projection * vec4f(neighbor.x, neighbor.y, 1.0, 1.0);
	let far: vec4f = inverse_view_projection * vec4f(neighbor.x, neighbor.y, depth, 1.0);
	let origin: vec3f = vec3f(near.x, near.y, near.z) / near.w;
	let ray: vec3f = vec3f(far.x, far.y, far.z) / far.w - origin;
	// A ray along the plane never crosses it. The floor keeps a grazing triangle's derivative large but finite.
	let facing: f32 = dot(ray, plane_normal);
	if (abs(facing) < 0.000001) {
		facing = 0.000001;
	}
	return origin + ray * (dot(position - origin, plane_normal) / facing) - position;
}
"#;

/// Starts a surface shader's fragment: its pixel, and the arm key of the material that covers it. The fragment
/// discards a pixel no opaque surface covers, which the lighting shader finds by its depth, and a pixel the opaque
/// phase's other surface shader writes; `translucent_arm_bit` is declared first.
pub(crate) const MATERIAL_EVALUATION_FRAGMENT_SOURCE: &str = r#"
material_evaluation_fragment: fn (input: StageInput) -> void {
	let pixel_coordinates: vec2u = input.pixel;
	let image_extent: vec2u = image_size(visibility_buffer.primitive_index);
	let instance_index: u32 = image_load_u32(visibility_buffer.instance_index, pixel_coordinates);
	if (instance_index == 4294967295) {
		discard;
	}
	let mesh: Mesh = scene.meshes[instance_index];
	let material_arm: u32 = scene.material_evaluations.evaluation_indices[mesh.material & MESH_MATERIAL_MASK];
	if ((material_arm & 1) != translucent_arm_bit) {
		discard;
	}
}
"#;

/// Starts a deferred transparent uber shader's fragment: its pixel and the arm key of the material covering it.
/// Pixels with no surface discard immediately; the arm membership match discards opaque pixels afterward.
pub(crate) const MATERIAL_EVALUATION_TRANSPARENT_FRAGMENT_SOURCE: &str = r#"
material_evaluation_transparent_fragment: fn (input: StageInput) -> void {
	let pixel_coordinates: vec2u = input.pixel;
	let image_extent: vec2u = image_size(visibility_buffer.primitive_index);
	let instance_index: u32 = image_load_u32(visibility_buffer.instance_index, pixel_coordinates);
	if (instance_index == 4294967295) {
		discard;
	}
	let mesh: Mesh = scene.meshes[instance_index];
	let material_arm: u32 = scene.material_evaluations.evaluation_indices[mesh.material & MESH_MATERIAL_MASK];
}
"#;

/// Ends a pixel the runtime gave no arm of the surface shader. No pixel reaches it, see the uber coverage rule, but a
/// fragment that returned would write undefined attachments, so it discards.
pub(crate) const DISCARD_SOURCE: &str = r#"
discard_fragment: fn () -> void {
	discard;
}
"#;

/// Writes a surface shader's G-buffer attachments from the material's outputs and the surface resolve. The outputs are
/// declared by [`super::super::ast::deferred_gbuffer_outputs`].
pub(crate) const MATERIAL_EVALUATION_GBUFFER_SOURCE: &str = r#"
material_evaluation_gbuffer: fn () -> void {
	let exposure: f32 = material_evaluation.lighting_data.exposure;
	surface_albedo = vec4f(f32(albedo.x), f32(albedo.y), f32(albedo.z), f32(metalness));
	surface_normal = gbuffer_pack_normal(vec3f(normal), f32(roughness));
	surface_emission = vec4f(f32(emission.x) * exposure, f32(emission.y) * exposure, f32(emission.z) * exposure, 0.0);
	surface_geometry = gbuffer_pack_normal(geometric_normal, f32(occlusion));
	// A frame lit by lightmaps keeps the lightmap light the surface resolve read, pre-exposed like the emission; one lit
	// by SSGI keeps the interpolated vertex normal its history texels are weighed with. Surfel and probe GI weigh theirs
	// against the geometric normal, so their frames leave the attachment unwritten.
	let indirect: u32 = 0;
	// Bits 0-6 of the scattering alpha hold the lightmap's environment visibility in 126 steps, or 127 where no
	// lightmap lights the pixel; bit 7 marks a pixel that scatters below its surface.
	let scattering_code: f32 = 127.0;
	if (push_constant.indirect_diffuse == 3) {
		indirect = gbuffer_pack_shared_exponent(vec3f(lightmap_light.x, lightmap_light.y, lightmap_light.z) * exposure);
		if (lightmap_light.w >= 0.0) {
			scattering_code = round(lightmap_light.w * 126.0);
		}
	} else if (push_constant.indirect_diffuse == 1) {
		indirect = gbuffer_pack_normal(vec3f(base_normal), 0.0);
	}
	surface_indirect = indirect;
	if (subsurface_scatters) {
		scattering_code = scattering_code + 128.0;
	}
	surface_scattering = vec4f(f32(translucency.x), f32(translucency.y), f32(translucency.z), scattering_code / 255.0);
}
"#;

/// Starts the lighting shader's fragment: it reads the G-buffer at its pixel into the values the lighting suffix
/// reads, under the names a monolithic shader gives them. A background pixel writes what the uber shader of the opaque
/// phase writes there and returns.
///
/// The position comes back from the depth through the view's inverse projection. Its change to the next pixel in x
/// and in y, which local shadows filter over, is where those pixels' rays cross the triangle's plane, see
/// [`GBUFFER_POSITION_DERIVATIVE_SOURCE`], so it matches the change a monolithic shader interpolates across the
/// triangle.
pub(crate) const MATERIAL_LIGHTING_PREFIX_SOURCE: &str = r#"
material_lighting_prefix: fn (input: StageInput) -> void {
	let pixel_coordinates: vec2u = input.pixel;
	let image_extent: vec2u = image_size(visibility_buffer.primitive_index);
	let depth: f32 = fetch(gbuffer.visibility_depth, pixel_coordinates).x;
	if (depth == 0.0) {
		let zero: vec4f = vec4f(0.0, 0.0, 0.0, 0.0);
		lit_output = zero;
		write(material_evaluation.diffuse_radiance_map, pixel_coordinates, zero);
		write(material_evaluation.subsurface_albedo, pixel_coordinates, zero);
		return;
	}
	let exposure: f32 = material_evaluation.lighting_data.exposure;

	let surface_albedo: vec4f = load(gbuffer.surface_albedo);
	let albedo: vec4f16 = vec4f16(vec4f(surface_albedo.x, surface_albedo.y, surface_albedo.z, 1.0));
	let metalness: f16 = f16(surface_albedo.w);
	let packed_normal: u32 = load(gbuffer.surface_normal).x;
	let normal: vec3f16 = vec3f16(gbuffer_unpack_normal(packed_normal));
	let roughness: f16 = f16(gbuffer_unpack_share(packed_normal));
	let surface_emission: vec4f = load(gbuffer.surface_emission);
	let emission: vec3f16 = vec3f16(vec3f(surface_emission.x, surface_emission.y, surface_emission.z) / exposure);
	let packed_geometry: u32 = load(gbuffer.surface_geometry).x;
	let geometric_normal: vec3f = gbuffer_unpack_normal(packed_geometry);
	let occlusion: f16 = f16(gbuffer_unpack_share(packed_geometry));
	// Only blended surfaces pass light through.
	let transmission: vec3f = vec3f(0.0, 0.0, 0.0);

	let inverse_view_projection: mat4f = scene.views.views[push_constant.camera_view].inverse_view_projection;
	let nc: vec2f = make_raster_ndc_from_pixel_coordinates(pixel_coordinates, image_extent);
	let homogeneous_position: vec4f = inverse_view_projection * vec4f(nc.x, nc.y, depth, 1.0);
	let world_space_vertex_position: vec3f = vec3f(homogeneous_position.x, homogeneous_position.y, homogeneous_position.z)
		/ homogeneous_position.w;
	// The view projection maps the position to the pixel's coordinates over w, so w is the inverse of the unprojected one.
	let perspective_w: f32 = 1.0 / homogeneous_position.w;
	let camera_position: vec3f = scene.views.views[push_constant.camera_view].inverse_view * vec4f(0.0, 0.0, 0.0, 1.0);
	let V: vec3f = normalize(camera_position - world_space_vertex_position);
	let V_material: vec3f16 = vec3f16(V);

	// Only local lights' shadow filters read the derivatives, so a frame without local lights skips their four
	// projections and six divisions. The branch is uniform across the draw. On the Sponza hall view at 4K, which has no
	// local lights, building them anyway cost 0.27 ms of the lighting draw (2026-11-29).
	let position_derivative_x: vec3f = vec3f(0.0, 0.0, 0.0);
	let position_derivative_y: vec3f = vec3f(0.0, 0.0, 0.0);
	if (material_evaluation.lighting_data.light_count > material_evaluation.lighting_data.directional_light_count) {
		position_derivative_x = gbuffer_position_derivative(
			inverse_view_projection, vec2f(nc.x + 2.0 / f32(image_extent.x), nc.y), depth, world_space_vertex_position,
			geometric_normal
		);
		position_derivative_y = gbuffer_position_derivative(
			inverse_view_projection, vec2f(nc.x, nc.y + 2.0 / f32(image_extent.y)), depth, world_space_vertex_position,
			geometric_normal
		);
	}

	let surface_scattering: vec4f = load(gbuffer.surface_scattering);
	let scattering_code: u32 = u32(round(surface_scattering.w * 255.0));
	let translucency: vec3f16 = vec3f16(vec3f(surface_scattering.x, surface_scattering.y, surface_scattering.z));

	// Only the indirect diffuse sources read the indirect attachment: lightmaps their light and SSGI the interpolated
	// vertex normal. Surfel and probe GI weigh their history against the geometric normal, so they read none.
	let base_normal: vec3f16 = vec3f16(geometric_normal);
	let lightmap_light: vec4f = vec4f(0.0, 0.0, 0.0, 0.0 - 1.0);
	if (push_constant.indirect_diffuse == 3) {
		let environment_code: u32 = scattering_code & 127;
		if (environment_code != 127) {
			let light: vec3f = gbuffer_unpack_shared_exponent(load(gbuffer.surface_indirect).x) / exposure;
			lightmap_light = vec4f(light.x, light.y, light.z, f32(environment_code) / 126.0);
		}
	} else if (push_constant.indirect_diffuse == 1) {
		base_normal = vec3f16(gbuffer_unpack_normal(load(gbuffer.surface_indirect).x));
	}

	let albedo_rgb: vec3f16 = vec3f16(albedo.x, albedo.y, albedo.z);
	let subsurface_scatters: bool = scattering_code >= 128;
	let diffuse_albedo_rgb: vec3f16 = albedo_rgb;
	if (subsurface_scatters) {
		diffuse_albedo_rgb = vec3f16(sqrt(albedo_rgb.x), sqrt(albedo_rgb.y), sqrt(albedo_rgb.z));
	}
	// Only blended surfaces filter their own sun shadows.
	let first_sun_visibility: f16 = 1.0;
}
"#;
