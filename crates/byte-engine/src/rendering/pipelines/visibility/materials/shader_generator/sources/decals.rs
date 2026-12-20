//! Decals: the block every opaque evaluation shader blends them into the surface with, and its helpers.

/// Returns `position` in the box `decal_to_world` maps the cube from -0.5 to 0.5 onto. A transform never shears, so a
/// coordinate along a box axis is the dot product with the axis over the axis's squared length, without an inverse.
pub(crate) const DECAL_BOX_POSITION_SOURCE: &str = r#"
decal_box_position: fn (decal_to_world: mat4x3f, position: vec3f) -> vec3f {
	let offset: vec3f = position - decal_to_world[3];
	return vec3f(
		dot(decal_to_world[0], offset) / max(dot(decal_to_world[0], decal_to_world[0]), 0.0000000001),
		dot(decal_to_world[1], offset) / max(dot(decal_to_world[1], decal_to_world[1]), 0.0000000001),
		dot(decal_to_world[2], offset) / max(dot(decal_to_world[2], decal_to_world[2]), 0.0000000001)
	);
}
"#;

/// Returns how much of a decal a surface takes for the cosine `facing` between its geometric normal and the decal's
/// `+Z` axis: none at 0.2 and below, all from 0.45 up, as the rendering reference's decals specify.
pub(crate) const DECAL_ANGLE_FADE_SOURCE: &str = r#"
decal_angle_fade: fn (facing: f32) -> f32 {
	return clamp((facing - 0.2) * 4.0, 0.0, 1.0);
}
"#;

/// Blends the decals whose boxes hold an opaque pixel into the material's outputs, oldest first, after the material's
/// body and before the surface resolve, as the rendering reference's decals specify. Every opaque evaluation shader
/// runs it, in every material evaluation mode. It visits only the decals the decal-cluster pass bucketed into the
/// pixel's light cluster.
///
/// The statement that assigns [`DECAL_ARMS_MARKER`] stands where the generator puts the dispatch over the decal
/// materials' arms, which [`super::super::material::decal_body`] writes. An arm reads the `decal_` locals declared
/// before the marker and blends its graph's outputs into the ones declared before the loops.
pub(crate) const MATERIAL_EVALUATION_DECALS_SOURCE: &str = r#"
material_evaluation_decals: fn () -> void {
	let decal_count: u32 = material_evaluation.decal_table.decal_count;
	when decal_count > 0 {
		true => {
			// Each light cluster keeps its own mask words, one bit per decal-table entry.
			let decal_mask_base: u32 = light_cluster_of_pixel(
				pixel_coordinates,
				image_extent,
				perspective_w,
				material_evaluation.light_cluster_parameters.near,
				material_evaluation.light_cluster_parameters.depth_slice_scale
			) * DECAL_CLUSTER_MASK_WORDS;
			let decal_word_count: u32 = (decal_count + 31) >> 5;
			let decal_albedo: vec3f = vec3f(f32(albedo.x), f32(albedo.y), f32(albedo.z));
			let decal_metalness: f32 = f32(metalness);
			let decal_roughness: f32 = f32(roughness);
			let decal_occlusion: f32 = f32(occlusion);
			let decal_emission: vec3f = emission;
			let decal_normal: vec3f = vec3f(normal);
			let texture_footprint: f32 = scene.frame.texture_footprint;
			for (let decal_word: u32 = 0; decal_word < decal_word_count; decal_word = decal_word + 1) {
				// Each pass takes the lowest remaining decal and clears its bit, so decals apply in table order.
				for (
					let decal_bits: u32 = material_evaluation.decal_cluster_masks.words[decal_mask_base + decal_word];
					decal_bits != 0;
					decal_bits = decal_bits & (decal_bits - 1)
				) {
					let decal_index: u32 = decal_word * 32 + find_lsb(decal_bits);
					let decal_to_world: mat4x3f = material_evaluation.decal_table.decals[decal_index].decal_to_world;
					let decal_axis_x: vec3f = decal_to_world[0];
					let decal_axis_y: vec3f = decal_to_world[1];
					let decal_axis_z: vec3f = decal_to_world[2];
					let decal_position: vec3f = decal_box_position(decal_to_world, world_space_vertex_position);
					when abs(decal_position.x) > 0.5 || abs(decal_position.y) > 0.5 || abs(decal_position.z) > 0.5 {
						true => {
							continue;
						}
						false => {}
					}
					// Surfaces facing away from the decal, or meeting it at a grazing angle, take none of it.
					let decal_fade: f32 = decal_angle_fade(dot(geometric_normal, normalize(decal_axis_z)));
					when decal_fade <= 0.0 {
						true => {
							continue;
						}
						false => {}
					}
					let decal_scale_x: f32 = 1.0 / max(dot(decal_axis_x, decal_axis_x), 0.0000000001);
					let decal_scale_y: f32 = 1.0 / max(dot(decal_axis_y, decal_axis_y), 0.0000000001);
					// The top of an image lies toward +Y. The coordinates change across the pixel as the position does.
					let decal_uv: vec2f = vec2f(decal_position.x + 0.5, 0.5 - decal_position.y);
					let decal_uv_dx: vec2f = vec2f(
						dot(decal_axis_x, position_derivative_x) * decal_scale_x,
						0.0 - dot(decal_axis_y, position_derivative_x) * decal_scale_y
					) * texture_footprint;
					let decal_uv_dy: vec2f = vec2f(
						dot(decal_axis_x, position_derivative_y) * decal_scale_x,
						0.0 - dot(decal_axis_y, position_derivative_y) * decal_scale_y
					) * texture_footprint;
					// The box's +X and +Y axes laid onto the surface give the tangent frame of the decal's graph.
					let decal_tangent_direction: vec3f = decal_axis_x - decal_normal * dot(decal_normal, decal_axis_x);
					let decal_tangent: vec3f = decal_tangent_direction
						* inversesqrt(max(dot(decal_tangent_direction, decal_tangent_direction), 0.000000000000000000000000000001));
					let decal_bitangent: vec3f = cross(decal_normal, decal_tangent);
					when dot(decal_bitangent, decal_axis_y) < 0.0 {
						true => {
							decal_bitangent = decal_bitangent * (0.0 - 1.0);
						}
						false => {}
					}
					// The low half of the word is the decal material's table entry, and the high half its parameter block.
					let decal_material_word: u32 = material_evaluation.decal_table.decals[decal_index].material;
					let decal_material_index: u32 = decal_material_word & 65535;
					let decal_arm: u32 = material_evaluation.decal_table.decals[decal_index].arm;
					decal_arms_marker = 0;
				}
			}
			albedo = vec4f16(f16(decal_albedo.x), f16(decal_albedo.y), f16(decal_albedo.z), albedo.w);
			metalness = f16(decal_metalness);
			roughness = f16(decal_roughness);
			occlusion = f16(decal_occlusion);
			emission = decal_emission;
			normal = vec3f16(decal_normal);
		}
		false => {}
	}
}
"#;

/// The name [`MATERIAL_EVALUATION_DECALS_SOURCE`] assigns where the dispatch over the decal materials' arms goes.
pub(crate) const DECAL_ARMS_MARKER: &str = "decal_arms_marker";

/// Skips a decal the pixel takes none of. A decal arm runs it once its graph's `opacity` gave `decal_coverage`.
pub(crate) const DECAL_COVERAGE_TEST_SOURCE: &str = r#"
decal_coverage_test: fn () -> void {
	when decal_coverage <= 0.0 {
		true => {
			continue;
		}
		false => {}
	}
}
"#;

/// Skips a decal whose material no arm of the shader evaluates: the shader was baked before the material.
pub(crate) const DECAL_SKIP_SOURCE: &str = r#"
decal_skip: fn () -> void {
	continue;
}
"#;
