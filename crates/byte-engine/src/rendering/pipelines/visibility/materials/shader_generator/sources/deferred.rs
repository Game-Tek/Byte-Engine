//! The BESL of `deferred` material evaluation: the statements that start and end a surface shader, the lighting
//! shader's G-buffer reads, and the packings both share. The rendering reference's deferred G-buffer specifies the
//! attachments; [`super::super::ast::deferred_gbuffer_outputs`] declares them.

/// Folds a unit vector onto the octahedron's two coordinates, each in `[-1, 1]`, after Cigolle et al., "A Survey of
/// Efficient Representations for Independent Unit Vectors" (2014). `decode_octahedral_normal` unfolds the same mapping.
pub(crate) const GBUFFER_ENCODE_OCTAHEDRAL_SOURCE: &str = r#"
gbuffer_encode_octahedral: fn (normal: vec3f) -> vec2f {
	let projected: vec3f = normal / (abs(normal.x) + abs(normal.y) + abs(normal.z));
	when projected.z < 0.0 {
		true => {
			// The lower hemisphere folds over the diagonals onto the outer triangles of the square.
			return vec2f(
				(1.0 - abs(projected.y)) * (step(0.0, projected.x) * 2.0 - 1.0),
				(1.0 - abs(projected.x)) * (step(0.0, projected.y) * 2.0 - 1.0)
			);
		}
		false => {}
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
	when floor(largest / scale + 0.5) >= 512.0 {
		true => {
			exponent = exponent + 1.0;
			scale = scale * 2.0;
		}
		false => {}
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

/// Returns how far the surface moves from `position` to a neighboring pixel whose unprojected homogeneous coordinates
/// are `homogeneous_position + step_column` at `depth` and `homogeneous_position + step_column + near_delta` on the
/// near plane: where that pixel's ray crosses the plane through `position` with normal `plane_normal`, after Igehy,
/// "Tracing Ray Differentials" (1999). Stepping from the already-unprojected `homogeneous_position` avoids redundant
/// matrix multiplies while serving perspective and orthographic views alike.
pub(crate) const GBUFFER_POSITION_DERIVATIVE_SOURCE: &str = r#"
gbuffer_position_derivative: fn (
	homogeneous_position: vec4f,
	step_column: vec4f,
	near_delta: vec4f,
	position: vec3f,
	plane_normal: vec3f
) -> vec3f {
	let far: vec4f = homogeneous_position + step_column;
	let near: vec4f = far + near_delta;
	let origin: vec3f = vec3f(near.x, near.y, near.z) / near.w;
	let ray: vec3f = vec3f(far.x, far.y, far.z) / far.w - origin;
	// A ray along the plane never crosses it. The floor keeps a grazing triangle's derivative large but finite.
	let facing: f32 = dot(ray, plane_normal);
	when abs(facing) < 0.000001 {
		true => {
			facing = 0.000001;
		}
		false => {}
	}
	return origin + ray * (dot(position - origin, plane_normal) / facing) - position;
}
"#;

/// Starts a deferred surface shader: its pixel and the arm key of the material covering it.
///
/// Hardware Early-Z (`depth_compare = not_equal` against `0.0`) already rejects all sky pixels before the fragment
/// runs, so it never bails out.
pub(crate) const MATERIAL_EVALUATION_FRAGMENT_SOURCE: &str = r#"
material_evaluation_fragment: fn (input: StageInput) -> void {
	let pixel_coordinates: vec2u = input.pixel;
	let image_extent: vec2u = image_size(visibility_buffer.visibility);
	let visibility_id: u32 = image_load_u32(visibility_buffer.visibility, pixel_coordinates);
	// The ID names the lane that culled the pixel's meshlet; the lane's work item names the instance.
	let work_item: u32 = visible_work_item(scene, visibility_id);
	let instance_index: u32 = work_item_instance(work_item);
	let mesh_instance: MeshInstance = scene.mesh_instances[instance_index];
	let material_arm: u32 = scene.material_evaluations.evaluation_indices[mesh_instance.material & MESH_INSTANCE_MATERIAL_MASK];
}
"#;

/// Ends a pixel the runtime gave no arm of the surface shader. No pixel reaches it, see the uber coverage rule, but a
/// fragment that returned would write undefined attachments, so it bails out. Only a `main` built bailing holds it.
pub(crate) const BAIL_SOURCE: &str = r#"
bail_fragment: fn () -> void | () {
	return ();
}
"#;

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

/// Blends the decals whose boxes hold a deferred surface shader's pixel into the material's `albedo`, `roughness`, and
/// `normal`, oldest first, after the material's arm and before the surface resolve, as the rendering reference's decals
/// specify. It visits only the decals the decal-cluster pass bucketed into the pixel's light cluster.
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
			let decal_roughness: f32 = f32(roughness);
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
					let decal_color: vec4f = sample_texture_2d_array_grad(
						scene.textures,
						material_evaluation.decal_table.decals[decal_index].albedo_texture,
						decal_uv,
						decal_uv_dx,
						decal_uv_dy
					);
					let decal_coverage: f32 = clamp(decal_color.w, 0.0, 1.0) * decal_fade;
					when decal_coverage <= 0.0 {
						true => {
							continue;
						}
						false => {}
					}
					decal_albedo = mix(decal_albedo, vec3f(decal_color.x, decal_color.y, decal_color.z), decal_coverage);
					decal_roughness = mix(decal_roughness, material_evaluation.decal_table.decals[decal_index].roughness, decal_coverage);
					let decal_normal_texture: u32 = material_evaluation.decal_table.decals[decal_index].normal_texture;
					when decal_normal_texture != NO_DECAL_TEXTURE {
						true => {
							let decal_texel: vec4f = sample_texture_2d_array_grad(
								scene.textures, decal_normal_texture, decal_uv, decal_uv_dx, decal_uv_dy
							);
							// Two channels suffice for a unit vector in the upper hemisphere, so block-compressed normal maps that
							// keep only red and green read the same.
							let decal_xy: vec2f = vec2f(decal_texel.x, decal_texel.y) * 2.0 - vec2f(1.0, 1.0);
							let decal_tangent_z: f32 = sqrt(max(1.0 - dot(decal_xy, decal_xy), 0.0));
							// The box's +X and +Y axes laid onto the surface give the tangent frame.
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
							let decal_surface_normal: vec3f = normalize(
								decal_xy.x * decal_tangent + decal_xy.y * decal_bitangent + decal_tangent_z * decal_normal
							);
							decal_normal = normalize(mix(decal_normal, decal_surface_normal, decal_coverage));
						}
						false => {}
					}
				}
			}
			albedo = vec4f16(f16(decal_albedo.x), f16(decal_albedo.y), f16(decal_albedo.z), albedo.w);
			roughness = f16(decal_roughness);
			normal = vec3f16(decal_normal);
		}
		false => {}
	}
}
"#;

/// Writes a surface shader's G-buffer attachments from the material's outputs and the surface resolve. The outputs are
/// declared by [`super::super::ast::deferred_gbuffer_outputs`].
pub(crate) const MATERIAL_EVALUATION_GBUFFER_SOURCE: &str = r#"
material_evaluation_gbuffer: fn () -> void {
	let exposure: f32 = material_evaluation.lighting_data.exposure;
	surface_albedo = vec4f(f32(albedo.x), f32(albedo.y), f32(albedo.z), f32(metalness));
	surface_normal = gbuffer_pack_normal(vec3f(normal), f32(roughness));
	surface_emission = vec4f(emission.x * exposure, emission.y * exposure, emission.z * exposure, 0.0);
	surface_geometry = gbuffer_pack_normal(geometric_normal, f32(occlusion));
	// A frame lit by lightmaps keeps the lightmap light the surface resolve read, pre-exposed like the emission; one lit
	// by SSGI keeps the interpolated vertex normal its history texels are weighed with. Surfel and probe GI weigh theirs
	// against the geometric normal, so their frames leave the attachment unwritten.
	let indirect: u32 = 0;
	// Bits 0-6 of the scattering alpha hold the lightmap's environment visibility in 126 steps, or 127 where no
	// lightmap lights the pixel; bit 7 marks a pixel that scatters below its surface.
	let scattering_code: f32 = 127.0;
	when push_constant.indirect_diffuse == 1 {
		true => {
			indirect = gbuffer_pack_normal(vec3f(base_normal), 0.0);
		}
		false => {}
	}
	when lightmap_enabled {
		true => {
			indirect = gbuffer_pack_shared_exponent(vec3f(lightmap_light.x, lightmap_light.y, lightmap_light.z) * exposure);
			when lightmap_light.w >= 0.0 {
				true => {
					scattering_code = round(lightmap_light.w * 126.0);
				}
				false => {}
			}
		}
		false => {}
	}
	surface_indirect = indirect;
	when subsurface_scatters {
		true => {
			scattering_code = scattering_code + 128.0;
		}
		false => {}
	}
	surface_scattering = vec4f(f32(translucency.x), f32(translucency.y), f32(translucency.z), scattering_code / 255.0);
}
"#;

/// Starts the primary deferred lighting shader's fragment: reads the G-buffer at its pixel into the values the
/// lighting suffix reads, under the names a monolithic shader gives them.
///
/// Hardware Early-Z (`depth_compare = not_equal` against `0.0`) rejects all sky pixels before the fragment runs, so it
/// never bails out. Local lights and their shadow derivatives live in [`MATERIAL_LIGHTING_LOCAL_PREFIX_SOURCE`].
pub(crate) const MATERIAL_LIGHTING_PREFIX_SOURCE: &str = r#"
material_lighting_prefix: fn (input: StageInput) -> void {
	let pixel_coordinates: vec2u = input.pixel;
	let image_extent: vec2u = image_size(visibility_buffer.visibility);
	let depth: f32 = fetch(gbuffer.visibility_depth, pixel_coordinates).x;
	let exposure: f32 = material_evaluation.lighting_data.exposure;
	let inverse_exposure: f32 = 1.0 / exposure;

	let surface_albedo: vec4f = load(gbuffer.surface_albedo);
	let albedo: vec4f16 = vec4f16(vec4f(surface_albedo.x, surface_albedo.y, surface_albedo.z, 1.0));
	let metalness: f16 = f16(surface_albedo.w);
	let packed_normal: u32 = load(gbuffer.surface_normal).x;
	let normal: vec3f16 = vec3f16(gbuffer_unpack_normal(packed_normal));
	let roughness: f16 = f16(gbuffer_unpack_share(packed_normal));
	let surface_emission: vec4f = load(gbuffer.surface_emission);
	let emission: vec3f = vec3f(surface_emission.x, surface_emission.y, surface_emission.z) * inverse_exposure;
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
	let inverse_view: mat4x3f = scene.views.views[push_constant.camera_view].inverse_view;
	let camera_position: vec3f = inverse_view[3];
	let V: vec3f = normalize(camera_position - world_space_vertex_position);
	let V_material: vec3f16 = vec3f16(V);

	let surface_scattering: vec4f = load(gbuffer.surface_scattering);
	let scattering_code: u32 = u32(round(surface_scattering.w * 255.0));
	let translucency: vec3f16 = vec3f16(vec3f(surface_scattering.x, surface_scattering.y, surface_scattering.z));

	// Only the indirect diffuse sources read the indirect attachment: lightmaps their light and SSGI the interpolated
	// vertex normal. Surfel and probe GI weigh their history against the geometric normal, so they read none.
	let base_normal: vec3f16 = vec3f16(geometric_normal);
	let lightmap_enabled: bool = push_constant.indirect_diffuse == 3;
	let lightmap_light: vec4f = vec4f(0.0, 0.0, 0.0, 0.0 - 1.0);
	when lightmap_enabled {
		true => {
			let environment_code: u32 = scattering_code & 127;
			when environment_code != 127 {
				true => {
					let light: vec3f = gbuffer_unpack_shared_exponent(load(gbuffer.surface_indirect).x) * inverse_exposure;
					lightmap_light = vec4f(light.x, light.y, light.z, f32(environment_code) / 126.0);
				}
				false => {}
			}
		}
		false => {}
	}
	when push_constant.indirect_diffuse == 1 {
		true => {
			base_normal = vec3f16(gbuffer_unpack_normal(load(gbuffer.surface_indirect).x));
		}
		false => {}
	}

	let albedo_rgb: vec3f16 = vec3f16(albedo.x, albedo.y, albedo.z);
	let subsurface_scatters: bool = scattering_code >= 128;
	let diffuse_albedo_rgb: vec3f16 = albedo_rgb;
	when subsurface_scatters {
		true => {
			diffuse_albedo_rgb = vec3f16(sqrt(albedo_rgb.x), sqrt(albedo_rgb.y), sqrt(albedo_rgb.z));
		}
		false => {}
	}
	// Only blended surfaces filter their own sun shadows.
	let first_sun_visibility: f16 = 1.0;
}
"#;

/// Adds the on-tile local-lights diffuse contribution into `diffuse` before `MATERIAL_EVALUATION_SUFFIX_FINAL_SOURCE`
/// writes `subsurface_diffuse`, `diffuse_radiance_map`, and `Lit`, so subsurface scattering and SSGI both see local
/// lights without storage-image read-modify-write hazards.
pub(crate) const MATERIAL_LIGHTING_LOCAL_COMBINE_SOURCE: &str = r#"
material_lighting_local_combine: fn () -> void {
	when material_evaluation.lighting_data.light_count > material_evaluation.lighting_data.directional_light_count {
		true => {
			let local_diffuse_texel: vec4f = load(gbuffer.local_diffuse);
			diffuse = diffuse + vec3f(local_diffuse_texel.x, local_diffuse_texel.y, local_diffuse_texel.z) * inverse_exposure;
		}
		false => {}
	}
}
"#;

/// Starts the deferred local-lights shader: checks whether the pixel's cluster holds any local light before unpacking
/// the G-buffer or setting up BRDF constants, discarding empty clusters so they touch neither tile attachments nor
/// G-buffer memory. Lit clusters unpack the G-buffer, rebuild world position and screen-space position derivatives for
/// local shadow filters, and seed the BRDF constants before [`super::material::MATERIAL_EVALUATION_LOCAL_LIGHTS_SOURCE`].
pub(crate) const MATERIAL_LIGHTING_LOCAL_PREFIX_SOURCE: &str = r#"
material_lighting_local_prefix: fn (input: StageInput) -> void | () {
	let pixel_coordinates: vec2u = input.pixel;
	let image_extent: vec2u = image_size(visibility_buffer.visibility);
	let depth: f32 = fetch(gbuffer.visibility_depth, pixel_coordinates).x;
	let perspective_w: f32 = material_evaluation.half_resolution_view.depth_unproject_numerator
		/ (depth + material_evaluation.half_resolution_view.depth_unproject_denominator_offset);
	let precheck_light_count: u32 = material_evaluation.lighting_data.light_count;
	let precheck_directional_count: u32 = material_evaluation.lighting_data.directional_light_count;
	let precheck_cluster_base: u32 = light_cluster_of_pixel(
		pixel_coordinates,
		image_extent,
		perspective_w,
		material_evaluation.light_cluster_parameters.near,
		material_evaluation.light_cluster_parameters.depth_slice_scale
	) * 32;
	let precheck_word_count: u32 = (precheck_light_count + 31) >> 5;
	let any_cluster_light: u32 = 0;
	for (let precheck_word: u32 = precheck_directional_count >> 5; precheck_word < precheck_word_count; precheck_word = precheck_word + 1) {
		any_cluster_light = any_cluster_light | material_evaluation.light_cluster_masks.words[precheck_cluster_base + precheck_word];
	}
	when any_cluster_light == 0 {
		true => {
			return ();
		}
		false => {}
	}

	let surface_albedo: vec4f = load(gbuffer.surface_albedo);
	let albedo_rgb: vec3f16 = vec3f16(vec3f(surface_albedo.x, surface_albedo.y, surface_albedo.z));
	let metalness: f16 = f16(surface_albedo.w);
	let packed_normal: u32 = load(gbuffer.surface_normal).x;
	let normal: vec3f16 = vec3f16(gbuffer_unpack_normal(packed_normal));
	let roughness: f16 = f16(gbuffer_unpack_share(packed_normal));
	let packed_geometry: u32 = load(gbuffer.surface_geometry).x;
	let geometric_normal: vec3f = gbuffer_unpack_normal(packed_geometry);

	let inverse_view_projection: mat4f = scene.views.views[push_constant.camera_view].inverse_view_projection;
	let nc: vec2f = make_raster_ndc_from_pixel_coordinates(pixel_coordinates, image_extent);
	let homogeneous_position: vec4f = inverse_view_projection * vec4f(nc.x, nc.y, depth, 1.0);
	let world_space_vertex_position: vec3f = vec3f(homogeneous_position.x, homogeneous_position.y, homogeneous_position.z)
		/ homogeneous_position.w;
	let inverse_view: mat4x3f = scene.views.views[push_constant.camera_view].inverse_view;
	let camera_position: vec3f = inverse_view[3];
	let V: vec3f = normalize(camera_position - world_space_vertex_position);
	let V_material: vec3f16 = vec3f16(V);

	let near_delta: vec4f = inverse_view_projection[2] * (1.0 - depth);
	let position_derivative_x: vec3f = gbuffer_position_derivative(
		homogeneous_position,
		inverse_view_projection[0] * (2.0 / f32(image_extent.x)),
		near_delta,
		world_space_vertex_position,
		geometric_normal
	);
	let position_derivative_y: vec3f = gbuffer_position_derivative(
		homogeneous_position,
		inverse_view_projection[1] * (2.0 / f32(image_extent.y)),
		near_delta,
		world_space_vertex_position,
		geometric_normal
	);

	let surface_scattering: vec4f = load(gbuffer.surface_scattering);
	let scattering_code: u32 = u32(round(surface_scattering.w * 255.0));
	let translucency: vec3f16 = vec3f16(vec3f(surface_scattering.x, surface_scattering.y, surface_scattering.z));
	let subsurface_scatters: bool = scattering_code >= 128;
	let diffuse_albedo_rgb: vec3f16 = albedo_rgb;
	when subsurface_scatters {
		true => {
			diffuse_albedo_rgb = vec3f16(sqrt(albedo_rgb.x), sqrt(albedo_rgb.y), sqrt(albedo_rgb.z));
		}
		false => {}
	}

	let one_minus_metalness: f16 = f16(1.0) - metalness;
	let F0: vec3f16 = vec3f16(0.04, 0.04, 0.04) * one_minus_metalness + albedo_rgb * metalness;
	let NdotV: f16 = max(dot(normal, V_material), f16(0.0));
	let light_lobe_alpha: f32 = max(f32(roughness) * f32(roughness), 0.002025);
	let adjusted_roughness: f16 = roughness + 1.0;
	let geometry_k: f16 = adjusted_roughness * adjusted_roughness / 8.0;
	let geometry_view: f16 = NdotV / (NdotV * (1.0 - geometry_k) + geometry_k);
	let view_brdf: vec2f16 = environment_brdf(NdotV, roughness);
	let view_diffuse_transmission: f16 = clamp(f16(1.0) - (f16(0.04) * view_brdf.x + view_brdf.y), f16(0.0), f16(1.0));
	let direct_diffuse_normalization: f16 = f16(1.0) / (f16(3.14159265359) * (f16(1.0) - average_specular_albedo(roughness)));
	let direct_diffuse_albedo: vec3f16 = one_minus_metalness * view_diffuse_transmission * diffuse_albedo_rgb * direct_diffuse_normalization;
	let direct_translucency: vec3f16 = one_minus_metalness * view_diffuse_transmission * translucency * direct_diffuse_normalization;
	let passes_light: bool = max(max(translucency.x, translucency.y), translucency.z) > 0.0;

	let diffuse: vec3f = vec3f(0.0, 0.0, 0.0);
	let specular: vec3f = vec3f(0.0, 0.0, 0.0);
	let total_irradiance: vec3f = vec3f(0.0, 0.0, 0.0);
}
"#;

/// Finishes the deferred local-lights shader: writes pre-exposed local specular radiance to `lit_output` (attachment 6)
/// and pre-exposed local diffuse radiance to `local_diffuse_output` (attachment 7) so the primary deferred lighting pass
/// folds local diffuse into subsurface scattering, SSGI, and `Lit` in one race-free pass.
pub(crate) const MATERIAL_LIGHTING_LOCAL_OUTPUT_SOURCE: &str = r#"
material_lighting_local_output: fn () -> void {
	let exposure: f32 = material_evaluation.lighting_data.exposure;
	let exposed_specular: vec3f = specular * exposure;
	let exposed_diffuse: vec3f = diffuse * exposure;
	lit_output = vec4f(exposed_specular.x, exposed_specular.y, exposed_specular.z, 0.0);
	local_diffuse_output = vec4f(exposed_diffuse.x, exposed_diffuse.y, exposed_diffuse.z, 0.0);
}
"#;

/// Ends the impostor bake shader: writes the pixel's unlit surface to the bake's three color attachments, as the
/// impostors reference's atlas layers hold them before encoding. The normal's alpha holds the surface's depth in the
/// frame's reverse-Z view, which is never zero on a drawn surface, so the bake reads zero as background.
pub(crate) const IMPOSTOR_BAKE_OUTPUT_SOURCE: &str = r#"
impostor_bake_output: fn () -> void {
	let bake_clip: vec4f = view_projection * vec4f(world_space_vertex_position.x, world_space_vertex_position.y, world_space_vertex_position.z, 1.0);
	impostor_albedo = vec4f(f32(albedo.x), f32(albedo.y), f32(albedo.z), 1.0);
	impostor_normal = vec4f(f32(normal.x), f32(normal.y), f32(normal.z), max(bake_clip.z / bake_clip.w, 0.000001));
	impostor_surface = vec4f(f32(roughness), f32(metalness), f32(occlusion), 0.0);
}
"#;
