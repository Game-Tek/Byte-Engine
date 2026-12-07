// Screen-space reflection helpers. Material evaluation traces one mirror ray per pixel through this frame's min depth
// pyramid, walking its mips hierarchically, and reads the light at the hit from last frame's lit image.
//
// A ray's light is blurred to the width of its reflection cone, as Uludag's "Hi-Z Screen-Space Cone-Traced Reflections"
// (GPU Pro 5, 2014) reads a pre-blurred light pyramid, though from one read at the hit instead of several along the
// cone.
//
// The helpers read the `reflection_parameters`, `previous_lit`, `previous_lit_pyramid`, and `previous_depth` bindings that
// `screen_space_reflection_scope` declares, and the shared `depth_pyramid` binding. Each helper only calls helpers declared above it.

// Returns the ray parameter at which a ray leaves pyramid cell `cell`, `cell_size` mip-zero texels wide, along a path
// whose reciprocal components are `inverse_delta`, in mip-zero texels. `boundary` picks the cell side the ray heads for
// on each axis, one where the path grows and zero where it shrinks, and `exit_offset` is the hair past that side the
// exit lies at, so the next read lands in the next cell, less the path's start. FidelityFX SSSR's
// `FFX_SSSR_AdvanceRay` builds the same boundary planes. The march computes `boundary` and `exit_offset` once per ray
// and finds each cell once, so a call divides by nothing.
pub(crate) const REFLECTION_CELL_EXIT_SOURCE: &str = r#"
reflection_cell_exit: fn (cell: vec2f, cell_size: f32, boundary: vec2f, exit_offset: vec2f, inverse_delta: vec2f) -> f32 {
	let plane: vec2f = (cell + boundary) * cell_size + exit_offset;
	return min(plane.x * inverse_delta.x, plane.y * inverse_delta.y);
}
"#;

// Converts a fraction of a ray's screen path into the fraction of its world-space length. Depth is linear along the
// world-space ray, while 1/depth is linear along its screen path.
pub(crate) const REFLECTION_WORLD_FRACTION_SOURCE: &str = r#"
reflection_world_fraction: fn (screen_fraction: f32, start_z: f32, end_z: f32) -> f32 {
	return screen_fraction * start_z / ((1.0 - screen_fraction) * end_z + screen_fraction * start_z);
}
"#;

// Returns how far a pixel of the previous frame lies from a hit at view depth `hit_depth`, as a fraction of that depth,
// from the pixel's reversed device depth. The background, at zero, is never close.
pub(crate) const REFLECTION_HISTORY_DEPTH_ERROR_SOURCE: &str = r#"
reflection_history_depth_error: fn (material_evaluation: MaterialEvaluation, device_depth: f32, hit_depth: f32) -> f32 {
	when device_depth == 0.0 {
		true => {
			return 1.0;
		}
		false => {}
	}
	// The previous camera's clip w is its view depth, which the pixel's device depth unprojects to.
	let pixel_depth: f32 = material_evaluation.reflection_parameters.previous_depth_unproject_numerator
		/ (device_depth + material_evaluation.reflection_parameters.previous_depth_unproject_denominator_offset);
	return abs(pixel_depth - hit_depth) / hit_depth;
}
"#;

// Reads last frame's light where the previous camera saw `world_position`, converted back to unexposed radiance, at
// `light_level`: level 0 is the lit image, and level `n` past it is mip `n - 1` of the reflection light pyramid, so a
// cone a pixel wide or narrower reads its pixel. Returns zero alpha when the previous frame did not see that surface.
//
// `hit_level` is the min depth pyramid mip the ray hit at. A hit there lies on the nearest depth of a cell `2^level`
// texels wide, which the depth under it can lie behind, so the depth tolerance grows with the cell.
//
// A hit past the screen's edge was found in the mirrored depth, so its light is read from the same mirrored pixel:
// the coordinate folds back across the edge it crossed, as the depth pyramid's mirror sampler folds it.
//
// The trace finds hits in half-resolution depth, which keeps the nearest of each 2x2 pixel block, while light is
// stored per full-resolution pixel. Next to an object's edge, the pixel under the hit can belong to the background.
// So the depths of the four pixels around the hit are read, and only the one whose previous depth matches the hit
// supplies light.
pub(crate) const REFLECTION_HISTORY_RADIANCE_SOURCE: &str = r#"
reflection_history_radiance: fn (material_evaluation: MaterialEvaluation, world_position: vec3f, hit_level: u32, light_level: f32) -> vec4f {
	let miss: vec4f = vec4f(0.0, 0.0, 0.0, 0.0);
	let clip: vec4f = material_evaluation.reflection_parameters.world_to_previous_clip * vec4f(
		world_position.x,
		world_position.y,
		world_position.z,
		1.0
	);
	when clip.w <= 0.0 {
		true => {
			return miss;
		}
		false => {}
	}
	let unfolded_uv: vec2f = vec2f(0.5 + 0.5 * clip.x / clip.w, 0.5 - 0.5 * clip.y / clip.w);
	// Only one mirrored copy lies around the screen; folding further would read unrelated pixels.
	when unfolded_uv.x < -1.0 || unfolded_uv.x > 2.0 || unfolded_uv.y < -1.0 || unfolded_uv.y > 2.0 {
		true => {
			return miss;
		}
		false => {}
	}
	let uv: vec2f = vec2f(
		min(abs(unfolded_uv.x), 2.0 - abs(unfolded_uv.x)),
		min(abs(unfolded_uv.y), 2.0 - abs(unfolded_uv.y))
	);
	let lit_extent: vec2u = texture_size(material_evaluation.previous_lit);
	let base_x: f32 = floor(uv.x * f32(lit_extent.x) - 0.5);
	let base_y: f32 = floor(uv.y * f32(lit_extent.y) - 0.5);
	let x0: u32 = u32(clamp(base_x, 0.0, f32(lit_extent.x - 1)));
	let x1: u32 = u32(clamp(base_x + 1.0, 0.0, f32(lit_extent.x - 1)));
	let y0: u32 = u32(clamp(base_y, 0.0, f32(lit_extent.y - 1)));
	let y1: u32 = u32(clamp(base_y + 1.0, 0.0, f32(lit_extent.y - 1)));
	// One gather reads the four depths: the reflection sampler mirrors the image past its edges, which lands on the
	// same texels as clamping the 2x2 block's coordinates. Gather returns the second row left then right, then the
	// first row right then left.
	let depth_quad: vec4f = gather(
		material_evaluation.previous_depth,
		vec2f((base_x + 1.0) / f32(lit_extent.x), (base_y + 1.0) / f32(lit_extent.y))
	);
	// A pixel belongs to the hit only when its view depth is within this fraction of the hit's depth. The first of
	// equally close pixels wins, and an error still at the tolerance means none did. Only the winner's light is read,
	// so the four colors never stay live while the depths are compared.
	let tolerance: f32 = 0.05 * f32(1 << hit_level);
	let best_error: f32 = tolerance;
	let best_texel: vec2u = vec2u(x0, y0);
	let error_0: f32 = reflection_history_depth_error(material_evaluation, depth_quad.w, clip.w);
	when error_0 < best_error {
		true => {
			best_error = error_0;
		}
		false => {}
	}
	let error_1: f32 = reflection_history_depth_error(material_evaluation, depth_quad.z, clip.w);
	when error_1 < best_error {
		true => {
			best_error = error_1;
			best_texel = vec2u(x1, y0);
		}
		false => {}
	}
	let error_2: f32 = reflection_history_depth_error(material_evaluation, depth_quad.x, clip.w);
	when error_2 < best_error {
		true => {
			best_error = error_2;
			best_texel = vec2u(x0, y1);
		}
		false => {}
	}
	let error_3: f32 = reflection_history_depth_error(material_evaluation, depth_quad.y, clip.w);
	when error_3 < best_error {
		true => {
			best_error = error_3;
			best_texel = vec2u(x1, y1);
		}
		false => {}
	}
	when best_error >= tolerance {
		true => {
			return miss;
		}
		false => {}
	}
	// A cone a pixel wide or narrower reads the pixel whose depth matched; a wider one the blurred light around the
	// hit, trilinearly; between them the two blend, so the blur grows without a step.
	let color: vec4f = vec4f(0.0, 0.0, 0.0, 0.0);
	when light_level >= 1.0 {
		true => {
			color = texture_lod(material_evaluation.previous_lit_pyramid, uv, light_level - 1.0);
		}
		false => {
			color = fetch(material_evaluation.previous_lit, best_texel);
			when light_level > 0.0 {
				true => {
					color = mix(color, texture_lod(material_evaluation.previous_lit_pyramid, uv, 0.0), light_level);
				}
				false => {}
			}
		}
	}
	// The lit image holds light already multiplied by last frame's exposure, which keeps highlights in range.
	let radiance: vec3f = vec3f(color.x, color.y, color.z) / material_evaluation.reflection_parameters.previous_exposure;
	// One non-finite texel would otherwise spread through every later frame's reflections.
	when is_finite(radiance.x + radiance.y + radiance.z) == false {
		true => {
			return miss;
		}
		false => {}
	}
	return vec4f(max(radiance.x, 0.0), max(radiance.y, 0.0), max(radiance.z, 0.0), 1.0);
}
"#;

// Traces one reflection ray from a surface and returns the unexposed radiance it finds in RGB and how much to trust
// it in alpha. Zero alpha means the ray found nothing on screen, so the caller keeps the environment.
//
// `position` is the world-space surface point, `normal` its geometric normal, and `direction` the unit reflection
// direction. `view_depth` is the surface's view depth, its clip w, and `roughness` its perceptual roughness, which sets
// the reflection cone's width. `view_projection` is the camera that drew this frame's depth.
pub(crate) const TRACE_SCREEN_SPACE_REFLECTION_SOURCE: &str = r#"
trace_screen_space_reflection: fn (
	material_evaluation: MaterialEvaluation,
	position: vec3f,
	normal: vec3f,
	direction: vec3f,
	view_depth: f32,
	roughness: f32,
	view_projection: mat4f
) -> vec4f {
	let miss: vec4f = vec4f(0.0, 0.0, 0.0, 0.0);
	when material_evaluation.reflection_parameters.history_valid == 0 {
		true => {
			return miss;
		}
		false => {}
	}
	// View depth changes along the ray at this rate per world unit. A ray heading toward the camera can only reach
	// the sides of objects that face away from the camera, which the depth buffer does not hold, so it fades out.
	let direction_clip: vec4f = view_projection * vec4f(direction.x, direction.y, direction.z, 0.0);
	let facing_fade: f32 = clamp(1.0 + 2.0 * direction_clip.w, 0.0, 1.0);
	when facing_fade == 0.0 {
		true => {
			return miss;
		}
		false => {}
	}

	// Move the origin off the surface, relative to its distance, so the first steps do not hit the start pixel.
	let origin: vec3f = position + normal * (view_depth * 0.002);
	// World-space reach of one ray. Reflections of geometry further away than this come from the environment.
	let max_distance: f32 = 32.0;
	let ray_length: f32 = max_distance;
	// The projection is linear, so the far end's clip position follows from the origin's and the direction's.
	let start_clip: vec4f = view_projection * vec4f(origin.x, origin.y, origin.z, 1.0);
	let end_clip: vec4f = start_clip + direction_clip * ray_length;
	// Stop rays in front of the camera plane so every step keeps a positive depth.
	let minimum_z: f32 = start_clip.w * 0.05;
	when end_clip.w < minimum_z {
		true => {
			let kept_fraction: f32 = (start_clip.w - minimum_z) / (start_clip.w - end_clip.w);
			end_clip = mix(start_clip, end_clip, kept_fraction);
			ray_length = ray_length * kept_fraction;
		}
		false => {}
	}
	// The path's two ends' inverse depths, which project them and interpolate depth along it, each taken once.
	let inverse_start_z: f32 = 1.0 / start_clip.w;
	let inverse_far_z: f32 = 1.0 / end_clip.w;

	// The path is clipped in normalized image coordinates, which do not depend on the pyramid's resolution.
	let origin_uv: vec2f = vec2f(0.5 + 0.5 * start_clip.x * inverse_start_z, 0.5 - 0.5 * start_clip.y * inverse_start_z);
	let far_uv: vec2f = vec2f(0.5 + 0.5 * end_clip.x * inverse_far_z, 0.5 - 0.5 * end_clip.y * inverse_far_z);
	// Past the screen's edge the depth pyramid repeats mirrored, so a ray keeps marching into the mirrored copy instead
	// of ending at the border. Mirrored depth is only a plausible stand-in for the unseen scene, so the path is cut this
	// far past each edge, in image widths, and hits fade out on the way there. Every step lands where the mirrored copy
	// still resembles the scene, and none are wasted beyond it.
	let mirror_reach: f32 = 0.5;
	let path: vec2f = far_uv - origin_uv;
	let exit_fraction: f32 = 1.0;
	when path.x > 0.0 {
		true => {
			exit_fraction = min(exit_fraction, (1.0 + mirror_reach - origin_uv.x) / path.x);
		}
		false => when path.x < 0.0 {
			true => {
				exit_fraction = min(exit_fraction, (-mirror_reach - origin_uv.x) / path.x);
			}
			false => {}
		}
	}
	when path.y > 0.0 {
		true => {
			exit_fraction = min(exit_fraction, (1.0 + mirror_reach - origin_uv.y) / path.y);
		}
		false => when path.y < 0.0 {
			true => {
				exit_fraction = min(exit_fraction, (-mirror_reach - origin_uv.y) / path.y);
			}
			false => {}
		}
	}
	when exit_fraction <= 0.0 {
		true => {
			return miss;
		}
		false => {}
	}
	// Screen position and 1/z are both linear along the projected ray, so cutting both at the same fraction keeps the
	// ray on its line.
	ray_length = ray_length * reflection_world_fraction(exit_fraction, start_clip.w, end_clip.w);
	let inverse_end_z: f32 = mix(inverse_start_z, inverse_far_z, exit_fraction);
	let end_z: f32 = 1.0 / inverse_end_z;

	// Rays walk the min depth pyramid hierarchically, as AMD's FidelityFX SSSR (`FFX_SSSR_HierarchicalRaymarch`) does:
	// in front of a cell's nearest depth the ray jumps to the cell's exit and climbs a mip, up to the pyramid's last,
	// whose one texel covers the screen, so open space is crossed in cells that double with every read; where the ray
	// reaches the cell's nearest depth it moves there and descends. A cell's nearest depth stands for a solid slab
	// behind it, so at mip zero a ray that lies further behind a texel's depth than the thickness passed behind the
	// object instead of hitting it, and keeps walking past that texel, as Unity HDRP's hierarchical reflection trace
	// does.
	//
	// The path is walked in mip-zero texels and inverse depth, which are both linear along it, so `t` is the fraction
	// of the screen path. Cell `c` of mip `l` covers mip-zero texels `c * 2^l` up to `(c + 1) * 2^l`, which is the
	// block the pyramid reduces into it; texel coordinates past the image's edge read the mirrored copy.
	let extent: vec2u = texture_size(material_evaluation.depth_pyramid);
	let texel_extent: vec2f = vec2f(f32(extent.x), f32(extent.y));
	// The extent does not stay live through the march: the hit's coordinate comes back through mip zero's texel scale.
	let start: vec2f = origin_uv * texel_extent;
	let delta: vec2f = (mix(origin_uv, far_uv, exit_fraction) - origin_uv) * texel_extent;
	let inverse_delta_z: f32 = inverse_end_z - inverse_start_z;
	// A path that does not move along an axis never reaches that axis's cell planes, and one whose depth stays put
	// never meets a cell's nearest depth.
	let inverse_delta: vec2f = vec2f(
		when delta.x != 0.0 { true => { 1.0 / delta.x } false => { 1000000000.0 } },
		when delta.y != 0.0 { true => { 1.0 / delta.y } false => { 1000000000.0 } }
	);
	let inverse_delta_z_reciprocal: f32 = when inverse_delta_z != 0.0 { true => { 1.0 / inverse_delta_z } false => { 0.0 } };
	// Which side of a cell the ray leaves through, and the hair past it the exit lies at, less the start, are the same
	// for every cell of the ray.
	let boundary: vec2f = vec2f(when delta.x >= 0.0 { true => { 1.0 } false => { 0.0 } }, when delta.y >= 0.0 { true => { 1.0 } false => { 0.0 } });
	let exit_offset: vec2f = vec2f(
		when delta.x >= 0.0 { true => { 0.005 } false => { -0.005 } },
		when delta.y >= 0.0 { true => { 0.005 } false => { -0.005 } }
	) - start;
	// The reflection cone, after Uludag: the aperture of a Phong lobe, `acos(0.244^(1 / (n + 1)))`, whose exponent is the
	// Blinn-Phong equivalent of the GGX `alpha`, Karis's `n = 2 / alpha^2 - 2`, so `1 / (n + 1)` is
	// `alpha^2 / (2 - alpha^2)`. Half the aperture's tangent comes from its cosine by the half-angle identity, without an
	// arc cosine. Along the screen path, the cone covers the circle inscribed in the isosceles triangle of height `h`
	// and base `k * h`, `k` twice that tangent, whose radius is `h * k * (sqrt(k^2 + 4) - k) / 4`: linear in `h`.
	let alpha: f32 = roughness * roughness;
	let alpha_squared: f32 = alpha * alpha;
	let cone_cosine: f32 = pow(0.244, alpha_squared / (2.0 - alpha_squared));
	let cone_slope: f32 = 2.0 * sqrt((1.0 - cone_cosine) / (1.0 + cone_cosine));
	let cone_radius_rate: f32 = cone_slope * (sqrt(cone_slope * cone_slope + 4.0) - cone_slope) * 0.25;
	// The cone's diameter, in mip-zero texels, per unit of `t`. A ray that meets a cell's nearest depth where the cell
	// is no wider than the cone hits it there, at that mip, instead of descending to mip zero: the blurred light it
	// reads can't tell the two apart, and rough rays take fewer reads.
	let delta_length: f32 = length(delta);
	let cone_cells_rate: f32 = 2.0 * cone_radius_rate * delta_length;
	// Start at the edge of the origin's texel, so the first read is not the ray's own pixel.
	let t: f32 = reflection_cell_exit(vec2f(floor(start.x), floor(start.y)), 1.0, boundary, exit_offset, inverse_delta);
	let level: u32 = 0;
	// The half-resolution pyramid keeps the nearest depth of each 2x2 block, which can put the ray's own surface in
	// front of its first texels. A texel the ray is behind only counts as a hit once the ray was seen in front of the
	// depth buffer.
	let was_in_front: bool = false;
	// Consecutive steps spent behind a foreground occluder at mip zero; after two 1-texel steps (preserving thin edges),
	// the march doubles its step cell size so rays clear wide foreground rocks in O(log N) steps instead of crawling.
	let behind_steps: u32 = 0;
	let hit: bool = false;
	// Rays that need more reads than `max_steps`, long paths through cluttered depth, miss and keep the environment.
	let max_steps: u32 = material_evaluation.reflection_parameters.max_steps;
	let last_level: u32 = material_evaluation.reflection_parameters.last_pyramid_level;
	//
	// Each step divides by nothing on its common paths: a mip's cell size and its inverse are powers of two built from
	// their float bits, the cell is found once, the exit compares the ray's depth where it leaves the cell instead of
	// solving for where it meets the cell's depth, the thickness test multiplies inverse depths, and each mip's texel
	// scale comes from `reflection_parameters`. Only a ray that meets a cell's depth divides, to move onto it.
	for (let iteration: u32 = 0; iteration < max_steps; iteration = iteration + 1) {
		when t >= 1.0 {
			true => {
				break;
			}
			false => {}
		}
		let position: vec2f = start + delta * t;
		let inverse_z: f32 = inverse_start_z + inverse_delta_z * t;
		let cell_size: f32 = uint_bits_to_float((127 + level) << 23);
		let inverse_cell_size: f32 = uint_bits_to_float((127 - level) << 23);
		let cell: vec2f = vec2f(floor(position.x * inverse_cell_size), floor(position.y * inverse_cell_size));
		// Mip `level` is its own size, each mip half the one above it rounded down, so its texel scale is not the cell
		// size over mip zero's extent. The scale's second half moves the read to the cell's center in the same
		// multiply-add.
		let texel_scale: vec4f = material_evaluation.reflection_parameters.pyramid_inverse_extents[level];
		let scene_z: f32 = texture_lod(
			material_evaluation.depth_pyramid,
			vec2f(
				fma(cell.x, texel_scale.x, texel_scale.z),
				fma(cell.y, texel_scale.y, texel_scale.w)
			),
			f32(level)
		).x;
		let exit_t: f32 = reflection_cell_exit(cell, cell_size, boundary, exit_offset, inverse_delta);
		// Background holds zero depth and nothing to hit. Comparing inverse depths, `scene_z * inverse_z > 1`, needs
		// no division.
		when scene_z == 0.0 || scene_z * inverse_z > 1.0 {
			true => {
				was_in_front = true;
				behind_steps = 0;
				// Still in front where it leaves the cell, the ray passes over it, and the next mip may hold open space.
				// Depth is linear along the path, so between the two tests the ray stays in front too.
				when scene_z == 0.0 || scene_z * (inverse_start_z + inverse_delta_z * exit_t) > 1.0 {
					true => {
						t = exit_t;
						level = min(level + 1, last_level);
						continue;
					}
					false => {}
				}
				// The ray, heading away from the camera, meets the cell's nearest depth inside it: move onto it.
				t = (1.0 / scene_z - inverse_start_z) * inverse_delta_z_reciprocal;
				when level == 0 || cell_size <= cone_cells_rate * t {
					true => {
						hit = true;
						break;
					}
					false => {}
				}
				level = level - 1;
				continue;
			}
			false => {}
		}
		when level > 0 {
			true => {
				level = level - 1;
				continue;
			}
			false => {}
		}
		// The depth buffer stores only front faces. A ray further behind a surface than this passed behind the object.
		// The ray's depth is under `0.05 + 1.02 * scene_z` exactly where that times its inverse depth exceeds one, which
		// needs no division.
		when was_in_front && fma(scene_z, 1.02, 0.05) * inverse_z > 1.0 {
			true => {
				hit = true;
				break;
			}
			false => {}
		}
		was_in_front = false;
		behind_steps = behind_steps + 1;
		when behind_steps > 2 {
			true => {
				let stride_level: u32 = min(behind_steps - 2, last_level);
				let stride: f32 = uint_bits_to_float((127 + stride_level) << 23);
				let inverse_stride: f32 = uint_bits_to_float((127 - stride_level) << 23);
				let stride_cell: vec2f = vec2f(floor(position.x * inverse_stride), floor(position.y * inverse_stride));
				t = reflection_cell_exit(stride_cell, stride, boundary, exit_offset, inverse_delta);
			}
			false => {
				t = exit_t;
			}
		}
	}
	when hit == false {
		true => {
			return miss;
		}
		false => {}
	}

	let mip_zero_scale: vec4f = material_evaluation.reflection_parameters.pyramid_inverse_extents[0];
	let hit_uv: vec2f = (start + delta * t) * vec2f(mip_zero_scale.x, mip_zero_scale.y);
	let hit_distance: f32 = ray_length * reflection_world_fraction(t, start_clip.w, end_z);
	// The cone's radius at the hit, in full-resolution pixels: the screen path so far is `t` of `delta`, in
	// half-resolution texels, and the light level is the mip whose texels are that wide.
	let cone_radius: f32 = cone_radius_rate * delta_length * t * 2.0;
	let light_level: f32 = min(log2(max(cone_radius, 1.0)), 6.0);
	let radiance: vec4f = reflection_history_radiance(material_evaluation, origin + direction * hit_distance, level, light_level);
	when radiance.w == 0.0 {
		true => {
			return miss;
		}
		false => {}
	}
	// Fade hits in the outer half of the mirrored band and near the end of the ray's reach, so reflections do not
	// end in a hard line where the mirrored copy or the ray runs out. Hits on screen and just past its edge keep
	// full strength, which hides the screen's border in the reflection.
	let outside_distance: f32 = max(max(max(-hit_uv.x, hit_uv.x - 1.0), max(-hit_uv.y, hit_uv.y - 1.0)), 0.0);
	let mirror_fade: f32 = clamp((mirror_reach - outside_distance) / (0.5 * mirror_reach), 0.0, 1.0);
	let distance_fade: f32 = clamp((max_distance - hit_distance) / (0.25 * max_distance), 0.0, 1.0);
	return vec4f(radiance.x, radiance.y, radiance.z, facing_fade * mirror_fade * distance_fade);
}
"#;
