//! The frame blend of octahedral impostors, which the impostors reference specifies, and the impostor layer's raster
//! fragment entry points.
//!
//! Both the impostor raster shaders and material evaluation reconstruct an impostor's surface at a pixel with
//! [`IMPOSTOR_SURFACE_AT_SOURCE`]: it casts the pixel's ray through the proxy box into mesh space, picks the three
//! frames around the view direction, takes one parallax step into each, and blends what they hold. The arm of an
//! Impostor material runs it, through [`IMPOSTOR_RASTER_PROLOGUE_SOURCE`] or [`IMPOSTOR_EVALUATION_PROLOGUE_SOURCE`],
//! before the material's graph reads the blended values.

/// The members of the `ImpostorSurface` struct the frame blend returns: `albedo` holds the blended base color and, in
/// `w`, the coverage; `normal` the normal; `surface` roughness, metalness, and occlusion; `position` the surface point.
/// The blend works in mesh space relative to the bake sphere's center; [`IMPOSTOR_SURFACE_AT_SOURCE`] returns world
/// space.
pub(crate) const IMPOSTOR_SURFACE_MEMBERS: [(&str, &str); 4] = [
	("albedo", "vec4f"),
	("normal", "vec3f"),
	("surface", "vec3f"),
	("position", "vec3f"),
];

/// Maps a unit direction in mesh space to octahedral coordinates in `[0, 1]²`: hemi-octahedral (Brucks 2018) for a
/// `projection` of 0, octahedral (Cigolle et al. 2014) for 1. Hemi-octahedral coordinates clamp directions below the
/// horizon to it.
pub(crate) const IMPOSTOR_ENCODE_SOURCE: &str = r#"
impostor_encode: fn (direction: vec3f, projection: f32) -> vec2f {
	let hemi: bool = projection < 0.5;
	let y: f32 = direction.y;
	when hemi {
		true => {
			y = max(y, 0.0);
		}
		false => {}
	}
	let l1: f32 = max(abs(direction.x) + abs(y) + abs(direction.z), 0.000001);
	let p: vec2f = vec2f(direction.x / l1, direction.z / l1);
	when hemi {
		true => {
			// Turning the diamond by 45 degrees makes the upper hemisphere fill the whole square.
			p = vec2f(p.x + p.y, p.x - p.y);
		}
		false => {
			when y < 0.0 {
				true => {
					p = vec2f((1.0 - abs(p.y)) * sign_not_zero(p.x), (1.0 - abs(p.x)) * sign_not_zero(p.y));
				}
				false => {}
			}
		}
	}
	return p * 0.5 + vec2f(0.5, 0.5);
}
"#;

/// Maps octahedral coordinates in `[0, 1]²` back to a unit direction: the inverse of `impostor_encode`.
pub(crate) const IMPOSTOR_DECODE_SOURCE: &str = r#"
impostor_decode: fn (coordinates: vec2f, projection: f32) -> vec3f {
	let e: vec2f = coordinates * 2.0 - vec2f(1.0, 1.0);
	let direction: vec3f = vec3f(0.0, 1.0, 0.0);
	when projection < 0.5 {
		true => {
			let x: f32 = (e.x + e.y) * 0.5;
			let z: f32 = (e.x - e.y) * 0.5;
			direction = vec3f(x, 1.0 - abs(x) - abs(z), z);
		}
		false => {
			let y: f32 = 1.0 - abs(e.x) - abs(e.y);
			direction = vec3f(e.x, y, e.y);
			when y < 0.0 {
				true => {
					direction = vec3f((1.0 - abs(e.y)) * sign_not_zero(e.x), y, (1.0 - abs(e.x)) * sign_not_zero(e.y));
				}
				false => {}
			}
		}
	}
	return normalize(direction);
}
"#;

/// Returns the tile coordinates of `point`, relative to the bake sphere's center, in a frame whose image plane axes
/// are `right` and `up`.
pub(crate) const IMPOSTOR_TILE_SOURCE: &str = r#"
impostor_tile: fn (point: vec3f, right: vec3f, up: vec3f, radius: f32) -> vec2f {
	return vec2f(dot(point, right) / radius * 0.5 + 0.5, 0.5 - dot(point, up) / radius * 0.5);
}
"#;

/// Samples frame `frame`, its column and row, along the ray from `origin` in direction `ray`, both in mesh space
/// relative to the bake sphere's center: it meets the frame plane, reads the depth there, takes one parallax step
/// along the ray to that depth, and reads the layers at the new point. The surface and normal layers are read only
/// when `full` is set. A point outside the frame's tile has coverage 0.
pub(crate) const IMPOSTOR_FRAME_SOURCE: &str = r#"
impostor_frame: fn (
	scene: Scene,
	textures: vec3u,
	frame: vec2f,
	frames: f32,
	projection: f32,
	origin: vec3f,
	ray: vec3f,
	radius: f32,
	lod: f32,
	full: bool
) -> ImpostorSurface {
	let direction: vec3f = impostor_decode(frame / (frames - 1.0), projection);
	let forward: vec3f = vec3f(0.0, 0.0, 0.0) - direction;
	let reference: vec3f = vec3f(0.0, 1.0, 0.0);
	when abs(forward.y) > 0.99 {
		true => {
			reference = vec3f(0.0, 0.0, 1.0);
		}
		false => {}
	}
	let right: vec3f = normalize(cross(reference, forward));
	let up: vec3f = cross(forward, right);
	// A ray that grazes the frame plane would step without bound; the blend weights such a frame least.
	let facing: f32 = dot(ray, forward);
	when abs(facing) < 0.0001 {
		true => {
			facing = 0.0001;
		}
		false => {}
	}
	let tile_scale: f32 = 1.0 / frames;
	let plane_point: vec3f = origin + ray * ((0.0 - dot(origin, forward)) / facing);
	let plane_tile: vec2f = clamp(impostor_tile(plane_point, right, up, radius), vec2f(0.0, 0.0), vec2f(1.0, 1.0));
	let stored_depth: f32 = texture_lod(scene.textures[textures.y], (frame + plane_tile) * tile_scale, lod).w;
	// The stored depth is the signed distance from the frame plane along `forward`, over the radius, in 0 to 1.
	let point: vec3f = plane_point + ray * ((stored_depth * 2.0 - 1.0) * radius / facing);
	let tile: vec2f = impostor_tile(point, right, up, radius);
	let inside: f32 = step(0.0, tile.x) * step(tile.x, 1.0) * step(0.0, tile.y) * step(tile.y, 1.0);
	let uv: vec2f = (frame + clamp(tile, vec2f(0.0, 0.0), vec2f(1.0, 1.0))) * tile_scale;
	let albedo: vec4f = texture_lod(scene.textures[textures.x], uv, lod);
	let normal: vec3f = vec3f(0.0, 0.0, 0.0);
	let surface: vec3f = vec3f(0.0, 0.0, 0.0);
	when full {
		true => {
			let normal_depth: vec4f = texture_lod(scene.textures[textures.y], uv, lod);
			normal = vec3f(normal_depth.x, normal_depth.y, normal_depth.z) * 2.0 - vec3f(1.0, 1.0, 1.0);
			let stored_surface: vec4f = texture_lod(scene.textures[textures.z], uv, lod);
			surface = vec3f(stored_surface.x, stored_surface.y, stored_surface.z);
		}
		false => {}
	}
	return ImpostorSurface(vec4f(albedo.x, albedo.y, albedo.z, albedo.w * inside), normal, surface, point);
}
"#;

/// Blends the three frames around `selection`, the direction from the camera toward the bake sphere's center, with
/// barycentric weights (Brucks 2018). Coverage is the weighted sum of the frames'; every other value is averaged with
/// the weights times coverage.
pub(crate) const IMPOSTOR_BLEND_SOURCE: &str = r#"
impostor_blend: fn (
	scene: Scene,
	textures: vec3u,
	frames: f32,
	projection: f32,
	origin: vec3f,
	ray: vec3f,
	selection: vec3f,
	radius: f32,
	lod: f32,
	full: bool
) -> ImpostorSurface {
	let last: f32 = frames - 1.0;
	let grid: vec2f = impostor_encode(vec3f(0.0, 0.0, 0.0) - selection, projection) * last;
	let cell: vec2f = clamp(floor(grid), vec2f(0.0, 0.0), vec2f(last - 1.0, last - 1.0));
	let t: vec2f = grid - cell;
	// The cell's triangle that holds `t`: its lower-left half shares the cell's corner, its upper-right half the opposite one.
	let first: vec2f = cell;
	let weights: vec3f = vec3f(1.0 - t.x - t.y, t.x, t.y);
	when t.x + t.y >= 1.0 {
		true => {
			first = cell + vec2f(1.0, 1.0);
			weights = vec3f(t.x + t.y - 1.0, 1.0 - t.y, 1.0 - t.x);
		}
		false => {}
	}
	let a: ImpostorSurface = impostor_frame(scene, textures, first, frames, projection, origin, ray, radius, lod, full);
	let b: ImpostorSurface = impostor_frame(scene, textures, cell + vec2f(1.0, 0.0), frames, projection, origin, ray, radius, lod, full);
	let c: ImpostorSurface = impostor_frame(scene, textures, cell + vec2f(0.0, 1.0), frames, projection, origin, ray, radius, lod, full);
	let wa: f32 = weights.x * a.albedo.w;
	let wb: f32 = weights.y * b.albedo.w;
	let wc: f32 = weights.z * c.albedo.w;
	let coverage: f32 = wa + wb + wc;
	// Where no frame covers the pixel, the cutoff leaves it out; the first frame's values keep the rest finite.
	let position: vec3f = a.position;
	let color: vec3f = vec3f(a.albedo.x, a.albedo.y, a.albedo.z);
	let normal: vec3f = vec3f(0.0, 1.0, 0.0);
	let surface: vec3f = a.surface;
	when coverage > 0.00001 {
		true => {
			let scale: f32 = 1.0 / coverage;
			position = (a.position * wa + b.position * wb + c.position * wc) * scale;
			color = (vec3f(a.albedo.x, a.albedo.y, a.albedo.z) * wa + vec3f(b.albedo.x, b.albedo.y, b.albedo.z) * wb
				+ vec3f(c.albedo.x, c.albedo.y, c.albedo.z) * wc) * scale;
			surface = (a.surface * wa + b.surface * wb + c.surface * wc) * scale;
			let blended_normal: vec3f = a.normal * wa + b.normal * wb + c.normal * wc;
			when dot(blended_normal, blended_normal) > 0.0000001 {
				true => {
					normal = normalize(blended_normal);
				}
				false => {}
			}
		}
		false => {}
	}
	return ImpostorSurface(vec4f(color.x, color.y, color.z, coverage), normal, surface, position);
}
"#;

/// Returns the direction of the ray `view` casts through the world-space `point`: from the point the view projects
/// onto its near plane, where reversed depth is 1, toward `point`. For a perspective view that is the direction from
/// the camera; for an orthographic one, the view's forward axis.
pub(crate) const IMPOSTOR_VIEW_RAY_SOURCE: &str = r#"
impostor_view_ray: fn (view: View, point: vec3f) -> vec3f {
	let clip: vec4f = view.view_projection * vec4f(point.x, point.y, point.z, 1.0);
	let near: vec4f = view.inverse_view_projection * vec4f(clip.x / clip.w, clip.y / clip.w, 1.0, 1.0);
	return normalize(point - vec3f(near.x, near.y, near.z) / near.w);
}
"#;

/// Returns an impostor's blended surface, in world space, where `view`'s ray through `point`, a world-space point on
/// the proxy box, meets it. `model` is the instance's transform and `level` its impostor primitive's detail level,
/// whose bounds are the proxy box: the cube around the bake sphere. `footprint` is the world-space width of the pixel
/// at `point`, which picks the mip whose frame texel matches it, no coarser than one texel per frame.
pub(crate) const IMPOSTOR_SURFACE_AT_SOURCE: &str = r#"
impostor_surface_at: fn (
	scene: Scene,
	model: mat4x3f,
	level: PrimitiveLod,
	view: View,
	point: vec3f,
	textures: vec3u,
	frames: f32,
	projection: f32,
	footprint: f32,
	full: bool
) -> ImpostorSurface {
	let extent: vec3f = lod_aabb_extent(level);
	let center: vec3f = lod_aabb_min(level) + extent * 0.5;
	let radius: f32 = extent.x * 0.5;
	let world_center: vec3f = model * vec4f(center.x, center.y, center.z, 1.0);
	let ray_world: vec3f = impostor_view_ray(view, point);
	let selection_world: vec3f = impostor_view_ray(view, world_center);
	// The rows of the inverse of the model's linear part are its cofactors over its determinant.
	let cofactor0: vec3f = cross(model[1], model[2]);
	let cofactor1: vec3f = cross(model[2], model[0]);
	let cofactor2: vec3f = cross(model[0], model[1]);
	let determinant: f32 = dot(model[0], cofactor0);
	let relative: vec3f = point - model[3];
	let origin: vec3f = vec3f(dot(cofactor0, relative), dot(cofactor1, relative), dot(cofactor2, relative)) / determinant - center;
	let ray: vec3f = normalize(vec3f(dot(cofactor0, ray_world), dot(cofactor1, ray_world), dot(cofactor2, ray_world)));
	let selection: vec3f = normalize(vec3f(
		dot(cofactor0, selection_world),
		dot(cofactor1, selection_world),
		dot(cofactor2, selection_world)
	));
	// A frame texel spans the sphere's diameter over the tile's texels, scaled to world space by the model's scale.
	let tile_texels: f32 = f32(texture_size(scene.textures[textures.x]).x) / frames;
	let world_scale: f32 = pow(max(abs(determinant), 0.000000001), 0.33333334);
	let texel: f32 = 2.0 * radius * world_scale / tile_texels;
	let lod: f32 = clamp(log2(max(footprint / texel, 1.0)), 0.0, log2(tile_texels));
	let blended: ImpostorSurface = impostor_blend(scene, textures, frames, projection, origin, ray, selection, radius, lod, full);
	let mesh_position: vec3f = blended.position + center;
	let position: vec3f = model * vec4f(mesh_position.x, mesh_position.y, mesh_position.z, 1.0);
	let normal: vec3f = normalize(transform_normal(model[0], model[1], model[2], blended.normal));
	return ImpostorSurface(blended.albedo, normal, blended.surface, position);
}
"#;

/// The helpers of the frame blend, in dependency order. Both the impostor raster shaders and material evaluation
/// declare them, after the `ImpostorSurface` struct; they call the common module's `sign_not_zero`.
pub(crate) const IMPOSTOR_HELPER_SOURCES: [&str; 7] = [
	IMPOSTOR_ENCODE_SOURCE,
	IMPOSTOR_DECODE_SOURCE,
	IMPOSTOR_TILE_SOURCE,
	IMPOSTOR_FRAME_SOURCE,
	IMPOSTOR_BLEND_SOURCE,
	IMPOSTOR_VIEW_RAY_SOURCE,
	IMPOSTOR_SURFACE_AT_SOURCE,
];

/// The start of an Impostor material's arm in material evaluation. After the prefix rebuilt the proxy box's point
/// under the pixel, it blends the impostor's frames there, declares the domain's geometric properties, and moves the
/// surface to the blended point: its position, view vector, and normals. The generator declares `impostor_textures`
/// first, from the material's texture slots; `frames` and `projection` are the material's static values.
pub(crate) const IMPOSTOR_EVALUATION_PROLOGUE_SOURCE: &str = r#"
impostor_evaluation_prologue: fn () -> void {
	let impostor_surface: ImpostorSurface = impostor_surface_at(
		scene,
		mesh_instance.model,
		level,
		scene.views.views[push_constant.camera_view],
		world_space_vertex_position,
		impostor_textures,
		frames,
		projection,
		max(length(position_derivative_x), length(position_derivative_y)),
		true
	);
	let impostor_base_color: vec3f = vec3f(impostor_surface.albedo.x, impostor_surface.albedo.y, impostor_surface.albedo.z);
	let impostor_coverage: f32 = impostor_surface.albedo.w;
	let impostor_normal: vec3f = impostor_surface.normal;
	let impostor_roughness: f32 = impostor_surface.surface.x;
	let impostor_metalness: f32 = impostor_surface.surface.y;
	let impostor_occlusion: f32 = impostor_surface.surface.z;
	world_space_vertex_position = impostor_surface.position;
	N = impostor_normal;
	V = normalize(camera_position - world_space_vertex_position);
	V_material = vec3f16(V);
	base_normal = vec3f16(N);
	geometric_normal = N;
}
"#;

/// The start of an Impostor material's arm in the impostor raster shaders: it blends the impostor's coverage and base
/// color, which `opacity` can read, and leaves the blended point in `impostor_position` for the depth the fragment
/// writes. The generator declares `impostor_textures` first, from the material's texture slots.
pub(crate) const IMPOSTOR_RASTER_PROLOGUE_SOURCE: &str = r#"
impostor_raster_prologue: fn () -> void {
	let impostor_surface: ImpostorSurface = impostor_surface_at(
		scene,
		mesh_instance.model,
		scene.primitive_lods[mesh_instance.level & MESH_INSTANCE_LEVEL_MASK],
		view,
		point,
		impostor_textures,
		frames,
		projection,
		footprint,
		false
	);
	let impostor_base_color: vec3f = vec3f(impostor_surface.albedo.x, impostor_surface.albedo.y, impostor_surface.albedo.z);
	let impostor_coverage: f32 = impostor_surface.albedo.w;
	impostor_position = impostor_surface.position;
}
"#;

/// The impostor layer's visibility fragment: it writes the visibility ID of the proxy triangle and the depth of the
/// blended surface where the impostor's `opacity` reaches its cutoff.
///
/// The mesh stage, `impostor-visibility-mesh.besl`, passes the instance, its material word, the view, and the proxy
/// box's world-space point. The generator inserts the arms' `when` at [`IMPOSTOR_ARMS_POSITION`].
pub(crate) const IMPOSTOR_VISIBILITY_SOURCE: &str = r#"
impostor_visibility: fn (
	input: StageInput,
	pipeline_input: interface {
		instance: u32,
		material_word: u32,
		view: u32,
		visibility: primitive<u32>,
		world_position: vec3f,
	},
) -> output {
	visibility: u32,
	depth: f32,
} | () {
	let material_word: u32 = pipeline_input.material_word;
	let material_index: u32 = material_word & MESH_INSTANCE_MATERIAL_MASK;
	let impostor_arm: u32 = scene.materials.materials[material_index].coverage_arm;
	let point: vec3f = pipeline_input.world_position;
	// Measured before the arms, where every lane of the quad still runs.
	let footprint: f32 = max(length(dfdx(point)), length(dfdy(point)));
	let mesh_instance: MeshInstance = scene.mesh_instances[pipeline_input.instance];
	let view: View = scene.views.views[pipeline_input.view];
	let impostor_position: vec3f = point;
	let opacity: f32 = 1.0;
	let threshold: f32 = 0.5;
	let noise_slice: u32 = scene.frame.noise_slice;
	when noise_slice != 4294967295 {
		true => {
			let offset: f32 = f32(noise_slice) * 5.588238;
			let p: vec2f = vec2f(f32(input.thread_id.x) + offset, f32(input.thread_id.y) + offset);
			threshold = fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
		}
		false => {}
	}
	when !masked_coverage(opacity, scene.materials.materials[material_index].alpha_cutoff, fwidth(opacity), threshold) {
		true => {
			return ();
		}
		false => {}
	}
	let clip: vec4f = view.view_projection * vec4f(impostor_position.x, impostor_position.y, impostor_position.z, 1.0);
	return {
		visibility: pipeline_input.visibility,
		depth: clip.z / clip.w,
	};
}
"#;

/// The impostor layer's shadow fragment: it writes the depth of the blended surface where the impostor's `opacity`
/// reaches its cutoff, so an impostor casts the shadow of its silhouette. It moves the surface away from the light by a
/// share of the bake sphere's radius: the light's view and the camera's blend different frames, so their surfaces
/// disagree by far more than the shadow map's own margin, and an impostor would shadow itself. The mesh stage,
/// `impostor-shadow-mesh.besl`, passes what the visibility fragment's does but the visibility ID.
pub(crate) const IMPOSTOR_DEPTH_SOURCE: &str = r#"
impostor_depth: fn (
	input: StageInput,
	pipeline_input: interface {
		instance: u32,
		material_word: u32,
		view: u32,
		world_position: vec3f,
	},
) -> output {
	depth: f32,
} | () {
	let material_word: u32 = pipeline_input.material_word;
	let material_index: u32 = material_word & MESH_INSTANCE_MATERIAL_MASK;
	let impostor_arm: u32 = scene.materials.materials[material_index].coverage_arm;
	let point: vec3f = pipeline_input.world_position;
	let footprint: f32 = max(length(dfdx(point)), length(dfdy(point)));
	let mesh_instance: MeshInstance = scene.mesh_instances[pipeline_input.instance];
	let view: View = scene.views.views[pipeline_input.view];
	let impostor_position: vec3f = point;
	let opacity: f32 = 1.0;
	when opacity < scene.materials.materials[material_index].alpha_cutoff {
		true => {
			return ();
		}
		false => {}
	}
	let level: PrimitiveLod = scene.primitive_lods[mesh_instance.level & MESH_INSTANCE_LEVEL_MASK];
	let radius: f32 = lod_aabb_extent(level).x * 0.5 * length(mesh_instance.model[0]);
	impostor_position = impostor_position + impostor_view_ray(view, point) * (0.1 * radius);
	let clip: vec4f = view.view_projection * vec4f(impostor_position.x, impostor_position.y, impostor_position.z, 1.0);
	return {
		depth: clip.z / clip.w,
	};
}
"#;

/// How many statements of either impostor raster source come before the arms, which go right before the threshold in
/// the visibility source and the cutoff test in the depth source.
pub(crate) const IMPOSTOR_ARMS_POSITION: usize = 9;
