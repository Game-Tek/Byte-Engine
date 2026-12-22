//! The statements a proxy surface bake's closest-hit shader wraps around the arms of its sources' materials.
//!
//! The shader reuses the hit prefix of [`super::material_hit`], which rebuilds the hit point, and differs in what it
//! sizes texture reads by and in what it reports: the whole surface instead of the diffuse light a path carries. The
//! [levels reference](/docs/reference/assets/levels#baked-surfaces) specifies what a ray records.

/// Sizes the hit's footprint along the surface as the width of the texel the ray stands for, which the ray generation
/// shader passes in the payload, so a stop reads textures at the detail level whose texels are that wide.
pub(crate) const PROXY_TRANSFER_FOOTPRINT_SOURCE: &str = r#"
proxy_transfer_footprint: fn (payload: ProxyTransferSurface) -> void {
	let surface_footprint: f32 = payload.footprint;
}
"#;

/// Declares the outputs an arm's material body writes, at the types material evaluation gives them, and reads which
/// arm the hit's material runs.
pub(crate) const PROXY_TRANSFER_DEFAULTS_SOURCE: &str = r#"
proxy_transfer_defaults: fn () -> void {
	let albedo: vec4f16 = vec4f16(1.0, 0.0, 0.0, 1.0);
	let metalness: f16 = 0.0;
	let roughness: f16 = 1.0;
	let occlusion: f16 = 1.0;
	let emission: vec3f = vec3f(0.0, 0.0, 0.0);
	let normal: vec3f16 = vec3f16(0.0, 0.0, 1.0);
	let material_arm: u32 = scene.material_evaluations.evaluation_indices[mesh_instance.material & MESH_INSTANCE_MATERIAL_MASK];
}
"#;

/// Turns the normal an arm wrote out of the hit's tangent frame.
pub(crate) const PROXY_TRANSFER_TANGENT_NORMAL_SOURCE: &str = r#"
proxy_transfer_normal: fn () -> void {
	normal = vec3f16(normalize(f32(normal.x) * vec3f(T) + f32(normal.y) * vec3f(B) + f32(normal.z) * N));
}
"#;

/// Keeps the hit's vertex normal for an arm that wrote none.
pub(crate) const PROXY_TRANSFER_GEOMETRY_NORMAL_SOURCE: &str = r#"
proxy_transfer_normal: fn () -> void {
	normal = vec3f16(N);
}
"#;

/// Writes the payload. The ray stops at a surface that faces it whose opacity is at least its material's cutoff, which
/// is zero for every material but a masked one. Any other surface of a masked material reports that the ray passed a
/// mask, so a ray that stops nowhere after it counts as clear.
pub(crate) const PROXY_TRANSFER_SUFFIX_SOURCE: &str = r#"
proxy_transfer_suffix: fn (payload: ProxyTransferSurface) -> ProxyTransferSurface {
	let transfer: ProxyTransferSurface = payload;
	let color: vec4f = vec4f(albedo);
	let stop: u32 = PROXY_TRANSFER_PASSED;
	when material.alpha_cutoff > 0.0 {
		true => {
			stop = PROXY_TRANSFER_CLEAR;
		}
		false => {}
	}
	when facing > 0.5 && color.w >= material.alpha_cutoff {
		true => {
			stop = PROXY_TRANSFER_STOPPED;
		}
		false => {}
	}
	transfer.stop = stop;
	transfer.base_color = vec3f(color.x, color.y, color.z);
	transfer.normal = vec3f(normal);
	transfer.surface = vec3f(f32(occlusion), f32(roughness), f32(metalness));
	return transfer;
}
"#;
