/// Shared BRDF constant setup used by both monolithic/deferred direct lighting (`material.rs`) and the deferred
/// local-lights pass (`deferred.rs`).
macro_rules! brdf_constants_source {
	() => {
		r#"
	let one_minus_metalness: f16 = f16(1.0) - metalness;
	let F0: vec3f16 = vec3f16(0.04, 0.04, 0.04) * one_minus_metalness + albedo_rgb * metalness;
	let NdotV: f16 = max(dot(normal, V_material), f16(0.0));
	// The α lights see, at least Filament's single-precision floor of 0.045², so a mirror-smooth lobe, such as calm
	// water's, peaks at a finite value. See `trowbridge_reitz`.
	let light_lobe_alpha: f32 = max(f32(roughness) * f32(roughness), 0.002025);
	let adjusted_roughness: f16 = roughness + 1.0;
	let geometry_k: f16 = adjusted_roughness * adjusted_roughness / 8.0;
	let geometry_view: f16 = NdotV / (NdotV * (1.0 - geometry_k) + geometry_k);
	let view_brdf: vec2f16 = environment_brdf(NdotV, roughness);
	let view_diffuse_transmission: f16 = clamp(f16(1.0) - (f16(0.04) * view_brdf.x + view_brdf.y), f16(0.0), f16(1.0));
	let indirect_diffuse_albedo: vec3f16 = one_minus_metalness * view_diffuse_transmission * diffuse_albedo_rgb;
	let direct_diffuse_normalization: f16 = f16(1.0) / (f16(3.14159265359) * (f16(1.0) - average_specular_albedo(roughness)));
	let direct_diffuse_albedo: vec3f16 = indirect_diffuse_albedo * direct_diffuse_normalization;
	let indirect_translucency: vec3f16 = one_minus_metalness * view_diffuse_transmission * translucency;
	let direct_translucency: vec3f16 = indirect_translucency * direct_diffuse_normalization;
	let passes_light: bool = max(max(translucency.x, translucency.y), translucency.z) > 0.0;
"#
	};
}

mod backdrop;
mod coverage;
mod decals;
mod deferred;
mod displacement;
mod environment;
mod forward;
mod impostor;
mod material;
mod material_hit;
mod proxy_transfer;
mod reflection;
mod shadow;
mod ssgi;

pub(crate) use backdrop::*;
pub(crate) use coverage::*;
pub(crate) use decals::*;
pub(crate) use deferred::*;
pub(crate) use displacement::*;
pub(crate) use environment::*;
pub(crate) use forward::*;
pub(crate) use impostor::*;
pub(crate) use material::*;
pub(crate) use material_hit::*;
pub(crate) use proxy_transfer::*;
pub(crate) use reflection::*;
pub(crate) use shadow::*;
pub(crate) use ssgi::*;
