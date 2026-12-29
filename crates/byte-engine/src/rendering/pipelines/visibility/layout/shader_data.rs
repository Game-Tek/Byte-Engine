//! CPU mirrors of `repr(C)` visibility shader records in [`super::super::materials::shader_generator::visibility_shader_module`]; layout assertions pin shader offsets.

use ghi::pod::{Mat4f, Mat4x3f, Vec3f};

use super::super::layout::{
	LIGHT_CLUSTER_SLICES, MAX_DECALS, MAX_LIGHTS, MAX_MATERIAL_FIELDS, MAX_MATERIAL_TEXTURES, RuntimeUnitVector,
};
use crate::rendering::View;

/// Per-frame instance record shared by culling, rasterization, and shading; references a [`ShaderPrimitiveLod`](super::super::layout::ShaderPrimitiveLod) for shared geometry.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShaderMeshInstance {
	pub(crate) model: Mat4x3f,
	/// The [`ShaderPrimitiveLod`](super::super::layout::ShaderPrimitiveLod) the instance draws in bits 0-22, and flags such as [`MESH_INSTANCE_FLAG_MIRRORED`] and [`MESH_INSTANCE_FLAG_DOUBLE_SIDED`] above it.
	level: u32,
	/// Material table index (bits 0..14), virtual shadow visibility (bits 14..16) and dynamic parameter block offset (bits 16..32); see [`super::super::materials::material_parameters`].
	material: u32,
	/// Posed skinned first vertex (word 0) or lightmapped [`InstanceLightmap::rectangle`].
	surface: [u32; 2],
}

impl ShaderMeshInstance {
	/// Returns the record of an instance of the material table entry `material_index` placed by `model`.
	pub(crate) fn new(model: Mat4x3f, material_index: u32) -> Self {
		debug_assert!(
			material_index <= MESH_INSTANCE_MATERIAL_MASK,
			"Material index {material_index} does not fit an instance record."
		);
		Self {
			model,
			level: model_mirrored_flag(model),
			material: material_index,
			surface: [0; 2],
		}
	}

	/// Returns the matrix that places the instance in the world.
	pub(crate) fn model(&self) -> Mat4x3f {
		self.model
	}

	/// Places the instance with `model`. Returns whether that moved it, so the caller rebuilds only what moved.
	pub(crate) fn place(&mut self, model: Mat4x3f) -> bool {
		let moved = self.model != model;
		self.model = model;
		self.level = (self.level & !MESH_INSTANCE_FLAG_MIRRORED) | model_mirrored_flag(model);
		moved
	}

	pub(crate) fn material_index(&self) -> u32 {
		self.material & MESH_INSTANCE_MATERIAL_MASK
	}

	#[cfg(test)]
	pub(crate) fn level(&self) -> u32 {
		self.level & MESH_INSTANCE_LEVEL_MASK
	}

	#[cfg(test)]
	pub(crate) fn flags(&self) -> u32 {
		self.level & !MESH_INSTANCE_LEVEL_MASK
	}

	/// Names the level record the instance draws and its flags, and forgets its lightmap and posed vertices.
	pub(crate) fn set_level(&mut self, level: u32, flags: u32) {
		debug_assert!(level <= MESH_INSTANCE_LEVEL_MASK && flags & MESH_INSTANCE_LEVEL_MASK == 0);
		self.level = level | flags | model_mirrored_flag(self.model);
		self.surface = [0; 2];
	}

	/// Sets the first entry of the instance's dynamic material parameters.
	pub(crate) fn set_parameter_block(&mut self, block: u32) {
		debug_assert!(
			block <= u16::MAX as u32,
			"Parameter block {block} does not fit an instance record."
		);
		self.material = (self.material & u16::MAX as u32) | block << 16;
	}

	/// Keeps a camera LOD handoff from changing which primitive casts into the sun's page cache.
	pub(crate) fn set_virtual_shadow_caster(&mut self, casts: bool) {
		self.material &= !(VSM_ORIGINAL | VSM_REPLACEMENT);
		self.material |= if casts { VSM_ORIGINAL } else { VSM_REPLACEMENT };
	}

	/// Lights the instance with `lightmap`, or with none for [`InstanceLightmap::NONE`].
	pub(crate) fn set_lightmap(&mut self, lightmap: InstanceLightmap) {
		self.level = self.level & !(MESH_LIGHTMAP_MASK << MESH_LIGHTMAP_SHIFT) | lightmap.slot << MESH_LIGHTMAP_SHIFT;
		self.surface = lightmap.rectangle;
	}

	/// Marks or clears [`MESH_INSTANCE_FLAG_HIDDEN`] on the instance record.
	pub(crate) fn set_hidden(&mut self, hidden: bool) {
		if hidden {
			self.level |= MESH_INSTANCE_FLAG_HIDDEN;
		} else {
			self.level &= !MESH_INSTANCE_FLAG_HIDDEN;
		}
	}

	/// Switches the instance to deformed vertices at `first_vertex` (clearing lightmaps); `bound` grows culling spheres (`None` disables culling for skinning).
	pub(crate) fn set_own_vertices(&mut self, first_vertex: u32, bound: Option<f32>) {
		self.set_lightmap(InstanceLightmap::NONE);
		self.level |= MESH_INSTANCE_FLAG_DEFORMED;
		self.surface = [first_vertex, bound.map_or(UNBOUNDED_DEFORMATION, deformation_millimeters)];
	}
}

/// Masks the level index out of [`ShaderMeshInstance::level`]; the shaders spell it `MESH_INSTANCE_LEVEL_MASK`.
const MESH_INSTANCE_LEVEL_MASK: u32 = (1 << 23) - 1;
/// Masks the material table index out of [`ShaderMeshInstance::material`]; the shaders spell it `MESH_INSTANCE_MATERIAL_MASK`.
const MESH_INSTANCE_MATERIAL_MASK: u32 = (1 << 14) - 1;
const VSM_ORIGINAL: u32 = 1 << 14;
const VSM_REPLACEMENT: u32 = 1 << 15;
const _: () = assert!(super::MAX_MATERIALS <= MESH_INSTANCE_MATERIAL_MASK as usize + 1);
/// Where [`ShaderMeshInstance::level`] holds one plus the instance's lightmap slot, or zero when no lightmap lights it.
const MESH_LIGHTMAP_SHIFT: u32 = 26;
const MESH_LIGHTMAP_MASK: u32 = 0b1_1111;
const _: () = assert!(
	super::super::layout::MAX_LIGHTMAPS <= MESH_LIGHTMAP_MASK as usize
		&& super::super::layout::MAX_ADDRESSABLE_LEVELS == MESH_INSTANCE_LEVEL_MASK as usize + 1,
	"Update the instance record's bit layout, and the shaders' `scene_records` layer, when the lightmap or level limits change."
);

/// Negative-determinant model flag so mesh shaders flip winding without recomputing the 3x3 determinant per triangle.
pub(crate) const MESH_INSTANCE_FLAG_MIRRORED: u32 = 1 << 23;

/// Returns [`MESH_INSTANCE_FLAG_MIRRORED`] when `model`'s 3x3 linear determinant is negative, else `0`.
pub(crate) fn model_mirrored_flag(model: Mat4x3f) -> u32 {
	let cross_x = model.x.y * model.y.z - model.x.z * model.y.y;
	let cross_y = model.x.z * model.y.x - model.x.x * model.y.z;
	let cross_z = model.x.x * model.y.y - model.x.y * model.y.x;
	let determinant = cross_x * model.z.x + cross_y * model.z.y + cross_z * model.z.z;
	if determinant < 0.0 { MESH_INSTANCE_FLAG_MIRRORED } else { 0 }
}

/// Double-sided material flag: task shaders keep back-facing meshlets and shading flips back-face normals.
pub(crate) const MESH_INSTANCE_FLAG_DOUBLE_SIDED: u32 = 1 << 24;
/// Deformed-vertex flag (skinning/displacement); `surface` holds first vertex and bound (see [`ShaderMeshInstance::set_own_vertices`]).
pub(crate) const MESH_INSTANCE_FLAG_DEFORMED: u32 = 1 << 25;
/// Unbounded deformation sentinel (`UNBOUNDED_DEFORMATION` in shaders): disables culling for posed skinned meshes.
pub(crate) const UNBOUNDED_DEFORMATION: u32 = u32::MAX;

/// Encodes a displacement bound in whole millimeters, rounded up so grown bounds always enclose moved vertices.
fn deformation_millimeters(bound: f32) -> u32 {
	// A bound past what the record holds can't be told from no bound, which culls nothing either.
	(bound * 1000.0).ceil().clamp(0.0, (UNBOUNDED_DEFORMATION - 1) as f32) as u32
}
/// Hidden-instance flag (out of range or ray-only): skipped when building mesh work items.
pub(crate) const MESH_INSTANCE_FLAG_HIDDEN: u32 = 1 << 31;

/// Resident lightmap slot and UV rectangle passed to [`ShaderMeshInstance::set_lightmap`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct InstanceLightmap {
	/// One plus the lightmap's slot in the scene set's `lightmaps`, or zero for an instance no lightmap lights.
	slot: u32,
	/// 0.16 fixed-point `[scale_u|scale_v, offset_u|offset_v]` UV transform (exact for power-of-two atlases up to 65,536px).
	rectangle: [u32; 2],
}

impl InstanceLightmap {
	/// The entry of an instance no lightmap lights.
	pub(crate) const NONE: Self = Self {
		slot: 0,
		rectangle: [0; 2],
	};

	/// Creates an entry for `lightmap` slot with UV transform `uv * scale_offset.xy + scale_offset.zw`.
	pub(crate) fn new(lightmap: u32, scale_offset: [f32; 4]) -> Self {
		debug_assert!((lightmap as usize) < super::super::layout::MAX_LIGHTMAPS);
		let fixed = |fraction: f32| (fraction.clamp(0.0, 1.0) * 65536.0).round().min(u16::MAX as f32) as u32;
		let [scale_u, scale_v, offset_u, offset_v] = scale_offset.map(fixed);
		Self {
			slot: lightmap + 1,
			rectangle: [scale_u | scale_v << 16, offset_u | offset_v << 16],
		}
	}

	/// Returns the lightmap slot, or `None` for an instance no lightmap lights.
	#[cfg(test)]
	pub(crate) fn lightmap(&self) -> Option<u32> {
		self.slot.checked_sub(1)
	}
}

/// The `ShaderViewData` struct is one entry of the `views` buffer: the camera view followed by every shadow view.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShaderViewData {
	pub(crate) view: Mat4x3f,
	pub(crate) view_projection: Mat4f,
	/// Reconstructs world position from NDC and depth in deferred lighting.
	pub(crate) inverse_view_projection: Mat4f,
	pub(crate) inverse_view: Mat4x3f,
	pub(crate) fov: [f32; 2],
	pub(crate) near: f32,
	pub(crate) far: f32,
}

/// The [`ShaderFrame::noise_slice`] of a frame without jitter, whose masked cutoff reads no noise.
pub(crate) const FIXED_CUTOFF: u32 = u32::MAX;

/// Scene layer `frame` record written once per frame for all passes.
#[repr(C)]
#[derive(Copy, Clone, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShaderFrame {
	/// The frame clock's elapsed seconds, which a material's `time` node reads.
	pub(crate) time: f32,
	/// UV derivative scale: `1.0`, or `0.5` when jittered to bias mip selection one level finer.
	pub(crate) texture_footprint: f32,
	/// Blue-noise slice for jittered masked cutoffs, or [`FIXED_CUTOFF`] when unjittered.
	pub(crate) noise_slice: u32,
	/// Nonzero when task shaders count surviving meshlets; see [`super::super::geometry::lod::LodSettings::count_meshlets`].
	pub(crate) counts_meshlets: u32,
	/// Shadow-view LOD texel error allowance (0 = camera LODs); see [`super::super::geometry::lod::LodSettings::shadow_level_error`].
	pub(crate) shadow_level_error: f32,
	/// Bitmask (`table_len - 1`) indexing the power-of-two occlusion visibility hash table.
	pub(crate) occlusion_mask: u32,
}

impl From<View> for ShaderViewData {
	fn from(view: View) -> Self {
		Self {
			view: view.view().into(),
			view_projection: view.view_projection().into(),
			inverse_view_projection: math::inverse(view.view_projection()).into(),
			inverse_view: math::inverse(view.view()).into(),
			fov: view.fov(),
			near: view.near(),
			far: view.far(),
		}
	}
}

/// Sentinel used when a local light has no resident IES profile.
pub(crate) const NO_IES_PROFILE: u32 = u32::MAX;
/// Octahedral encoding of the +Z axis, used where no meaningful tangent exists.
pub(crate) const NEUTRAL_UNIT_VECTOR: RuntimeUnitVector = [32768, 32768];

/// Resident IES profile bindless slot and calibrated candela scale.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct IesProfileTexture {
	pub(crate) profile_index: u32,
	pub(crate) intensity_scale_candela: f32,
}

/// Scene-referred GPU light record: `color` is lux (directional) or candela (local, pre-scaled for IES), and `reach` is unit-exposure range scaled by `sqrt(exposure)` during clustering.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightData {
	pub position: Vec3f,
	pub color: Vec3f,
	pub direction: Vec3f,
	pub cone_cosines: [f32; 2],
	/// Packed light flags: `light_type` (bits 0..8), `shadow_size_class` (bits 8..12),
	/// `virtual_shadow` (bit 12), and 8-bit UNORM `blinds` (bits 16..24).
	pub(crate) flags: u32,
	/// Sun cascade views (4), cone view (`[0]`), or point first cube-face view (`[0]`); 0 means unshadowed.
	pub shadow_views: [u32; 4],
	/// A sun's slot, a cone's layer, or a point's cube within the image of its size class.
	pub shadow_layer: u32,
	pub(crate) ies_profile: u32,
	pub(crate) ies_c0_tangent: RuntimeUnitVector,
	pub(crate) reach: f32,
}

impl LightingData {
	/// Writes exposure, environment scale, and up to [`MAX_LIGHTS`] lights (directional first, preserving order) in a single pass.
	pub(crate) fn write(
		&mut self,
		exposure: f32,
		environment_intensity: f32,
		directional_count: usize,
		lights: impl Iterator<Item = LightData>,
	) {
		self.exposure = exposure;
		self.environment_intensity = environment_intensity;
		let (mut next_directional, mut next_local) = (0, directional_count);
		for light in lights.take(MAX_LIGHTS) {
			let slot = if light.is_directional() {
				&mut next_directional
			} else {
				&mut next_local
			};
			self.lights[*slot] = light;
			*slot += 1;
		}
		debug_assert_eq!(next_directional, directional_count);
		self.count = next_local as u32;
		self.directional_count = directional_count as u32;
	}
}

impl LightData {
	/// The `light_type` shaders read for a point light.
	pub(crate) const POINT: u32 = 0;
	/// The `light_type` shaders read for a cone light.
	pub(crate) const CONE: u32 = 1;
	/// The `light_type` shaders read for a directional light.
	pub(crate) const DIRECTIONAL: u32 = 68;

	/// Bit mask for the light type in [`Self::flags`] (bits 0..8).
	pub(crate) const TYPE_MASK: u32 = 0xFF;
	/// Bit shift for the local shadow map size class in [`Self::flags`] (bits 8..12).
	pub(crate) const SHADOW_SIZE_CLASS_SHIFT: u32 = 8;
	/// Bit mask (unshifted) for the local shadow map size class in [`Self::flags`].
	pub(crate) const SHADOW_SIZE_CLASS_MASK: u32 = 0xF;
	/// Bit flag marking the sun whose shadow lies in the virtual shadow map's pages (bit 12).
	pub(crate) const VIRTUAL_SHADOW_FLAG: u32 = 1 << 12;
	/// Bit shift for the 8-bit UNORM blinds factor in [`Self::flags`] (bits 16..24).
	pub(crate) const BLINDS_SHIFT: u32 = 16;

	/// Packs `light_type`, `shadow_size_class`, `virtual_shadow`, and 8-bit UNORM `blinds` into [`Self::flags`].
	pub(crate) const fn pack_flags(light_type: u32, shadow_size_class: u32, virtual_shadow: bool, blinds: u8) -> u32 {
		debug_assert!(light_type <= Self::TYPE_MASK);
		debug_assert!(shadow_size_class <= Self::SHADOW_SIZE_CLASS_MASK);
		(light_type & Self::TYPE_MASK)
			| ((shadow_size_class & Self::SHADOW_SIZE_CLASS_MASK) << Self::SHADOW_SIZE_CLASS_SHIFT)
			| if virtual_shadow { Self::VIRTUAL_SHADOW_FLAG } else { 0 }
			| ((blinds as u32) << Self::BLINDS_SHIFT)
	}

	pub(crate) const fn light_type(&self) -> u32 {
		self.flags & Self::TYPE_MASK
	}

	pub(crate) const fn is_directional(&self) -> bool {
		self.light_type() == Self::DIRECTIONAL
	}
}

impl Default for LightData {
	fn default() -> Self {
		Self {
			ies_profile: NO_IES_PROFILE,
			ies_c0_tangent: NEUTRAL_UNIT_VECTOR,
			..bytemuck::Zeroable::zeroed()
		}
	}
}

/// Per-frame light table (directional lights first so shading loops them uniformly before cluster lookups); fill via [`Self::write`].
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightingData {
	pub count: u32,
	pub directional_count: u32,
	/// Linear camera exposure multiplied into shaded output so physical intensities fit half-float targets.
	pub exposure: f32,
	/// The linear factor that brings the environment map to the illuminance its [`crate::rendering::Environment`] requests.
	pub environment_intensity: f32,
	pub lights: [LightData; MAX_LIGHTS],
}

/// GPU decal record: `decal_to_world` maps `[-0.5, 0.5]^3` (orthogonal axes let shaders project without an inverse); `material` packs table/param indices and `arm` is [`decal_arm_key`](super::super::materials::shader_generator::decal_arm_key).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DecalData {
	pub(crate) decal_to_world: Mat4x3f,
	pub(crate) material: u32,
	pub(crate) arm: u32,
	pub(crate) _padding: [u32; 2],
}

/// Per-frame ordered decal table (only first `count` entries valid); fill via [`Self::write`].
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DecalTable {
	pub(crate) count: u32,
	pub(crate) _padding: [u32; 3],
	pub(crate) decals: [DecalData; MAX_DECALS],
}

impl DecalTable {
	/// Writes up to [`MAX_DECALS`] decals in order and updates `count` (trailing slots are never read).
	pub(crate) fn write(&mut self, decals: impl Iterator<Item = DecalData>) {
		let mut count = 0;
		for (slot, decal) in self.decals.iter_mut().zip(decals) {
			*slot = decal;
			count += 1;
		}
		self.count = count;
	}
}

/// Frustum-to-cluster mapping uploaded by [`super::super::render_pass::LightClusterPass`] for clustering and shading.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct LightClusterParameters {
	/// Maps world space to the view space the clusters are laid out in, where depth grows along +Z.
	pub(crate) view: Mat4x3f,
	/// The view-space X/Z and Y/Z slopes at the right and top edges of the image.
	pub(crate) edge_slopes: [f32; 2],
	pub(crate) near: f32,
	/// Depth slices per doubling of view depth. A pixel at depth `z` lies in slice `floor(log2(z / near) * scale)`.
	pub(crate) depth_slice_scale: f32,
}

impl From<View> for LightClusterParameters {
	fn from(view: View) -> Self {
		let projection = view.projection();
		Self {
			view: view.view().into(),
			edge_slopes: [1.0 / projection[0], 1.0 / projection[5]],
			near: view.near(),
			// Slices split the whole clip range, so the last slice ends at the far plane.
			depth_slice_scale: LIGHT_CLUSTER_SLICES as f32 / (view.far() / view.near()).log2(),
		}
	}
}

/// Material table entry: bindless texture slots, coverage shader arm, alpha cutoff, and vector-field slots.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MaterialData {
	pub(crate) textures: [u32; MAX_MATERIAL_TEXTURES],
	/// The material's key in the coverage shaders, or `u32::MAX` for a material they don't test.
	pub(crate) coverage_arm: u32,
	pub(crate) alpha_cutoff: f32,
	/// Vector-field table slots in graph order, or `u32::MAX` if unresolved.
	pub(crate) fields: [u32; MAX_MATERIAL_FIELDS],
}

impl Default for MaterialData {
	fn default() -> Self {
		Self {
			textures: [u32::MAX; MAX_MATERIAL_TEXTURES],
			coverage_arm: u32::MAX,
			fields: [u32::MAX; MAX_MATERIAL_FIELDS],
			..bytemuck::Zeroable::zeroed()
		}
	}
}

impl MaterialData {
	/// Builds a material record from texture slots, coverage arm, and alpha mode, reporting whether textures overflowed.
	pub(crate) fn describe(
		textures: &[Option<u32>],
		coverage_arm: Option<u32>,
		alpha_mode: resource_management::types::AlphaMode,
	) -> (Self, bool) {
		let mut record = Self::default();
		let overflow = record.set_textures(textures.iter().copied());
		record.coverage_arm = coverage_arm.unwrap_or(u32::MAX);
		record.alpha_cutoff = match alpha_mode {
			resource_management::types::AlphaMode::Mask(cutoff) => cutoff,
			resource_management::types::AlphaMode::Opaque | resource_management::types::AlphaMode::Blend => 0.0,
		};
		(record, overflow)
	}

	/// Replaces the texture slots of this record and reports whether the input had more slots than fit.
	pub(crate) fn set_textures(&mut self, texture_indices: impl IntoIterator<Item = Option<u32>>) -> bool {
		self.textures = [u32::MAX; MAX_MATERIAL_TEXTURES];
		for (slot, texture_index) in texture_indices.into_iter().enumerate() {
			let Some(destination) = self.textures.get_mut(slot) else {
				return true;
			};
			*destination = texture_index.unwrap_or(u32::MAX);
		}
		false
	}
}

/// Per-frame SSR history parameters uploaded by [`super::super::render_pass::ScreenSpaceReflections`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ReflectionShaderParameters {
	/// Maps a world-space position to the previous frame's clip space, to find where the previous camera saw a hit.
	pub(crate) world_to_previous_clip: Mat4f,
	/// The exposure the previous frame's lit image was multiplied by.
	pub(crate) previous_exposure: f32,
	/// Nonzero when the previous frame's lit image and depth hold this sink's light.
	pub(crate) history_valid: u32,
	/// Turns the previous frame's device depth `d` into view depth as `numerator / (d + denominator_offset)`.
	pub(crate) previous_depth_unproject_numerator: f32,
	pub(crate) previous_depth_unproject_denominator_offset: f32,
	/// Per-mip `[1/w, 1/h, 0.5/w, 0.5/h]` for the min-depth pyramid (needed because floor-halved mips aren't powers of two).
	pub(crate) pyramid_inverse_extents: [[f32; 4]; 13],
	/// The most depth reads a ray takes before it misses, `render.reflections.max-steps`.
	pub(crate) max_steps: u32,
	/// The roughness from which pixels trace no ray, `render.reflections.max-roughness`.
	pub(crate) max_roughness: f32,
	/// The min depth pyramid's last mip, the coarsest a ray climbs to.
	pub(crate) last_pyramid_level: u32,
	/// Rounds the struct up to the 16-byte alignment of its matrix and vectors.
	pub(crate) padding: u32,
}

/// Compile-time layout guards pinning exact GPU buffer strides and field offsets against silent shader drift.
const _: () = assert!(std::mem::size_of::<ShaderMeshInstance>() == 64);
const _: () = assert!(std::mem::offset_of!(ShaderMeshInstance, level) == 48);
const _: () = assert!(std::mem::offset_of!(ShaderMeshInstance, material) == 52);
const _: () = assert!(std::mem::offset_of!(ShaderMeshInstance, surface) == 56);

const _: () = assert!(std::mem::size_of::<ShaderViewData>() == 240);
const _: () = assert!(std::mem::offset_of!(ShaderViewData, view) == 0);
const _: () = assert!(std::mem::offset_of!(ShaderViewData, view_projection) == 48);
const _: () = assert!(std::mem::offset_of!(ShaderViewData, inverse_view_projection) == 112);
const _: () = assert!(std::mem::offset_of!(ShaderViewData, inverse_view) == 176);
const _: () = assert!(std::mem::offset_of!(ShaderViewData, fov) == 224);
const _: () = assert!(std::mem::offset_of!(ShaderViewData, near) == 232);
const _: () = assert!(std::mem::offset_of!(ShaderViewData, far) == 236);

const _: () = assert!(std::mem::size_of::<LightData>() == 80);
const _: () = assert!(std::mem::offset_of!(LightData, position) == 0);
const _: () = assert!(std::mem::offset_of!(LightData, color) == 12);
const _: () = assert!(std::mem::offset_of!(LightData, direction) == 24);
const _: () = assert!(std::mem::offset_of!(LightData, cone_cosines) == 36);
const _: () = assert!(std::mem::offset_of!(LightData, flags) == 44);
const _: () = assert!(std::mem::offset_of!(LightData, shadow_views) == 48);
const _: () = assert!(std::mem::offset_of!(LightData, shadow_layer) == 64);
const _: () = assert!(std::mem::offset_of!(LightData, ies_profile) == 68);
const _: () = assert!(std::mem::offset_of!(LightData, ies_c0_tangent) == 72);
const _: () = assert!(std::mem::offset_of!(LightData, reach) == 76);

const _: () = assert!(std::mem::size_of::<LightingData>() == 16 + 80 * MAX_LIGHTS);
const _: () = assert!(std::mem::offset_of!(LightingData, count) == 0);
const _: () = assert!(std::mem::offset_of!(LightingData, directional_count) == 4);
const _: () = assert!(std::mem::offset_of!(LightingData, exposure) == 8);
const _: () = assert!(std::mem::offset_of!(LightingData, environment_intensity) == 12);
const _: () = assert!(std::mem::offset_of!(LightingData, lights) == 16);

const _: () = assert!(std::mem::size_of::<LightClusterParameters>() == 64);
const _: () = assert!(std::mem::offset_of!(LightClusterParameters, edge_slopes) == 48);
const _: () = assert!(std::mem::offset_of!(LightClusterParameters, near) == 56);
const _: () = assert!(std::mem::offset_of!(LightClusterParameters, depth_slice_scale) == 60);

const _: () = assert!(std::mem::size_of::<ReflectionShaderParameters>() == 304);
const _: () = assert!(std::mem::offset_of!(ReflectionShaderParameters, previous_exposure) == 64);
const _: () = assert!(std::mem::offset_of!(ReflectionShaderParameters, history_valid) == 68);
const _: () = assert!(std::mem::offset_of!(ReflectionShaderParameters, previous_depth_unproject_numerator) == 72);
const _: () = assert!(std::mem::offset_of!(ReflectionShaderParameters, previous_depth_unproject_denominator_offset) == 76);
const _: () = assert!(std::mem::offset_of!(ReflectionShaderParameters, pyramid_inverse_extents) == 80);
const _: () = assert!(std::mem::offset_of!(ReflectionShaderParameters, max_steps) == 288);
const _: () = assert!(std::mem::offset_of!(ReflectionShaderParameters, max_roughness) == 292);
const _: () = assert!(std::mem::offset_of!(ReflectionShaderParameters, last_pyramid_level) == 296);

/// Push constant for material evaluation dispatches, mirroring `shader_generator.rs`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MaterialEvaluationPushConstant {
	evaluation_index: u32,
	ambient_occlusion: u32,
	ssgi: u32,
	indirect_diffuse: u32,
	/// The sink's camera in the scene's views; see [`super::CAMERA_VIEW_OFFSET`].
	camera_view: u32,
	/// The pool slot the first shown debug view writes.
	debug_view_first_slot: u32,
	/// The shader's `bool` members, one bit per view of `MATERIAL_DEBUG_VIEWS`.
	debug_views: u8,
	_padding: [u8; 3],
}

impl MaterialEvaluationPushConstant {
	/// Packs evaluation slot, indirect-light flags, camera view, debug view bits, and subsurface-active flag.
	pub(crate) fn new(
		evaluation_index: u32,
		[ambient_occlusion, ssgi, indirect_diffuse]: [u32; 3],
		camera_view: u32,
		debug_view_first_slot: u32,
		debug_views: u8,
		subsurface_active: bool,
	) -> Self {
		let flags = debug_views
			| (u8::from(subsurface_active) << super::super::materials::shader_generator::MATERIAL_DEBUG_VIEW_NAMES.len());
		Self {
			evaluation_index,
			ambient_occlusion,
			ssgi,
			indirect_diffuse,
			camera_view,
			debug_view_first_slot,
			debug_views: flags,
			_padding: [0; 3],
		}
	}
}

/// The size of the push constant every material evaluation pipeline declares.
pub(crate) const MATERIAL_EVALUATION_PUSH_CONSTANT_SIZE: u32 = size_of::<MaterialEvaluationPushConstant>() as u32;

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn material_texture_updates_replace_the_complete_record() {
		let mut material_data = MaterialData::default();
		assert!(material_data.textures.iter().all(|texture_index| *texture_index == u32::MAX));
		material_data.textures.fill(41);

		assert!(!material_data.set_textures([Some(7), None, Some(11)]));
		assert_eq!(material_data.textures[..3], [7, u32::MAX, 11]);
		assert!(material_data.textures[3..].iter().all(|index| *index == u32::MAX));

		assert!(!material_data.set_textures([Some(3)]));
		assert_eq!(material_data.textures[0], 3);
		assert!(material_data.textures[1..].iter().all(|index| *index == u32::MAX));
	}

	/// Verifies directional lights sort before local lights while preserving scene order within each kind.
	#[test]
	fn light_table_lists_directional_lights_first() {
		// Point lights 0 and 2 and cone 3 around suns 1 and 4, told apart by their red channel.
		let light = |light_type: u32, tag: f32| LightData {
			flags: LightData::pack_flags(light_type, 0, false, 0),
			color: ghi::pod::Vec3f::new(tag, 0.0, 0.0),
			..LightData::default()
		};
		let scene = [
			light(LightData::POINT, 0.0),
			light(LightData::DIRECTIONAL, 1.0),
			light(LightData::POINT, 2.0),
			light(LightData::CONE, 3.0),
			light(LightData::DIRECTIONAL, 4.0),
		];
		let mut table: Box<LightingData> = bytemuck::allocation::zeroed_box();
		let directional_count = scene.iter().take(MAX_LIGHTS).filter(|l| l.is_directional()).count();
		table.write(1.0, 1.0, directional_count, scene.iter().copied());

		assert_eq!((table.count, table.directional_count), (5, 2));
		let order: Vec<f32> = table.lights[..5].iter().map(|light| light.color.x).collect();
		assert_eq!(order, [1.0, 4.0, 0.0, 2.0, 3.0]);
	}

	#[test]
	fn light_flags_pack_fields_without_overlap() {
		let flags = LightData::pack_flags(LightData::DIRECTIONAL, 4, true, 0xAB);
		assert_eq!(flags & LightData::TYPE_MASK, LightData::DIRECTIONAL);
		assert_eq!(
			(flags >> LightData::SHADOW_SIZE_CLASS_SHIFT) & LightData::SHADOW_SIZE_CLASS_MASK,
			4
		);
		assert_ne!(flags & LightData::VIRTUAL_SHADOW_FLAG, 0);
		assert_eq!((flags >> LightData::BLINDS_SHIFT) & 0xFF, 0xAB);

		let local = LightData::pack_flags(LightData::CONE, 3, false, 0);
		assert_eq!(local & LightData::TYPE_MASK, LightData::CONE);
		assert_eq!(
			(local >> LightData::SHADOW_SIZE_CLASS_SHIFT) & LightData::SHADOW_SIZE_CLASS_MASK,
			3
		);
		assert_eq!(local & LightData::VIRTUAL_SHADOW_FLAG, 0);
		assert_eq!((local >> LightData::BLINDS_SHIFT) & 0xFF, 0);
	}

	#[test]
	fn shadow_visibility_survives_parameter_updates_without_changing_material() {
		let mut mesh = ShaderMeshInstance::new(Default::default(), 1023);
		mesh.set_virtual_shadow_caster(true);
		mesh.set_parameter_block(65535);
		assert_eq!(mesh.material, 0xffff_43ff);
		mesh.set_virtual_shadow_caster(false);
		assert_eq!(mesh.material, 0xffff_83ff);
		assert_eq!(mesh.material_index(), 1023);
	}

	#[test]
	fn shader_mesh_tracks_mirrored_flag_across_placement_and_level_updates() {
		let identity = Mat4x3f::new(
			Vec3f::new(1.0, 0.0, 0.0),
			Vec3f::new(0.0, 1.0, 0.0),
			Vec3f::new(0.0, 0.0, 1.0),
			Vec3f::new(0.0, 0.0, 0.0),
		);
		let mirrored = Mat4x3f::new(
			Vec3f::new(-1.0, 0.0, 0.0),
			Vec3f::new(0.0, 1.0, 0.0),
			Vec3f::new(0.0, 0.0, 1.0),
			Vec3f::new(0.0, 0.0, 0.0),
		);

		let mut mesh = ShaderMeshInstance::new(identity, 5);
		assert_eq!(mesh.flags() & MESH_INSTANCE_FLAG_MIRRORED, 0);

		mesh.place(mirrored);
		assert_eq!(mesh.flags() & MESH_INSTANCE_FLAG_MIRRORED, MESH_INSTANCE_FLAG_MIRRORED);

		// set_level must preserve MESH_INSTANCE_FLAG_MIRRORED derived from the current model.
		mesh.set_level(42, MESH_INSTANCE_FLAG_DOUBLE_SIDED);
		assert_eq!(mesh.level(), 42);
		assert_eq!(mesh.flags(), MESH_INSTANCE_FLAG_DOUBLE_SIDED | MESH_INSTANCE_FLAG_MIRRORED);

		// Un-mirroring clears MESH_INSTANCE_FLAG_MIRRORED while keeping other flags and the level index.
		mesh.place(identity);
		assert_eq!(mesh.level(), 42);
		assert_eq!(mesh.flags(), MESH_INSTANCE_FLAG_DOUBLE_SIDED);
	}
}
