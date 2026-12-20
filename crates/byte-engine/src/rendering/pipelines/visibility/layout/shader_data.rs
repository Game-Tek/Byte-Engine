//! CPU mirrors of the GPU records read by the visibility shaders.
//!
//! Every type here is `repr(C)` and matches a struct declared in [`super::super::materials::shader_generator::visibility_shader_module`].
//! The layout tests at the bottom pin the offsets the shaders depend on.

use ghi::pod::{Mat4f, Mat4x3f, Vec3f};

use super::super::layout::{
	LIGHT_CLUSTER_SLICES, MAX_DECALS, MAX_LIGHTS, MAX_MATERIAL_FIELDS, MAX_MATERIAL_TEXTURES, RuntimeUnitVector,
};
use crate::rendering::View;

/// The `ShaderMeshInstance` struct is one entry of the per-frame instance table read by culling, rasterization, and material
/// evaluation.
///
/// Its geometry lives in the [`ShaderPrimitiveLod`](super::super::layout::ShaderPrimitiveLod) record it names, which every instance drawing that level shares, so
/// the record holds only what differs between instances. Build one with [`Self::new`]; the frame's rebuild names the
/// level and the rest each frame.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShaderMeshInstance {
	pub(crate) model: Mat4x3f,
	/// The [`ShaderPrimitiveLod`](super::super::layout::ShaderPrimitiveLod) the instance draws in bits 0-22, and flags such as [`MESH_INSTANCE_FLAG_MIRRORED`] and [`MESH_INSTANCE_FLAG_DOUBLE_SIDED`] above it.
	level: u32,
	/// The material table index in bits 0-15, and in bits 16-31 the first entry of the instance's dynamic material
	/// parameters in the material parameter buffer: its own block when the application set a parameter on it, else its
	/// material's. See [`super::super::materials::material_parameters`].
	material: u32,
	/// A posed skinned instance's first vertex in the first word, or a lightmapped instance's
	/// [`InstanceLightmap::rectangle`].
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
		self.material = self.material_index() | block << 16;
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

	/// Draws the instance from its own deformed vertices, which start at `first_vertex`, instead of its level's. A
	/// deformed instance moved away from what a lightmap holds, so it loses its lightmap.
	///
	/// `bound` is how far, in meters, the vertices may leave the level's bounds: a displaced instance's
	/// displacement bound, which the task shader grows its spheres by, or `None` for a skinned instance, whose pose can
	/// move them anywhere, so no view culls it.
	pub(crate) fn set_own_vertices(&mut self, first_vertex: u32, bound: Option<f32>) {
		self.set_lightmap(InstanceLightmap::NONE);
		self.level |= MESH_INSTANCE_FLAG_DEFORMED;
		self.surface = [first_vertex, bound.map_or(UNBOUNDED_DEFORMATION, deformation_millimeters)];
	}
}

/// Masks the level index out of [`ShaderMeshInstance::level`]; the shaders spell it `MESH_INSTANCE_LEVEL_MASK`.
const MESH_INSTANCE_LEVEL_MASK: u32 = (1 << 23) - 1;
/// Masks the material table index out of [`ShaderMeshInstance::material`]; the shaders spell it `MESH_INSTANCE_MATERIAL_MASK`.
const MESH_INSTANCE_MATERIAL_MASK: u32 = u16::MAX as u32;
/// Where [`ShaderMeshInstance::level`] holds one plus the instance's lightmap slot, or zero when no lightmap lights it.
const MESH_LIGHTMAP_SHIFT: u32 = 26;
const MESH_LIGHTMAP_MASK: u32 = 0b1_1111;
const _: () = assert!(
	super::super::layout::MAX_LIGHTMAPS <= MESH_LIGHTMAP_MASK as usize
		&& super::super::layout::MAX_ADDRESSABLE_LEVELS == MESH_INSTANCE_LEVEL_MASK as usize + 1,
	"Update the instance record's bit layout, and the shaders' `scene_records` layer, when the lightmap or level limits change."
);

/// [`ShaderMeshInstance`] flag for a mirroring model matrix (negative 3x3 determinant), whose triangles swap winding in mesh
/// shaders without recomputing `dot(cross(model[0], model[1]), model[2])` per triangle.
pub(crate) const MESH_INSTANCE_FLAG_MIRRORED: u32 = 1 << 23;

/// Returns [`MESH_INSTANCE_FLAG_MIRRORED`] when `model`'s 3x3 linear determinant is negative, else `0`.
pub(crate) fn model_mirrored_flag(model: Mat4x3f) -> u32 {
	let cross_x = model.x.y * model.y.z - model.x.z * model.y.y;
	let cross_y = model.x.z * model.y.x - model.x.x * model.y.z;
	let cross_z = model.x.x * model.y.y - model.x.y * model.y.x;
	let determinant = cross_x * model.z.x + cross_y * model.z.y + cross_z * model.z.z;
	if determinant < 0.0 { MESH_INSTANCE_FLAG_MIRRORED } else { 0 }
}

/// [`ShaderMeshInstance`] flag for a material with both faces visible. Task shaders keep its back-facing meshlets and material
/// evaluation reverses the normal of its back-facing pixels.
pub(crate) const MESH_INSTANCE_FLAG_DOUBLE_SIDED: u32 = 1 << 24;
/// [`ShaderMeshInstance`] flag for an instance that draws its own vertices, which skinning posed or displacement moved this
/// frame. Its `surface` holds its first vertex and how far its vertices may leave the level's bounds; see
/// [`ShaderMeshInstance::set_own_vertices`].
pub(crate) const MESH_INSTANCE_FLAG_DEFORMED: u32 = 1 << 25;
/// The bound of a deformed instance whose vertices may go anywhere, such as a posed skinned one: task shaders keep all
/// of its meshlets in every view. The shaders spell it `UNBOUNDED_DEFORMATION`.
pub(crate) const UNBOUNDED_DEFORMATION: u32 = u32::MAX;

/// Returns a displacement bound in whole millimeters, rounded up so the grown bounds always hold the moved vertices,
/// as the instance record stores it.
fn deformation_millimeters(bound: f32) -> u32 {
	// A bound past what the record holds can't be told from no bound, which culls nothing either.
	(bound * 1000.0).ceil().clamp(0.0, (UNBOUNDED_DEFORMATION - 1) as f32) as u32
}
/// [`ShaderMeshInstance`] flag for a listed instance that draws nothing from where the camera is, such as one out of its
/// primitive's range or one only rays hit. The passes that build the frame's mesh work give it no work items.
pub(crate) const MESH_INSTANCE_FLAG_HIDDEN: u32 = 1 << 31;

/// The `InstanceLightmap` struct says where an instance's light lies in the resident lightmaps, so material evaluation
/// can read it.
///
/// [`super::super::lightmaps::Lightmaps::instance`] makes one per primitive of a lit renderable, and the frame's rebuild hands
/// it to [`ShaderMeshInstance::set_lightmap`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct InstanceLightmap {
	/// One plus the lightmap's slot in the scene set's `lightmaps`, or zero for an instance no lightmap lights.
	slot: u32,
	/// Maps the instance's lightmap UVs into the lightmap, as 0.16 fixed-point fractions of its side: scale U and V
	/// in the low and high halves of the first word, offset U and V in the second. Rectangles of a power-of-two image
	/// of up to 65,536 texels land on exact values.
	rectangle: [u32; 2],
}

impl InstanceLightmap {
	/// The entry of an instance no lightmap lights.
	pub(crate) const NONE: Self = Self {
		slot: 0,
		rectangle: [0; 2],
	};

	/// Returns the entry of an instance lit by the lightmap in slot `lightmap`, whose UVs map into it as
	/// `uv * scale_offset.xy + scale_offset.zw`.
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
	/// Turns a pixel's normalized device coordinates and depth back into its world-space position, as the deferred
	/// lighting shader does.
	pub(crate) inverse_view_projection: Mat4f,
	pub(crate) inverse_view: Mat4x3f,
	pub(crate) fov: [f32; 2],
	pub(crate) near: f32,
	pub(crate) far: f32,
}

/// The [`ShaderFrame::noise_slice`] of a frame without jitter, whose masked cutoff reads no noise.
pub(crate) const FIXED_CUTOFF: u32 = u32::MAX;

/// The `ShaderFrame` struct is the scene layer's `frame` record: what every pass of a frame shares, written once a
/// frame.
#[repr(C)]
#[derive(Copy, Clone, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShaderFrame {
	/// The frame clock's elapsed seconds, which a material's `time` node reads.
	pub(crate) time: f32,
	/// The scale material texture reads apply to their one-pixel UV differences: 1, or 0.5 in a jittered frame, which
	/// selects one level finer.
	pub(crate) texture_footprint: f32,
	/// The slice of the blue noise the masked cutoff reads in a jittered frame, or [`FIXED_CUTOFF`] in a frame without
	/// jitter, where the cutoff is fixed.
	pub(crate) noise_slice: u32,
	/// Nonzero in a frame whose task stage counts the meshlets it keeps for each view; see
	/// [`super::super::geometry::lod::LodSettings::count_meshlets`].
	pub(crate) counts_meshlets: u32,
	/// The error, in texels of a shadow view, that the detail level the view draws may show, or zero in a frame whose
	/// shadow views draw the camera's levels; see [`super::super::geometry::lod::LodSettings::shadow_level_error`].
	pub(crate) shadow_level_error: f32,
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

/// The `IesProfileTexture` struct carries a resident intensity map's slot in the scene set's `ies_profiles` and its
/// calibrated candela scale.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct IesProfileTexture {
	pub(crate) profile_index: u32,
	pub(crate) intensity_scale_candela: f32,
}

/// The `LightData` struct is one scene-referred light record consumed by material evaluation.
///
/// `color` stores RGB illuminance in lux for directional lights and RGB luminous intensity in candela for local
/// lights. IES-backed local lights resolve their calibrated candela scale into `color` on the CPU, so the shader
/// only samples a normalized profile when `ies_profile` is not [`NO_IES_PROFILE`].
///
/// `reach` is how far a local light visibly lights at an exposure of one. The light-cluster pass scales it by the
/// square root of the frame's exposure and buckets the light into every cluster within that distance.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightData {
	pub position: Vec3f,
	pub color: Vec3f,
	pub direction: Vec3f,
	pub cone_cosines: [f32; 2],
	pub light_type: u32,
	/// A sun's four cascade views, or a cone's view or a point's first cube-face view in the first entry. Zero means
	/// the light has no shadow map.
	pub shadow_views: [u32; 4],
	/// The size class of a cone or point light's shadow map, which picks the image of that class. See
	/// [`super::super::layout::LOCAL_SHADOW_SIZE_CLASS_COUNT`].
	pub(crate) shadow_size_class: u32,
	/// Nonzero for the sun whose shadow lies in the virtual shadow map's pages instead of cascades.
	pub(crate) virtual_shadow: u32,
	/// The light's [blinds](/docs/reference/rendering/lighting#blinds) as an 8-bit unorm: material evaluation and fog scale the
	/// light by `1 - blinds * (1 - max(facing, 0))`, where `facing` is how straight the camera looks at it.
	pub(crate) blinds: u8,
	pub(crate) _padding_byte: u8,
	pub(crate) _padding_half: u16,
	pub(crate) _padding: u32,
	/// A sun's slot, a cone's layer, or a point's cube within the image of its size class.
	pub shadow_layer: u32,
	pub(crate) ies_profile: u32,
	pub(crate) ies_c0_tangent: RuntimeUnitVector,
	pub(crate) reach: f32,
	/// The tangent of a directional light's angular radius, which sizes its shadow penumbrae. Other lights leave it at
	/// zero.
	pub(crate) angular_radius_tangent: f32,
}

impl LightingData {
	/// Writes the camera `exposure`, the `environment_intensity`, and the first [`MAX_LIGHTS`] of the lights `lights`
	/// yields into the table, directional lights first and each kind in the order given, and sets both counts. `lights`
	/// is called twice, once to count the directional lights, and must yield the same lights both times.
	pub(crate) fn write<I: Iterator<Item = LightData>>(
		&mut self,
		exposure: f32,
		environment_intensity: f32,
		lights: impl Fn() -> I,
	) {
		self.exposure = exposure;
		self.environment_intensity = environment_intensity;
		let directional_count = lights().take(MAX_LIGHTS).filter(LightData::is_directional).count();
		let (mut next_directional, mut next_local) = (0, directional_count);
		for light in lights().take(MAX_LIGHTS) {
			let slot = if light.is_directional() {
				&mut next_directional
			} else {
				&mut next_local
			};
			self.lights[*slot] = light;
			*slot += 1;
		}
		self.count = next_local as u32;
		self.directional_count = directional_count as u32;
	}
}

impl LightData {
	/// The `light_type` shaders read for a directional light.
	pub(crate) const DIRECTIONAL: u32 = 68;

	fn is_directional(&self) -> bool {
		self.light_type == Self::DIRECTIONAL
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

/// The `LightingData` struct is the complete light table and per-frame lighting scales uploaded once per frame.
///
/// Only the first `count` lights are current; shaders never read past them. The table lists its
/// `directional_count` directional lights first, so material evaluation lights every pixel with them in one uniform
/// loop and looks up light clusters only for the local lights after them. Fill it with [`Self::write`].
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightingData {
	pub count: u32,
	pub directional_count: u32,
	/// The camera exposure as a linear factor. Material evaluation multiplies the light it writes by it, so scenes lit
	/// with real-world intensities stay within the half-float range of the scene color target.
	pub exposure: f32,
	/// The linear factor that brings the environment map to the illuminance its [`crate::rendering::Environment`] requests.
	pub environment_intensity: f32,
	pub lights: [LightData; MAX_LIGHTS],
}

/// The `DecalData` struct is one decal record the decal-cluster pass and the opaque evaluation shaders read.
///
/// `decal_to_world` maps the decal's box, the cube from -0.5 to 0.5, into world space. A transform rotates and scales
/// but never shears, so its columns are the box's axes, each as long as the box is along it: a shader finds a point's
/// box coordinate along an axis as its dot product with the axis over the axis's squared length, without an inverse.
/// `material` holds the decal material's table entry in its low half and the first entry of the decal's parameter
/// block in its high half, as [`ShaderMeshInstance`]'s `material` does. `arm` is the material's
/// [`decal_arm_key`](super::super::materials::shader_generator::decal_arm_key).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DecalData {
	pub(crate) decal_to_world: Mat4x3f,
	pub(crate) material: u32,
	pub(crate) arm: u32,
	pub(crate) _padding: [u32; 2],
}

/// The `DecalTable` struct is the frame's decal table, in the order decals apply, uploaded once per frame.
///
/// Only the first `count` decals are current; shaders never read past them. Fill it with [`Self::write`].
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DecalTable {
	pub(crate) count: u32,
	pub(crate) _padding: [u32; 3],
	pub(crate) decals: [DecalData; MAX_DECALS],
}

impl DecalTable {
	/// Writes the first [`MAX_DECALS`] of `decals` into the table in order and sets the count. Entries past it keep
	/// what they held, since no shader reads them.
	pub(crate) fn write(&mut self, decals: impl Iterator<Item = DecalData>) {
		let mut count = 0;
		for (slot, decal) in self.decals.iter_mut().zip(decals) {
			*slot = decal;
			count += 1;
		}
		self.count = count;
	}
}

/// The `LightClusterParameters` struct describes how one sink's view frustum splits into light clusters.
///
/// [`super::super::render_pass::LightClusterPass`] uploads it once per frame. The light-cluster pass reads it to bound each
/// cluster, and material evaluation reads it to find the cluster of the pixel it shades.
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

/// The `MaterialData` struct is one entry of the material table: bindless texture slots, the material's arm in the
/// coverage shaders, the cutoff the masked passes test its opacity against, and the slots of the vector fields its
/// graph reads.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MaterialData {
	pub(crate) textures: [u32; MAX_MATERIAL_TEXTURES],
	/// The material's key in the coverage shaders, or `u32::MAX` for a material they don't test.
	pub(crate) coverage_arm: u32,
	pub(crate) alpha_cutoff: f32,
	/// The field-table slot of each vector field the material's graph reads, in the order the graph first names them,
	/// or `u32::MAX` where no field has the name.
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
	/// Creates the record of a material whose variables take the bindless texture slots `textures`, and whose arm in the
	/// coverage shaders is `coverage_arm`, and reports whether it named more textures than a record holds.
	///
	/// The visibility manager records each material it loads with it, and the lightmap bake each material its rays hit.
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

/// The `ReflectionShaderParameters` struct gives one sink's reflection rays what they need to read last frame's light.
///
/// [`super::super::render_pass::ScreenSpaceReflections`] uploads it once per frame for material evaluation.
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
	/// One over each min depth pyramid mip's width and height in `x` and `y`, and half of each in `z` and `w`, mip zero
	/// first. Each mip halves the one above it and rounds down, so a mip's texel scale is not a power of two of mip
	/// zero's.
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

/// The shader-facing structs must keep the exact layouts their GPU buffers are read with.
///
/// The visibility shaders index each buffer by a fixed stride and read fields at fixed offsets. The stride
/// constants in [`layout`](crate::rendering::pipelines::visibility::layout) take their values from these types.
///
/// These are compile-time checks so a layout change fails the build at the definition rather than later
/// in a shader that silently reads the wrong bytes.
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

const _: () = assert!(std::mem::size_of::<LightData>() == 100);
const _: () = assert!(std::mem::offset_of!(LightData, position) == 0);
const _: () = assert!(std::mem::offset_of!(LightData, color) == 12);
const _: () = assert!(std::mem::offset_of!(LightData, direction) == 24);
const _: () = assert!(std::mem::offset_of!(LightData, cone_cosines) == 36);
const _: () = assert!(std::mem::offset_of!(LightData, light_type) == 44);
const _: () = assert!(std::mem::offset_of!(LightData, shadow_views) == 48);
const _: () = assert!(std::mem::offset_of!(LightData, shadow_size_class) == 64);
// Blinds pair with a padding byte in a 2-byte window, which DX12's u8 storage requires.
const _: () = assert!(std::mem::offset_of!(LightData, blinds) == 72);
const _: () = assert!(std::mem::offset_of!(LightData, shadow_layer) == 80);
const _: () = assert!(std::mem::offset_of!(LightData, ies_profile) == 84);
const _: () = assert!(std::mem::offset_of!(LightData, ies_c0_tangent) == 88);
const _: () = assert!(std::mem::offset_of!(LightData, reach) == 92);
const _: () = assert!(std::mem::offset_of!(LightData, angular_radius_tangent) == 96);

const _: () = assert!(std::mem::size_of::<LightingData>() == 16 + 100 * MAX_LIGHTS);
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

/// The `MaterialEvaluationPushConstant` struct mirrors the push constant of the material evaluation shaders, which
/// `shader_generator.rs` declares: what one dispatch shades and which lighting and debug views it uses.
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
	/// Describes one evaluation dispatch: its slot, which of ambient occlusion, SSGI, and indirect diffuse it reads, the
	/// sink's camera view, the debug views it shows from the pool slot `debug_view_first_slot` on, and whether any
	/// subsurface scattering material is active in this frame.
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

	/// Verifies the light table lists its directional lights first, each kind in scene order, and counts both, so
	/// material evaluation's sun loop and cluster loop between them visit every light once.
	#[test]
	fn light_table_lists_directional_lights_first() {
		// Point lights 0 and 2 and cone 3 around suns 1 and 4, told apart by their red channel.
		let light = |light_type: u32, tag: f32| LightData {
			light_type,
			color: ghi::pod::Vec3f::new(tag, 0.0, 0.0),
			..LightData::default()
		};
		let scene = [
			light(0, 0.0),
			light(LightData::DIRECTIONAL, 1.0),
			light(0, 2.0),
			light(1, 3.0),
			light(LightData::DIRECTIONAL, 4.0),
		];
		let mut table: Box<LightingData> = bytemuck::allocation::zeroed_box();
		table.write(1.0, 1.0, || scene.iter().copied());

		assert_eq!((table.count, table.directional_count), (5, 2));
		let order: Vec<f32> = table.lights[..5].iter().map(|light| light.color.x).collect();
		assert_eq!(order, [1.0, 4.0, 0.0, 2.0, 3.0]);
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
