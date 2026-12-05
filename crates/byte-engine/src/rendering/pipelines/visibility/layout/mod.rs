//! Fixed limits and record layouts shared by every visibility shader and the CPU code that feeds them.
//!
//! The descriptor sets the shaders read these records through are declared by the layers in the modules under
//! `assets/rendering/visibility/layouts`; see [`set_layouts`]. The layers spell out the array sizes, so the
//! guards here and in [`super::materials::shader_generator`] fail the build when a limit changes without them.

pub(crate) mod set_layouts;
pub(crate) mod shader_data;
pub(super) mod builders;
/* Limits */

/// Meshlets one primitive instance can hold. Task shaders address an instance's meshlets with 12 bits, relative to its
/// first meshlet, so this bounds each primitive rather than the scene. See [`super::geometry::GeometryCapacity`] for the
/// scene-wide geometry limits.
pub(crate) const MAX_INSTANCE_MESHLETS: usize = resource_management::resources::geometry::mesh::MAX_LEVEL_MESHLETS;
/// Resident detail levels an instance record can name: it stores the level below its 9 flag and lightmap bits. See
/// [`super::geometry::GeometryCapacity::levels`].
pub(crate) const MAX_ADDRESSABLE_LEVELS: usize = 1 << 23;
/// Instances a mesh dispatch work item can address: it stores the instance above a 7-bit meshlet chunk. See
/// [`super::scene::InstanceCapacity`] for how many the pipeline holds.
pub(crate) const MAX_ADDRESSABLE_INSTANCES: usize = 1 << 25;
/// Mesh dispatch work items the camera's visibility IDs can address: an ID stores its workgroup's first item, counted
/// from the first after the work header, above a shared-workgroup bit, a 5-bit lane, and a 7-bit triangle index. See
/// `VISIBILITY_KEY_SHIFT` in `visibility/layouts/scene_records.besl`.
pub(crate) const MAX_MESHLET_GROUPS: u32 = 1 << (u32::BITS - VISIBILITY_KEY_SHIFT);
/// The bit an ID's work item key starts at. Match `VISIBILITY_KEY_SHIFT` in `visibility/layouts/scene_records.besl`.
pub(crate) const VISIBILITY_KEY_SHIFT: u32 = 13;
pub(crate) const MAX_MATERIALS: usize = 1024;
/// One bit per material evaluation slot; a set bit means a material of that slot has at least one active instance in
/// the mask's phase this frame. There are never more slots than materials. See [`super::scene::MaterialEvaluation`].
pub(crate) type ActiveEvaluationMask = [u64; MAX_MATERIALS / u64::BITS as usize];
/// Materials use a small indirection table so generated shaders can use stable per-material slots into the
/// larger scene-wide bindless texture pool.
pub(crate) const MAX_MATERIAL_TEXTURES: usize = 16;
pub(crate) const MAX_BINDLESS_TEXTURES: usize = 1024;
/// The distinct IES profiles the scene's lights can have resident at once. Lights that share a profile share its slot.
pub(crate) const MAX_IES_PROFILES: usize = 64;
/// The lightmap pages that can be resident at once, which is as many as an instance record's 5-bit lightmap field
/// addresses. Match the `count` of `lightmaps` in `visibility/layouts/scene.besl`.
pub(crate) const MAX_LIGHTMAPS: usize = 31;
/// The most pages one lightmap may have: half the resident pages, so a lightmap that replaces another loads while the
/// one it replaces still lights the scene.
pub(crate) const MAX_LIGHTMAP_PAGES: usize = MAX_LIGHTMAPS / 2;
/// Entries of the material parameter buffer, one per dynamic parameter of a loaded material or of an instance the
/// application set parameters on. See [`super::materials::material_parameters`].
pub(crate) const MAX_MATERIAL_PARAMETERS: usize = 16384;
/// The size of the scene light table. Light bucketing keeps per-pixel cost proportional to the lights near each pixel.
pub(crate) const MAX_LIGHTS: usize = 1024;
/// The size of the scene decal table. Decal bucketing keeps per-pixel cost proportional to the decals near each pixel.
pub(crate) const MAX_DECALS: usize = 256;
/// The bindless texture slot a decal without a normal image names.
pub(crate) const NO_DECAL_TEXTURE: u32 = u32::MAX;
pub(crate) const MAX_PIXEL_MAPPING_ENTRIES: usize = 3840 * 2160;

/// The specialization constant that compiles a material evaluation pipeline for the transparent phase.
///
/// The opaque and transparent phases light and write pixels differently, and a runtime flag would compile the
/// transparent path's shadow-map filtering into every opaque pipeline. The loader sets it from the variant's alpha mode.
pub(crate) const TRANSPARENT_SPECIALIZATION_ID: u32 = 0;
/// The specialization constant that compiles a material evaluation pipeline for the project's kind of material list,
/// `tile_threshold`: pixel lists, lists of whole tiles, or lists of tiles that leave threads to other pixels.
///
/// Each kind picks its pixels differently, and a runtime flag would compile every kind's prologue into every material
/// pipeline. The loader sets it from [`VisibilityFeatures::tile_threshold`](super::VisibilityFeatures::tile_threshold).
pub(crate) const TILE_THRESHOLD_SPECIALIZATION_ID: u32 = 1;
/// Returns the first specialization constant of the material variable at `variable_index`.
///
/// Variables follow [`TILE_THRESHOLD_SPECIALIZATION_ID`], four constants each: one per component of the widest
/// variable type, `vec4f`.
pub(crate) const fn material_variable_specialization_id(variable_index: u32) -> u32 {
	TILE_THRESHOLD_SPECIALIZATION_ID + 1 + variable_index * 4
}

/// Vertices and triangles one meshlet can hold.
pub(crate) const VERTEX_COUNT: u32 = 64;
pub(crate) const TRIANGLE_COUNT: u32 = 126;
/// Meshlets culled by one task workgroup.
pub(crate) const MESHLET_CULLING_TASK_GROUP_SIZE: u32 = 32;
/// Views one task workgroup culls its meshlets against, such as one point light's cube faces or all the cascades.
/// `meshlet-task.besl` and the mesh shaders size their payload for this many views of every meshlet and spell the limit
/// as a literal.
pub(crate) const MAX_TASK_VIEWS: usize = 6;

/* Shadow views */

pub(crate) const SHADOW_CASCADE_COUNT: usize = 4;
/// Texels per side of each directional cascade unless the application sets `render.directional-shadows.resolution`.
pub(crate) const DEFAULT_SHADOW_MAP_RESOLUTION: u32 = 2048;
/// The most lights of each kind that can hold shadow maps at once. Every one has reserved slots in the `views` buffer;
/// within these limits, the shadow-map budget decides how many lights get maps. See
/// [`super::shadows::shadow_selection::ShadowBudget`].
pub(crate) const MAX_DIRECTIONAL_SHADOW_COUNT: usize = 4;
pub(crate) const MAX_CONE_SHADOW_COUNT: usize = 16;
pub(crate) const MAX_POINT_SHADOW_COUNT: usize = 16;
/// The shadow-map memory, in mebibytes, that lights share unless the application sets `render.shadow-maps.budget-mb`.
/// One sun's cascades take 32 MiB of it at the default resolution, which leaves 96 MiB for local lights and other
/// suns.
pub(crate) const DEFAULT_SHADOW_MAP_BUDGET_MIB: u32 = 128;
/// Cone and point shadow maps come in power-of-two size classes, so a light's map changes size only when its projected
/// size crosses a power of two. Class `c` holds maps of `MIN_LOCAL_SHADOW_MAP_RESOLUTION << c` texels per side, from
/// 128 to 2048. Each kind keeps one image per class, which material evaluation binds as a descriptor array and indexes
/// by the light's class. See [`super::shadows::shadow_selection::size_class_for_span`].
pub(crate) const LOCAL_SHADOW_SIZE_CLASS_COUNT: usize = 5;
pub(crate) const MIN_LOCAL_SHADOW_MAP_RESOLUTION: u32 = 128;

/// Returns the texels per side of the cone maps and point cube faces of size class `size_class`.
pub(crate) const fn local_shadow_map_resolution(size_class: usize) -> u32 {
	MIN_LOCAL_SHADOW_MAP_RESOLUTION << size_class
}
/// Shadow maps use 16-bit depth to halve their memory. Directional cascades project orthographically, so their depth
/// steps are even: each cascade's depth range over 65,535, a few millimeters at most, and finer than its texels.
pub(crate) const CONE_SHADOW_MAP_FORMAT: ghi::Formats = ghi::Formats::Depth16;
pub(crate) const POINT_SHADOW_MAP_FORMAT: ghi::Formats = ghi::Formats::Depth16;
pub(crate) const DIRECTIONAL_SHADOW_MAP_FORMAT: ghi::Formats = ghi::Formats::Depth16;
/// Layout of the `views` buffer: the first sink's camera, then each sun's cascades, then cone layers, then point cube
/// faces, then one camera for each sink.
///
/// View 0 is the camera that work done once per frame follows, such as fitting cascades and marking virtual shadow
/// pages. A sink's own passes, its raster, culling, and shading, read its camera at [`CAMERA_VIEW_OFFSET`] plus the
/// sink's position among its scene's sinks, so each sink, such as each eye of an XR display, draws its own view.
///
/// Sun slot `s` owns views `1 + 4s` through `4 + 4s`, and directional view `v` draws into layer `v - 1` of the
/// directional shadow map. The shadow shaders find a cascade's layer from its view this way.
pub(crate) const DIRECTIONAL_SHADOW_VIEW_OFFSET: usize = 1;
pub(crate) const CONE_SHADOW_VIEW_OFFSET: usize =
	DIRECTIONAL_SHADOW_VIEW_OFFSET + MAX_DIRECTIONAL_SHADOW_COUNT * SHADOW_CASCADE_COUNT;
pub(crate) const POINT_SHADOW_FACE_COUNT: usize = 6;
pub(crate) const POINT_SHADOW_VIEW_OFFSET: usize = CONE_SHADOW_VIEW_OFFSET + MAX_CONE_SHADOW_COUNT;
/// The views before the sinks' cameras.
pub(crate) const SHADOW_VIEW_COUNT: usize = POINT_SHADOW_VIEW_OFFSET + MAX_POINT_SHADOW_COUNT * POINT_SHADOW_FACE_COUNT;
/// The first sink camera's view; the sink at position `p` among its scene's sinks reads view `CAMERA_VIEW_OFFSET + p`.
pub(crate) const CAMERA_VIEW_OFFSET: usize = SHADOW_VIEW_COUNT;
/// The most sinks one scene draws with the visibility pipeline at once, each with a camera view of its own.
pub(crate) const MAX_SINK_CAMERAS: usize = 16;
/// The shaders declare the `views` buffer, and the task stage's per-view meshlet counts, with this many entries.
pub(crate) const VIEW_COUNT: usize = CAMERA_VIEW_OFFSET + MAX_SINK_CAMERAS;
/// The camera and every sun's cascades, the views the directional shadow passes declare.
pub(crate) const DIRECTIONAL_VIEW_COUNT: usize = CONE_SHADOW_VIEW_OFFSET;
const _: () = assert!(
	VIEW_COUNT == 145 && DIRECTIONAL_VIEW_COUNT == 17 && MAX_TASK_VIEWS == 6 && SHADOW_CASCADE_COUNT <= MAX_TASK_VIEWS,
	"Update the `View[145]` declaration in `layouts/scene.besl`, the `atomicu32[145]` one in `layouts/occlusion.besl`, the `View[17]` declarations in the directional shadow shaders, and the task payload, when shadow view limits change."
);

/* Light clusters */

/// Screen columns, screen rows, and exponential depth slices that split each sink's view frustum into light clusters.
pub(crate) const LIGHT_CLUSTER_COLUMNS: u32 = 16;
pub(crate) const LIGHT_CLUSTER_ROWS: u32 = 8;
pub(crate) const LIGHT_CLUSTER_SLICES: u32 = 24;
pub(crate) const LIGHT_CLUSTER_COUNT: usize = (LIGHT_CLUSTER_COLUMNS * LIGHT_CLUSTER_ROWS * LIGHT_CLUSTER_SLICES) as usize;
/// Each cluster stores one bit per light-table entry.
pub(crate) const LIGHT_CLUSTER_MASK_WORDS: usize = MAX_LIGHTS / u32::BITS as usize;
pub(crate) const LIGHT_CLUSTER_MASK_WORD_COUNT: usize = LIGHT_CLUSTER_COUNT * LIGHT_CLUSTER_MASK_WORDS;
/// Decal clusters are the light clusters, and each stores one bit per decal-table entry.
pub(crate) const DECAL_CLUSTER_MASK_WORDS: usize = MAX_DECALS / u32::BITS as usize;
pub(crate) const DECAL_CLUSTER_MASK_WORD_COUNT: usize = LIGHT_CLUSTER_COUNT * DECAL_CLUSTER_MASK_WORDS;

/* Runtime vertex formats */

/// The octahedrally encoded runtime unit-vector element.
pub(crate) type RuntimeUnitVector = [u16; 2];
pub(crate) type RuntimeVertexNormal = RuntimeUnitVector;
pub(crate) const VERTEX_NORMAL_BUFFER_STRIDE: u32 = std::mem::size_of::<RuntimeVertexNormal>() as u32;
/// Half-float UVs preserve sampler wrapping coordinates outside `[0, 1]`.
pub(crate) type RuntimeVertexUv = [u16; 2];
pub(crate) const VERTEX_UV_BUFFER_STRIDE: u32 = std::mem::size_of::<RuntimeVertexUv>() as u32;
/// UNORM16 lightmap UVs: lightmap UVs never leave `[0, 1]`, and 16-bit fractions keep a texel's position within a
/// 4,096-texel lightmap where half floats would drift by half a texel.
pub(crate) type RuntimeVertexLightmapUv = [u16; 2];
pub(crate) const VERTEX_LIGHTMAP_UV_BUFFER_STRIDE: u32 = std::mem::size_of::<RuntimeVertexLightmapUv>() as u32;

/// The `ShaderMeshletData` struct is one meshlet as the visibility shaders read it: where its indices lie, and the
/// bounds task shaders cull it with.
///
/// Build one with [`Self::new`]. Its bounding sphere is stored relative to its level's sphere, so the level's
/// [`ShaderMeshLevel`] record must be at hand to decode it, as [`Self::sphere`] does.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct ShaderMeshletData {
	/// First entry in the vertex-index buffer. Prepared meshes count it from the start of their own stream until
	/// [`super::geometry::GeometryBuffers`] places them.
	pub(crate) primitive_offset: u32,
	/// First triangle in the primitive-index buffer, counted like `primitive_offset`. Multiply by three for the raw
	/// index.
	pub(crate) triangle_offset: u32,
	/// The vertex count in bits 0-7 and the triangle count in bits 8-15.
	pub(crate) counts: u32,
	/// The object-space normal cone: the axis as three SNORM8 components in bits 0-23 and the cutoff as SNORM8 in bits
	/// 24-31. A cutoff of 127 never culls.
	pub(crate) cone: u32,
	/// The bounding sphere as UNORM16 values within the level's sphere: center x and y in the first word, center z and
	/// radius in the second, each low half first.
	pub(crate) bounds: [u32; 2],
}

/// The flag of [`ShaderMeshletData::counts`] of a meshlet whose vertices are also stored in the meshlet vertex
/// stream, which the mesh stages then read in place of the indexed vertices. `scene_records.besl` spells it too.
pub(crate) const MESHLET_LOCAL_VERTICES: u32 = 1 << 16;

/// The `ShaderMeshletVertex` struct is one vertex of a meshlet stored in the meshlet's own order: its quantized
/// position, UV, and octahedral normal packed into 16 bytes (one 128-bit load) so both mesh stages and material
/// evaluation read a meshlet's vertices contiguously without chasing `vertex_indices` or separate attribute streams.
///
/// It lies at the same element of its stream as the vertex's index does in the vertex-index stream. Deformed
/// instances, rays, and skinning keep reading the indexed vertices.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShaderMeshletVertex {
	/// The position as UNORM16 components within the level's sphere: x and y in the first word, low half first, and z
	/// in the low half of the second. A component `c` decodes to `center + (c / 65535 * 2 - 1) * radius`.
	pub(crate) position: [u32; 2],
	/// The UV as the half-float pair the vertex UV stream stores.
	pub(crate) uv: [u8; 4],
	/// The octahedrally encoded unit normal as the UNORM16 pair the vertex normal stream stores.
	pub(crate) normal: [u16; 2],
}

impl ShaderMeshletVertex {
	/// Packs `position`, which lies within `level_sphere`, `uv`, and octahedral `normal`. The stored position is at
	/// most half a step, the sphere's radius over 65,535, from `position` on each axis.
	pub(crate) fn new(position: [f32; 3], [cx, cy, cz, radius]: [f32; 4], uv: [u8; 4], normal: [u16; 2]) -> Self {
		let [x, y, z] = [(position[0], cx), (position[1], cy), (position[2], cz)].map(|(component, center)| {
			if radius > 0.0 {
				(((component - center) / radius * 0.5 + 0.5).clamp(0.0, 1.0) * 65535.0).round() as u32
			} else {
				32768
			}
		});
		Self {
			position: [x | y << 16, z],
			uv,
			normal,
		}
	}
}

impl ShaderMeshletData {
	/// Returns the meshlet moved to where its mesh was placed: `vertex_indices` and `triangles` are the first entries of
	/// the mesh's ranges in the shared buffers, which the meshlet's offsets count from until then.
	pub(crate) fn placed(mut self, vertex_indices: u32, triangles: u32) -> Self {
		self.primitive_offset = self.primitive_offset.wrapping_add(vertex_indices);
		self.triangle_offset = self.triangle_offset.wrapping_add(triangles);
		self
	}

	/// Returns the meshlet marked as reading its own local vertex records instead of the mesh's shared vertices.
	pub(crate) fn with_local_vertices(mut self) -> Self {
		self.counts |= MESHLET_LOCAL_VERTICES;
		self
	}

	/// Packs a meshlet whose indices start at `primitive_offset` and `triangle_offset`.
	///
	/// `sphere` is the meshlet's object-space bounding sphere, and `level_sphere` the sphere of its level, which must
	/// contain it with the margin [`level_sphere`] leaves. The stored sphere contains `sphere` after rounding. A normal
	/// cone with a `cone_cutoff` of one or more never culls; the stored cutoff widens the cone by the axis's rounding,
	/// so culling stays conservative.
	pub(crate) fn new(
		primitive_offset: u32,
		triangle_offset: u32,
		[vertex_count, triangle_count]: [u8; 2],
		sphere: [f32; 4],
		level_sphere: [f32; 4],
		cone_axis: [f32; 3],
		cone_cutoff: f32,
	) -> Self {
		let [cx, cy, cz, radius] = sphere;
		let [lx, ly, lz, level_radius] = level_sphere;
		let center = [cx, cy, cz].map(|component| component as f64);
		let quantized = [(cx, lx), (cy, ly), (cz, lz)].map(|(component, level_center)| {
			if level_radius > 0.0 {
				let unit = ((component - level_center) as f64 / level_radius as f64 * 0.5 + 0.5).clamp(0.0, 1.0);
				(unit * 65535.0).round() as u32
			} else {
				// Every center of a level without extent is the level's center, which the midpoint decodes to.
				32768
			}
		});
		let decoded = Self::decode_center(quantized, level_sphere).map(|component| component as f64);
		// The radius grows by how far rounding moved the center, plus a margin for the shader's float arithmetic.
		let moved = (0..3).map(|axis| (decoded[axis] - center[axis]).powi(2)).sum::<f64>().sqrt();
		let margin = 1e-6 * (lx.abs().max(ly.abs()).max(lz.abs()) + level_radius) as f64;
		let needed = radius as f64 + moved + margin;
		let quantized_radius = if level_radius > 0.0 {
			(needed / level_radius as f64 * 65535.0).ceil().clamp(0.0, 65535.0) as u32
		} else {
			0
		};
		Self {
			primitive_offset,
			triangle_offset,
			counts: u32::from(vertex_count) | u32::from(triangle_count) << 8,
			cone: encode_cone(cone_axis, cone_cutoff),
			bounds: [quantized[0] | quantized[1] << 16, quantized[2] | quantized_radius << 16],
		}
	}

	pub(crate) fn vertex_count(&self) -> u32 {
		self.counts & 0xFF
	}

	pub(crate) fn triangle_count(&self) -> u32 {
		(self.counts >> 8) & 0xFF
	}

	/// Returns the object-space bounding sphere the record stores within `level_sphere`, decoded as task shaders
	/// decode it.
	#[cfg(test)]
	pub(crate) fn sphere(&self, level_sphere: [f32; 4]) -> [f32; 4] {
		let [first, second] = self.bounds;
		let [x, y, z] = Self::decode_center([first & 0xFFFF, first >> 16, second & 0xFFFF], level_sphere);
		[x, y, z, (second >> 16) as f32 / 65535.0 * level_sphere[3]]
	}

	fn decode_center(quantized: [u32; 3], [lx, ly, lz, level_radius]: [f32; 4]) -> [f32; 3] {
		let decode = |value: u32, center: f32| center + ((value as f32 / 65535.0) * 2.0 - 1.0) * level_radius;
		[decode(quantized[0], lx), decode(quantized[1], ly), decode(quantized[2], lz)]
	}
}

/// Packs a normal cone as SNORM8 axis components and cutoff, widening the cutoff by the rounding of each axis component
/// so a cone test never culls a meshlet the exact cone keeps. A cutoff of one or more never culls.
fn encode_cone(axis: [f32; 3], cutoff: f32) -> u32 {
	let snorm8 = |value: f32| (value.clamp(-1.0, 1.0) * 127.0).round() as i8;
	let quantized_axis = axis.map(snorm8);
	let error: f32 = (0..3)
		.map(|index| (quantized_axis[index] as f32 / 127.0 - axis[index]).abs())
		.sum();
	let quantized_cutoff = if cutoff >= 1.0 || !cutoff.is_finite() {
		127
	} else {
		((cutoff + error) * 127.0 + 1.0).clamp(-127.0, 127.0) as i8
	};
	u32::from_le_bytes([
		quantized_axis[0] as u8,
		quantized_axis[1] as u8,
		quantized_axis[2] as u8,
		quantized_cutoff as u8,
	])
}

/// Returns `enclosing`, a sphere around every meshlet sphere of a level, grown by the margin [`ShaderMeshletData::new`]
/// needs to round them conservatively within it.
///
/// The margin covers the distance rounding can move a center, at most √3 / 65,535 of the radius.
pub(crate) fn level_sphere(enclosing: [f32; 4]) -> [f32; 4] {
	let [x, y, z, radius] = enclosing;
	[x, y, z, radius * (1.0 + 4.0 / 65535.0)]
}

/// The `ShaderMeshLevel` struct is one resident detail level of a primitive, which every instance that draws it names.
///
/// [`super::geometry::GeometryBuffers`] writes one for each level it places, and [`super::geometry::lod::MeshLod::level`] names
/// it, so switching an instance's level rewrites one index of its [`shader_data::ShaderMesh`]. The records of
/// one primitive's resident levels form a chain from fine to coarse through [`Self::coarser`], which the task shader
/// follows to draw a shadow view at a coarser level than the camera's.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct ShaderMeshLevel {
	/// Object-space sphere around the level's meshlets, as xyz center and w radius, made with [`level_sphere`]. Task
	/// shaders cull whole instances with it and decode the level's meshlet spheres within it.
	pub(crate) bounding_sphere: [f32; 4],
	pub(crate) first_meshlet: u32,
	pub(crate) meshlet_count: u32,
	/// The level's first vertex in the vertex attribute buffers.
	pub(crate) vertex_base: u32,
	/// Object-space radius of the largest part of the level that casts a shadow as one object. It is the sphere's
	/// own radius, except for a level cluster mesh, whose sphere spans many copies: there it is the largest copy's, as
	/// its baked primitive records. Cascades that skip small casters measure it, so clustering copies doesn't draw
	/// shadows the copies alone would skip.
	pub(crate) caster_radius: f32,
	/// Estimated largest distance, in model-space units, between this level's surface and full detail, as
	/// [`super::geometry::lod::MeshLod::error`] holds it.
	pub(crate) error: f32,
	/// The record of the primitive's next coarser level, or [`NO_COARSER_LEVEL`] for its coarsest level, a cluster
	/// mesh, and geometry with one level. Every level coarser than a resident one is resident, so the record it names
	/// always names resident geometry.
	pub(crate) coarser: u32,
	/// Rounds the record up to the 16-byte alignment its sphere gives it in the shaders' buffer layout.
	pub(crate) padding: [u32; 2],
}

/// The [`ShaderMeshLevel::coarser`] of a level without a coarser one. `scene_records.besl` spells it too.
pub(crate) const NO_COARSER_LEVEL: u32 = u32::MAX;
const _: () = assert!(
	resource_management::resources::geometry::mesh::MAX_PRIMITIVE_LODS == 8,
	"Update `MAX_LEVEL_STEPS` and the three bits each view's level steps take in the task payload, in `scene_records.besl`, when the levels a primitive can hold change."
);

impl Default for ShaderMeshLevel {
	/// A level without geometry or error, and without a coarser level: a zeroed link would name record zero.
	fn default() -> Self {
		Self {
			coarser: NO_COARSER_LEVEL,
			..bytemuck::Zeroable::zeroed()
		}
	}
}

/// The [`set_layouts::SCENE`] `material_evaluations` entry of a material that no evaluation dispatch shades. The
/// material prepasses skip its pixels; the shaders spell it as `4294967295`, which fails their `< 1024` slot tests.
pub(crate) const NO_EVALUATION: u32 = u32::MAX;

/// `ShaderMeshletData` and `ShaderMeshLevel` must keep the packed layouts their buffers are read with.
///
/// The culling shaders index these buffers by stride and read each field at a fixed offset.
///
/// These are compile-time checks so a layout change fails the build at the definition rather than
/// later in a shader that silently reads the wrong bytes.
const _: () = assert!(std::mem::align_of::<ShaderMeshletData>() == 4);
const _: () = assert!(std::mem::size_of::<ShaderMeshletData>() == 24);
const _: () = assert!(std::mem::offset_of!(ShaderMeshletData, counts) == 8);
const _: () = assert!(std::mem::offset_of!(ShaderMeshletData, cone) == 12);
const _: () = assert!(std::mem::offset_of!(ShaderMeshletData, bounds) == 16);
const _: () = assert!(std::mem::size_of::<ShaderMeshLevel>() == 48);
const _: () = assert!(std::mem::offset_of!(ShaderMeshLevel, first_meshlet) == 16);
const _: () = assert!(std::mem::offset_of!(ShaderMeshLevel, vertex_base) == 24);
const _: () = assert!(std::mem::offset_of!(ShaderMeshLevel, error) == 32);
const _: () = assert!(std::mem::offset_of!(ShaderMeshLevel, coarser) == 36);

#[cfg(test)]
mod tests {
	use super::*;

	fn contains(outer: [f32; 4], inner: [f32; 4]) -> bool {
		let distance = (0..3).map(|axis| (outer[axis] - inner[axis]).powi(2)).sum::<f32>().sqrt();
		distance + inner[3] <= outer[3]
	}

	/// Verifies a stored meshlet sphere still contains the meshlet after rounding, wherever it lies in its level.
	#[test]
	fn stored_meshlet_spheres_contain_their_meshlets() {
		let spheres = [
			[0.3, -0.2, 0.1, 0.25],
			[9.9, 0.0, 0.0, 0.1],
			[-3.0, 4.0, 5.0, 1.0],
			[1234.5, -987.6, 42.0, 3.0],
			[0.0; 4],
		];
		for level in [[0.0, 0.0, 0.0, 10.0], [1000.0, -1000.0, 40.0, 500.0]] {
			let level = level_sphere(level);
			for sphere in spheres.into_iter().filter(|&sphere| contains(level, sphere)) {
				let stored = ShaderMeshletData::new(0, 0, [0; 2], sphere, level, [0.0, 0.0, 1.0], 2.0).sphere(level);
				assert!(contains(stored, sphere), "{stored:?} leaves out {sphere:?} in {level:?}");
				assert!(
					stored[3] <= sphere[3] + level[3] / 1000.0,
					"{stored:?} grew too much for {sphere:?}"
				);
			}
		}
		// A level without extent holds only meshlets at its center, which decode exactly.
		let point = [2.0, 3.0, 4.0, 0.0];
		assert_eq!(
			ShaderMeshletData::new(0, 0, [0; 2], point, point, [0.0, 0.0, 1.0], 2.0).sphere(point),
			point
		);
	}

	/// Verifies the stored cone culls no more than the exact cone: its cutoff, read back, is at least the exact cutoff
	/// plus the axis's rounding.
	#[test]
	fn stored_cones_are_never_narrower_than_their_meshlets_cones() {
		let decode = |cone: u32| cone.to_le_bytes().map(|byte| byte as i8 as f32 / 127.0);
		for (axis, cutoff) in [([0.0, 0.0, 1.0], 0.5), ([0.6, 0.0, 0.8], 0.9), ([0.577, -0.577, 0.577], -0.2)] {
			let [x, y, z, stored_cutoff] = decode(encode_cone(axis, cutoff));
			let error = (x - axis[0]).abs() + (y - axis[1]).abs() + (z - axis[2]).abs();
			assert!(
				stored_cutoff >= cutoff + error,
				"{stored_cutoff} is narrower than {cutoff} + {error}"
			);
		}
		// A cone that keeps every view stays that way.
		assert_eq!(decode(encode_cone([0.0, 0.0, 1.0], 1.0))[3], 1.0);
		assert_eq!(decode(encode_cone([0.0, 0.0, 1.0], 2.0))[3], 1.0);
	}
}
