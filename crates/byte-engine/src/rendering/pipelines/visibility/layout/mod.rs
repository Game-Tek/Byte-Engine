//! Fixed limits and GPU record layouts shared by visibility shaders and CPU uploaders.
//! Must stay in sync with `assets/rendering/visibility/layouts` (see [`set_layouts`]); compile-time asserts guard drift.

pub(super) mod builders;
pub(crate) mod set_layouts;
pub(crate) mod shader_data;
/* Limits */

/// Max meshlets per primitive instance (12-bit relative task-shader index); see [`super::geometry::GeometryCapacity`].
pub(crate) const MAX_INSTANCE_MESHLETS: usize = resource_management::resources::geometry::mesh::MAX_LEVEL_MESHLETS;
/// Max resident LOD records addressable by an instance's 23-bit level field; see [`super::geometry::GeometryCapacity::levels`].
pub(crate) const MAX_ADDRESSABLE_LEVELS: usize = 1 << 23;
/// Max instances addressable above a 7-bit meshlet chunk in dispatch work items; see [`super::scene::InstanceCapacity`].
pub(crate) const MAX_ADDRESSABLE_INSTANCES: usize = 1 << 25;
/// Max visibility-ID work items (above shared bit, 5-bit lane, 7-bit triangle); matches `VISIBILITY_KEY_SHIFT` in `scene_records.besl`.
pub(crate) const MAX_MESHLET_GROUPS: u32 = 1 << (u32::BITS - VISIBILITY_KEY_SHIFT);
/// The bit an ID's work item key starts at. Match `VISIBILITY_KEY_SHIFT` in `visibility/layouts/scene_records.besl`.
pub(crate) const VISIBILITY_KEY_SHIFT: u32 = 13;
pub(crate) const MAX_MATERIALS: usize = 1024;
/// Per-slot active-material bitmask for a frame phase; see [`super::scene::MaterialEvaluation`].
pub(crate) type ActiveEvaluationMask = [u64; MAX_MATERIALS / u64::BITS as usize];
/// Per-material texture indirection slots mapping into the scene-wide bindless texture pool.
pub(crate) const MAX_MATERIAL_TEXTURES: usize = 16;
/// Max distinct vector fields per material graph; matches `Material::fields` in `layouts/scene.besl`.
pub(crate) const MAX_MATERIAL_FIELDS: usize = 2;
pub(crate) const MAX_BINDLESS_TEXTURES: usize = 1024;
/// The distinct IES profiles the scene's lights can have resident at once. Lights that share a profile share its slot.
pub(crate) const MAX_IES_PROFILES: usize = 64;
/// Max resident lightmap pages (5-bit instance lightmap field); matches `lightmaps` count in `layouts/scene.besl`.
pub(crate) const MAX_LIGHTMAPS: usize = 31;
/// Max pages per lightmap (half of resident pages so a replacement loads while the old one still renders).
pub(crate) const MAX_LIGHTMAP_PAGES: usize = MAX_LIGHTMAPS / 2;
/// Material parameter buffer capacity for dynamic material/instance parameters; see [`super::materials::material_parameters`].
pub(crate) const MAX_MATERIAL_PARAMETERS: usize = 16384;
/// The size of the scene light table. Light bucketing keeps per-pixel cost proportional to the lights near each pixel.
pub(crate) const MAX_LIGHTS: usize = 1024;
/// The size of the scene decal table. Decal bucketing keeps per-pixel cost proportional to the decals near each pixel.
pub(crate) const MAX_DECALS: usize = 256;
pub(crate) const MAX_PIXEL_MAPPING_ENTRIES: usize = 3840 * 2160;

/// Specialization constant ID selecting material list kind (`tile_threshold`) at compile time; see [`VisibilityFeatures::tile_threshold`](super::VisibilityFeatures::tile_threshold).
pub(crate) const TILE_THRESHOLD_SPECIALIZATION_ID: u32 = 1;
/// First specialization constant ID for `variable_index` (4 IDs per variable after [`TILE_THRESHOLD_SPECIALIZATION_ID`] for `vec4f`).
pub(crate) const fn material_variable_specialization_id(variable_index: u32) -> u32 {
	TILE_THRESHOLD_SPECIALIZATION_ID + 1 + variable_index * 4
}

/// Vertices and triangles one meshlet can hold.
pub(crate) const VERTEX_COUNT: u32 = 64;
pub(crate) const TRIANGLE_COUNT: u32 = 126;
/// Meshlets culled by one task workgroup.
pub(crate) const MESHLET_CULLING_TASK_GROUP_SIZE: u32 = 32;
/// Max views culled per task workgroup (e.g. 6 point cube faces); hardcoded in `meshlet-task.besl` payloads.
pub(crate) const MAX_TASK_VIEWS: usize = 6;

/* Shadow views */

pub(crate) const SHADOW_CASCADE_COUNT: usize = 4;
/// Texels per side of each directional cascade unless the application sets `render.directional-shadows.resolution`.
pub(crate) const DEFAULT_SHADOW_MAP_RESOLUTION: u32 = 2048;
/// Hard view-slot caps per shadow kind; [`super::shadows::shadow_selection::ShadowBudget`] allocates within them.
pub(crate) const MAX_DIRECTIONAL_SHADOW_COUNT: usize = 4;
pub(crate) const MAX_CONE_SHADOW_COUNT: usize = 16;
pub(crate) const MAX_POINT_SHADOW_COUNT: usize = 16;
/// Default shared shadow-map budget in MiB (`render.shadow-maps.budget-mb`); one sun's cascades take 32 MiB.
pub(crate) const DEFAULT_SHADOW_MAP_BUDGET_MIB: u32 = 128;
/// Power-of-two local shadow size classes (128..=2048 px), one image per class; see [`super::shadows::shadow_selection::size_class_for_span`].
pub(crate) const LOCAL_SHADOW_SIZE_CLASS_COUNT: usize = 5;
pub(crate) const MIN_LOCAL_SHADOW_MAP_RESOLUTION: u32 = 128;

/// Returns the texels per side of the cone maps and point cube faces of size class `size_class`.
pub(crate) const fn local_shadow_map_resolution(size_class: usize) -> u32 {
	MIN_LOCAL_SHADOW_MAP_RESOLUTION << size_class
}
/// 16-bit depth halves shadow memory while staying sub-texel precise on orthographic cascades.
pub(crate) const CONE_SHADOW_MAP_FORMAT: ghi::Formats = ghi::Formats::Depth16;
pub(crate) const POINT_SHADOW_MAP_FORMAT: ghi::Formats = ghi::Formats::Depth16;
pub(crate) const DIRECTIONAL_SHADOW_MAP_FORMAT: ghi::Formats = ghi::Formats::Depth16;
/// `views` buffer layout: view 0 (frame-wide primary camera), directional cascades (`1 + 4s..`), cone layers, point faces, then per-sink cameras at [`CAMERA_VIEW_OFFSET`] and [`MARKED_VIEW_OFFSET`].
/// Directional view `v` renders into cascade layer `v - 1`.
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
/// The first sink camera's view without jitter, which marked instances draw through; sinks take them in the order of
/// [`CAMERA_VIEW_OFFSET`]'s.
pub(crate) const MARKED_VIEW_OFFSET: usize = CAMERA_VIEW_OFFSET + MAX_SINK_CAMERAS;
/// The shaders declare the `views` buffer, and the task stage's per-view meshlet counts, with this many entries.
pub(crate) const VIEW_COUNT: usize = MARKED_VIEW_OFFSET + MAX_SINK_CAMERAS;
/// The camera and every sun's cascades, the views the directional shadow passes declare.
pub(crate) const DIRECTIONAL_VIEW_COUNT: usize = CONE_SHADOW_VIEW_OFFSET;
const _: () = assert!(
	VIEW_COUNT == 161 && DIRECTIONAL_VIEW_COUNT == 17 && MAX_TASK_VIEWS == 6 && SHADOW_CASCADE_COUNT <= MAX_TASK_VIEWS,
	"Update the `View[161]` declarations in `layouts/scene.besl` and `layouts/shadow_work_build.besl`, the `atomicu32[161]` one in `layouts/occlusion.besl`, the `View[17]` declarations in the directional shadow shaders, and the task payload, when shadow view limits change."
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
/// UNORM16 lightmap UVs stay in `[0, 1]` with sub-texel precision on 4,096px atlases where `f16` drifts.
pub(crate) type RuntimeVertexLightmapUv = [u16; 2];
pub(crate) const VERTEX_LIGHTMAP_UV_BUFFER_STRIDE: u32 = std::mem::size_of::<RuntimeVertexLightmapUv>() as u32;

/// 16-byte GPU meshlet record (single 128-bit load) with offsets and quantized bounds relative to its [`ShaderPrimitiveLod`].
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct ShaderMeshletData {
	/// Bits 0..18: relative vertex offset, 18..25: vertex count, 25: [`MESHLET_LOCAL_VERTICES`], 26..32: radius low 6 bits.
	pub(crate) vertex_info: u32,
	/// Bits 0..19: relative triangle offset, 19..26: triangle count, 26..32: radius high 6 bits.
	pub(crate) triangle_info: u32,
	/// Object-space normal cone: SNORM8 axis (bits 0..24) and cutoff (bits 24..32; 127 never culls).
	pub(crate) cone: u32,
	/// The bounding sphere center within the level's AABB: x (11 bits, 0-10), y (11 bits, 11-21), z (10 bits, 22-31).
	pub(crate) bounds: u32,
}

/// Flag in [`ShaderMeshletData::vertex_info`] enabling contiguous `meshlet_vertices` reads (matches `scene_records.besl`).
pub(crate) const MESHLET_LOCAL_VERTICES: u32 = 1 << 25;

/// 12-byte meshlet-local vertex (14-bit AABB pos, 11-bit oct normal, f16 UV) for contiguous reads without index indirection; deformed/ray paths still use indexed streams.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShaderMeshletVertex {
	/// Packs 14/14/14-bit AABB position and 11/11-bit oct normal (`[0]`: x0..14|y14..28|z_lo28..32; `[1]`: z_hi0..10|nx10..21|ny21..32).
	pub(crate) packed: [u32; 2],
	/// The UV as the half-float pair the vertex UV stream stores.
	pub(crate) uv: [u8; 4],
}

impl ShaderMeshletVertex {
	/// Packs `position`, which lies within `[aabb_min, aabb_min + aabb_extent]`, `uv`, and UNORM16 octahedral `normal`.
	pub(crate) fn new(position: [f32; 3], aabb_min: [f32; 3], aabb_extent: [f32; 3], uv: [u8; 4], normal: [u16; 2]) -> Self {
		let [x, y, z] = [0, 1, 2].map(|axis| {
			if aabb_extent[axis] > 0.0 {
				(((position[axis] - aabb_min[axis]) / aabb_extent[axis]).clamp(0.0, 1.0) * 16383.0).round() as u32
			} else {
				0
			}
		});
		let nx = (u32::from(normal[0]) * 2047 + 32767) / 65535;
		let ny = (u32::from(normal[1]) * 2047 + 32767) / 65535;
		Self {
			packed: [x | (y << 14) | ((z & 0xF) << 28), (z >> 4) | (nx << 10) | (ny << 21)],
			uv,
		}
	}
}

impl ShaderMeshletData {
	/// Returns the meshlet marked as reading its own local vertex records instead of the mesh's shared vertices.
	pub(crate) fn with_local_vertices(mut self) -> Self {
		self.vertex_info |= MESHLET_LOCAL_VERTICES;
		self
	}

	/// Packs a meshlet relative to its level's AABB/radius (`level_sphere_radius`), inflating radius and cone cutoff conservatively for quantization error.
	pub(crate) fn new(
		vertex_index_offset: u32,
		triangle_offset: u32,
		[vertex_count, triangle_count]: [u8; 2],
		sphere: [f32; 4],
		aabb_min: [f32; 3],
		aabb_extent: [f32; 3],
		level_radius: f32,
		cone_axis: [f32; 3],
		cone_cutoff: f32,
	) -> Self {
		debug_assert!(
			vertex_index_offset < (1 << 18),
			"relative vertex_index_offset {vertex_index_offset} exceeds 18 bits"
		);
		debug_assert!(
			triangle_offset < (1 << 19),
			"relative triangle_offset {triangle_offset} exceeds 19 bits"
		);
		debug_assert!(vertex_count <= 64 && triangle_count <= 126);
		let [cx, cy, cz, radius] = sphere;
		let center = [cx, cy, cz].map(|component| component as f64);
		let quantize = |component: f32, min: f32, extent: f32, max_code: f64| -> u32 {
			if extent > 0.0 {
				let unit = ((component as f64 - min as f64) / extent as f64).clamp(0.0, 1.0);
				(unit * max_code).round() as u32
			} else {
				0
			}
		};
		let qx = quantize(cx, aabb_min[0], aabb_extent[0], 2047.0);
		let qy = quantize(cy, aabb_min[1], aabb_extent[1], 2047.0);
		let qz = quantize(cz, aabb_min[2], aabb_extent[2], 1023.0);
		let decoded = Self::decode_center([qx, qy, qz], aabb_min, aabb_extent).map(|component| component as f64);
		// The radius grows by how far rounding moved the center, plus a margin for the shader's float arithmetic.
		let moved = (0..3).map(|axis| (decoded[axis] - center[axis]).powi(2)).sum::<f64>().sqrt();
		let max_coord = aabb_min[0].abs().max(aabb_min[1].abs()).max(aabb_min[2].abs());
		let margin = 1e-6 * (max_coord + level_radius) as f64;
		let needed = radius as f64 + moved + margin;
		let quantized_radius = if level_radius > 0.0 {
			(needed / level_radius as f64 * 4095.0).ceil().clamp(0.0, 4095.0) as u32
		} else {
			0
		};
		Self {
			vertex_info: (vertex_index_offset & 0x3_FFFF) | (u32::from(vertex_count) << 18) | ((quantized_radius & 0x3F) << 26),
			triangle_info: (triangle_offset & 0x7_FFFF) | (u32::from(triangle_count) << 19) | ((quantized_radius >> 6) << 26),
			cone: encode_cone(cone_axis, cone_cutoff),
			bounds: qx | (qy << 11) | (qz << 22),
		}
	}

	pub(crate) fn vertex_index_offset(&self) -> u32 {
		self.vertex_info & 0x3_FFFF
	}

	pub(crate) fn vertex_count(&self) -> u32 {
		(self.vertex_info >> 18) & 0x7F
	}

	pub(crate) fn triangle_count(&self) -> u32 {
		(self.triangle_info >> 19) & 0x7F
	}

	/// Decodes the stored object-space bounding sphere exactly as task shaders do.
	#[cfg(test)]
	pub(crate) fn sphere(&self, aabb_min: [f32; 3], aabb_extent: [f32; 3], level_radius: f32) -> [f32; 4] {
		let [x, y, z] = Self::decode_center(
			[self.bounds & 2047, (self.bounds >> 11) & 2047, self.bounds >> 22],
			aabb_min,
			aabb_extent,
		);
		let r_bits = (self.vertex_info >> 26) | ((self.triangle_info >> 26) << 6);
		[x, y, z, r_bits as f32 / 4095.0 * level_radius]
	}

	fn decode_center(quantized: [u32; 3], aabb_min: [f32; 3], aabb_extent: [f32; 3]) -> [f32; 3] {
		[
			aabb_min[0] + (quantized[0] as f32 / 2047.0) * aabb_extent[0],
			aabb_min[1] + (quantized[1] as f32 / 2047.0) * aabb_extent[1],
			aabb_min[2] + (quantized[2] as f32 / 1023.0) * aabb_extent[2],
		]
	}
}

/// Packs SNORM8 normal cone, widening cutoff by axis quantization error so culling stays conservative (`>= 1` never culls).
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

/// Inflates level sphere radius to cover 11/11/10-bit center quantization margin in [`ShaderMeshletData::new`].
pub(crate) fn level_sphere_radius(radius: f32) -> f32 {
	radius * (1.0 + 4.0 / 1023.0)
}

/// Resident primitive LOD record referenced by [`shader_data::ShaderMeshInstance`]; chains fine-to-coarse via [`Self::coarser`] for shadow-view LOD selection.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct ShaderPrimitiveLod {
	/// Object-space AABB min (xyz) and grown enclosing sphere radius (w); center is `min + extent * 0.5`.
	pub(crate) bounds_min_radius: [f32; 4],
	/// Object-space AABB extent (xyz) and caster radius (w: largest copy radius for clusters, else sphere radius).
	pub(crate) bounds_extent_caster: [f32; 4],
	pub(crate) first_meshlet: u32,
	pub(crate) meshlet_count: u32,
	/// First entry of this level's meshlets in `vertex_indices` and `meshlet_vertices`.
	pub(crate) first_vertex_index: u32,
	/// First triangle of this level's meshlets in `meshlet_triangles`.
	pub(crate) first_triangle: u32,
	/// The level's first vertex in the vertex attribute buffers.
	pub(crate) vertex_base: u32,
	/// Max model-space surface error relative to full detail (matches [`super::geometry::lod::ResidentLod::error`]).
	pub(crate) error: f32,
	/// Next coarser resident level record, or [`NO_COARSER_LEVEL`] at the coarsest/single level.
	pub(crate) coarser: u32,
	/// `1` when the mesh lacks vertex normals (shades by triangle plane while keeping smoothed normals for displacement).
	pub(crate) face_normals: u32,
}

impl ShaderPrimitiveLod {
	/// Returns the level's AABB minimum.
	pub(crate) fn aabb_min(&self) -> [f32; 3] {
		[
			self.bounds_min_radius[0],
			self.bounds_min_radius[1],
			self.bounds_min_radius[2],
		]
	}

	/// Returns the level's AABB extent.
	pub(crate) fn aabb_extent(&self) -> [f32; 3] {
		[
			self.bounds_extent_caster[0],
			self.bounds_extent_caster[1],
			self.bounds_extent_caster[2],
		]
	}

	/// Returns the level's enclosing bounding sphere as `[cx, cy, cz, radius]`.
	pub(crate) fn bounding_sphere(&self) -> [f32; 4] {
		[
			self.bounds_min_radius[0] + self.bounds_extent_caster[0] * 0.5,
			self.bounds_min_radius[1] + self.bounds_extent_caster[1] * 0.5,
			self.bounds_min_radius[2] + self.bounds_extent_caster[2] * 0.5,
			self.bounds_min_radius[3],
		]
	}
}

/// The [`ShaderPrimitiveLod::coarser`] of a level without a coarser one. `scene_records.besl` spells it too.
pub(crate) const NO_COARSER_LEVEL: u32 = u32::MAX;
const _: () = assert!(
	resource_management::resources::geometry::mesh::MAX_PRIMITIVE_LODS == 8,
	"Update `MAX_LEVEL_STEPS` and the three bits each view's level steps take in the task stage's packed word, in `scene_records.besl`, when the levels a primitive can hold change."
);

impl Default for ShaderPrimitiveLod {
	/// A level without geometry or error, and without a coarser level: a zeroed link would name record zero.
	fn default() -> Self {
		Self {
			coarser: NO_COARSER_LEVEL,
			..bytemuck::Zeroable::zeroed()
		}
	}
}

/// Sentinel `material_evaluations` entry (`u32::MAX`) skipped by material prepasses (`< 1024` check).
pub(crate) const NO_EVALUATION: u32 = u32::MAX;

/// Compile-time layout guards pinning GPU strides and field offsets for culling shaders.
const _: () = assert!(std::mem::align_of::<ShaderMeshletData>() == 4);
const _: () = assert!(std::mem::size_of::<ShaderMeshletData>() == 16);
const _: () = assert!(std::mem::offset_of!(ShaderMeshletData, triangle_info) == 4);
const _: () = assert!(std::mem::offset_of!(ShaderMeshletData, cone) == 8);
const _: () = assert!(std::mem::offset_of!(ShaderMeshletData, bounds) == 12);
const _: () = assert!(std::mem::size_of::<ShaderMeshletVertex>() == 12);
const _: () = assert!(std::mem::offset_of!(ShaderMeshletVertex, uv) == 8);
const _: () = assert!(std::mem::size_of::<ShaderPrimitiveLod>() == 64);
const _: () = assert!(std::mem::offset_of!(ShaderPrimitiveLod, bounds_extent_caster) == 16);
const _: () = assert!(std::mem::offset_of!(ShaderPrimitiveLod, first_meshlet) == 32);
const _: () = assert!(std::mem::offset_of!(ShaderPrimitiveLod, first_vertex_index) == 40);
const _: () = assert!(std::mem::offset_of!(ShaderPrimitiveLod, first_triangle) == 44);
const _: () = assert!(std::mem::offset_of!(ShaderPrimitiveLod, vertex_base) == 48);
const _: () = assert!(std::mem::offset_of!(ShaderPrimitiveLod, error) == 52);
const _: () = assert!(std::mem::offset_of!(ShaderPrimitiveLod, coarser) == 56);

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
			let radius = level_sphere_radius(level[3]);
			let aabb_min = [level[0] - level[3], level[1] - level[3], level[2] - level[3]];
			let aabb_extent = [level[3] * 2.0; 3];
			let level_sphere = [level[0], level[1], level[2], radius];
			for sphere in spheres.into_iter().filter(|&sphere| contains(level_sphere, sphere)) {
				let stored = ShaderMeshletData::new(0, 0, [0; 2], sphere, aabb_min, aabb_extent, radius, [0.0, 0.0, 1.0], 2.0)
					.sphere(aabb_min, aabb_extent, radius);
				assert!(
					contains(stored, sphere),
					"{stored:?} leaves out {sphere:?} in {level_sphere:?}"
				);
				assert!(
					stored[3] <= sphere[3] + radius / 500.0,
					"{stored:?} grew too much for {sphere:?}"
				);
			}
		}
		// A level without extent holds only meshlets at its center, which decode exactly.
		let point = [2.0, 3.0, 4.0, 0.0];
		assert_eq!(
			ShaderMeshletData::new(0, 0, [0; 2], point, [2.0, 3.0, 4.0], [0.0; 3], 0.0, [0.0, 0.0, 1.0], 2.0).sphere(
				[2.0, 3.0, 4.0],
				[0.0; 3],
				0.0
			),
			point
		);
	}

	/// Verifies stored cone cutoff is never narrower than exact cutoff plus axis quantization error.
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
