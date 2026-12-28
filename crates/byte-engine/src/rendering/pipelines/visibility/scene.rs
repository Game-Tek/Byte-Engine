//! Scene-visible visibility state: resident scene mesh instances, lights, poses, and the per-frame buffers they feed.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::num::NonZeroU32;
use std::sync::Arc;

use ghi::submission::frame::Frame as _;
use resource_management::resources::geometry::streams::encode_octahedral_normal;
use smallvec::SmallVec;
use utils::hash::HashMap;
use utils::{StableVec, StableVecHandle};

use super::geometry::lod::ResidentLods;
use super::geometry::renderables::Renderables;
use super::geometry::residency::ResidencySlot;
use super::geometry::skinning::SkinningDispatch;
use super::layout::shader_data::{
	DecalData, DecalTable, IesProfileTexture, InstanceLightmap, LightData, LightingData, NEUTRAL_UNIT_VECTOR, NO_IES_PROFILE,
	ShaderFrame, ShaderMeshInstance, ShaderViewData,
};
use super::layout::{
	ActiveEvaluationMask, DIRECTIONAL_SHADOW_VIEW_OFFSET, MAX_ADDRESSABLE_INSTANCES, MAX_MESHLET_GROUPS, SHADOW_CASCADE_COUNT,
	VIEW_COUNT,
};
use super::loader::CoveragePipelines;
use super::manager::readiness::RenderableMaterials;
use super::shadows::shadow_selection::{LightShadow, sun_cascade_view};
use crate::core::handle::Handle;
use crate::rendering::Decal;
use crate::rendering::lighting::lights::Lights;
use crate::rendering::scene::renderable::mesh::MeshKey;
use crate::simulation::space::transform::Transform;
use crate::simulation::space::{Orientable as _, Positionable as _};

/// The `DrawnMeshInstance` struct identifies one mesh instance record a raster phase lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawnMeshInstance {
	pub mesh_instance_index: u32,
	/// The meshlets it drew when the instances were last rebuilt. The GPU counts what it draws each frame.
	pub meshlet_count: u32,
}

/// The `SceneMeshInstance` struct is one resident primitive of a renderable, ready to become a frame instance.
pub struct SceneMeshInstance {
	pub(crate) handle: Handle,
	/// The mesh the primitive belongs to, whose bottom-level acceleration structure rays hit it through.
	pub(crate) mesh: MeshKey,
	/// The primitive's index in its mesh.
	pub(crate) primitive: u32,
	/// Per-instance material readiness token checked during frame-local admission.
	pub(crate) materials: RenderableMaterials,
	/// The instance's record with its model and material. Each frame copies it and names the level picked for that
	/// frame.
	pub(crate) shader_mesh_instance: ShaderMeshInstance,
	/// Object-space sphere around the primitive at full detail, as xyz center and w radius, which detail level
	/// selection measures the instance's distance with.
	pub(crate) bounding_sphere: [f32; 4],
	/// Object-space AABB minimum and maximum enclosing the primitive's geometry, used for screen-space projections.
	pub(crate) bounds_min: [f32; 3],
	pub(crate) bounds_max: [f32; 3],
	/// The primitive's detail levels, with the ones it holds now marked resident.
	pub(crate) lods: ResidentLods,
	/// Where the primitive's wanted level is recorded each frame, when it has finer levels to load.
	pub(crate) residency: Option<ResidencySlot>,
	/// Where the primitive's light lies in the resident lightmap, or [`InstanceLightmap::NONE`].
	pub(crate) lightmap: InstanceLightmap,
	/// 1-based index into [`VisibilityScene::deform_states`] for skinned or displaced instances.
	pub(crate) deform: Option<NonZeroU32>,
	/// Whether this primitive has a skin binding (stored in its [`DeformState`]).
	pub(crate) has_skin: bool,
}

/// The `DeformState` struct holds skinning and deformed-vertex state for the minority of scene instances that are
/// skinned or displaced, keeping static [`SceneMeshInstance`] records compact.
pub(crate) struct DeformState {
	pub(crate) skinning: Option<RenderSkin>,
	/// The instance's own vertices, which skinning poses and displacement moves, once it's first drawn deformed.
	pub(crate) own_vertices: OwnVertices,
	/// Whether skinning or displacement wrote the instance's own vertices in the last frame that drew it, so they hold
	/// its previous positions.
	pub(crate) deformed_last_frame: bool,
}

/// The `DeformStates` struct owns the side table of [`DeformState`] entries referenced by [`SceneMeshInstance::deform`].
#[derive(Default)]
pub(crate) struct DeformStates {
	entries: Vec<Option<DeformState>>,
	free: Vec<u32>,
}

impl DeformStates {
	/// Inserts `state` into a recycled or fresh slot and returns its 1-based handle.
	pub(crate) fn insert(&mut self, state: DeformState) -> NonZeroU32 {
		if let Some(index) = self.free.pop() {
			self.entries[index as usize] = Some(state);
			NonZeroU32::new(index + 1).expect("deform state index + 1 is non-zero")
		} else {
			let index = self.entries.len() as u32;
			self.entries.push(Some(state));
			NonZeroU32::new(index + 1).expect("deform state index + 1 is non-zero")
		}
	}

	/// Returns the state at `handle`, if live.
	pub(crate) fn get(&self, handle: NonZeroU32) -> Option<&DeformState> {
		self.entries.get(handle.get() as usize - 1).and_then(Option::as_ref)
	}

	/// Returns mutable access to the state at `handle`, if live.
	pub(crate) fn get_mut(&mut self, handle: NonZeroU32) -> Option<&mut DeformState> {
		self.entries.get_mut(handle.get() as usize - 1).and_then(Option::as_mut)
	}

	/// Removes and returns the state at `handle`, recycling its slot for future deformed instances.
	pub(crate) fn remove(&mut self, handle: NonZeroU32) -> Option<DeformState> {
		let index = handle.get() - 1;
		let state = self.entries.get_mut(index as usize)?.take()?;
		self.free.push(index);
		Some(state)
	}
}

/// The `RenderSkin` struct keeps one primitive's immutable skin source and palette mapping beside its scene instance.
pub(crate) struct RenderSkin {
	/// The primitive's skin binding, as an index into the resident mesh's [`super::geometry::MeshData::skins`]. The
	/// instance's mesh stays resident while the instance is in the scene, so the index stays valid.
	pub(crate) skin: u32,
	pub(crate) source_vertex_offset: u32,
	pub(crate) vertex_count: u32,
	pub(crate) skeleton_node_count: u32,
	pub(crate) bounds_min: [f32; 3],
	pub(crate) bounds_extent: [f32; 3],
}

/// The `OwnVertices` enum follows a deformed instance's own range of the resident vertex streams: a skinned instance
/// that receives a pose, or one whose material displaces its vertices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OwnVertices {
	/// Not drawn deformed yet, so it holds no range.
	Unallocated,
	/// Holds `range` until the instance is removed. Its first `uvs` vertices hold the rest UVs copied beside the
	/// deformed positions and normals.
	Allocated { range: std::ops::Range<u32>, uvs: u32 },
	/// The vertex capacity couldn't hold its range when it was first deformed, so it draws in its rest pose.
	Unavailable,
}

/// The `MaterialEvaluation` struct is one material-evaluation dispatch of a visibility phase. It lets materials that
/// differ only in the textures they sample share one dispatch instead of one each.
///
/// Every ready material that compiled to `pipeline` belongs to it. Materials whose generated programs are the same,
/// such as most of a glTF scene's metallic-roughness materials, request equal pipelines, and the pipeline manager
/// gives equal requests one pipeline, so they share it automatically. The material prepasses bucket every pixel by
/// its material's slot in [`super::layout::MATERIAL_EVALUATIONS_BINDING`], and the dispatch reads each pixel's own
/// material record for its textures. Material evaluation records one dispatch per entry of
/// [`RenderInfo::opaque_evaluations`], and the transparent phase one forward draw per entry of
/// [`RenderInfo::transparent_evaluations`].
#[derive(Clone)]
pub(crate) struct MaterialEvaluation {
	/// The debug label: the first material's name, and how many more share the dispatch.
	pub(crate) name: Arc<str>,
	/// The evaluation slot, which indexes the pixel counts, offsets, and indirect dispatches.
	pub(crate) index: u32,
	pub(crate) pipeline: ghi::PipelineHandle,
	/// Optional 7-color-attachment compact deferred surface pipeline (omitting `surface_indirect`).
	pub(crate) compact_pipeline: Option<ghi::PipelineHandle>,
	/// Whether a material of the slot reads the opaque scene behind its surface, so a frame that draws it copies that
	/// scene first.
	pub(crate) reads_backdrop: bool,
	/// Whether a material of the slot sets `subsurface_radius`, which gates the subsurface pass and storage writes.
	pub(crate) scatters: bool,
	/// Whether a material of the slot is translucent (passes light from its far side), disabling sun back-face early-out.
	pub(crate) translucent: bool,
}

/// The `RenderInfo` struct groups frame-local visibility work by the phase that consumes it.
#[derive(Default)]
pub struct RenderInfo {
	pub(crate) opaque_instances: Vec<DrawnMeshInstance>,
	pub(crate) masked_instances: Vec<DrawnMeshInstance>,
	/// Opaque instances whose material shows both faces, drawn without back-face culling.
	pub(crate) double_sided_instances: Vec<DrawnMeshInstance>,
	/// Masked instances whose material shows both faces. They are kept apart from the opaque ones so only they pay for
	/// the alpha test, which also stops the GPU from discarding hidden surfaces early.
	pub(crate) double_sided_masked_instances: Vec<DrawnMeshInstance>,
	pub(crate) transparent_instances: Vec<DrawnMeshInstance>,
	/// Instances of impostor primitives, which the impostor layer draws with the impostor raster shaders.
	pub(crate) impostor_instances: Vec<DrawnMeshInstance>,
	/// How many slots of the instance table hold records: the scene's entity slots, up to the table's capacity.
	pub(crate) instance_slots: u32,
	pub(crate) skinning_dispatches: Vec<SkinningDispatch>,
	/// The chunks of this frame's displaced instances, which the displacement pass moves in one dispatch after
	/// skinning.
	pub(crate) displacement_chunks: u32,
	/// Copies of new deformed ranges' rest UVs, which neither skinning nor displacement writes. They're recorded before
	/// the skinning dispatches, and kept across frames until a frame records them.
	pub(crate) posed_uv_copies: Vec<ghi::BufferCopyDescriptor>,
	pub(crate) opaque_evaluations: Vec<MaterialEvaluation>,
	pub(crate) transparent_evaluations: Vec<MaterialEvaluation>,
	/// The evaluation slots of the opaque and masked instances admitted this frame.
	pub(crate) opaque_evaluation_mask: ActiveEvaluationMask,
	/// The evaluation slots of the blend instances admitted this frame.
	pub(crate) transparent_evaluation_mask: ActiveEvaluationMask,
	/// The masked raster pipelines, once the coverage shaders compiled. No masked instance is admitted before.
	pub(crate) coverage_pipelines: Option<CoveragePipelines<ghi::PipelineHandle>>,
	/// The displacement pipeline, once the displacement shader compiled. No displaced instance is admitted before.
	pub(crate) displacement_pipeline: Option<ghi::PipelineHandle>,
	/// The deferred lighting pipeline, once the lighting shader compiled. A deferred bake draws no frame before.
	pub(crate) lighting_pipeline: Option<ghi::PipelineHandle>,
	/// The 7-color-attachment compact deferred lighting pipeline (omitting `surface_indirect`).
	pub(crate) lighting_compact_pipeline: Option<ghi::PipelineHandle>,
	/// The layout of the set the lighting pipelines read the G-buffer through, once they compiled.
	pub(crate) gbuffer_layout: Option<crate::rendering::SetLayout>,
	/// The deferred local-lights pipeline, drawn before [`Self::lighting_pipeline`] when visible local lights exist.
	pub(crate) local_lighting_pipeline: Option<ghi::PipelineHandle>,
	/// The 7-color-attachment compact deferred local-lights pipeline (omitting `surface_indirect`).
	pub(crate) local_lighting_compact_pipeline: Option<ghi::PipelineHandle>,
	/// How many decals this frame's decal table holds. The decal-cluster pass runs only when it isn't zero.
	pub(crate) decal_count: u32,
}

impl RenderInfo {
	/// Clears frame-local instance work while retaining the allocations used by prior frames.
	pub(crate) fn clear_active_instances(&mut self) {
		self.opaque_instances.clear();
		self.masked_instances.clear();
		self.double_sided_instances.clear();
		self.double_sided_masked_instances.clear();
		self.transparent_instances.clear();
		self.impostor_instances.clear();
		self.opaque_evaluation_mask.fill(0);
		self.transparent_evaluation_mask.fill(0);
	}
}

/// The `InstanceCapacity` struct sizes the per-frame tables of the instances the visibility pipeline draws.
///
/// Every frame writes one record per drawn instance, and every frame in flight has its own copy, so size this for the
/// most instances an application shows at once rather than for the most it keeps loaded. Instances past
/// [`Self::instances`], and meshlet groups past [`Self::meshlet_groups`], are not drawn that frame. Set it with
/// the startup parameters under
/// [`super::INSTANCE_CAPACITY_PARAMETER_PREFIX`], such as `render.instances.capacity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstanceCapacity {
	/// Instances one frame draws, each one primitive of a renderable mesh.
	pub instances: u32,
	/// Work items for the task workgroups that cull meshlets, 32 to a workgroup. An instance takes one item per 32
	/// meshlets of the detail level it draws, or one per meshlet when the level has 8 or fewer, so a scene of small
	/// meshes needs up to 8 for each instance. At most `MAX_MESHLET_GROUPS`, which the visibility IDs can address.
	pub meshlet_groups: u32,
}

impl Default for InstanceCapacity {
	fn default() -> Self {
		Self {
			instances: 1024,
			// Room for every default instance to draw a level of 4,096 meshlets.
			meshlet_groups: 1024 * 128,
		}
	}
}

impl InstanceCapacity {
	/// Checks that every table can be allocated and that the mesh dispatch work items can address every instance.
	pub(crate) fn validate(&self) -> Result<(), String> {
		if self.instances == 0 || self.meshlet_groups == 0 {
			return Err(
				"Instance capacity was not set. The most likely cause is that the instance or meshlet group capacity is zero; each table needs at least one element.".to_owned(),
			);
		}
		if self.meshlet_groups > MAX_MESHLET_GROUPS {
			return Err(format!(
				"Instance capacity was not set. The most likely cause is that {} meshlet groups exceed the {MAX_MESHLET_GROUPS} the visibility IDs can address.",
				self.meshlet_groups
			));
		}
		if self.instances as usize > MAX_ADDRESSABLE_INSTANCES {
			return Err(format!(
				"Instance capacity was not set. The most likely cause is that {} instances exceed the {MAX_ADDRESSABLE_INSTANCES} the mesh dispatch work items can address.",
				self.instances
			));
		}
		Ok(())
	}
}

/// The `PrimitiveIndex` struct indexes live [`VisibilityScene::scene_mesh_instances`] handles by `(mesh, primitive)`
/// with O(1) insertion and swap-remove so LOD refreshes visit only affected entities.
#[derive(Default)]
pub(crate) struct PrimitiveIndex {
	slots: HashMap<(MeshKey, u32), Vec<StableVecHandle>>,
	positions: Vec<u32>,
}

impl PrimitiveIndex {
	fn insert(&mut self, key: (MeshKey, u32), handle: StableVecHandle) {
		let list = self.slots.entry(key).or_default();
		let pos = list.len() as u32;
		list.push(handle);
		let idx = handle.index();
		if idx >= self.positions.len() {
			self.positions.resize(idx + 1, 0);
		}
		self.positions[idx] = pos;
	}

	fn remove(&mut self, key: (MeshKey, u32), handle: StableVecHandle) {
		if let Some(list) = self.slots.get_mut(&key) {
			let pos = self.positions[handle.index()] as usize;
			list.swap_remove(pos);
			if let Some(&moved) = list.get(pos) {
				self.positions[moved.index()] = pos as u32;
			}
			if list.is_empty() {
				self.slots.remove(&key);
			}
		}
	}

	pub(crate) fn slots(&self, key: (MeshKey, u32)) -> &[StableVecHandle] {
		self.slots.get(&key).map_or(&[], Vec::as_slice)
	}
}

/// The `VisibilityScene` struct owns everything the renderer retains between frames for one visibility world.
pub struct VisibilityScene {
	pub(crate) scene_mesh_instances: StableVec<SceneMeshInstance>,
	/// Resident scene-instance handles indexed by `(mesh, primitive)` for O(instances) LOD refreshes.
	pub(crate) mesh_primitives: PrimitiveIndex,
	/// Side table of skinning and deformed-vertex state for skinned or displaced instances.
	pub(crate) deform_states: DeformStates,
	/// Retained global poses keyed by renderable handle.
	pub(crate) skinning_poses: HashMap<Handle, Vec<math::AffineMatrix>>,
	/// Each instance's lifecycle, owning its mesh wait or its resident primitive slots.
	pub(crate) renderables: Renderables,
	pub(crate) lights: StableVec<(Handle, Lights, Transform)>,
	/// Light slots grouped by light handle.
	pub(crate) light_handles: HashMap<Handle, SmallVec<[StableVecHandle; 1]>>,
	/// Every decal the world created and hasn't deleted, with its transform, oldest first: later decals apply over
	/// earlier ones.
	pub(crate) decals: Vec<SceneDecal>,
	/// The decal table the decal-cluster pass and the opaque evaluation shaders read, one copy per frame in flight.
	pub(crate) decal_table: ghi::BufferHandle<DecalTable>,
	/// The layout of [`Self::descriptor_set`], reflected from [`super::layout::set_layouts::SCENE`].
	pub(crate) layout: crate::rendering::SetLayout,
	/// The scene descriptor set every visibility pass binds.
	pub(crate) descriptor_set: ghi::DescriptorSetHandle,
	pub(crate) views_buffer: ghi::BufferHandle<[ShaderViewData; VIEW_COUNT]>,
	/// The frame record every pass shares, such as the time materials read.
	pub(crate) frame_buffer: ghi::BufferHandle<ShaderFrame>,
	/// One record per instance the frame draws, [`InstanceCapacity::instances`] long.
	pub(crate) mesh_instances_buffer: ghi::BufferHandle<[ShaderMeshInstance]>,
	pub(crate) lighting_data: ghi::BufferHandle<LightingData>,
	pub(crate) render_info: RenderInfo,
}

impl VisibilityScene {
	/// Returns the binder that writes the scene set's resources by name.
	pub(crate) fn binder(&self) -> crate::rendering::SetBinder<'_> {
		self.layout.binder(self.descriptor_set)
	}

	/// Registers a renderable primitive and records its scene-instance slot.
	pub(crate) fn add_render_entity(&mut self, scene_mesh_instance: SceneMeshInstance) {
		let renderable_handle = scene_mesh_instance.handle;
		let key = (scene_mesh_instance.mesh, scene_mesh_instance.primitive);
		let scene_handle = self.scene_mesh_instances.push(scene_mesh_instance);
		self.mesh_primitives.insert(key, scene_handle);
		self.renderables.add_primitive(renderable_handle, scene_handle);
	}

	/// Applies the latest transform update to every primitive, light, and decal owned by `handle`, and returns whether
	/// it moved any, so the scene must be drawn again. It calls `moved` with the slot of each primitive it moved, whose
	/// instance the frame then picks again. A light's move reaches the instances through the detail view instead, and
	/// an update that repeats the transform a primitive has moves nothing.
	pub(crate) fn update_transform(&mut self, handle: Handle, transform: &Transform, mut moved: impl FnMut(usize)) -> bool {
		let mut changed = false;
		let model: ghi::pod::Mat4x3f = transform.get_matrix().into();
		for &slot in self.renderables.primitives(handle) {
			if let Some(entity) = self.scene_mesh_instances.get_mut(slot)
				&& entity.shader_mesh_instance.place(model)
			{
				moved(slot.index());
				changed = true;
			}
		}
		let lights = self.light_handles.get(&handle).map_or(&[][..], |slots| slots.as_slice());
		update_instances(lights, &mut self.lights, |(_, _, light_transform)| {
			*light_transform = transform.clone();
		});
		changed |= !lights.is_empty();
		if !self.decals.is_empty()
			&& let Some(decal) = self.decals.iter_mut().find(|decal| decal.handle == handle)
		{
			decal.transform = transform.clone();
			changed = true;
		}
		changed
	}

	/// Registers a light and records its slot, or replaces the light of the same shape its handle already has, where
	/// it already shows: a light created again under its handle is an update of its settings.
	pub(crate) fn add_light(&mut self, handle: Handle, light: Lights) {
		let slots = self.light_handles.get(&handle).map_or(&[][..], |slots| slots.as_slice());
		for &slot in slots {
			if let Some((_, existing, _)) = self.lights.get_mut(slot)
				&& std::mem::discriminant(existing) == std::mem::discriminant(&light)
			{
				*existing = light;
				return;
			}
		}
		let slot = self.lights.push((handle, light, Transform::default()));
		self.light_handles.entry(handle).or_default().push(slot);
	}

	/// Registers a decal after every decal before it, or replaces the decal its handle already has, in its place: a
	/// decal created again under its handle is an update of its settings.
	pub(crate) fn add_decal(&mut self, handle: Handle, decal: Decal) {
		if let Some(existing) = self.decals.iter_mut().find(|existing| existing.handle == handle) {
			existing.decal = decal;
			existing.material = None;
			return;
		}
		self.decals.push(SceneDecal {
			handle,
			decal,
			transform: Transform::default(),
			material: None,
		});
	}

	/// Removes the decal registered for `handle`, if any, keeping the others in creation order.
	pub(crate) fn remove_decal(&mut self, handle: Handle) {
		self.decals.retain(|decal| decal.handle != handle);
	}

	/// Uploads the decals whose materials `material` resolves into this frame's decal table, oldest first, and returns
	/// how many it holds. `material` returns a decal's material word and arm key, as [`DecalData`] holds them, or
	/// `None` while the decal's material can't draw.
	pub(crate) fn write_decals(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		mut material: impl FnMut(&mut SceneDecal) -> Option<(u32, u32)>,
	) -> u32 {
		let table = frame.map(self.decal_table);
		table.write(self.decals.iter_mut().filter_map(|scene_decal| {
			let (material, arm) = material(scene_decal)?;
			Some(DecalData {
				decal_to_world: scene_decal.transform.get_matrix().into(),
				material,
				arm,
				_padding: [0; 2],
			})
		}));
		table.count
	}

	/// Retains one global transform per skeleton node for the renderable identified by `handle`, returning whether the
	/// pose changed.
	///
	/// A pose remains active until it is replaced or the renderable is removed.
	pub fn write_skinned_pose(&mut self, handle: Handle, global_matrices: &[math::AffineMatrix]) -> bool {
		let pose = self.skinning_poses.entry(handle).or_default();
		if pose.as_slice() == global_matrices {
			return false;
		}
		pose.clear();
		pose.extend_from_slice(global_matrices);
		true
	}

	/// Removes all scene state owned by the renderable identified by `handle`, handing each deformed instance's vertex
	/// range to `release`. A UV copy into the range that no frame recorded yet is dropped, so it can't overwrite the
	/// range's next owner. Returns `None` when `handle` is unknown, or `Some(materials)` with the renderable's
	/// material readiness token if it had resident primitives.
	pub(crate) fn remove_renderable(
		&mut self,
		handle: Handle,
		mut release: impl FnMut(std::ops::Range<u32>),
	) -> Option<Option<RenderableMaterials>> {
		let primitives = self.renderables.remove(handle)?;
		self.skinning_poses.remove(&handle);
		let mut materials = None;
		for render_entity_handle in primitives {
			if let Some(entity) = self.scene_mesh_instances.remove(render_entity_handle) {
				self.mesh_primitives.remove((entity.mesh, entity.primitive), render_entity_handle);
				materials.get_or_insert(entity.materials);
				if let Some(deform) = entity.deform.and_then(|id| self.deform_states.remove(id))
					&& let OwnVertices::Allocated { range, .. } = deform.own_vertices
				{
					// A finer level's UVs land past the range's start, so every copy into the range is dropped.
					let stride = super::layout::VERTEX_UV_BUFFER_STRIDE as usize;
					let uvs = range.start as usize * stride..range.end as usize * stride;
					self.render_info
						.posed_uv_copies
						.retain(|copy| !uvs.contains(&copy.destination_offset));
					release(range);
				}
			}
		}
		Some(materials)
	}

	/// Removes every light registered for `handle`.
	pub(crate) fn remove_light(&mut self, handle: Handle) {
		for slot in self.light_handles.remove(&handle).into_iter().flatten() {
			self.lights.remove(slot);
		}
	}

	/// Uploads the current scene lights and the frame's lighting scales to the GPU buffer used by material evaluation.
	///
	/// `exposure` is the camera's linear exposure and `environment_intensity` calibrates the environment map; see
	/// [`LightingData`]. `ies_profiles` holds each light's IES intensity scale and resident profile by light index.
	pub(crate) fn write_lighting(
		&self,
		frame: &mut ghi::implementation::Frame,
		shadow_for: impl Fn(usize) -> LightShadow,
		exposure: f32,
		environment_intensity: f32,
		ies_profiles: &[(f32, Option<IesProfileTexture>)],
	) {
		let lighting_data = frame.map(self.lighting_data);
		// Rewrite the header and every current light, so a recycled frame sequence cannot retain a stale count or
		// light. Entries past the count are never read, so they are left as they are. Shadows and IES profiles stay
		// keyed by scene light index; only the table reorders the lights, suns first.
		let directional_count = self
			.lights
			.iter()
			.take(super::layout::MAX_LIGHTS)
			.filter(|(_, light, _)| matches!(light, Lights::Direction(_)))
			.count();
		lighting_data.write(
			exposure,
			environment_intensity,
			directional_count,
			self.lights
				.iter()
				.enumerate()
				.map(|(index, (_, light, transform))| light_data(light, transform, shadow_for(index), ies_profiles[index].1)),
		);
	}
}

/// The exposed illuminance below which a local light stops lighting a cluster.
///
/// A white diffuse surface lit by this much reflects about `1 / (1024 π)` of display white, which stays near the
/// smallest step an 8-bit display shows. Lights keep their inverse-square falloff, so leaving a light out past its
/// reach does not visibly change the image.
pub(crate) const LIGHT_REACH_THRESHOLD_LUX: f32 = 1.0 / 1024.0;

/// Builds one GPU light record from a scene light, its retained transform, and its shadow assignment.
pub(crate) fn light_data(
	light: &Lights,
	transform: &Transform,
	shadow: LightShadow,
	ies_texture: Option<IesProfileTexture>,
) -> LightData {
	let (shadow_views, shadow_size_class, shadow_layer) = match shadow {
		LightShadow::None => ([0; 4], 0, 0),
		// Each sun's cascades are its four views; its slot picks its sun-visibility layer.
		LightShadow::Directional { slot } => {
			let first_view = sun_cascade_view(slot as usize) as u32;
			let views = std::array::from_fn::<u32, SHADOW_CASCADE_COUNT, _>(|cascade| first_view + cascade as u32);
			(views, 0, slot)
		}
		// The virtual shadow map's sun has no cascades: its first view marks it shadowed, and `virtual_shadow` tells
		// readers its shadow lies in pages.
		LightShadow::Virtual => ([DIRECTIONAL_SHADOW_VIEW_OFFSET as u32, 0, 0, 0], 0, 0),
		LightShadow::Cone {
			view_index,
			size_class,
			layer,
		} => ([view_index, 0, 0, 0], size_class, layer),
		LightShadow::Point {
			view_index,
			size_class,
			cube_index,
		} => ([view_index, 0, 0, 0], size_class, cube_index),
	};
	let position = transform.position().into_maths();
	let orientation = transform.orientation();
	let direction = math::direction_from_orientation(orientation).into_maths();
	let (emission, cone_cosines, light_type) = match light {
		Lights::Direction(light) => {
			return LightData {
				position: shader_vec3(direction),
				color: shader_vec3(light.illuminance),
				flags: LightData::pack_flags(LightData::DIRECTIONAL, 0, shadow == LightShadow::Virtual, light.blinds),
				shadow_views,
				shadow_layer,
				..LightData::default()
			};
		}
		Lights::Cone(light) => (light.emission(), light.cone_cosines(), LightData::CONE),
		Lights::Point(light) => (&light.emission, [0.0; 2], LightData::POINT),
	};
	let color = emission.color;
	let (color, ies_profile, ies_c0_tangent) = match (emission.ies_profile(), ies_texture) {
		(None, _) => (color, NO_IES_PROFILE, NEUTRAL_UNIT_VECTOR),
		// Dimmed fallback until the profile texture is resident.
		(Some(profile), None) => (color * profile.dimmer(), NO_IES_PROFILE, NEUTRAL_UNIT_VECTOR),
		(Some(_), Some(texture)) => {
			let tangent = orientation
				.rotate_vector(math::UnitVector::<math::WorldSpace>::x_axis().into_vector())
				.into_maths();
			(
				color * texture.intensity_scale_candela,
				texture.profile_index,
				encode_octahedral_normal([tangent.x, tangent.y, tangent.z]),
			)
		}
	};
	LightData {
		position: shader_vec3(position),
		color: shader_vec3(color),
		direction: shader_vec3(direction),
		cone_cosines,
		flags: LightData::pack_flags(light_type, shadow_size_class, false, emission.blinds),
		shadow_views,
		shadow_layer,
		ies_profile,
		ies_c0_tangent,
		reach: light_reach(color),
	}
}

/// Converts an engine vector to the vector layout shaders read.
fn shader_vec3(value: maths_rs::Vec3f) -> ghi::pod::Vec3f {
	ghi::pod::Vec3f::new(value.x, value.y, value.z)
}

/// Returns how far a local light with peak RGB intensity `color`, in candela, lights at an exposure of one.
///
/// The brightest channel sets the reach, so a saturated light keeps its full reach. A light with unusable
/// intensity gets no reach and lights nothing.
fn light_reach(color: maths_rs::Vec3f) -> f32 {
	let reach = (color.x.max(color.y).max(color.z) / LIGHT_REACH_THRESHOLD_LUX).sqrt();
	if reach.is_finite() { reach } else { 0.0 }
}

/// The `SceneDecal` struct is one decal the visibility scene keeps between frames.
pub(crate) struct SceneDecal {
	pub(crate) handle: Handle,
	pub(crate) decal: Decal,
	pub(crate) transform: Transform,
	/// The material table slot of the decal's material, once the material loaded. Slots never move, so it's found once.
	pub(crate) material: Option<u32>,
}

/// Applies one update to every live scene slot registered for one handle.
fn update_instances<T>(slots: &[StableVecHandle], instances: &mut StableVec<T>, mut update: impl FnMut(&mut T)) {
	for &slot in slots {
		if let Some(instance) = instances.get_mut(slot) {
			update(instance);
		}
	}
}

#[cfg(test)]
mod tests {
	use math::{Orientation, UnitVector, WorldSpace};
	use maths_rs::Vec3f;

	use super::*;
	use crate::rendering::lighting::lights::{DirectionalLight, LightColor, PhotometricIntensity, PointLight};

	/// Verifies the meshlet group capacity stops at the work items a visibility ID's key can name.
	#[test]
	fn meshlet_groups_stop_at_what_visibility_ids_address() {
		let capacity = |meshlet_groups| InstanceCapacity {
			meshlet_groups,
			..InstanceCapacity::default()
		};

		assert!(capacity(MAX_MESHLET_GROUPS).validate().is_ok());
		assert!(capacity(MAX_MESHLET_GROUPS + 1).validate().is_err());
		assert!(InstanceCapacity::default().validate().is_ok());
	}

	#[test]
	fn ies_light_data_rotates_the_c0_tangent_with_the_retained_transform() {
		let orientation = Orientation::try_from_axis_angle(
			UnitVector::<WorldSpace>::y_axis(),
			math::Radians::new(std::f32::consts::FRAC_PI_2),
		)
		.expect("finite IES orientation");
		let transform = Transform::from_rotation(orientation);
		let light = PointLight::new(
			LightColor::LinearSrgb([1.0, 1.0, 1.0]),
			PhotometricIntensity::Ies {
				profile: "lights/office.ies".into(),
				dimmer: 0.25,
			},
		)
		.expect("physical IES point light");
		let resident = light_data(
			&Lights::Point(light),
			&transform,
			LightShadow::None,
			Some(IesProfileTexture {
				profile_index: 37,
				intensity_scale_candela: 45.0,
			}),
		);
		let tangent = orientation.rotate_vector(UnitVector::<WorldSpace>::x_axis().into_vector());
		let encoded_tangent = encode_octahedral_normal([tangent.x(), tangent.y(), tangent.z()]);

		assert_eq!(resident.color, ghi::pod::Vec3f::splat(45.0));
		assert_eq!(resident.ies_profile, 37);
		assert_eq!(resident.ies_c0_tangent, encoded_tangent);
	}

	#[test]
	fn a_light_reaches_where_its_brightest_channel_falls_to_the_threshold() {
		let reach = light_reach(Vec3f::new(100.0, 400.0, 25.0));

		assert!((400.0 / (reach * reach) - LIGHT_REACH_THRESHOLD_LUX).abs() < 1.0e-9);
		assert_eq!(light_reach(Vec3f::new(0.0, 0.0, 0.0)), 0.0);
		assert_eq!(light_reach(Vec3f::new(f32::NAN, f32::NAN, f32::NAN)), 0.0);
	}

	#[test]
	fn light_data_uploads_directional_lux_and_local_candela_without_unit_tags() {
		let white = LightColor::LinearSrgb([1.0, 1.0, 1.0]);
		let directional = DirectionalLight::new(
			white,
			PhotometricIntensity::Illuminance {
				lux: 80_000.0,
				measurement_distance_m: 1.0,
			},
		)
		.expect("physical directional light");
		let point = PointLight::new(
			white,
			PhotometricIntensity::Illuminance {
				lux: 25.0,
				measurement_distance_m: 2.0,
			},
		)
		.expect("physical point light");
		let transform = Transform::default();
		let directional_data = light_data(
			&Lights::Direction(directional),
			&transform,
			LightShadow::Directional { slot: 1 },
			None,
		);
		let point_data = light_data(&Lights::Point(point), &transform, LightShadow::None, None);

		assert_eq!(directional_data.color, ghi::pod::Vec3f::splat(80_000.0));
		assert_eq!(directional_data.shadow_views, [5, 6, 7, 8]);
		assert_eq!(directional_data.shadow_layer, 1);
		assert_eq!(point_data.color, ghi::pod::Vec3f::splat(100.0));
		assert_eq!(directional_data.light_type(), LightData::DIRECTIONAL);
		assert_eq!(point_data.light_type(), LightData::POINT);
	}
}
