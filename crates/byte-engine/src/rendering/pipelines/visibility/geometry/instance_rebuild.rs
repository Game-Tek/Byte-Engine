//! Turns the scene's scene mesh instances into the frame's instance records on several alley lanes.
//!
//! An instance's index is its entity's slot in [`super::super::scene::VisibilityScene::scene_mesh_instances`], so every lane
//! writes the records of its own range of slots, in one pass, without knowing what the other lanes admit. Virtual
//! shadow invalidation also reads unlisted slots, so a rebuild marks those hidden. Each lane lists its instances per
//! raster phase in slot order, and the lists join in lane order, so the output is the same for every lane count. Work
//! that changes shared state, a deformed instance's vertices and its skinning palette or displacement dispatch, or a
//! parameter block that must be written, can't run on a lane: the lane writes the rest of the record and lists the
//! instance in [`LaneScratch::deferred`] for the caller to finish in order.
//!
//! A rebuild reads the scene's entities, their loaded resources and materials, and the detail view. The visibility
//! manager rebuilds only on a frame after one of those changed, once for each frame sequence's copy of the instance
//! table, and otherwise draws the instances it has. The deferred instances it lists go to the manager, which deforms the
//! skinned and displaced ones every frame without a rebuild.

use std::ops::Range;

use resource_management::types::AlphaMode;
use smallvec::SmallVec;
use utils::{StableVec, hash::HashSet};

use super::super::layout::shader_data::{MESH_INSTANCE_FLAG_DOUBLE_SIDED, MESH_INSTANCE_FLAG_HIDDEN, ShaderMeshInstance};
use super::super::layout::{ActiveEvaluationMask, MAX_MATERIALS};
use super::super::loader::MaterialDisplacement;
use super::super::materials::material_parameters::MaterialParameters;
use super::super::scene::{DrawnMeshInstance, SceneMeshInstance};
use super::acceleration_structures::TracedPrimitive;
use super::lod::{Held, LodViews, WorldSphere};
use super::residency::{MeshResidencies, ResidencySlot};
use crate::core::execution::alley::Alley;
use crate::core::handle::Handle;

/// The raster phases instances are listed by: opaque, masked, double-sided, double-sided masked, transparent, and
/// impostor.
pub(in super::super) const PHASES: usize = 6;
/// The phase of blended instances, whose evaluation slots go to the transparent mask.
pub(in super::super) const TRANSPARENT_PHASE: usize = 4;
/// The phase of impostor instances, the impostor layer, which draws with the impostor raster shaders.
pub(in super::super) const IMPOSTOR_PHASE: usize = 5;

/// The scene mesh instances one lane takes.
///
/// On an Apple M4 one lane rebuilds about 25 instances a microsecond and a dispatch costs about a microsecond, so a
/// lane pays for itself well below this; the margin keeps lanes off small scenes, where the caller is already fast.
/// The rebuild reads each entity whole, so past a few lanes it waits on memory rather than on the cores.
const ENTITIES_PER_LANE: usize = 8192;

const EMPTY_MASK: ActiveEvaluationMask = [0; MAX_MATERIALS / u64::BITS as usize];

/// Returns the raster phase of an instance drawn with `alpha_mode`, showing both faces when `double_sided`, or the
/// impostor layer for an `impostor` material's.
///
/// Double-sided blend instances stay in the transparent phase, which still culls back faces.
pub(in super::super) fn instance_phase(alpha_mode: &AlphaMode, double_sided: bool, impostor: bool) -> usize {
	if impostor {
		return IMPOSTOR_PHASE;
	}
	match alpha_mode {
		AlphaMode::Opaque if double_sided => 2,
		AlphaMode::Opaque => 0,
		AlphaMode::Mask(_) if double_sided => 3,
		AlphaMode::Mask(_) => 1,
		AlphaMode::Blend => TRANSPARENT_PHASE,
	}
}

/// Returns whether rays hit the instances of raster phase `phase`: the opaque ones. Rays pass through masked and
/// blended materials, whose primitives no bottom-level acceleration structure holds.
pub(in super::super) fn rays_hit_phase(phase: usize) -> bool {
	matches!(phase, 0 | 2)
}

/// Returns how many lanes rebuild `entities` scene mesh instances, at most `max_lanes`.
pub(in super::super) fn rebuild_lanes(entities: usize, max_lanes: usize) -> usize {
	(entities / ENTITIES_PER_LANE).clamp(1, max_lanes.max(1))
}

/// The `Admission` struct is what the frame knows about an entity it draws: its phase and evaluation slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in super::super) struct Admission {
	pub(in super::super) phase: usize,
	pub(in super::super) evaluation: u32,
	pub(in super::super) double_sided: bool,
	/// How the material moves the instance's vertices, when it displaces them.
	pub(in super::super) displacement: Option<MaterialDisplacement>,
}

/// The `InstanceSources` struct holds what every lane reads while it rebuilds instances.
///
/// `admit` decides whether an entity enters the frame and how, so this module doesn't see the manager's material
/// tables. Build one per frame and hand it to [`rebuild_instances`].
pub(in super::super) struct InstanceSources<'a, A> {
	pub(in super::super) entities: &'a StableVec<SceneMeshInstance>,
	pub(in super::super) admit: A,
	/// The frame's cameras. Without one, every instance draws its finest level.
	pub(in super::super) lod_views: &'a LodViews,
	pub(in super::super) residencies: &'a MeshResidencies,
	pub(in super::super) parameters: &'a MaterialParameters,
	pub(in super::super) traces_rays: bool,
	pub(in super::super) virtual_shadows: bool,
}

/// The `Deferred` struct names an instance a lane couldn't finish, by its entity slot, which is also its index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in super::super) struct Deferred {
	pub(in super::super) slot: u32,
	/// The first vertex of the level the instance draws, which a newly deformed instance copies its UVs from and
	/// displacement reads its rest vertices from.
	pub(in super::super) vertex_base: u32,
	/// How many vertices the level the instance draws has.
	pub(in super::super) vertex_count: u32,
	/// How the material moves the instance's vertices, when it displaces them.
	pub(in super::super) displacement: Option<MaterialDisplacement>,
}

/// The `Kept` struct is what a rebuild remembers of one entity slot, so a later frame can follow the camera without
/// rebuilding: the entity's pick and how long it holds, and the phase that lists its instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in super::super) struct Kept {
	/// The level the entity wants and the camera distances over which it keeps wanting it.
	held: Held,
	/// Where the wanted level is recorded each frame.
	residency: Option<ResidencySlot>,
	/// The phase list that holds the entity's instance, or [`PHASES`] for a slot the frame doesn't draw.
	phase: u8,
}

impl Kept {
	/// A slot without an instance: an empty one, or an entity the frame doesn't admit.
	const ABSENT: Self = Self {
		held: Held::always(None),
		residency: None,
		phase: PHASES as u8,
	};

	/// Gives up the slot's pick, so the next [`follow_instances`] picks its entity again and rewrites its record.
	/// Call it for an entity whose transform changed.
	pub(in super::super) fn release(&mut self) {
		if self.phase as usize != PHASES {
			self.held = Held::never(self.held.wanted);
		}
	}

	/// Returns the raster phase that lists the slot's instance, or `None` for a slot the frame doesn't draw.
	pub(in super::super) fn phase(&self) -> Option<usize> {
		Some(self.phase as usize).filter(|&phase| phase != PHASES)
	}

	/// Returns whether detail level selection hid this slot's instance (e.g. replaced by another primitive).
	pub(in super::super) fn is_hidden(&self) -> bool {
		self.held.wanted.is_none()
	}
}

/// The `LaneScratch` struct is what one lane lists while it rebuilds, kept across frames so they reuse its room.
#[derive(Default)]
pub(in super::super) struct LaneScratch {
	phases: [Vec<DrawnMeshInstance>; PHASES],
	traced: Vec<TracedPrimitive>,
	/// The instances whose deformation or parameter block the caller finishes, in slot order. A rebuild lists every one
	/// of its slots; following lists only the ones it picked again.
	pub(in super::super) deferred: Vec<Deferred>,
	masks: [ActiveEvaluationMask; 2],
	/// The slots whose records [`follow_instances`] changed, from the first to one past the last.
	rewritten: Range<usize>,
	/// Whether [`follow_instances`] met an entity it can't follow, so the frame has to rebuild.
	outdated: bool,
}

/// The `InstanceOutputs` struct is where [`rebuild_instances`] writes the instances and [`follow_instances`] patches
/// them.
///
/// `meshes` is the instance table, whose length is the capacity. A rebuild empties and refills the vectors, and the
/// masks gain the evaluation slots of the admitted instances. `lanes` keeps one scratch per lane across frames, and
/// `kept` what a later frame follows the camera with.
pub(in super::super) struct InstanceOutputs<'a> {
	pub(in super::super) mesh_instances: &'a mut [ShaderMeshInstance],
	/// Filled only when the sources trace rays.
	pub(in super::super) traced: &'a mut Vec<TracedPrimitive>,
	/// The opaque, masked, double-sided, double-sided masked, and transparent instance lists. Each holds every
	/// admitted instance of its phase, in slot order, with no meshlets for one that isn't drawn from here.
	pub(in super::super) phases: [&'a mut Vec<DrawnMeshInstance>; PHASES],
	/// The opaque-pass and transparent evaluation masks.
	pub(in super::super) masks: [&'a mut ActiveEvaluationMask; 2],
	pub(in super::super) lanes: &'a mut Vec<LaneScratch>,
	pub(in super::super) kept: &'a mut Vec<Kept>,
}

/// The `Share` struct is one lane's part of a rebuild: a range of slots and the outputs they fill.
struct Share<'a> {
	slots: Range<usize>,
	mesh_instances: &'a mut [ShaderMeshInstance],
	kept: &'a mut [Kept],
	scratch: &'a mut LaneScratch,
}

/// Gives every lane a balanced range of the first `slots` slots, with the same range of the table and of `kept`.
fn shares<'a>(
	slots: usize,
	lanes: usize,
	mesh_instances: &'a mut [ShaderMeshInstance],
	kept: &'a mut [Kept],
	scratches: &'a mut [LaneScratch],
) -> SmallVec<[Share<'a>; 16]> {
	let (mut mesh_instances, mut kept) = (&mut mesh_instances[..slots], &mut kept[..slots]);
	let mut shares = SmallVec::new();
	for (lane, scratch) in scratches.iter_mut().enumerate() {
		let range = slots * lane / lanes..slots * (lane + 1) / lanes;
		let (share_instances, share_kept);
		(share_instances, mesh_instances) = std::mem::take(&mut mesh_instances).split_at_mut(range.len());
		(share_kept, kept) = std::mem::take(&mut kept).split_at_mut(range.len());
		shares.push(Share {
			slots: range,
			mesh_instances: share_instances,
			kept: share_kept,
			scratch,
		});
	}
	shares
}

/// Rebuilds the instances from `sources` on up to `lanes` of `alley`'s lanes and returns how many admitted instances
/// didn't fit in the instance table.
///
/// A renderable with an entity whose slot lies past the table is left out whole, so the outputs are the same for every lane count. Next,
/// finish the instances each of `outputs.lanes` lists in [`LaneScratch::deferred`], lane by lane, which may need to
/// write shared state. While nothing but the camera changes afterward, [`follow_instances`] keeps them current.
pub(in super::super) fn rebuild_instances<A>(
	alley: &mut Alley,
	sources: &InstanceSources<'_, A>,
	lanes: usize,
	outputs: InstanceOutputs<'_>,
) -> usize
where
	A: Fn(&SceneMeshInstance) -> Option<Admission> + Sync,
{
	let InstanceOutputs {
		mesh_instances,
		traced,
		phases,
		masks,
		lanes: scratches,
		kept,
	} = outputs;
	let slots = sources.entities.slots_len().min(mesh_instances.len());
	scratches.resize_with(lanes, LaneScratch::default);
	kept.clear();
	kept.resize(slots, Kept::ABSENT);

	// A renderable enters a frame whole, as the acceleration structures rely on, so one that the table's end cuts stays
	// out with all its entities. Only a scene with more slots than the table holds has any.
	let cut = (slots..sources.entities.slots_len())
		.filter_map(|slot| sources.entities.get_slot(slot))
		.map(|entity| entity.handle)
		.collect::<HashSet<_>>();

	let mut shares = shares(slots, lanes, mesh_instances, kept, scratches);
	alley.for_each_mut(&mut shares, lanes, |_, shares| {
		for share in shares {
			write_instances(share, sources, &cut);
		}
	});
	drop(shares);

	// Join the lanes' lists in lane order, which is slot order.
	for (phase, list) in phases.into_iter().enumerate() {
		list.clear();
		for scratch in scratches.iter() {
			list.extend_from_slice(&scratch.phases[phase]);
		}
	}
	traced.clear();
	for scratch in scratches.iter() {
		traced.extend_from_slice(&scratch.traced);
	}
	let [opaque_mask, transparent_mask] = masks;
	for scratch in scratches.iter() {
		for (mask, lane_mask) in [&mut *opaque_mask, &mut *transparent_mask].into_iter().zip(&scratch.masks) {
			for (word, lane_word) in mask.iter_mut().zip(lane_mask) {
				*word |= lane_word;
			}
		}
	}

	if cut.is_empty() {
		return 0;
	}
	(0..sources.entities.slots_len())
		.filter_map(|slot| sources.entities.get_slot(slot))
		.filter(|entity| cut.contains(&entity.handle) && (sources.admit)(entity).is_some())
		.count()
}

/// The `Followed` struct is what [`follow_instances`] changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct Followed {
	/// The slots whose records changed, from the first to one past the last. Empty when none did.
	pub(in super::super) records: Range<usize>,
	/// Whether the phases list other instances than before, so the frames' copies of the lists are out of date.
	/// Following never does: an instance that stops drawing keeps its place.
	pub(in super::super) relisted: bool,
	/// Whether an entity changed in a way only [`rebuild_instances`] handles. The instances are then partly
	/// followed: rebuild them before drawing.
	pub(in super::super) outdated: bool,
}

/// Brings rebuilt instances up to date with a camera that moved and with entities that did, when nothing else changed
/// since `outputs` were rebuilt or last followed: no other part of an entity, no resource or material, and no term of
/// the view's error scale. [`Kept::release`] the slot of each entity that moved first.
///
/// Each entity's pick says how far the camera can move before it changes, so most entities cost one distance. The
/// ones whose pick expired are picked again and their records rewritten. The lists stay as they are: the GPU counts
/// each instance's meshlets from its record. Every entity's wanted level goes to the residencies, as in a rebuild.
pub(in super::super) fn follow_instances<A>(
	alley: &mut Alley,
	sources: &InstanceSources<'_, A>,
	lanes: usize,
	outputs: InstanceOutputs<'_>,
) -> Followed
where
	A: Fn(&SceneMeshInstance) -> Option<Admission> + Sync,
{
	let InstanceOutputs {
		mesh_instances,
		traced,
		lanes: scratches,
		kept,
		..
	} = outputs;
	scratches.resize_with(lanes, LaneScratch::default);
	let mut shares = shares(kept.len(), lanes, mesh_instances, kept, scratches);
	alley.for_each_mut(&mut shares, lanes, |_, shares| {
		for share in shares {
			follow_share(share, sources);
		}
	});
	drop(shares);

	let mut followed = Followed::default();
	for scratch in scratches.iter() {
		followed.outdated |= scratch.outdated;
		if !scratch.rewritten.is_empty() {
			followed.records = if followed.records.is_empty() {
				scratch.rewritten.clone()
			} else {
				followed.records.start.min(scratch.rewritten.start)..followed.records.end.max(scratch.rewritten.end)
			};
		}
		// Rays hit a moved primitive where it is now. `traced` is sorted by record slot, so binary search updates in O(log N).
		for moved in &scratch.traced {
			if let Ok(index) = traced.binary_search_by_key(&moved.record, |primitive| primitive.record) {
				traced[index].model = moved.model;
			}
		}
	}
	followed
}

/// Follows the camera for the slots of `share`: records every held pick's want, and picks the expired ones again.
fn follow_share<A>(share: &mut Share<'_>, sources: &InstanceSources<'_, A>)
where
	A: Fn(&SceneMeshInstance) -> Option<Admission>,
{
	assert!(
		!sources.lod_views.is_empty(),
		"Instances were followed without a camera. The most likely cause is a frame without a sink that follows a detail view instead of rebuilding."
	);
	let scratch = &mut *share.scratch;
	scratch.traced.clear();
	scratch.deferred.clear();
	scratch.rewritten = 0..0;
	scratch.outdated = false;
	for (offset, slot) in share.slots.clone().enumerate() {
		let kept = &mut share.kept[offset];
		if sources.lod_views.hold(&kept.held) {
			if let (Some(wanted), Some(residency)) = (kept.held.wanted, kept.residency) {
				sources.residencies.want(residency, wanted);
			}
			continue;
		}
		// The entity and its phase are what the rebuild saw unless something other than the camera changed.
		let admitted = sources
			.entities
			.get_slot(slot)
			.and_then(|entity| Some((entity, (sources.admit)(entity)?)))
			.filter(|(_, admission)| admission.phase == kept.phase as usize);
		let Some((entity, admission)) = admitted else {
			scratch.outdated = true;
			continue;
		};
		let picked = pick(entity, admission, slot, sources);
		// The caller finishes the instance again from its new pick: the record below no longer holds its own vertices.
		scratch.deferred.extend(picked.deferred);
		if bytemuck::bytes_of(&share.mesh_instances[offset]) != bytemuck::bytes_of(&picked.record) {
			if picked.traced && share.mesh_instances[offset].model != picked.record.model {
				scratch.traced.push(TracedPrimitive {
					renderable: entity.handle,
					mesh: entity.mesh,
					primitive: entity.primitive,
					record: slot as u32,
					model: picked.record.model,
				});
			}
			share.mesh_instances[offset] = picked.record;
			scratch.rewritten = if scratch.rewritten.is_empty() {
				slot..slot + 1
			} else {
				scratch.rewritten.start..slot + 1
			};
		}
		kept.held = picked.held;
	}
}

/// The `Picked` struct is one admitted entity's instance for the current view.
struct Picked {
	/// The instance's record, or `None` for an entity that is neither drawn nor hit by rays from here.
	record: ShaderMeshInstance,
	/// The meshlets the instance draws: none when it isn't drawn.
	meshlets: u32,
	held: Held,
	/// Set for an instance whose deformation or parameter block the caller finishes.
	deferred: Option<Deferred>,
	/// Whether rays hit the instance.
	traced: bool,
}

/// Picks the detail level `entity` draws from the sources' views, records the level it wants with the residencies, and
/// returns its instance. `slot` is the entity's slot and `admission` what the frame admits it with.
fn pick<A>(entity: &SceneMeshInstance, admission: Admission, slot: usize, sources: &InstanceSources<'_, A>) -> Picked {
	assert!(
		(admission.evaluation as usize) < MAX_MATERIALS,
		"Visibility evaluation slot is out of range. The most likely cause is that an active primitive's material is not in any material evaluation list."
	);

	let mut shader_mesh_instance = entity.shader_mesh_instance;
	let block = sources
		.parameters
		.current_block(entity.handle, shader_mesh_instance.material_index());
	shader_mesh_instance.set_parameter_block(block.unwrap_or(0));
	// A primitive that takes over from others of its mesh, such as a billboard, shows only past their range.
	let takes_over = entity.lods.takes_over();
	let sphere = WorldSphere::new(&shader_mesh_instance.model(), entity.bounding_sphere);
	let held = match sources.lod_views.held(&entity.lods, sphere) {
		Some(held) => {
			if let (Some(wanted), Some(slot)) = (held.wanted, entity.residency) {
				sources.residencies.want(slot, wanted);
			}
			held
		}
		None => Held::always((!takes_over).then_some(0)),
	};
	let wanted = held.wanted;
	// Rays hit a primitive that others replace, at its coarsest level, wherever it is and never the ones that
	// replace it, so an object is hit once whichever of them is drawn. Such a primitive keeps its record while
	// it's hidden. Only opaque primitives are listed: rays pass through the rest, so listing them would make the
	// acceleration structures sort and look up instances they never place.
	// Rays pass through displaced primitives, whose acceleration structures hold their rest shape.
	let traced = sources.traces_rays && !takes_over && rays_hit_phase(admission.phase) && admission.displacement.is_none();
	// Naming another level's record is all a level switch takes. The camera's views then draw this level, and each
	// shadow view this level or a coarser one that the task shader reaches from it, whichever its texels show.
	// A camera billboard leaves the original plant in the sun's cache. Start a shadow-only draw
	// at the finest resident level so the task shader can choose by texel size. This requests no
	// streaming and leaves the coarsest record used by rays intact.
	let shadow_only = sources.virtual_shadows && wanted.is_none() && !takes_over && admission.phase < TRANSPARENT_PHASE;
	let hidden_level = if shadow_only && !traced { 0 } else { usize::MAX };
	let lod = (wanted.is_some() || traced || shadow_only)
		.then(|| entity.lods.drawn(wanted.map_or(hidden_level, usize::from)))
		.flatten();
	let Some(lod) = lod else {
		// The instance stays listed, so its record says that it draws nothing.
		shader_mesh_instance.set_level(0, MESH_INSTANCE_FLAG_HIDDEN);
		return Picked {
			record: shader_mesh_instance,
			meshlets: 0,
			held,
			deferred: None,
			traced: false,
		};
	};
	// Sidedness comes from the currently loaded material, so a reloaded material takes effect next frame.
	let sides = if admission.double_sided {
		MESH_INSTANCE_FLAG_DOUBLE_SIDED
	} else {
		0
	};
	// The GPU counts the meshlets of every listed instance's level, so one that only rays hit is marked hidden.
	let hidden = if wanted.is_some() { 0 } else { MESH_INSTANCE_FLAG_HIDDEN };
	shader_mesh_instance.set_level(lod.level, sides | hidden);
	if shadow_only || (sources.virtual_shadows && takes_over) {
		shader_mesh_instance.set_virtual_shadow_caster(shadow_only);
	}
	// A deformed instance gives this up when the caller finishes it.
	shader_mesh_instance.set_lightmap(entity.lightmap);
	Picked {
		record: shader_mesh_instance,
		meshlets: if wanted.is_some() { lod.meshlet_count } else { 0 },
		held,
		deferred: (entity.has_skin || admission.displacement.is_some() || block.is_none()).then_some(Deferred {
			slot: slot as u32,
			vertex_base: lod.vertex_base,
			vertex_count: lod.vertex_count,
			displacement: admission.displacement,
		}),
		traced,
	}
}

/// Writes the record of every instance the slots of `share` admit, and what a later frame follows them with.
///
/// Each instance draws the detail level the sources' views pick for it, and its wanted level goes to the residencies.
/// The renderables in `cut` are left out.
fn write_instances<A>(share: &mut Share<'_>, sources: &InstanceSources<'_, A>, cut: &HashSet<Handle>)
where
	A: Fn(&SceneMeshInstance) -> Option<Admission>,
{
	let scratch = &mut *share.scratch;
	for list in &mut scratch.phases {
		list.clear();
	}
	scratch.traced.clear();
	scratch.deferred.clear();
	scratch.masks = [EMPTY_MASK; 2];
	for (offset, slot) in share.slots.clone().enumerate() {
		let admitted = sources
			.entities
			.get_slot(slot)
			.filter(|entity| cut.is_empty() || !cut.contains(&entity.handle))
			.and_then(|entity| Some((entity, (sources.admit)(entity)?)));
		let Some((entity, admission)) = admitted else {
			// Invalidation scans slots directly, including holes left by removed or unready casters.
			if sources.virtual_shadows {
				share.mesh_instances[offset] = ShaderMeshInstance::new(Default::default(), 0);
				share.mesh_instances[offset].set_hidden(true);
			}
			continue;
		};
		let picked = pick(entity, admission, slot, sources);
		share.mesh_instances[offset] = picked.record;
		if picked.traced {
			scratch.traced.push(TracedPrimitive {
				renderable: entity.handle,
				mesh: entity.mesh,
				primitive: entity.primitive,
				record: slot as u32,
				model: picked.record.model,
			});
		}
		scratch.deferred.extend(picked.deferred);
		// An instance that isn't drawn from here keeps its place in the list, so following the camera only changes
		// records. Its material's evaluation stays active, and finds no pixels.
		scratch.phases[admission.phase].push(DrawnMeshInstance {
			mesh_instance_index: slot as u32,
			meshlet_count: picked.meshlets,
		});
		let mask = &mut scratch.masks[usize::from(admission.phase == TRANSPARENT_PHASE)];
		mask[admission.evaluation as usize / u64::BITS as usize] |= 1 << (admission.evaluation % u64::BITS);
		share.kept[offset] = Kept {
			held: picked.held,
			residency: entity.residency,
			phase: admission.phase as u8,
		};
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::rendering::pipelines::visibility::geometry::lod::{LodView, ResidentLod, ResidentLods};
	use crate::rendering::pipelines::visibility::layout::shader_data::InstanceLightmap;
	use crate::rendering::pipelines::visibility::manager::readiness::RenderableMaterials;
	use crate::rendering::scene::renderable::mesh::MeshKey;

	/// The material slots of the fixture scene: one per phase, then one whose entities never enter the frame.
	const MATERIALS: u32 = PHASES as u32 + 1;

	/// A scene of `count` entities whose material slot cycles through [`MATERIALS`], with every seventh slot removed.
	fn scene(count: u32) -> StableVec<SceneMeshInstance> {
		let mut entities = StableVec::new();
		let mut removed = Vec::new();
		for index in 0..count {
			let handle = entities.push(SceneMeshInstance {
				handle: Handle::from_id(index + 1),
				mesh: MeshKey::Generated(u64::from(index % 3)),
				primitive: 0,
				materials: RenderableMaterials::single(index % MATERIALS),
				shader_mesh_instance: ShaderMeshInstance::new(bytemuck::Zeroable::zeroed(), index % MATERIALS),
				bounding_sphere: [0.0; 4],
				bounds_min: [0.0; 3],
				bounds_max: [0.0; 3],
				lods: ResidentLods::new(&[ResidentLod {
					level: index,
					meshlet_count: 1 + index % 40,
					..ResidentLod::default()
				}]),
				residency: None,
				lightmap: InstanceLightmap::NONE,
				deform: None,
				has_skin: false,
			});
			if index % 7 == 3 {
				removed.push(handle);
			}
		}
		for handle in removed {
			entities.remove(handle);
		}
		entities
	}

	/// Admits an entity unless its material is the last slot; the slot picks the phase and the evaluation.
	fn admit(entity: &SceneMeshInstance) -> Option<Admission> {
		let material = entity.shader_mesh_instance.material_index();
		(material < PHASES as u32).then_some(Admission {
			phase: material as usize,
			evaluation: material * 3,
			double_sided: material >= 2,
			displacement: None,
		})
	}

	/// The `Rebuilt` struct is everything one rebuild wrote that the frame reads: the records the phase lists name.
	#[derive(Debug, PartialEq)]
	struct Rebuilt {
		/// Each listed instance's slot, with its record's material, level, and flags, and its transform.
		phases: [Vec<(u32, [u32; 3], ghi::pod::Mat4x3f)>; PHASES],
		masks: [ActiveEvaluationMask; 2],
		/// The record of each primitive listed for the acceleration structures, and where rays hit it.
		traced: Vec<(u32, ghi::pod::Mat4x3f)>,
		left_out: usize,
	}

	/// The `Rig` struct holds one scene's instances between rebuilds, as the visibility manager does.
	struct Rig {
		alley: Alley,
		lanes: usize,
		residencies: MeshResidencies,
		mesh_instances: Vec<ShaderMeshInstance>,
		traced: Vec<TracedPrimitive>,
		phases: [Vec<DrawnMeshInstance>; PHASES],
		masks: [ActiveEvaluationMask; 2],
		scratches: Vec<LaneScratch>,
		kept: Vec<Kept>,
		left_out: usize,
	}

	impl Rig {
		fn new(lanes: usize, capacity: usize, residencies: MeshResidencies) -> Self {
			Self {
				alley: Alley::with_parallelism(lanes),
				lanes,
				residencies,
				mesh_instances: vec![bytemuck::Zeroable::zeroed(); capacity],
				traced: Vec::new(),
				phases: Default::default(),
				masks: [EMPTY_MASK; 2],
				scratches: Vec::new(),
				kept: Vec::new(),
				left_out: 0,
			}
		}

		/// Rebuilds the instances of `entities` for `view`, or follows the camera to it with `follow`, and returns
		/// what following changed.
		fn update(&mut self, entities: &StableVec<SceneMeshInstance>, view: Option<LodView>, follow: bool) -> Followed {
			let parameters = MaterialParameters::new();
			let sources = InstanceSources {
				entities,
				admit,
				lod_views: &LodViews::new(view),
				residencies: &self.residencies,
				parameters: &parameters,
				traces_rays: true,
				virtual_shadows: true,
			};
			let [opaque, masked, double_sided, double_sided_masked, transparent, impostor] = &mut self.phases;
			let [opaque_mask, transparent_mask] = &mut self.masks;
			let outputs = InstanceOutputs {
				mesh_instances: &mut self.mesh_instances,
				traced: &mut self.traced,
				phases: [opaque, masked, double_sided, double_sided_masked, transparent, impostor],
				masks: [opaque_mask, transparent_mask],
				lanes: &mut self.scratches,
				kept: &mut self.kept,
			};
			if follow {
				follow_instances(&mut self.alley, &sources, self.lanes, outputs)
			} else {
				self.left_out = rebuild_instances(&mut self.alley, &sources, self.lanes, outputs);
				Followed::default()
			}
		}

		/// Returns everything the frame reads.
		fn rebuilt(&self) -> Rebuilt {
			Rebuilt {
				phases: self.phases.clone().map(|list| {
					list.into_iter()
						.map(|instance| {
							let mesh: &ShaderMeshInstance = &self.mesh_instances[instance.mesh_instance_index as usize];
							let record = [mesh.material_index(), mesh.level(), mesh.flags()];
							(instance.mesh_instance_index, record, mesh.model)
						})
						.collect()
				}),
				masks: self.masks,
				traced: self
					.traced
					.iter()
					.map(|primitive| (primitive.record, primitive.model))
					.collect(),
				left_out: self.left_out,
			}
		}

		/// Closes the frame and returns the detail levels it asks to load, by primitive. The loads end without
		/// bringing anything, so the next frame asks again for what it wants.
		fn loads(&mut self) -> Vec<(u32, u8)> {
			let mut loads = Vec::new();
			let mut meshes = Vec::new();
			self.residencies.end_frame(|key, primitives| {
				loads.extend(primitives.iter().map(|levels| (levels.primitive, levels.finest)));
				meshes.push(key);
				true
			});
			for key in meshes {
				self.residencies.load_finished(key, Vec::new());
			}
			loads
		}
	}

	/// Rebuilds `entities` on `lanes` lanes into an instance table of `capacity` records.
	fn rebuild(entities: &StableVec<SceneMeshInstance>, lanes: usize, capacity: usize) -> Rebuilt {
		let mut rig = Rig::new(lanes, capacity, MeshResidencies::default());
		rig.update(entities, None, false);
		rig.rebuilt()
	}

	/// The specification: an entity in a slot below the capacity that the frame admits is the instance of that index,
	/// and each phase lists its instances in slot order.
	fn expected(entities: &StableVec<SceneMeshInstance>, capacity: usize) -> Rebuilt {
		let mut rebuilt = Rebuilt {
			phases: Default::default(),
			masks: [EMPTY_MASK; 2],
			traced: Vec::new(),
			left_out: 0,
		};
		for (slot, entity) in entities.indexed_iter() {
			let Some(admission) = admit(entity) else {
				continue;
			};
			if slot >= capacity {
				rebuilt.left_out += 1;
				continue;
			}
			let flags = if admission.double_sided {
				MESH_INSTANCE_FLAG_DOUBLE_SIDED
			} else {
				0
			};
			let Some(lod) = entity.lods.drawn(0) else {
				continue;
			};
			rebuilt.phases[admission.phase].push((
				slot as u32,
				[entity.shader_mesh_instance.material_index(), lod.level, flags],
				entity.shader_mesh_instance.model,
			));
			let mask = &mut rebuilt.masks[usize::from(admission.phase == TRANSPARENT_PHASE)];
			mask[admission.evaluation as usize / 64] |= 1 << (admission.evaluation % 64);
			// Rays hit the opaque phases only: solid and double-sided.
			if admission.phase == 0 || admission.phase == 2 {
				rebuilt.traced.push((slot as u32, entity.shader_mesh_instance.model));
			}
		}
		rebuilt
	}

	/// Verifies every lane count rebuilds the instances in slot order, and leaves out the slots past the table.
	#[test]
	fn every_lane_count_rebuilds_the_instances_in_slot_order() {
		let entities = scene(40_000);

		for (capacity, leaves_out) in [(50_000, false), (25_001, true)] {
			for lanes in [1, 2, 4, 8] {
				let rebuilt = rebuild(&entities, lanes, capacity);
				assert_eq!(rebuilt.left_out > 0, leaves_out, "{lanes} lanes");
				assert_eq!(rebuilt, expected(&entities, capacity), "{lanes} lanes");
			}
		}
	}

	/// A row of plants along +Z, each a plant primitive with three levels that a billboard primitive replaces, all
	/// instances of one mesh whose finer levels load as they are wanted.
	fn plants(count: u32, residencies: &MeshResidencies) -> StableVec<SceneMeshInstance> {
		let mut entities = StableVec::new();
		let level = |level: u32, meshlet_count: u32, error: f32| ResidentLod {
			level,
			meshlet_count,
			error,
			..ResidentLod::default()
		};
		let plant = ResidentLods::new(&[level(0, 18, 0.0), level(1, 9, 0.02), level(2, 6, 0.05)]).replaced_at(Some(0.2));
		let billboard = ResidentLods::new(&[level(3, 1, 0.2)]);
		for index in 0..count {
			let model = [
				[1.0, 0.0, 0.0],
				[0.0, 1.0, 0.0],
				[0.0, 0.0, 1.0],
				[0.0, 0.0, 3.0 + index as f32 * 0.5],
			];
			for (primitive, lods) in [plant, billboard].into_iter().enumerate() {
				entities.push(SceneMeshInstance {
					handle: Handle::from_id(index + 1),
					mesh: MeshKey::Generated(1),
					primitive: primitive as u32,
					materials: RenderableMaterials::single(1),
					// Material one is masked, as plants are.
					shader_mesh_instance: ShaderMeshInstance::new(model.into(), 1),
					bounding_sphere: [0.0, 0.0, 0.0, 0.5],
					bounds_min: [-0.5; 3],
					bounds_max: [0.5; 3],
					lods,
					residency: residencies.slot(MeshKey::Generated(1), primitive as u32),
					lightmap: InstanceLightmap::NONE,
					deform: None,
					has_skin: false,
				});
			}
		}
		entities
	}

	#[test]
	fn a_renderable_that_the_tables_end_cuts_stays_out_whole() {
		let residencies = || {
			let mut residencies = MeshResidencies::default();
			residencies.add_mesh(MeshKey::Generated(1), [2, 0]);
			residencies
		};
		let entities = plants(3, &residencies());
		for lanes in [1, 2] {
			// Two plants of two primitives fit, and the third one's first primitive would.
			let mut rig = Rig::new(lanes, 5, residencies());
			rig.update(&entities, Some(LodView::for_test(0.01)), false);
			assert_eq!(rig.left_out, 2);
			let listed = rig.phases.iter().flatten().map(|drawn| drawn.mesh_instance_index);
			assert_eq!(listed.collect::<Vec<_>>(), [0, 1, 2, 3]);
		}
	}

	#[test]
	fn a_billboard_changes_the_camera_draw_but_keeps_the_plant_for_virtual_shadows() {
		let mut residencies = MeshResidencies::default();
		residencies.add_mesh(MeshKey::Generated(1), [2, 0]);
		let entities = plants(1, &residencies);
		let mut rig = Rig::new(1, 2, residencies);
		let view = LodView::for_test(0.01);
		rig.update(&entities, Some(view), false);
		assert_eq!(rig.mesh_instances[0].flags() & MESH_INSTANCE_FLAG_HIDDEN, 0);
		assert_ne!(rig.mesh_instances[1].flags() & MESH_INSTANCE_FLAG_HIDDEN, 0);

		let far = view.moved_to(maths_rs::Vec3f::new(0.0, 0.0, -50.0));
		rig.update(&entities, Some(far), true);
		let plant = &rig.mesh_instances[0];
		let billboard = &rig.mesh_instances[1];
		assert_eq!(plant.level(), 0);
		assert_ne!(plant.flags() & MESH_INSTANCE_FLAG_HIDDEN, 0);
		assert_eq!(billboard.flags() & MESH_INSTANCE_FLAG_HIDDEN, 0);
		assert_eq!(billboard.level(), 3);
		for (record, casts) in [(plant, true), (billboard, false)] {
			let mut expected = *record;
			expected.set_virtual_shadow_caster(casts);
			assert_eq!(*record, expected);
			assert_eq!(record.material_index(), 1);
		}
	}

	#[test]
	fn following_the_camera_leaves_what_a_rebuild_from_there_would() {
		let residencies = || {
			let mut residencies = MeshResidencies::default();
			// The plant holds its coarsest level, and the billboard its only one.
			residencies.add_mesh(MeshKey::Generated(1), [2, 0]);
			residencies
		};
		let entities = plants(400, &residencies());
		// A pixel covers a hundredth of a unit at each unit of distance.
		let view = LodView::for_test(0.01);
		let eyes = [0.0, 0.25, 4.0, 40.0, 41.0, 120.0, 300.0, -50.0, -49.5];

		for lanes in [1, 4] {
			let mut followed = Rig::new(lanes, entities.slots_len(), residencies());
			followed.update(&entities, Some(view), false);
			followed.loads();
			let mut changes = 0;
			for z in eyes {
				let moved = view.moved_to(maths_rs::Vec3f::new(0.0, 0.0, z));
				let change = followed.update(&entities, Some(moved), true);
				assert!(!change.outdated);
				changes += usize::from(!change.records.is_empty());

				let mut rebuilt = Rig::new(lanes, entities.slots_len(), residencies());
				rebuilt.update(&entities, Some(moved), false);
				assert_eq!(followed.rebuilt(), rebuilt.rebuilt(), "{lanes} lanes, camera at {z}");
				// Both frames ask for the same detail.
				assert_eq!(followed.loads(), rebuilt.loads(), "{lanes} lanes, camera at {z}");

				// A camera that stays put changes nothing.
				assert_eq!(followed.update(&entities, Some(moved), true), Followed::default());
				followed.loads();
			}
			assert!(changes > 4, "the camera should cross detail switches: {changes}");
		}
	}

	#[test]
	fn following_a_moved_entity_leaves_what_a_rebuild_would() {
		let residencies = || {
			let mut residencies = MeshResidencies::default();
			residencies.add_mesh(MeshKey::Generated(1), [2, 0]);
			residencies
		};
		let mut entities = plants(60, &residencies());
		// Opaque plants, which rays hit.
		for (_, entity) in entities.indexed_iter_mut() {
			entity.shader_mesh_instance = ShaderMeshInstance::new(entity.shader_mesh_instance.model, 0);
		}
		let view = LodView::for_test(0.01);

		for lanes in [1, 4] {
			let mut followed = Rig::new(lanes, entities.slots_len(), residencies());
			followed.update(&entities, Some(view), false);
			followed.loads();
			// Carry the nearest plant, both of its primitives, far enough for its billboard to take over.
			let far = [
				[1.0, 0.0, 0.0],
				[0.0, 1.0, 0.0],
				[0.0, 0.0, 1.0],
				[2.0, 0.0, 90.0 + lanes as f32],
			];
			let mut moved = Vec::new();
			for (slot, entity) in entities.indexed_iter_mut().take(2) {
				entity.shader_mesh_instance.model = far.into();
				moved.push(slot);
			}
			for &slot in &moved {
				followed.kept[slot].release();
			}

			let change = followed.update(&entities, Some(view), true);

			assert_eq!(change.records, moved[0]..moved[1] + 1, "{lanes} lanes");
			assert!(!change.outdated && !change.relisted);
			let mut rebuilt = Rig::new(lanes, entities.slots_len(), residencies());
			rebuilt.update(&entities, Some(view), false);
			assert_eq!(followed.rebuilt(), rebuilt.rebuilt(), "{lanes} lanes");
			assert_eq!(followed.loads(), rebuilt.loads(), "{lanes} lanes");
		}
	}
}
