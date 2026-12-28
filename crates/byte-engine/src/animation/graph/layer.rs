//! Pose layers: masked additive and override transforms composed on top of a graph's evaluated pose before the global
//! pose is built.

use math::{Orientation, Point, Scale, UnitVector, Vector};
use resource_management::resources::{
	ParentSpace,
	geometry::skeleton::{LocalTransform, Skeleton},
};

use super::{AnimationGraphPlayerError, reach::reach};
use crate::{
	animation::math::{
		NodeLookup, model_rotation, object_transform, scaled_rotation, unique_node, yaw_of_direction, yaw_rotation,
	},
	simulation::space::Transform,
};

/// The `AnimationLayerId` struct identifies one pose layer authored on its originating [`super::AnimationGraph`].
///
/// Use [`Self::rotation`], [`Self::translation`], [`Self::scale`], [`Self::transform`], or [`Self::clear`] to build an
/// [`AnimationLayerRequest`] for an animator.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct AnimationLayerId {
	pub(super) graph: std::num::NonZeroU64,
	pub(super) index: usize,
}

const _: () = assert!(size_of::<Option<AnimationLayerId>>() == size_of::<AnimationLayerId>());

impl AnimationLayerId {
	/// Builds a request that applies `rotation` on this layer at full weight (`1.0`).
	///
	/// Only the rotation channel is touched; translation and scale remain unchanged even on a [`LayerBlend::Override`]
	/// layer.
	pub const fn rotation(self, rotation: Orientation) -> AnimationLayerRequest {
		self.clear().weight(1.0).with_rotation(rotation)
	}

	/// Builds a request that applies `translation` on this layer at full weight (`1.0`).
	pub const fn translation(self, translation: Vector<ParentSpace>) -> AnimationLayerRequest {
		self.clear().weight(1.0).with_translation(translation)
	}

	/// Builds a request that applies `scale` on this layer at full weight (`1.0`).
	pub const fn scale(self, scale: Scale) -> AnimationLayerRequest {
		self.clear().weight(1.0).with_scale(scale)
	}

	/// Builds a request that applies every channel of `transform` on this layer at full weight (`1.0`).
	pub const fn transform(self, transform: LocalTransform) -> AnimationLayerRequest {
		self.clear()
			.weight(1.0)
			.with_translation(transform.translation)
			.with_rotation(transform.rotation)
			.with_scale(transform.scale)
	}

	/// Builds a request that disables this layer so it leaves the underlying pose untouched.
	pub const fn clear(self) -> AnimationLayerRequest {
		AnimationLayerRequest {
			layer: self,
			pose: LayerPose {
				translation: None,
				rotation: None,
				scale: None,
				aim: None,
				reach: None,
				weight: 0.0,
			},
		}
	}
}

/// The `AimLayerId` struct identifies a chain of nodes that an [`super::AnimationGraph`] points along directions in the
/// world, like a neck and head that look at something.
///
/// Create one with [`super::AnimationGraphBuilder::aim`], then send [`Self::toward`] to an animator whenever the direction
/// changes, and [`Self::clear`] to let go.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct AimLayerId(pub(super) AnimationLayerId);

impl AimLayerId {
	/// Builds a request that points the chain's last node along `direction`, in world space, at once and without limits.
	///
	/// Ease and clamp `direction` before you send it; [`AnimationLayerRequest::weight`] fades the aim in and out. It holds
	/// in the world while clips and root motion turn the body, until another request replaces it.
	pub const fn toward(self, direction: UnitVector) -> AnimationLayerRequest {
		let mut request = self.0.clear().weight(1.0);
		request.pose.aim = Some(direction);
		request
	}

	/// Builds a request that stops aiming, so the chain plays the clips' pose.
	pub const fn clear(self) -> AnimationLayerRequest {
		self.0.clear()
	}
}

/// The `ReachLayerId` struct identifies a limb that an [`super::AnimationGraph`] reaches for points in the world with, like
/// an arm whose hand takes a door knob.
///
/// Create one with [`super::AnimationGraphBuilder::reach`], then send [`Self::toward`] to an animator whenever the point
/// moves, and [`Self::clear`] to let go.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ReachLayerId(pub(super) AnimationLayerId);

impl ReachLayerId {
	/// Builds a request that puts the limb's end on `point`, in world space, at once.
	///
	/// Ease the reach in and out with [`AnimationLayerRequest::weight`]. It holds in the world while clips and root motion
	/// move the body, until another request replaces it.
	pub const fn toward(self, point: Point) -> AnimationLayerRequest {
		let mut request = self.0.clear().weight(1.0);
		request.pose.reach = Some(point);
		request
	}

	/// Builds a request that stops reaching, so the limb plays the clips' pose.
	pub const fn clear(self) -> AnimationLayerRequest {
		self.0.clear()
	}
}

/// The `LayerBlend` enum selects how a pose layer combines with the pose beneath it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LayerBlend {
	/// Composes a delta transform on top of the underlying pose, scaled by effective weight.
	#[default]
	Additive,
	/// Blends the underlying pose toward the layer's transform by effective weight.
	Override,
}

/// The `PoseSpace` enum selects the coordinate space in which a pose layer's transform is interpreted.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PoseSpace {
	/// Each node's parent-bone space.
	#[default]
	Local,
	/// The skeleton's object (model) space.
	Object,
}

/// One entry in a [`BoneMask`], resolved against the canonical skeleton when the graph binds.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum MaskEntry {
	Node { name: String, weight: f32 },
	Subtree { root: String, weight: f32 },
}

/// The `BoneMask` struct selects which skeleton nodes a pose layer affects and with what per-node weight in `0.0..=1.0`.
///
/// Later entries override earlier ones for the same node, so a subtree can set a base weight and explicit node entries
/// can adjust or zero out individual bones within it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoneMask {
	entries: Option<Vec<MaskEntry>>,
}

impl BoneMask {
	/// Affects every node of the canonical skeleton at full weight (`1.0`).
	pub const fn all() -> Self {
		Self { entries: None }
	}

	/// Affects only the named nodes, each with its weight in `0.0..=1.0`.
	pub fn weighted<'a>(nodes: impl IntoIterator<Item = (&'a str, f32)>) -> Self {
		Self {
			entries: Some(
				nodes
					.into_iter()
					.map(|(name, weight)| MaskEntry::Node {
						name: name.into(),
						weight,
					})
					.collect(),
			),
		}
	}

	/// Affects `root` and every node descending from it with `weight` in `0.0..=1.0`.
	pub fn subtree(root: impl Into<String>, weight: f32) -> Self {
		Self {
			entries: Some(vec![MaskEntry::Subtree {
				root: root.into(),
				weight,
			}]),
		}
	}

	/// Adds or overrides `name`'s mask weight in `0.0..=1.0`.
	pub fn with_node(mut self, name: impl Into<String>, weight: f32) -> Self {
		self.entries.get_or_insert_with(Vec::new).push(MaskEntry::Node {
			name: name.into(),
			weight,
		});
		self
	}

	/// Adds or overrides the mask weight for `root` and all of its descendants in `0.0..=1.0`.
	pub fn with_subtree(mut self, root: impl Into<String>, weight: f32) -> Self {
		self.entries.get_or_insert_with(Vec::new).push(MaskEntry::Subtree {
			root: root.into(),
			weight,
		});
		self
	}

	/// Returns whether every authored weight is finite and within `0.0..=1.0`, and an explicit mask has a positive one.
	pub(super) fn is_valid(&self) -> bool {
		let Some(entries) = &self.entries else {
			return true;
		};
		let mut entries = entries.iter().map(|entry| match entry {
			MaskEntry::Node { name, weight } => (name.as_str(), *weight),
			MaskEntry::Subtree { root, weight } => (root.as_str(), *weight),
		});
		entries.clone().any(|(_, weight)| weight > 0.0)
			&& entries.all(|(name, weight)| !name.is_empty() && (0.0..=1.0).contains(&weight))
	}
}

/// The `AnimationLayerRequest` struct is a per-entity update for one pose layer on an [`super::AnimationGraph`].
///
/// Build one from an [`AnimationLayerId`], an [`AimLayerId`], or a [`ReachLayerId`], optionally adjust its weight or channels, and send it to
/// an animator with `world.set(request).on(handle)` or [`super::AnimationGraphPlayer::set_layer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimationLayerRequest {
	pub(super) layer: AnimationLayerId,
	pub(super) pose: LayerPose,
}

impl AnimationLayerRequest {
	/// Returns the layer this request targets.
	pub const fn layer(&self) -> AnimationLayerId {
		self.layer
	}

	/// Scales the layer's contribution by `weight`, in `0.0..=1.0`. A weight of `0.0` disables the layer.
	pub const fn weight(mut self, weight: f32) -> Self {
		self.pose.weight = weight;
		self
	}

	/// Sets the translation channel on this request.
	pub const fn with_translation(mut self, translation: Vector<ParentSpace>) -> Self {
		self.pose.translation = Some(translation);
		self
	}

	/// Sets the rotation channel on this request.
	pub const fn with_rotation(mut self, rotation: Orientation) -> Self {
		self.pose.rotation = Some(rotation);
		self
	}

	/// Sets the scale channel on this request.
	pub const fn with_scale(mut self, scale: Scale) -> Self {
		self.pose.scale = Some(scale);
		self
	}
}

/// The `LayerPose` struct stores the channels and global weight currently active on one player's pose layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LayerPose {
	pub(super) translation: Option<Vector<ParentSpace>>,
	pub(super) rotation: Option<Orientation>,
	pub(super) scale: Option<Scale>,
	/// Where an aim layer points its chain, in world space.
	pub(super) aim: Option<UnitVector>,
	/// Where a reach layer puts its limb's end, in world space.
	pub(super) reach: Option<Point>,
	pub(super) weight: f32,
}

impl LayerPose {
	/// Returns whether this layer has a positive weight and at least one channel to apply.
	pub(super) fn is_active(self) -> bool {
		self.weight > 0.0
			&& (self.translation.is_some()
				|| self.rotation.is_some()
				|| self.scale.is_some()
				|| self.aim.is_some()
				|| self.reach.is_some())
	}
}

/// The `LayerTarget` enum says what a pose layer's requests ask its nodes for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum LayerTarget {
	/// Transforms for the masked nodes.
	Transforms,
	/// A world direction for a chain to point along.
	Direction,
	/// A world point for a limb of three nodes to reach, folding about `axis` in the middle node's own space.
	Point { axis: UnitVector<ParentSpace> },
}

/// The authored definition of one pose layer on an [`AnimationGraph`].
#[derive(Clone, Debug)]
pub(super) struct AnimationLayerData {
	pub(super) name: String,
	pub(super) mask: BoneMask,
	pub(super) blend: LayerBlend,
	pub(super) space: PoseSpace,
	pub(super) target: LayerTarget,
}

/// A pose layer resolved against a graph's canonical skeleton, shared across every player of that graph.
pub(super) struct ResolvedPoseLayer {
	/// Affected skeleton nodes in ascending index (topological parent-before-child) order, with positive weights.
	nodes: Box<[(u32, f32)]>,
	blend: LayerBlend,
	space: PoseSpace,
	/// The object-space rest rotation of an aim layer's last node, which its aim measures from; `None` for other layers.
	aim_rest: Option<Orientation>,
	/// The axis a reach layer's middle node folds its limb about, in that node's own space; `None` for other layers.
	reach_axis: Option<UnitVector<ParentSpace>>,
}

/// Resolves `data`'s [`BoneMask`] against `skeleton` into a topological `(node_index, weight)` list.
pub(super) fn resolve_pose_layer(
	skeleton: &Skeleton,
	data: &AnimationLayerData,
) -> Result<ResolvedPoseLayer, AnimationGraphPlayerError> {
	let mut nodes: Box<[(u32, f32)]> = match &data.mask.entries {
		None => (0..skeleton.nodes.len()).map(|index| (index as u32, 1.0)).collect(),
		Some(entries) => {
			let mut weights = vec![0.0f32; skeleton.nodes.len()];
			let mut in_subtree = Vec::new();
			let lookup = |name: &str| {
				unique_node(skeleton, name).map_err(|lookup| match lookup {
					NodeLookup::Missing => AnimationGraphPlayerError::LayerNodeNotFound { name: name.into() },
					NodeLookup::Duplicate => AnimationGraphPlayerError::DuplicateLayerNodeName { name: name.into() },
				})
			};
			for entry in entries {
				match entry {
					MaskEntry::Node { name, weight } => {
						let index = lookup(name)?;
						weights[index] = *weight;
					}
					MaskEntry::Subtree { root, weight } => {
						let root_index = lookup(root)?;
						in_subtree.clear();
						in_subtree.resize(skeleton.nodes.len(), false);
						in_subtree[root_index] = true;
						weights[root_index] = *weight;
						// Skeleton validation guarantees every parent precedes its children.
						for index in (root_index + 1)..skeleton.nodes.len() {
							if let Some(parent) = skeleton.nodes[index].parent
								&& in_subtree[parent as usize]
							{
								in_subtree[index] = true;
								weights[index] = *weight;
							}
						}
					}
				}
			}
			weights
				.into_iter()
				.enumerate()
				.filter_map(|(index, weight)| (weight > 0.0).then_some((index as u32, weight)))
				.collect()
		}
	};

	let (mut aim_rest, mut reach_axis) = (None, None);
	match data.target {
		LayerTarget::Transforms => {}
		LayerTarget::Direction => aim_rest = Some(resolve_aim(skeleton, &mut nodes)?),
		LayerTarget::Point { axis } => {
			check_chain(skeleton, &nodes)?;
			// A node named twice leaves fewer than three.
			if nodes.len() != 3 {
				return Err(not_descendant(skeleton, nodes[nodes.len() - 1].0));
			}
			reach_axis = Some(axis);
		}
	}

	Ok(ResolvedPoseLayer {
		nodes,
		aim_rest,
		reach_axis,
		blend: data.blend,
		space: data.space,
	})
}

/// Fails unless each of `nodes` descends from the one before it, because only then does turning one carry the next.
fn check_chain(skeleton: &Skeleton, nodes: &[(u32, f32)]) -> Result<(), AnimationGraphPlayerError> {
	for pair in nodes.windows(2) {
		let (ancestor, node) = (pair[0].0, pair[1].0);
		let parent = |node: &u32| skeleton.nodes[*node as usize].parent;
		if !std::iter::successors(parent(&node), parent).any(|parent| parent == ancestor) {
			return Err(not_descendant(skeleton, node));
		}
	}
	Ok(())
}

fn not_descendant(skeleton: &Skeleton, node: u32) -> AnimationGraphPlayerError {
	AnimationGraphPlayerError::ChainNodeNotDescendant {
		name: skeleton.nodes[node as usize].name.clone().unwrap_or_default(),
	}
}

/// Makes the shares of an aim layer's `nodes` sum to one, and returns the object-space rest rotation of the last node.
fn resolve_aim(skeleton: &Skeleton, nodes: &mut [(u32, f32)]) -> Result<Orientation, AnimationGraphPlayerError> {
	check_chain(skeleton, nodes)?;
	let total: f32 = nodes.iter().map(|(_, share)| share).sum();
	for (_, share) in nodes.iter_mut() {
		*share /= total;
	}
	let last = nodes.last().expect("an aim layer's mask has a positive share").0;
	Ok(model_rotation(
		skeleton,
		|node| skeleton.nodes[node].rest_local.rotation,
		Some(last),
	))
}

/// Applies one resolved pose layer onto `pose` in place, in topological node order.
pub(super) fn apply_pose_layer(skeleton: &Skeleton, layer: &ResolvedPoseLayer, input: LayerPose, pose: &mut [LocalTransform]) {
	if !input.is_active() {
		return;
	}

	let additive_rotation = (layer.blend == LayerBlend::Additive)
		.then(|| input.rotation.map(|rotation| rotation.to_rotation_vector::<ParentSpace>()))
		.flatten();
	let needs_parent = layer.space == PoseSpace::Object
		&& (input.rotation.is_some() || (layer.blend == LayerBlend::Additive && input.translation.is_some()));

	for &(node, mask_weight) in &layer.nodes {
		let weight = (input.weight * mask_weight).clamp(0.0, 1.0);
		if weight <= 0.0 {
			continue;
		}
		let node_index = node as usize;
		let parent = needs_parent.then(|| model_rotation(skeleton, |n| pose[n].rotation, skeleton.nodes[node_index].parent));
		let local = &mut pose[node_index];

		if let Some(translation) = input.translation {
			match layer.blend {
				LayerBlend::Additive => {
					let delta = translation * weight;
					local.translation += match parent {
						Some(parent) => parent.inverse().rotate_vector(delta),
						None => delta,
					};
				}
				LayerBlend::Override => local.translation = Vector::lerp(local.translation, translation, weight),
			}
		}

		if let Some(rotation) = input.rotation {
			local.rotation = match (layer.blend, parent) {
				(LayerBlend::Additive, None) => local.rotation.compose(scaled_rotation(
					additive_rotation.expect("additive rotation vector is precomputed"),
					weight,
				)),
				(LayerBlend::Additive, Some(parent)) => {
					let delta = scaled_rotation(additive_rotation.expect("additive rotation vector is precomputed"), weight);
					parent.inverse().compose(delta.compose(parent.compose(local.rotation)))
				}
				(LayerBlend::Override, None) => local.rotation.slerp(rotation, weight),
				(LayerBlend::Override, Some(parent)) => parent
					.inverse()
					.compose(parent.compose(local.rotation).slerp(rotation, weight)),
			};
		}

		if let Some(scale) = input.scale {
			local.scale = match layer.blend {
				LayerBlend::Additive => additive_scale(local.scale, scale, weight),
				LayerBlend::Override => Scale::lerp(local.scale, scale, weight),
			};
		}
	}
}

/// Turns an aim layer's chain in `pose` so its last node points along the direction `input` names, by its weight.
///
/// `entity` is the orientation the entity has once it applied the step's root motion, which the world direction is
/// measured from. The node points where the object's forward, -Z, goes when the node turns from its rest rotation. The
/// clips may already point it part of the way, or past the direction, so the chain only makes up the difference.
pub(super) fn apply_aim_layer(
	skeleton: &Skeleton,
	layer: &ResolvedPoseLayer,
	input: LayerPose,
	entity: Orientation,
	pose: &mut [LocalTransform],
) {
	let (Some(direction), Some(rest), Some(&(last, _))) = (input.aim, layer.aim_rest, layer.nodes.last()) else {
		return;
	};
	let target: Vector = entity.inverse().rotate_vector(direction.into_vector());
	let posed = model_rotation(skeleton, |node| pose[node].rotation, Some(last));
	let current: Vector = posed.compose(rest.inverse()).rotate_vector(Vector::new(0.0, 0.0, -1.0));

	// Undo the current yaw, change the pitch, then apply the target yaw. The shortest rotation between the two
	// directions would tilt the head sideways instead.
	let pitch = |direction: Vector| direction.y().atan2(direction.x().hypot(direction.z()));
	let yaw = |direction: Vector| yaw_of_direction(direction.x(), direction.z());
	let current_yaw = yaw(current);
	// Straight up and down have no yaw, so the chain keeps the one it has.
	let target_yaw = if target.x().hypot(target.z()) > 1e-4 {
		yaw(target)
	} else {
		current_yaw
	};
	let pitched = Orientation::try_from_rotation_vector(Vector::<ParentSpace>::new(pitch(target) - pitch(current), 0.0, 0.0))
		.expect("the difference of two finite pitches is a valid rotation");
	let turn: Vector<ParentSpace> = yaw_rotation(target_yaw)
		.compose(pitched)
		.compose(yaw_rotation(-current_yaw))
		.to_rotation_vector();

	// Every node turns about the same object-space axis, so the shares add up to the whole turn at the last node.
	for &(node, share) in &layer.nodes {
		let parent = model_rotation(skeleton, |node| pose[node].rotation, skeleton.nodes[node as usize].parent);
		let local = &mut pose[node as usize];
		let delta = scaled_rotation(turn, share * input.weight);
		local.rotation = parent.inverse().compose(delta).compose(parent).compose(local.rotation);
	}
}

/// Turns a reach layer's limb in `pose` so its last node reaches the point `input` names, by its weight.
///
/// `entity` is where the entity stands once it applied the step's root motion, which the world point is measured from.
/// Only the first two nodes turn; what hangs from them, such as a wrist and its fingers, keeps its local pose.
pub(super) fn apply_reach_layer(
	skeleton: &Skeleton,
	layer: &ResolvedPoseLayer,
	input: LayerPose,
	entity: &Transform,
	pose: &mut [LocalTransform],
) {
	let (Some(point), Some(axis), &[(base, _), (middle, _), (end, _)]) = (input.reach, layer.reach_axis, &*layer.nodes) else {
		return;
	};
	let offset = entity.get_orientation().inverse().rotate_vector(point - entity.get_position());
	let target = Vector::new(
		offset.x() / entity.scale().x(),
		offset.y() / entity.scale().y(),
		offset.z() / entity.scale().z(),
	);
	let nodes = [base, middle, end].map(|node| object_transform(skeleton, pose, node as usize));
	let axis = nodes[1].rotation.rotate_vector(axis.into_vector());
	let [bend, swing] = reach(nodes.map(|node| node.translation), axis, target, input.weight);

	// The swing carries the middle node along with its parent, so each node only makes its own turn.
	for (node, turn) in [(middle, bend), (base, swing)] {
		let parent = model_rotation(skeleton, |node| pose[node].rotation, skeleton.nodes[node as usize].parent);
		let local = &mut pose[node as usize];
		local.rotation = parent.inverse().compose(turn).compose(parent).compose(local.rotation);
	}
}

/// Composes an additive scale `delta` onto `base` by `weight`, where identity scale `(1, 1, 1)` is a no-op.
fn additive_scale(base: Scale, delta: Scale, weight: f32) -> Scale {
	Scale::new(
		base.x() * (1.0 + (delta.x() - 1.0) * weight),
		base.y() * (1.0 + (delta.y() - 1.0) * weight),
		base.z() * (1.0 + (delta.z() - 1.0) * weight),
	)
}
