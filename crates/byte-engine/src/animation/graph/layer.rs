//! Pose layers: masked additive and override transforms composed on top of a graph's evaluated pose before the global
//! pose is built.

use math::{Orientation, Scale, Vector};
use resource_management::resources::{
	ParentSpace,
	geometry::skeleton::{LocalTransform, Skeleton},
};

use super::AnimationGraphPlayerError;
use crate::animation::math::{NodeLookup, model_rotation, unique_node};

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
				weight: 0.0,
			},
		}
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

	/// Returns whether every authored weight is finite and within `0.0..=1.0` and an explicit mask is not empty.
	pub(super) fn is_valid(&self) -> bool {
		let Some(entries) = &self.entries else {
			return true;
		};
		if entries.is_empty() {
			return false;
		}
		entries.iter().all(|entry| {
			let (name, weight) = match entry {
				MaskEntry::Node { name, weight } => (name.as_str(), *weight),
				MaskEntry::Subtree { root, weight } => (root.as_str(), *weight),
			};
			!name.is_empty() && weight.is_finite() && (0.0..=1.0).contains(&weight)
		})
	}
}

/// The `AnimationLayerRequest` struct is a per-entity update for one pose layer on an [`super::AnimationGraph`].
///
/// Build one from an [`AnimationLayerId`], optionally adjust its weight or channels, and send it to an animator with
/// `world.set(request).on(handle)` or [`super::AnimationGraphPlayer::set_layer`].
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
	pub(super) weight: f32,
}

impl LayerPose {
	/// Returns whether this layer has a positive weight and at least one channel to apply.
	pub(super) fn is_active(self) -> bool {
		self.weight > 0.0 && (self.translation.is_some() || self.rotation.is_some() || self.scale.is_some())
	}
}

/// The authored definition of one pose layer on an [`AnimationGraph`].
#[derive(Clone, Debug)]
pub(super) struct AnimationLayerData {
	pub(super) name: String,
	pub(super) mask: BoneMask,
	pub(super) blend: LayerBlend,
	pub(super) space: PoseSpace,
}

/// A pose layer resolved against a graph's canonical skeleton, shared across every player of that graph.
pub(super) struct ResolvedPoseLayer {
	/// Affected skeleton nodes in ascending index (topological parent-before-child) order, with positive weights.
	nodes: Box<[(u32, f32)]>,
	blend: LayerBlend,
	space: PoseSpace,
}

/// Resolves `data`'s [`BoneMask`] against `skeleton` into a topological `(node_index, weight)` list.
pub(super) fn resolve_pose_layer(
	skeleton: &Skeleton,
	data: &AnimationLayerData,
) -> Result<ResolvedPoseLayer, AnimationGraphPlayerError> {
	let nodes = match &data.mask.entries {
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

	Ok(ResolvedPoseLayer {
		nodes,
		blend: data.blend,
		space: data.space,
	})
}

/// Applies one resolved pose layer onto `pose` in place, in topological node order.
pub(super) fn apply_pose_layer(
	skeleton: &Skeleton,
	layer: &ResolvedPoseLayer,
	input: LayerPose,
	pose: &mut [LocalTransform],
) {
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
		let parent = needs_parent
			.then(|| model_rotation(skeleton, |n| pose[n].rotation, skeleton.nodes[node_index].parent));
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
					let delta = scaled_rotation(
						additive_rotation.expect("additive rotation vector is precomputed"),
						weight,
					);
					parent.inverse().compose(delta.compose(parent.compose(local.rotation)))
				}
				(LayerBlend::Override, None) => slerp_orientation(local.rotation, rotation, weight),
				(LayerBlend::Override, Some(parent)) => {
					parent.inverse().compose(slerp_orientation(parent.compose(local.rotation), rotation, weight))
				}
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

/// Scales an axis-angle rotation vector by `weight` into a unit orientation.
fn scaled_rotation(vector: Vector<ParentSpace>, weight: f32) -> Orientation {
	Orientation::try_from_rotation_vector(vector * weight)
		.expect("a scaled finite rotation vector is a valid orientation")
}

/// Geodesic slerp from `from` to `to` by `weight` along the shortest path.
fn slerp_orientation(from: Orientation, to: Orientation, weight: f32) -> Orientation {
	from.compose(scaled_rotation(from.inverse().compose(to).to_rotation_vector(), weight))
}

/// Composes an additive scale `delta` onto `base` by `weight`, where identity scale `(1, 1, 1)` is a no-op.
fn additive_scale(base: Scale, delta: Scale, weight: f32) -> Scale {
	Scale::new(
		base.x() * (1.0 + (delta.x() - 1.0) * weight),
		base.y() * (1.0 + (delta.y() - 1.0) * weight),
		base.z() * (1.0 + (delta.z() - 1.0) * weight),
	)
}
