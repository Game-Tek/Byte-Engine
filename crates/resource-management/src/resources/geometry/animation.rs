use math::{Orientation, Scale, Vector};

use crate::{
	Reference, Link, Solver, resource,
	resources::ParentSpace,
	resources::geometry::skeleton::{LocalTransform, Skeleton, SkeletonModel, SkeletonNode},
	resource::solver::SolveError,
};

/// The `CubicTangents` struct stores the incoming and outgoing spline tangents of a [`Curve::CubicSpline`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct CubicTangents<T> {
	pub in_tangents: Box<[T]>,
	pub out_tangents: Box<[T]>,
}

/// The `Curve` enum provides the keyframes of one animated local-pose component for CPU pose evaluation.
///
/// Values have type `V` and cubic spline tangents have type `T`. Translation uses [`TranslationCurve`], scale uses
/// [`ScaleCurve`], and rotation uses [`RotationCurve`]. Importers build one, and consumers read it through
/// [`Self::times`] and [`Self::values`] or match its interpolation.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum Curve<V, T = V> {
	Step {
		times: Box<[f32]>,
		values: Box<[V]>,
	},
	Linear {
		times: Box<[f32]>,
		values: Box<[V]>,
	},
	CubicSpline {
		times: Box<[f32]>,
		values: Box<[V]>,
		tangents: Box<CubicTangents<T>>,
	},
}

/// Translation keyframes.
pub type TranslationCurve = Curve<Vector<ParentSpace>>;

/// Scale keyframes.
pub type ScaleCurve = Curve<Scale>;

/// Rotation keyframes. Cubic spline tangents are quaternion derivatives, so they are raw `[x, y, z, w]` components
/// rather than rotations.
pub type RotationCurve = Curve<Orientation, [f32; 4]>;

impl<V, T> Curve<V, T> {
	/// Returns the key times shared by every interpolation form.
	pub fn times(&self) -> &[f32] {
		match self {
			Self::Step { times, .. } | Self::Linear { times, .. } | Self::CubicSpline { times, .. } => times,
		}
	}

	/// Returns the key values shared by every interpolation form.
	pub fn values(&self) -> &[V] {
		match self {
			Self::Step { values, .. } | Self::Linear { values, .. } | Self::CubicSpline { values, .. } => values,
		}
	}

	/// Splits glTF-style interleaved `[in_tangent, value, out_tangent]` triplets into a cubic spline curve.
	///
	/// `map_value` converts each key value, such as normalizing rotations; tangents are kept as authored.
	pub fn cubic_spline_from_triplets<E>(
		times: Vec<f32>,
		triplets: &[[T; 3]],
		mut map_value: impl FnMut(T) -> Result<V, E>,
	) -> Result<Self, E>
	where
		T: Copy,
	{
		let mut in_tangents = Vec::with_capacity(triplets.len());
		let mut values = Vec::with_capacity(triplets.len());
		let mut out_tangents = Vec::with_capacity(triplets.len());

		for [incoming, value, outgoing] in triplets {
			in_tangents.push(*incoming);
			values.push(map_value(*value)?);
			out_tangents.push(*outgoing);
		}

		Ok(Self::CubicSpline {
			times: times.into_boxed_slice(),
			values: values.into_boxed_slice(),
			tangents: Box::new(CubicTangents {
				in_tangents: in_tangents.into_boxed_slice(),
				out_tangents: out_tangents.into_boxed_slice(),
			}),
		})
	}

}

/// The `CurveComponents` trait lets samplers read a curve value or tangent as its `N` raw components.
pub trait CurveComponents<const N: usize>: Copy {
	fn components(self) -> [f32; N];
}

impl CurveComponents<3> for Vector<ParentSpace> {
	fn components(self) -> [f32; 3] {
		self.to_array()
	}
}

impl CurveComponents<3> for Scale {
	fn components(self) -> [f32; 3] {
		self.to_array()
	}
}

impl CurveComponents<4> for Orientation {
	fn components(self) -> [f32; 4] {
		self.to_array()
	}
}

/// Rotation tangents are quaternion derivatives, which are already raw components.
impl CurveComponents<4> for [f32; 4] {
	fn components(self) -> [f32; 4] {
		self
	}
}

/// The `RootMotionDelta` struct carries a change in the root bone's translation and rotation from one moment to
/// another.
///
/// Clips store their whole travel in one as [`Animation::root_displacement`], and the animation graph player reports
/// each frame's travel to gameplay in one. Its default is [`Self::IDENTITY`].
#[derive(
	Clone,
	Copy,
	Debug,
	Default,
	PartialEq,
	serde::Serialize,
	serde::Deserialize,
	rkyv::Archive,
	rkyv::Serialize,
	rkyv::Deserialize,
)]
pub struct RootMotionDelta {
	/// Translation to apply in the skeleton root's parent space.
	pub translation: Vector<ParentSpace>,
	/// Rotation to apply after the previous root rotation.
	pub rotation: Orientation,
}

impl RootMotionDelta {
	/// The delta that preserves the current gameplay transform.
	pub const IDENTITY: Self = Self {
		translation: Vector::zero(),
		rotation: Orientation::identity(),
	};

	/// Calculates the shortest local transform delta between two sampled root poses.
	pub fn between(previous: LocalTransform, current: LocalTransform) -> Self {
		Self {
			translation: current.translation - previous.translation,
			rotation: current.rotation.compose(previous.rotation.inverse()),
		}
	}

	/// Composes this delta followed by `next`.
	///
	/// Translation remains in the skeleton root's parent space, so segment
	/// translations add directly. Use this to join root-motion segments across
	/// a looping clip boundary.
	pub fn then(self, next: Self) -> Self {
		Self {
			translation: self.translation + next.translation,
			rotation: next.rotation.compose(self.rotation),
		}
	}

	/// Blends two root-motion deltas for pose blending.
	pub fn blend(self, other: Self, factor: f32) -> Self {
		let factor = factor.clamp(0.0, 1.0);
		Self {
			translation: self.translation.lerp(other.translation, factor),
			rotation: self.rotation.nlerp(other.rotation, factor),
		}
	}
}

/// Calculates how far `root_bone` travels in the skeleton's object space from a clip's start to its end.
///
/// `nodes` is the skeleton the `tracks` target, and the tracks must be validated. Curves hold their first key before it
/// and their last key after it, and every interpolation passes through its keys, so the clip's start pose is each
/// curve's first value and its end pose is each curve's last value. Channels without a curve keep the rest pose. The
/// bone's ancestors are composed in, so a parent that moves the whole rig counts as travel.
fn root_displacement(nodes: &[SkeletonNode], root_bone: u32, tracks: &[NodeTrack]) -> RootMotionDelta {
	let start = object_space_key_pose(nodes, root_bone, tracks, |_| 0);
	let end = object_space_key_pose(nodes, root_bone, tracks, |count| count - 1);
	RootMotionDelta::between(start, end)
}

/// Composes `node` and its ancestors into the skeleton's object space from the keys `key` picks, given each curve's key
/// count.
fn object_space_key_pose(nodes: &[SkeletonNode], node: u32, tracks: &[NodeTrack], key: fn(usize) -> usize) -> LocalTransform {
	let local = |node: u32| {
		let mut transform = nodes[node as usize].rest_local;
		// Tracks ascend by node, so a binary search finds the node's track without a lookup table.
		if let Ok(track) = tracks.binary_search_by_key(&node, |track| track.node) {
			let track = &tracks[track];
			if let Some(values) = track.translation.as_ref().map(Curve::values) {
				transform.translation = values[key(values.len())];
			}
			if let Some(values) = track.rotation.as_ref().map(Curve::values) {
				transform.rotation = values[key(values.len())];
			}
			if let Some(values) = track.scale.as_ref().map(Curve::values) {
				transform.scale = values[key(values.len())];
			}
		}
		transform
	};
	let mut transform = local(node);
	let mut ancestor = nodes[node as usize].parent;
	while let Some(parent) = ancestor {
		transform = local(parent).compose(transform);
		ancestor = nodes[parent as usize].parent;
	}
	transform
}

/// The `NodeTrack` struct groups all animated local-pose curves for one skeleton node.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct NodeTrack {
	pub node: u32,
	pub translation: Option<TranslationCurve>,
	pub rotation: Option<RotationCurve>,
	pub scale: Option<ScaleCurve>,
}

/// The `ClipEvent` struct names a moment of a clip, such as a foot landing, so an animation graph can tell gameplay
/// when playback passes it.
///
/// Model sidecars author them with the `events` setting; see the
/// [assets reference](/docs/reference/assets#clip-events). The animation system fires them as
/// [events](/docs/reference/animation/animators#events).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ClipEvent {
	/// The event's name, which the engine gives no meaning.
	pub name: String,
	/// Seconds from the clip's start, in `[0, duration]`.
	pub time: f32,
}

/// The `Animation` struct supplies a validated clip to a CPU animation graph, with the ID of the skeleton it targets.
///
/// The clip names its skeleton without loading it, so clips that share a skeleton load it once: request
/// [`Self::skeleton`] as a [`Skeleton`] the first time a clip names it. The bake that stored the clip guarantees its
/// tracks target that skeleton's nodes in ascending order with valid curves.
#[derive(Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Animation {
	pub name: Option<String>,
	pub skeleton: Link<SkeletonModel>,
	pub duration: f32,
	/// The frames per second the clip was authored at, so code can address its moments by frame number. `None` when
	/// the source format does not record one, like glTF.
	pub frame_rate: Option<f32>,
	pub tracks: Vec<NodeTrack>,
	/// How far the skeleton's [root bone](Skeleton::root_bone) travels from the clip's start to its end, in the
	/// skeleton's object space. Divide its translation by [`Self::duration`] for the clip's average speed. `None`
	/// when the skeleton declares no root bone.
	pub root_displacement: Option<RootMotionDelta>,
	/// The clip's named moments, sorted by time.
	pub events: Vec<ClipEvent>,
}

super::super::impl_direct_resource!(Animation, "Animation", references = animation_references);

/// Lists the skeleton the clip animates.
fn animation_references(animation: &Animation) -> Vec<&str> {
	vec![animation.skeleton.id().as_str()]
}

impl Animation {
	/// Stores how far the referenced skeleton's root bone travels over the clip in [`Self::root_displacement`], or
	/// clears it when the skeleton declares no root bone.
	///
	/// Importers call it once [`Self::tracks`] target `skeleton`, the model [`Self::skeleton`] names, so a clip that
	/// shares another file's skeleton measures that skeleton's root bone.
	pub(crate) fn measure_root_displacement(&mut self, skeleton: &SkeletonModel) {
		self.root_displacement = skeleton
			.root_bone
			.map(|root_bone| root_displacement(&skeleton.nodes, root_bone, &self.tracks));
	}
}

#[cfg(test)]
mod tests {
	use math::{Orientation, Scale, Vector};

	use super::{Animation, NodeTrack, RootMotionDelta, RotationCurve, ScaleCurve, TranslationCurve, root_displacement};
	use crate::{
		ProcessedAsset, Link, ResourceId, Solver,
		resource::{WriteStorageBackend, storage_backend::MemoryStorageBackend},
		resources::{
			ParentSpace,
			geometry::skeleton::{SkeletonModel, tests::node},
		},
	};

	fn yaw(radians: f32) -> Orientation {
		Orientation::try_from_rotation_vector(Vector::<ParentSpace>::new(0.0, radians, 0.0)).unwrap()
	}

	fn assert_near(actual: impl IntoIterator<Item = f32>, expected: impl IntoIterator<Item = f32>) {
		let (actual, expected): (Vec<_>, Vec<_>) = (actual.into_iter().collect(), expected.into_iter().collect());
		assert!(
			actual
				.iter()
				.zip(&expected)
				.all(|(actual, expected)| (actual - expected).abs() < 1.0e-5),
			"{actual:?} is not near {expected:?}"
		);
	}

	#[test]
	fn root_displacement_measures_end_keys_through_the_bone_ancestors() {
		// An untracked grandparent offsets the rig, a parent turns it a quarter, and the root bone walks along its
		// parent's +Z between keys that start after the clip begins and end before it ends.
		let nodes = vec![
			node(Some("Offset"), None, [5.0, 0.0, 0.0]),
			node(Some("Rig"), Some(0), [0.0; 3]),
			node(Some("Root"), Some(1), [0.0, 1.0, 0.0]),
		];
		let quarter = yaw(std::f32::consts::FRAC_PI_2);
		let tracks = vec![
			NodeTrack {
				node: 1,
				translation: None,
				rotation: Some(RotationCurve::Step {
					times: Box::from([0.0]),
					values: Box::from([quarter]),
				}),
				scale: None,
			},
			NodeTrack {
				node: 2,
				translation: Some(TranslationCurve::Linear {
					times: Box::from([0.25, 0.75]),
					values: Box::from([Vector::new(0.0, 1.0, 0.0), Vector::new(0.0, 1.0, 2.0)]),
				}),
				rotation: Some(RotationCurve::Linear {
					times: Box::from([0.25, 0.75]),
					values: Box::from([Orientation::identity(), yaw(0.5)]),
				}),
				scale: None,
			},
		];

		let displacement = root_displacement(&nodes, 2, &tracks);

		// The walk turns with the parent, and the grandparent's fixed offset cancels out.
		assert_near(
			displacement.translation.to_array(),
			quarter.rotate_vector(Vector::<ParentSpace>::new(0.0, 0.0, 2.0)).to_array(),
		);
		assert_near(displacement.rotation.to_array(), yaw(0.5).to_array());
	}

	#[test]
	fn root_displacement_of_an_unanimated_bone_is_the_identity() {
		let nodes = vec![node(Some("Root"), None, [1.0, 2.0, 3.0])];

		assert_eq!(root_displacement(&nodes, 0, &[]), RootMotionDelta::IDENTITY);
	}
}
