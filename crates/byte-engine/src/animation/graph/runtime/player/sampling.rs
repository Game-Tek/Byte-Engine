//! Sampling clips into poses: the resident clips a motion weighs, sampling them over spans and chains, and the root
//! motion they carry.

use super::*;

/// Removes extracted motion from a pose so the owning object applies it once: the root motion node keeps its
/// reference values on the extracted channels.
pub(super) fn remove_root_motion(root_motion: Option<RootMotionTarget>, pose: &mut [LocalTransform]) {
	let Some(root_motion) = root_motion else {
		return;
	};
	let local = &mut pose[root_motion.node];
	local.translation = root_motion
		.translation
		.select(root_motion.reference.translation, local.translation);
	if root_motion.rotation == RootMotionRotation::Full {
		local.rotation = root_motion.reference.rotation;
	}
}

/// The `ResidentClip` struct is one clip of a motion with its packed data already found in the pool, so a step that
/// samples the clip many times looks it up once. Build it with [`ResidentClip::new`], or a motion's weighted clips with
/// [`weighted_clips`], then pass it to [`sample_clip`] or [`sample_chain`].
#[derive(Clone, Copy)]
pub(super) struct ResidentClip<'a> {
	pub(super) binding: &'a ClipBinding,
	pub(super) packed: PackedAnimation<'a>,
	/// A matched clip's ground root database and the placement that puts its poses on that root, when it has one.
	pub(super) ground: Option<(PackedDatabase<'a>, &'a GroundPlacement)>,
	/// The turn in place the entity takes over from the clip, which its poses leave out.
	pub(super) turned: Option<TurnedBody<'a>>,
}

impl<'a> ResidentClip<'a> {
	/// Finds `binding`'s clip, and a matched clip's ground root database, in `pool`. `placement` is the clip's state's
	/// [`StateBinding::placement`], which only a matched clip reads.
	pub(super) fn new(binding: &'a ClipBinding, placement: Option<&'a GroundPlacement>, pool: &'a AnimationPool) -> Self {
		let packed = pool
			.resident(&binding.resource_id)
			.expect("a ready motion's clips must remain resident")
			.packed;
		let ground = binding.ground.as_ref().and_then(|ground| {
			let placement = placement?;
			let database = pool
				.resident_database(&ground.database)
				.expect("a ready matched motion's database must remain resident");
			Some((database, placement))
		});
		Self {
			binding,
			packed,
			ground,
			turned: None,
		}
	}
}

/// A motion's weighted clips, at most a blend's. The length is a literal because the compiler panics evaluating a
/// constant expression under the clips' lifetime; the assertion keeps it equal to [`BlendWeights::MAX`].
pub(super) type WeightedClips<'a> = smallvec::SmallVec<[(ResidentClip<'a>, f32); 3]>;
const _: () = assert!(BlendWeights::MAX == 3);

/// Finds each clip `motion` weighs in `pool`, with its weight, as `graph`'s binding resolved them. Pass the result to
/// [`sample_motion`]. `body` is the player's [`PlayerPose::body`], which only a turning one-shot turns.
pub(super) fn weighted_clips<'a>(
	motion: &RuntimeMotion,
	body: Option<u32>,
	graph: &'a AnimationGraph,
	pool: &'a AnimationPool,
) -> WeightedClips<'a> {
	let binding = motion.binding(graph);
	motion
		.weights
		.iter()
		.map(|(sample, weight)| {
			let mut clip = ResidentClip::new(&binding.clips[sample], binding.placement.as_ref(), pool);
			clip.turned = clip.binding.turn.as_ref().zip(body).map(|(path, node)| TurnedBody {
				path,
				skeleton: &graph.bound().skeleton,
				node,
			});
			(clip, weight)
		})
		.collect()
}

/// Samples one clip of a motion at `phase` into canonical-skeleton local transforms. A matched state's clip is placed
/// relative to its ground root at that time, and a turning one-shot's leaves out the turn it has made.
pub(super) fn sample_clip(clip: &ResidentClip<'_>, phase: f32, output: &mut [LocalTransform]) {
	let time = phase * clip.binding.duration;
	clip.packed.sample_pose(time, &clip.binding.targets, output);
	if let (Some((database, placement)), Some(ground)) = (clip.ground, &clip.binding.ground) {
		matched::place_on_ground(output, placement, database.ground_at(ground.clip, time));
	}
	if let Some(turned) = clip.turned {
		turned.turn_back(phase, output);
	}
}

/// Samples the root chain's nodes of one clip of a motion at `phase` into `output`, one transform per chain node.
pub(super) fn sample_chain(clip: &ResidentClip<'_>, phase: f32, nodes: &[u32], output: &mut [LocalTransform]) {
	clip.packed
		.sample_nodes(phase * clip.binding.duration, &clip.binding.targets, nodes, output);
}

/// Samples `motion` at its phase into `current`, and `interval` before it into `previous`, so the two measure its
/// velocity there.
///
/// Nothing comes before a clip's start, so there the span after it measures the velocity, mirrored to before.
pub(super) fn sample_span(
	motion: &RuntimeMotion,
	body: Option<u32>,
	graph: &AnimationGraph,
	interval: MediaTime,
	pool: &AnimationPool,
	scratch: &mut PoseScratch,
	previous: &mut [LocalTransform],
	current: &mut [LocalTransform],
) {
	let duration = motion.duration(motion.samples(graph));
	let span = if duration > 0.0 {
		interval.as_seconds_f32() / duration
	} else {
		0.0
	};
	let clips = weighted_clips(motion, body, graph, pool);
	sample_motion(&clips, motion.phase, &mut scratch.blend_poses, current);
	if motion.phase >= span {
		sample_motion(&clips, motion.phase - span, &mut scratch.blend_poses, previous);
		return;
	}
	let later = &mut scratch.loop_start[..current.len()];
	sample_motion(&clips, (motion.phase + span).min(1.0), &mut scratch.blend_poses, later);
	for ((previous, later), current) in previous.iter_mut().zip(&*later).zip(&*current) {
		*previous = shifted_sample(*current, *later, current);
	}
}

/// Samples a motion's weighted `clips`, from [`weighted_clips`], at `phase`, mixing a blend's clips through
/// `blend_poses`.
pub(super) fn sample_motion(
	clips: &[(ResidentClip<'_>, f32)],
	phase: f32,
	blend_poses: &mut [Vec<LocalTransform>; BlendWeights::MAX],
	output: &mut [LocalTransform],
) {
	// One weighted clip, a clip state's or a blend's at one of its samples, samples straight into the output.
	if let [(clip, _)] = clips {
		sample_clip(clip, phase, output);
		return;
	}

	let nodes = output.len();
	let mut weights = [0.0; BlendWeights::MAX];
	let mut count = 0;
	for (clip, weight) in clips {
		sample_clip(clip, phase, &mut blend_poses[count][..nodes]);
		weights[count] = *weight;
		count += 1;
	}
	let [first, second, third] = blend_poses;
	let poses = [&first[..nodes], &second[..nodes], &third[..nodes]];
	blend_local_poses(&poses[..count], &weights[..count], output);
}

/// The `RootChain` struct holds the nodes root motion measures, the root motion node and its ancestors, and their
/// transforms at the moments one root delta measures between.
///
/// A root delta composes only these nodes, so measuring one clip's travel samples them alone instead of whole poses.
pub(super) struct RootChain {
	/// The root motion node, then each ancestor up to the skeleton's root. Empty without root motion.
	pub(super) nodes: Box<[u32]>,
	pub(super) previous: Box<[LocalTransform]>,
	pub(super) current: Box<[LocalTransform]>,
	pub(super) loop_start: Box<[LocalTransform]>,
	pub(super) loop_end: Box<[LocalTransform]>,
}

impl RootChain {
	/// Collects the chain of `root_motion`'s node in `skeleton`, and sizes its buffers.
	pub(super) fn new(skeleton: &Skeleton, root_motion: Option<RootMotionTarget>) -> Self {
		let nodes: Box<[u32]> = std::iter::successors(root_motion.map(|root_motion| root_motion.node as u32), |&node| {
			skeleton.nodes[node as usize].parent
		})
		.collect();
		let buffer = || vec![LocalTransform::identity(); nodes.len()].into_boxed_slice();
		Self {
			previous: buffer(),
			current: buffer(),
			loop_start: buffer(),
			loop_end: buffer(),
			nodes,
		}
	}
}

/// Calculates a motion's root delta since its previous phase.
///
/// A single clip measures between its retained `previous` and `current` poses. A blend measures each weighted clip
/// on its own and mixes the deltas by weight: the blended pose's root can jump when the weights change, but each
/// clip's own travel cannot. Either way, only the root chain's nodes are read or sampled.
pub(super) fn motion_root_delta(
	root_motion: Option<RootMotionTarget>,
	chain: &mut RootChain,
	motion: &RuntimeMotion,
	samples: &[ClipBinding],
	previous: &[LocalTransform],
	current: &[LocalTransform],
	wrapped_loops: usize,
	pool: &AnimationPool,
) -> RootMotionDelta {
	let Some(root_motion) = root_motion else {
		return RootMotionDelta::IDENTITY;
	};
	// A matched state's clip moves the entity as its ground root moves, whatever the root motion node does.
	if let Some(ground) = samples.first().and_then(|sample| sample.ground.as_ref()) {
		let clip = playing_clip(motion);
		let duration = samples[clip].duration;
		let database = pool
			.resident_database(&ground.database)
			.expect("a ready matched motion's database must remain resident");
		let at = |phase: f32| database.ground_at(clip, phase * duration);
		// Past a looping clip's wraps, the ground root continues by its cycle.
		return matched::ground_delta(at(motion.previous_phase), at(motion.phase + wrapped_loops as f32));
	}
	if let [sample] = samples {
		// A single clip's poses are already sampled, so the chain copies its links from them.
		for (link, &node) in chain.nodes.iter().enumerate() {
			chain.previous[link] = previous[node as usize];
			chain.current[link] = current[node as usize];
		}
		// A matched clip returned above, so no clip here reads a ground placement.
		return clip_root_delta(root_motion, chain, || ResidentClip::new(sample, None, pool), wrapped_loops);
	}

	let mut mixed: Option<(RootMotionDelta, f32)> = None;
	for (sample, weight) in motion.weights.iter() {
		let clip = ResidentClip::new(&samples[sample], None, pool);
		sample_chain(&clip, motion.previous_phase, &chain.nodes, &mut chain.previous);
		sample_chain(&clip, motion.phase, &chain.nodes, &mut chain.current);
		let delta = clip_root_delta(root_motion, chain, || clip, wrapped_loops);
		// Folding each delta in by its share of the weight so far gives the weighted mean.
		mixed = Some(match mixed {
			None => (delta, weight),
			Some((sum, total)) => (sum.blend(delta, weight / (total + weight)), total + weight),
		});
	}
	mixed.map_or(RootMotionDelta::IDENTITY, |(delta, _)| delta)
}

/// Calculates one clip's root delta between the chain's previous and current transforms, preserving forward progress
/// across loop boundaries.
///
/// A clip that wrapped samples its chain at both ends, to join the travel up to its end, any whole loops, and the
/// travel from its start. Only then does it call `clip` for the clip to sample.
pub(super) fn clip_root_delta<'a>(
	root_motion: RootMotionTarget,
	chain: &mut RootChain,
	clip: impl FnOnce() -> ResidentClip<'a>,
	wrapped_loops: usize,
) -> RootMotionDelta {
	let previous = object_space_root(root_motion, &chain.previous);
	let current = object_space_root(root_motion, &chain.current);
	if wrapped_loops == 0 {
		return RootMotionDelta::between(previous, current);
	}

	// Sample the clip ends only for a loop crossing. This keeps the common
	// steady-state path to one clip sample while preserving forward root motion.
	let clip = clip();
	sample_chain(&clip, 1.0, &chain.nodes, &mut chain.loop_end);
	sample_chain(&clip, 0.0, &chain.nodes, &mut chain.loop_start);
	let end = object_space_root(root_motion, &chain.loop_end);
	let start = object_space_root(root_motion, &chain.loop_start);

	let mut delta = RootMotionDelta::between(previous, end);
	let full_loop = RootMotionDelta::between(start, end);
	for _ in 1..wrapped_loops {
		delta = delta.then(full_loop);
	}
	delta.then(RootMotionDelta::between(start, current))
}

/// Returns the root motion node's transform in the owning object's space, with only its extracted channels.
///
/// `chain` holds the local transforms of the root motion node and each ancestor up to the skeleton's root. Replacing
/// the unselected channels with their reference values before composing lets the selected local axes inherit
/// authored parent scale and rotation, while pose-only hip motion cannot leak into the owning object.
pub(super) fn object_space_root(root_motion: RootMotionTarget, chain: &[LocalTransform]) -> LocalTransform {
	let (node, ancestors) = chain.split_first().expect("a root chain starts with the root motion node");
	ancestors
		.iter()
		.fold(extracted_root_transform(root_motion, *node), |result, ancestor| {
			ancestor.compose(result)
		})
}

/// Keeps selected root-motion channels and restores all other channels to the reference pose.
pub(super) fn extracted_root_transform(root_motion: RootMotionTarget, mut transform: LocalTransform) -> LocalTransform {
	transform.translation = root_motion
		.translation
		.select(transform.translation, root_motion.reference.translation);
	if root_motion.rotation == RootMotionRotation::None {
		transform.rotation = root_motion.reference.rotation;
	}
	transform
}
