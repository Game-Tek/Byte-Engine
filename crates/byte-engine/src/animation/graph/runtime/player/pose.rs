//! A player's pose: sampling the playing motion and transition, blending them, and applying root motion and pose
//! layers.

use super::*;
use crate::animation::math::object_transform;

impl PlayerPose {
	/// Allocates sampling buffers once from the canonical rest pose.
	pub(super) fn new(
		target: &Skeleton,
		root_motion: Option<RootMotionSettings<'_>>,
	) -> Result<Self, AnimationGraphPlayerError> {
		let root_motion = resolve_root_motion_target(target, root_motion)?;
		let root_chain = RootChain::new(target, root_motion);
		let node_count = target.nodes.len();
		let rest_pose: Vec<_> = target.nodes.iter().map(|node| node.rest_local).collect();
		let mut global_pose = Vec::with_capacity(node_count);
		write_global_pose(target, &rest_pose, &mut global_pose);

		Ok(Self {
			root_motion,
			body: match root_motion {
				Some(root_motion) if root_motion.rotation == RootMotionRotation::Full => None,
				Some(root_motion) => Some(root_motion.node as u32),
				None => Some(0),
			},
			pivot: root_motion.map_or(Vector::zero(), |root_motion| {
				let rest = object_transform(target, &rest_pose, root_motion.node).translation;
				root_motion.translation.select(rest, Vector::zero())
			}),
			active_previous: rest_pose.clone(),
			active_current: rest_pose.clone(),
			destination_previous: rest_pose.clone(),
			destination_current: rest_pose.clone(),
			root_chain,
			local_previous: rest_pose.clone(),
			layered_pose: rest_pose.clone(),
			local_pose: rest_pose,
			global_pose,
			inertializer: PoseInertializer::new(node_count),
			settling: false,
			events: StepEvents::default(),
		})
	}

	/// Samples `motion` at `phase` into the active or destination pose.
	pub(super) fn sample(&mut self, motion: &RuntimeMotion, phase: f32, evaluation: &mut Evaluation<'_, '_>, into: Sampled) {
		let output = match into {
			Sampled::Active => &mut self.active_current,
			Sampled::Destination => &mut self.destination_current,
		};
		let clips = weighted_clips(motion, self.body, evaluation.graph, evaluation.pool);
		sample_motion(&clips, phase, &mut evaluation.scratch.blend_poses, output);
	}

	/// Returns `motion`'s root delta since its previous phase. `poses` selects the retained poses it played between.
	pub(super) fn root_delta(
		&mut self,
		motion: &RuntimeMotion,
		samples: &[ClipBinding],
		wrapped_loops: usize,
		pool: &AnimationPool,
		poses: Sampled,
	) -> RootMotionDelta {
		let (previous, current) = match poses {
			Sampled::Active => (&self.active_previous, &self.active_current),
			Sampled::Destination => (&self.destination_previous, &self.destination_current),
		};
		let delta = motion_root_delta(
			self.root_motion,
			&mut self.root_chain,
			motion,
			samples,
			previous,
			current,
			wrapped_loops,
			pool,
		);
		if self.hands_over_turn(samples) {
			turned_delta(delta, motion, samples, self.pivot)
		} else {
			delta
		}
	}

	/// Returns whether the entity takes over a turn that a state's bound clips make in place.
	pub(super) fn hands_over_turn(&self, samples: &[ClipBinding]) -> bool {
		self.body.is_some() && samples.first().is_some_and(|sample| sample.turn.is_some())
	}

	/// Advances `motion` by `delta` and returns how many times it wrapped. With a `scale`, also records the events it
	/// passed, weighed by it; a transition's lighter side passes `None` and fires nothing.
	fn play(&mut self, motion: &mut RuntimeMotion, samples: &[ClipBinding], delta: MediaTime, scale: Option<f32>) -> usize {
		let first = !motion.started;
		let wraps = motion.advance(samples, delta);
		if let Some(scale) = scale {
			motion.fire(samples, wraps, first, scale, &mut self.events);
		}
		wraps
	}

	/// Returns the clip events this frame's advances passed, in playback order.
	pub(super) fn events(&self) -> &[FiredEvent] {
		self.events.as_slice()
	}

	/// Samples the playing motion into the retained visual pose and extracts its root motion.
	pub(super) fn advance_active(
		&mut self,
		active: &mut RuntimeMotion,
		samples: &[ClipBinding],
		delta: MediaTime,
		evaluation: &mut Evaluation<'_, '_>,
	) -> RootMotionDelta {
		let wrapped_loops = self.play(active, samples, delta, Some(1.0));
		std::mem::swap(&mut self.active_previous, &mut self.active_current);
		self.sample(active, active.phase, evaluation, Sampled::Active);
		let root_motion = self.root_delta(active, samples, wrapped_loops, evaluation.pool, Sampled::Active);
		if self.settling {
			self.inertializer.apply(&self.active_current, delta, &mut self.local_pose);
			self.settling = self.inertializer.is_active();
		} else {
			self.local_pose.copy_from_slice(&self.active_current);
		}
		// A matched state's pose keeps every root motion channel: its ground root places it.
		if !is_matched(samples) {
			remove_root_motion(self.root_motion, &mut self.local_pose);
		}
		root_motion
	}

	/// Starts playing `switched`, a matched state's found frame, from the end of this step: samples it at its time and
	/// `interval` before, and inertializes from the pose this step reached over `blend`.
	///
	/// The next step's root motion measures from the found frame's sample.
	pub(super) fn begin_switch(
		&mut self,
		switched: &RuntimeMotion,
		interval: MediaTime,
		blend: MediaTime,
		evaluation: &mut Evaluation<'_, '_>,
	) {
		sample_span(
			switched,
			self.body,
			evaluation.graph,
			interval,
			evaluation.pool,
			evaluation.scratch,
			&mut self.active_previous,
			&mut self.active_current,
		);
		self.settling = blend > MediaTime::ZERO && interval > MediaTime::ZERO;
		if self.settling {
			self.inertializer.begin(
				&self.local_previous,
				&self.local_pose,
				&self.active_previous,
				&self.active_current,
				interval,
				blend,
			);
		}
	}

	/// Starts inertializing from the pose posted last, and its velocity over `interval`, into `destination` sampled at
	/// its phase and `interval` before it, over `duration`. A blend into or out of a matched state starts this way.
	///
	/// A destination that isn't matched has its root motion removed first, so the blend moves between poses as shown.
	pub(super) fn begin_visual_blend(
		&mut self,
		destination: &RuntimeMotion,
		samples: &[ClipBinding],
		interval: MediaTime,
		duration: MediaTime,
		evaluation: &mut Evaluation<'_, '_>,
	) {
		self.settling = false;
		sample_span(
			destination,
			self.body,
			evaluation.graph,
			interval,
			evaluation.pool,
			evaluation.scratch,
			&mut self.destination_previous,
			&mut self.destination_current,
		);
		// Without a velocity to measure, the pose posted last stands still.
		let (source_previous, interval) = if interval > MediaTime::ZERO {
			(&self.local_previous, interval)
		} else {
			(&self.local_pose, MediaTime::from_seconds_f32(1.0e-3))
		};
		let (previous, current): (&[LocalTransform], &[LocalTransform]) = if is_matched(samples) {
			(&self.destination_previous, &self.destination_current)
		} else {
			let nodes = self.local_pose.len();
			let PoseScratch {
				loop_start, loop_end, ..
			} = &mut *evaluation.scratch;
			let (previous, current) = (&mut loop_start[..nodes], &mut loop_end[..nodes]);
			previous.copy_from_slice(&self.destination_previous);
			current.copy_from_slice(&self.destination_current);
			remove_root_motion(self.root_motion, previous);
			remove_root_motion(self.root_motion, current);
			(previous, current)
		};
		self.inertializer
			.begin(source_previous, &self.local_pose, previous, current, interval, duration);
	}

	/// Starts inertializing from the pose a step reached at a hand-over into `destination`, a matched state, which
	/// then plays `leftover` of the step. `played` is the part of the step before the hand-over.
	pub(super) fn begin_visual_handover(
		&mut self,
		destination: &mut RuntimeMotion,
		samples: &[ClipBinding],
		played: MediaTime,
		leftover: MediaTime,
		blend: MediaTime,
		evaluation: &mut Evaluation<'_, '_>,
	) -> RootMotionDelta {
		self.begin_visual_blend(destination, samples, played, blend, evaluation);
		let wrapped_loops = self.play(destination, samples, leftover, Some(1.0));
		std::mem::swap(&mut self.destination_previous, &mut self.destination_current);
		self.sample(destination, destination.phase, evaluation, Sampled::Destination);
		let root_motion = self.root_delta(destination, samples, wrapped_loops, evaluation.pool, Sampled::Destination);
		self.inertializer
			.apply(&self.destination_current, leftover, &mut self.local_pose);
		root_motion
	}

	/// Blends both transition motions and retains the destination samples when blending completes.
	pub(super) fn advance_transition(
		&mut self,
		transition: &mut ActiveTransition,
		delta: MediaTime,
		evaluation: &mut Evaluation<'_, '_>,
	) -> RootMotionDelta {
		let graph = evaluation.graph;
		let (source_samples, destination_samples) = (transition.source.samples(graph), transition.destination.samples(graph));
		// The side that weighs more as the step starts fires its events, weighed by its share of the blend.
		let progress = if transition.duration == MediaTime::ZERO {
			1.0
		} else {
			(transition.elapsed.as_seconds_f32() / transition.duration.as_seconds_f32()).clamp(0.0, 1.0)
		};
		let (source_scale, destination_scale) = if progress < 0.5 {
			(Some(1.0 - progress), None)
		} else {
			(None, Some(progress))
		};
		let source_wrapped_loops = self.play(&mut transition.source, source_samples, delta, source_scale);
		let destination_wrapped_loops = self.play(&mut transition.destination, destination_samples, delta, destination_scale);
		std::mem::swap(&mut self.active_previous, &mut self.active_current);
		std::mem::swap(&mut self.destination_previous, &mut self.destination_current);
		self.sample(&transition.source, transition.source.phase, evaluation, Sampled::Active);
		self.sample(
			&transition.destination,
			transition.destination.phase,
			evaluation,
			Sampled::Destination,
		);
		let pool = evaluation.pool;

		let source_root_motion = self.root_delta(
			&transition.source,
			source_samples,
			source_wrapped_loops,
			pool,
			Sampled::Active,
		);
		let destination_root_motion = self.root_delta(
			&transition.destination,
			destination_samples,
			destination_wrapped_loops,
			pool,
			Sampled::Destination,
		);

		let duration = transition.duration;
		self.settling = false;
		// A blend as shown moves toward the destination with its root motion removed, unless it is matched.
		let visual = is_visual(source_samples, destination_samples);
		let nodes = self.local_pose.len();
		let shown = &mut evaluation.scratch.loop_end[..nodes];
		let destination: &[LocalTransform] = if visual && !is_matched(destination_samples) {
			shown.copy_from_slice(&self.destination_current);
			remove_root_motion(self.root_motion, shown);
			shown
		} else {
			&self.destination_current
		};
		// How far this frame takes the blend, which starts from the poses this frame samples.
		let mut blended = delta;
		if duration == MediaTime::ZERO {
			self.local_pose.copy_from_slice(destination);
		} else if delta == MediaTime::ZERO && !transition.begun {
			// Inertialization needs a non-zero sample interval to derive velocities.
			// Keep the source pose for this zero-time tick and begin next advance.
			self.local_pose.copy_from_slice(&self.active_current);
		} else {
			if !transition.begun {
				self.inertializer.begin(
					&self.active_previous,
					&self.active_current,
					&self.destination_previous,
					&self.destination_current,
					delta,
					duration,
				);
				transition.begun = true;
				// The offsets are measured at the end of this frame, so the blend starts there: decaying them over
				// this frame too would move the pose by a frame of decay in a single step.
				blended = MediaTime::ZERO;
			}
			self.inertializer.apply(destination, blended, &mut self.local_pose);
		}

		transition.elapsed = (transition.elapsed + blended).min(duration);
		let transition_factor = if duration == MediaTime::ZERO {
			1.0
		} else {
			(transition.elapsed.as_seconds_f32() / duration.as_seconds_f32()).clamp(0.0, 1.0)
		};
		if !visual {
			remove_root_motion(self.root_motion, &mut self.local_pose);
		}

		if transition.elapsed == duration {
			self.active_previous.copy_from_slice(&self.destination_current);
			self.active_current.copy_from_slice(&self.destination_current);
		}
		// A finished one-shot holds its last pose and no longer moves, so the destination carries all root motion.
		if transition.source.is_finished() {
			destination_root_motion
		} else {
			let blended = source_root_motion.blend(destination_root_motion, transition_factor);
			if self.hands_over_turn(destination_samples) {
				// The pose blends toward a destination that leaves out all of its turn, so the entity makes all of it,
				// not only the blend's share.
				let source = source_root_motion.blend(RootMotionDelta::IDENTITY, transition_factor);
				RootMotionDelta {
					rotation: destination_root_motion.rotation.compose(source.rotation),
					..blended
				}
			} else {
				blended
			}
		}
	}

	/// Starts inertializing from the motion that just handed over, a finished one-shot or a source at its wait point,
	/// into `destination`, which then plays `leftover` of this frame.
	///
	/// Samples each motion over one frame at its current weights to measure its velocity without a gait change
	/// being divided by the fraction of the frame left before the hand-over.
	pub(super) fn begin_handover_blend(
		&mut self,
		source: &RuntimeMotion,
		destination: &mut RuntimeMotion,
		delta: MediaTime,
		leftover: MediaTime,
		blend: MediaTime,
		evaluation: &mut Evaluation<'_, '_>,
	) -> RootMotionDelta {
		// The source can finish only microseconds into this frame. Its retained previous pose has last frame's
		// weights, so dividing their difference by that remainder invents extreme velocities when a gait changes.
		// Use a full-frame span at the current weights for both motions, kept within one cycle to avoid root wraps.
		let interval = delta;
		// The source stopped at the hand-over moment, so the offset must compare it with the destination at that same
		// moment, where it starts, not after it plays the leftover, or the destination's own travel would count as an
		// offset. Spans of a clip are measured within one cycle: looping clips need not be continuous across their wrap
		// in local space (the root travels), so a span across it would invent a huge jump. The starting pose is the one
		// the destination reaches less its travel over the leftover, which keeps it continuous with that pose even when
		// a loop wraps on the way, and the velocity span then moves onto it.
		let start = destination.phase;
		let samples = destination.samples(evaluation.graph);
		let duration = destination.duration(samples);
		let within_cycle = |time: MediaTime| {
			if duration > 0.0 {
				let span = (time.as_seconds_f32() / duration).min(1.0);
				let later = (start + span).clamp(span, 1.0);
				(later - span, later)
			} else {
				(start, start)
			}
		};
		let wrapped_loops = self.play(destination, samples, leftover, Some(1.0));
		self.sample(destination, destination.phase, evaluation, Sampled::Destination);
		let pool = evaluation.pool;
		let PoseScratch {
			blend_poses,
			loop_start,
			loop_end,
		} = &mut *evaluation.scratch;
		// The scratch spans hold as many transforms as this skeleton has nodes.
		let nodes = self.local_pose.len();
		let (loop_start, loop_end) = (&mut loop_start[..nodes], &mut loop_end[..nodes]);
		let source_samples = source.samples(evaluation.graph);
		let source_duration = source.duration(source_samples);
		let span = if source_duration > 0.0 {
			(interval.as_seconds_f32() / source_duration).min(1.0)
		} else {
			0.0
		};
		let later = source.phase.clamp(span, 1.0);
		let source_clips = weighted_clips(source, self.body, evaluation.graph, pool);
		sample_motion(&source_clips, later - span, blend_poses, loop_start);
		sample_motion(&source_clips, later, blend_poses, loop_end);
		for (((previous, earlier), later), current) in self
			.active_previous
			.iter_mut()
			.zip(&*loop_start)
			.zip(&*loop_end)
			.zip(&self.active_current)
		{
			*previous = shifted_sample(*earlier, *later, current);
		}
		// The loop buffers only serve root motion, which is measured below, so they hold spans until then.
		let (earlier, later) = within_cycle(leftover);
		let clips = weighted_clips(destination, self.body, evaluation.graph, pool);
		sample_motion(&clips, earlier, blend_poses, loop_start);
		sample_motion(&clips, later, blend_poses, loop_end);
		for ((earlier, later), current) in loop_start.iter_mut().zip(&*loop_end).zip(&self.destination_current) {
			*earlier = shifted_sample(*earlier, *later, current);
		}
		let (earlier, later) = within_cycle(interval);
		sample_motion(&clips, earlier, blend_poses, &mut self.destination_previous);
		sample_motion(&clips, later, blend_poses, loop_end);
		for ((previous, later), starting) in self.destination_previous.iter_mut().zip(&*loop_end).zip(&*loop_start) {
			*previous = shifted_sample(*previous, *later, starting);
		}
		self.inertializer.begin(
			&self.active_previous,
			&self.active_current,
			&self.destination_previous,
			loop_start,
			interval,
			blend,
		);
		// Root motion runs from where the destination starts, which replaces the earlier sample the inertializer no
		// longer needs.
		sample_motion(&clips, start, blend_poses, &mut self.destination_previous);
		let root_motion = self.root_delta(destination, samples, wrapped_loops, pool, Sampled::Destination);

		self.inertializer
			.apply(&self.destination_current, leftover, &mut self.local_pose);
		self.settling = false;
		remove_root_motion(self.root_motion, &mut self.local_pose);
		root_motion
	}

	/// Keeps the pose shown last frame as the previous one before this frame writes a new pose.
	pub(super) fn begin_frame(&mut self) {
		std::mem::swap(&mut self.local_pose, &mut self.local_previous);
		self.events.clear();
	}

	/// Shows last frame's pose again when no clip is ready to sample.
	pub(super) fn hold_frame(&mut self) {
		self.local_pose.copy_from_slice(&self.local_previous);
	}

	/// Starts inertializing from the pose on screen, moving over `interval`, toward the sampled destination.
	pub(super) fn begin_from_display(&mut self, interval: MediaTime, duration: MediaTime) {
		self.inertializer.begin(
			&self.local_previous,
			&self.local_pose,
			&self.destination_previous,
			&self.destination_current,
			interval,
			duration,
		);
	}

	/// Restores the rest pose of the canonical skeleton `skeleton` while no clip is ready.
	pub(super) fn write_rest_pose(&mut self, skeleton: &Skeleton) {
		for (output, node) in self.local_pose.iter_mut().zip(&skeleton.nodes) {
			*output = node.rest_local;
		}
		self.write_global_pose(skeleton);
	}

	/// Applies active pose layers on the frame's visual pose and builds the global pose over the canonical `skeleton`.
	///
	/// `entity` is where the entity stands after the step's root motion; aim and reach layers wait until it's known.
	pub(super) fn write_visual_pose(
		&mut self,
		skeleton: &Skeleton,
		layers: &[ResolvedPoseLayer],
		inputs: &[Option<LayerPose>],
		entity: Option<&Transform>,
	) {
		if !inputs.iter().any(|input| input.is_some_and(LayerPose::is_active)) {
			self.write_global_pose(skeleton);
			return;
		}
		self.layered_pose.copy_from_slice(&self.local_pose);
		for (layer, input) in layers.iter().zip(inputs) {
			if let Some(input) = *input {
				apply_pose_layer(skeleton, layer, input, &mut self.layered_pose);
				if let Some(entity) = entity {
					apply_aim_layer(skeleton, layer, input, entity.get_orientation(), &mut self.layered_pose);
					apply_reach_layer(skeleton, layer, input, entity, &mut self.layered_pose);
				}
			}
		}
		write_global_pose(skeleton, &self.layered_pose, &mut self.global_pose);
	}

	/// Updates the borrowed global pose over the canonical `skeleton` after local sampling.
	pub(super) fn write_global_pose(&mut self, skeleton: &Skeleton) {
		write_global_pose(skeleton, &self.local_pose, &mut self.global_pose);
	}
}
