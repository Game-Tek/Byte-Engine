use std::{cmp::Ordering, ops::Range, time::Instant};

use math::{AABB, Scale, Vector, collision::ray_aabb_intersection};
use utils::{StableVec, StableVecHandle, hash::HashMap};

use crate::{
	core::{
		execution::alley::{Alley, ConcreteLane, Lane as _, LaneOwned, LaneRanges, Stage},
		factory::{CreateMessage, Factory},
		handle::Handle,
		messaging::channel::{Channel, DefaultChannel},
		messaging::listener::{DefaultListener, Listener},
		messaging::message::DeleteMessage,
	},
	simulation::physics::{
		OverlapEvent, RayHit, RayQuery, RayQueryResponse,
		body::{Body, BodyTypes},
		constraint::Constraint,
		dynabit::{
			body::{PhysicsBody, Rest, bodies_overlap, intersect, takes_search},
			constraint::Constraints,
			contact::{Contact, ContactPart, Contacts, Mobility},
			kinematic::Mover,
			recycle::{self, Manifold, ManifoldPart},
			sleep::{Sleep, WAKE_SPEED},
			solver::{self, ContactSolver, WideContact},
			step_lanes::StepLanes,
			work_shares::WorkShares,
		},
		epa::ContactScratch,
		intersection::SweepBounds,
	},
	simulation::space::transform::{Transform, TransformationUpdate},
	simulation::time::{MediaTime, Time},
};

/// Minimum contacts per batch to justify a parallel barrier stage (smaller batches solve faster serially).
const SHARED_BATCH_CONTACTS: usize = 32;

/// Margin (meters) around sleeping bodies for waking on nearby movement or disturbance (catches supports falling away).
const WAKE_REACH: f32 = 0.05;

/// The `World` struct owns Dynabit simulation state and synchronizes it with entity handles.
pub struct World {
	/// The bodies, by slot. Lanes change them side by side, each the bodies in its own range of the slots.
	bodies: LaneRanges<StableVec<PhysicsBody>>,
	gravity: Vector,
	body_listener: DefaultListener<CreateMessage<Body>>,
	constraint_listener: DefaultListener<CreateMessage<Constraint>>,
	/// Deletions of any entity. The world removes the body and the constraint that were created with the handle.
	delete_listener: DefaultListener<DeleteMessage>,
	/// The ray queries to answer after the next step.
	ray_queries: DefaultListener<CreateMessage<RayQuery>>,
	/// Where the answers to ray queries are created.
	ray_responses: Factory<RayQueryResponse>,
	/// Where sensor overlap enter/exit events are published.
	overlaps: DefaultChannel<OverlapEvent>,
	/// The handles of all active [`BodyTypes::Sensor`] bodies.
	sensors: Vec<Handle>,
	/// Sensor/body pairs overlapping at the end of the previous step, sorted by `(sensor.id(), other.id())`.
	active_overlaps: Vec<(Handle, Handle)>,
	/// Working storage for the current step's overlapping pairs, swapped into `active_overlaps` so detection does not allocate.
	current_overlaps: Vec<(Handle, Handle)>,
	/// Cached world-space AABBs for active sensors during [`Self::detect_overlaps`], reused across steps.
	sensor_bounds: Vec<OverlapBounds>,
	/// Cached world-space AABBs for bodies overlapping the sensor union AABB during [`Self::detect_overlaps`], reused across steps.
	overlap_candidates: Vec<OverlapBounds>,
	handles_to_bodies: HashMap<Handle, StableVecHandle>,
	/// What pairs of bodies are held to, such as a distance between them.
	constraints: Constraints,
	/// The bounds every body sweeps through during the current step, which contact detection scans for overlaps.
	bounds: SweepBounds,
	/// What each lane produced from its share of a stage, until one lane collects it.
	shares: LaneOwned<Share>,
	/// How many lanes [`Self::update`] runs a step on.
	step_lanes: StepLanes,
	/// How the lanes split the swept bounds to find contacts, by how long each share took in the last step.
	detection: WorkShares,
	/// The step's contacts in the order they were found, kept between steps so gathering them does not allocate.
	contacts: Contacts,
	/// Solves the step's contacts.
	solver: ContactSolver,
	/// Which bodies sleep, and how long the others have been at rest.
	sleep: Sleep,
	/// Whether bodies that have come to rest go to sleep.
	sleeps: bool,
	/// AABBs of bodies added, removed, or externally moved since last step; wakes nearby sleepers next step.
	disturbed: Vec<AABB>,
	/// Reusable scratch list of sleeping slots queued to wake.
	roused: Vec<u32>,
	/// Reusable sorted list of body slots created since last step (suppresses pre-move disturbance bounds).
	created: Vec<u32>,
	/// Previous step's per-lane contact manifolds, read across lanes for manifold recycling.
	manifolds: Vec<ManifoldPart>,
	/// Sorted constrained body-slot pairs; bypasses manifold recycling and defines sleep islands.
	held: Vec<[usize; 2]>,
	/// The sorted slot pairs of `held` that a joint connects, which don't collide with each other.
	jointed: Vec<[usize; 2]>,
	/// Kinematic movers in creation order (determines sweep order).
	movers: Vec<Mover>,
	/// Reusable scratch list of candidate obstacle slots for kinematic sweeps.
	obstacles: Vec<u32>,
	/// Working storage for the sweeps of kinematic bodies.
	scratch: ContactScratch,
	/// Handles marked driven before their body exists (applied on creation; existing bodies store state in [`PhysicsBody::driven`]).
	driven_without_body: Vec<Handle>,
	/// Whether [`Self::answer_ray_queries`] records answered queries for physics debug drawing.
	#[cfg(feature = "headed")]
	record_ray_queries: bool,
	/// Ray queries answered in the most recent update when [`Self::record_ray_queries`] is enabled.
	#[cfg(feature = "headed")]
	answered_ray_queries: Vec<(RayQuery, Option<RayHit>)>,
}

impl World {
	/// Creates a Dynabit world listening for bodies, constraints, deletions, and ray queries; step via [`Self::update`].
	pub fn new(
		body_listener: DefaultListener<CreateMessage<Body>>,
		constraint_listener: DefaultListener<CreateMessage<Constraint>>,
		delete_listener: DefaultListener<DeleteMessage>,
		ray_queries: DefaultListener<CreateMessage<RayQuery>>,
		ray_responses: Factory<RayQueryResponse>,
		overlaps: DefaultChannel<OverlapEvent>,
	) -> Self {
		Self {
			bodies: LaneRanges::new(StableVec::new()),
			gravity: Vector::new(0.0, -16.0, 0.0),
			body_listener,
			constraint_listener,
			delete_listener,
			ray_queries,
			ray_responses,
			overlaps,
			sensors: Vec::new(),
			active_overlaps: Vec::new(),
			current_overlaps: Vec::new(),
			sensor_bounds: Vec::new(),
			overlap_candidates: Vec::new(),
			handles_to_bodies: HashMap::with_capacity_and_hasher(1024, Default::default()),
			constraints: Constraints::default(),
			bounds: SweepBounds::default(),
			shares: LaneOwned::default(),
			step_lanes: StepLanes::for_machine(),
			detection: WorkShares::default(),
			contacts: Contacts::default(),
			solver: ContactSolver::default(),
			sleep: Sleep::default(),
			sleeps: true,
			disturbed: Vec::new(),
			roused: Vec::new(),
			created: Vec::new(),
			manifolds: Vec::new(),
			held: Vec::new(),
			jointed: Vec::new(),
			movers: Vec::new(),
			obstacles: Vec::new(),
			scratch: ContactScratch::default(),
			driven_without_body: Vec::new(),
			#[cfg(feature = "headed")]
			record_ray_queries: false,
			#[cfg(feature = "headed")]
			answered_ray_queries: Vec::new(),
		}
	}

	/// Toggles externally driven mode (zero velocity/gravity/inv_mass, exact transform tracking); restores mass/gravity on release, or defers until creation.
	pub fn set_driven(&mut self, handle: Handle, driven: bool) {
		let Some(&slot) = self.handles_to_bodies.get(&handle) else {
			// Without a body, only remember whether to hold the body once it is created.
			let pending = self.driven_without_body.iter().position(|&pending| pending == handle);
			match (driven, pending) {
				(true, None) => self.driven_without_body.push(handle),
				(false, Some(index)) => {
					self.driven_without_body.swap_remove(index);
				}
				_ => {}
			}
			return;
		};
		let body = &mut self.bodies.get_mut()[slot];
		match (driven, body.driven) {
			(true, None) => self.hold_driven(slot),
			(false, Some((inv_mass, gravity))) => {
				body.driven = None;
				(body.inv_mass, body.gravity) = (inv_mass, gravity);
				(body.linear_velocity, body.angular_velocity) = (Vector::zero(), Vector::zero());
				self.wake(slot.index());
			}
			_ => {}
		}
	}

	/// Takes the body in `slot` from the simulation for its driver, keeping on the body what release gives back.
	fn hold_driven(&mut self, slot: StableVecHandle) {
		let body = &mut self.bodies.get_mut()[slot];
		body.driven = Some((body.inv_mass, body.gravity));
		(body.inv_mass, body.gravity) = (0.0, false);
		(body.linear_velocity, body.angular_velocity) = (Vector::zero(), Vector::zero());
		// A kinematic body forgets where it was going and how fast it fell; its driver places it from now on.
		let handle = body.handle;
		if let Some(mover) = self.movers.iter_mut().find(|mover| mover.handle == handle) {
			(mover.placed, mover.target, mover.fall) = (true, None, Vector::zero());
		}
	}

	/// Overrides the [`StepLanes`] lane-count policy (defaults to [`StepLanes::for_machine`]).
	pub fn set_step_lanes(&mut self, step_lanes: StepLanes) {
		self.step_lanes = step_lanes;
	}

	/// Enables or disables resting-body sleep (disabling wakes all bodies; sleeping bodies behave as static until disturbed, pushed, or approached).
	pub fn set_sleeping(&mut self, sleeps: bool) {
		self.sleeps = sleeps;
		if !sleeps {
			for slot in 0..self.bodies.get_mut().slots_len() {
				self.wake(slot);
			}
		}
	}

	/// Applies a world-space linear impulse to `handle` (waking it); returns `false` if not yet registered, deleted, or non-finite.
	pub fn apply_impulse(&mut self, handle: Handle, impulse: Vector) -> bool {
		if !impulse.x().is_finite() || !impulse.y().is_finite() || !impulse.z().is_finite() {
			return false;
		}
		let Some(index) = self.handles_to_bodies.get(&handle).copied() else {
			return false;
		};
		// A push moves a sleeping body, which wakes what it comes near as it moves.
		self.wake(index.index());
		let Some(body) = self.bodies.get_mut().get_mut(index) else {
			return false;
		};

		body.apply_linear_impulse(impulse);
		true
	}

	/// Returns the bodies where the last step left them.
	#[cfg(feature = "headed")]
	pub(crate) fn bodies(&self) -> &StableVec<PhysicsBody> {
		self.bodies.all()
	}

	/// Returns the contacts that the last step solved.
	#[cfg(feature = "headed")]
	pub(crate) fn contacts(&self) -> impl Iterator<Item = &Contact> + '_ {
		self.contacts.iter()
	}

	/// Returns every constraint whose bodies both exist, with those bodies.
	#[cfg(feature = "headed")]
	pub(crate) fn joined_bodies(&self) -> impl Iterator<Item = (&Constraint, [&PhysicsBody; 2])> + '_ {
		let body = |handle| self.bodies.all().get(*self.handles_to_bodies.get(&handle)?);
		self.constraints.iter().filter_map(move |constraint| {
			let [first, second] = constraint.bodies();
			Some((constraint, [body(first)?, body(second)?]))
		})
	}

	/// Enables or disables recording answered ray queries for physics debug drawing.
	#[cfg(feature = "headed")]
	pub(crate) fn set_record_ray_queries(&mut self, record: bool) {
		self.record_ray_queries = record;
		if !record {
			self.answered_ray_queries.clear();
		}
	}

	/// Returns the ray queries answered on the latest update when recording is enabled.
	#[cfg(feature = "headed")]
	pub(crate) fn answered_ray_queries(&self) -> &[(RayQuery, Option<RayHit>)] {
		&self.answered_ray_queries
	}

	/// Wakes the body in `slot` and the island it sleeps with, between two steps.
	fn wake(&mut self, slot: usize) {
		self.sleep.wake(self.bodies.get_mut(), slot, 0, |_, _| ());
	}

	/// Wakes bodies constrained to `handle` when it appears, moves, or is removed.
	fn wake_held_to(&mut self, handle: Handle) {
		for bodies in self.constraints.iter().map(Constraint::bodies).filter(|bodies| bodies.contains(&handle)) {
			for index in bodies.iter().filter_map(|body| self.handles_to_bodies.get(body)) {
				self.sleep.wake(self.bodies.get_mut(), index.index(), 0, |_, _| ());
			}
		}
	}

	/// Wakes sleeping bodies within [`WAKE_REACH`] of any disturbed AABB since last step.
	fn wake_disturbed(&mut self) {
		if self.sleep.asleep() != 0 && !self.disturbed.is_empty() {
			let near = |bounds: AABB| {
				let (low, high) = (bounds.min().to_array(), bounds.max().to_array());
				self.disturbed.iter().any(|disturbed| {
					let (min, max) = (disturbed.min().to_array(), disturbed.max().to_array());
					(0..3).all(|axis| low[axis] <= max[axis] + WAKE_REACH && min[axis] <= high[axis] + WAKE_REACH)
				})
			};
			let bodies = self.bodies.get_mut();
			let asleep = bodies
				.indexed_iter()
				.filter(|(_, body)| body.is_asleep() && near(body.bounds()));
			self.roused.extend(asleep.map(|(slot, _)| slot as u32));
			for slot in self.roused.drain(..) {
				self.sleep.wake(bodies, slot as usize, 0, |_, _| ());
			}
		}
		self.disturbed.clear();
	}

	/// Adopts entity updates, sweeps kinematics, runs one lane-count-deterministic physics step on `alley`, then answers ray queries and sensor overlaps.
	/// Pipeline: gravity/bounds -> broadphase -> narrowphase (+ wake round) -> batched contact/constraint solver -> integrate/publish -> sleep settle.
	pub fn update(
		&mut self,
		time: Time,
		transforms_rx: &mut impl Listener<TransformationUpdate>,
		transforms_tx: &(impl Channel<TransformationUpdate> + Sync),
		alley: &mut Alley,
	) {
		// Listeners belong to the calling thread, so messages are adopted before the lanes start.
		self.adopt_updates(transforms_rx);
		if time.delta() > MediaTime::ZERO {
			self.move_kinematic(time.delta().as_seconds_f32(), transforms_tx);
		}
		self.wake_disturbed();
		if time.delta() > MediaTime::ZERO {
			self.step(time, transforms_tx, alley);
		}
		self.answer_ray_queries();
		self.detect_overlaps();
	}

	/// Runs the step that [`Self::update`] describes, once the world has adopted what was created and moved.
	fn step(&mut self, time: Time, transforms_tx: &(impl Channel<TransformationUpdate> + Sync), alley: &mut Alley) {
		let step = time.delta();
		if step <= MediaTime::ZERO {
			return;
		}
		let bodies = self.bodies.get_mut();
		// Skip the entire step if no dynamic body is awake.
		if !bodies.iter().any(|body| body.active_since() == 0) {
			// Nothing touches in a step that doesn't run, so the last one's contacts don't outlive it.
			self.contacts.clear_from(0);
			self.contacts.seal();
			return;
		}
		let (count, slots) = (bodies.len(), bodies.slots_len());
		let lanes = self.step_lanes.lanes(count).min(alley.parallelism());
		// What lanes write side by side is lent to this alley's lanes, each lane its own part.
		self.shares.lend(alley.id());
		self.shares.grow(lanes);
		self.bodies.lend(alley.id());
		self.bodies.split(lanes);
		self.bounds.lend(alley.id());
		self.solver.reserve(slots, alley.id(), lanes);
		// A world without constraints, as most are, has no stage for them.
		let constrained = !self.constraints.is_empty();
		let executed = alley.execute_phased(self, lanes, |lane, world| {
			let _ = lane.each_ref(world, |world, lane| world.start_share(lane, step));
			lane.broadcast_mut(world, |world| world.stage_shares(lanes));
			let _ = lane.each_ref(world, |world, lane| world.bounds.repair(lane));
			lane.broadcast_mut(world, |world| world.bounds.share_order());
			let _ = lane.each_ref(world, |world, lane| world.bounds.merge(lane));
			let in_cells = lane.broadcast_mut(world, |world| world.bounds.lay_out(lanes));
			if in_cells {
				let _ = lane.each_ref(world, |world, lane| world.bounds.fill(lane));
				lane.broadcast_mut(world, |world| world.bounds.share_cells());
			}
			// Round 1 detects contacts for islands woken in round 0 (newly woken bodies don't wake further islands).
			let mut round = 0;
			let (shared_batches, rest) = loop {
				let _ = lane.each_ref(world, |world, lane| world.detect_share_contacts(lane, lanes, step, round));
				let batches = lane.broadcast_mut(world, |world| {
					let woke = world.gather_share_contacts(lanes, round, step);
					if woke && round == 0 {
						return None;
					}
					let batches = world.batch_contacts(lanes, (round as usize + 1) * lanes);
					world.pre_solve_constraints(step);
					Some(batches)
				});
				match batches {
					Some(batches) => break batches,
					None => round += 1,
				}
			};
			// Every lane works on one batch at a time, which the stage's key says.
			for batch in 0..shared_batches {
				let _ = lane.each_ref_keyed(world, batch, |world, stage| world.prepare_share(stage, step));
			}
			if rest {
				lane.broadcast_mut(world, |world| world.prepare_rest(shared_batches, step));
			}
			for _ in 0..solver::ITERATIONS {
				if constrained {
					lane.broadcast_mut(world, |world| world.constraints.solve(&mut world.solver));
				}
				for batch in 0..shared_batches {
					let _ = lane.each_ref_keyed(world, batch, |world, stage| world.solve_share(stage));
				}
				if rest {
					lane.broadcast_mut(world, |world| world.solver.solve_rest());
				}
			}
			lane.broadcast_mut(world, |world| {
				world.solver.end_passes();
				world.constraints.post_solve();
			});
			if constrained {
				let _ = lane.each_ref(world, |world, lane| world.move_share(lane, step));
				lane.broadcast_mut(world, |world| world.correct_constrained());
			}
			let _ = lane.each_ref(world, |world, lane| {
				if !constrained {
					world.move_share(lane, step);
				}
				world.finish_share(lane, transforms_tx);
			});
		});
		// Between steps the bodies are read as a whole.
		self.bodies.join();
		if let Err(panic) = executed {
			std::panic::resume_unwind(panic);
		}
		// The manifolds each lane kept are the ones the next step recycles, and their storage is the next to fill.
		self.manifolds
			.resize_with(self.shares.iter_mut().count(), ManifoldPart::default);
		for (lane, (share, last)) in self.shares.iter_mut().zip(&mut self.manifolds).enumerate() {
			if lane < lanes {
				std::mem::swap(&mut share.manifolds, last);
			} else {
				// A lane that did not run kept nothing in this step.
				last.clear();
			}
			share.manifolds.clear();
		}
		if self.sleep.watch(step.as_seconds_f32()) {
			self.settle();
		}
	}

	/// Answers every ray query created since the last call, against the bodies where they are now.
	fn answer_ray_queries(&mut self) {
		#[cfg(feature = "headed")]
		self.answered_ray_queries.clear();
		let bodies = self.bodies.get_mut();
		while let Some(message) = self.ray_queries.read() {
			let hit = first_hit(bodies, message.data());
			#[cfg(feature = "headed")]
			if self.record_ray_queries {
				self.answered_ray_queries.push((*message.data(), hit));
			}
			self.ray_responses.create(RayQueryResponse::new(message.handle(), hit));
		}
	}

	/// Tests all [`BodyTypes::Sensor`] bodies against all other bodies and emits [`OverlapEvent`] enter/exit diffs.
	fn detect_overlaps(&mut self) {
		if self.sensors.is_empty() && self.active_overlaps.is_empty() {
			return;
		}
		self.current_overlaps.clear();
		if !self.sensors.is_empty() {
			let bodies = self.bodies.get_mut();
			self.sensor_bounds.clear();
			let mut sensors_min = [f32::INFINITY; 3];
			let mut sensors_max = [f32::NEG_INFINITY; 3];
			for &sensor_handle in &self.sensors {
				let Some(&sensor_index) = self.handles_to_bodies.get(&sensor_handle) else {
					continue;
				};
				let Some(sensor) = bodies.get(sensor_index) else {
					continue;
				};
				let bounds = sensor.bounds();
				let (min, max) = (bounds.min().to_array(), bounds.max().to_array());
				for axis in 0..3 {
					sensors_min[axis] = sensors_min[axis].min(min[axis]);
					sensors_max[axis] = sensors_max[axis].max(max[axis]);
				}
				self.sensor_bounds.push(OverlapBounds {
					slot: sensor_index.index(),
					min,
					max,
				});
			}

			match self.sensor_bounds.len() {
				0 => {}
				1 => {
					// Single-sensor fast path: scan bodies once without staging or sorting.
					let sensor_box = self.sensor_bounds[0];
					let sensor = bodies.get_slot(sensor_box.slot).expect("sensor slot is occupied");
					for (slot, other) in bodies.indexed_iter() {
						if slot == sensor_box.slot {
							continue;
						}
						let bounds = other.bounds();
						let (min, max) = (bounds.min().to_array(), bounds.max().to_array());
						if boxes_overlap(&sensor_box.min, &sensor_box.max, &min, &max) && bodies_overlap(sensor, other) {
							self.current_overlaps.push((sensor.handle, other.handle));
						}
					}
				}
				_ => {
					// Compute each body's AABB once and cull bodies outside the enclosing union of all sensors.
					self.overlap_candidates.clear();
					for (slot, other) in bodies.indexed_iter() {
						let bounds = other.bounds();
						let (min, max) = (bounds.min().to_array(), bounds.max().to_array());
						if boxes_overlap(&sensors_min, &sensors_max, &min, &max) {
							self.overlap_candidates.push(OverlapBounds { slot, min, max });
						}
					}

					// Sweep along the axis where sensors spread widest to minimize active interval overlaps.
					let axis = (0..3)
						.max_by(|&a, &b| (sensors_max[a] - sensors_min[a]).total_cmp(&(sensors_max[b] - sensors_min[b])))
						.unwrap_or(0);
					self.sensor_bounds
						.sort_unstable_by(|a, b| a.min[axis].total_cmp(&b.min[axis]));
					self.overlap_candidates
						.sort_unstable_by(|a, b| a.min[axis].total_cmp(&b.min[axis]));

					let current_overlaps = &mut self.current_overlaps;
					let mut test_pair = |sensor_box: &OverlapBounds, other_box: &OverlapBounds| {
						if sensor_box.slot == other_box.slot
							|| !boxes_overlap(&sensor_box.min, &sensor_box.max, &other_box.min, &other_box.max)
						{
							return;
						}
						let (Some(sensor), Some(other)) = (bodies.get_slot(sensor_box.slot), bodies.get_slot(other_box.slot)) else {
							return;
						};
						if bodies_overlap(sensor, other) {
							current_overlaps.push((sensor.handle, other.handle));
						}
					};

					// Pass 1: pairs with sensor.min <= other.min <= sensor.max.
					let mut candidate_start = 0;
					for sensor_box in &self.sensor_bounds {
						while candidate_start < self.overlap_candidates.len()
							&& self.overlap_candidates[candidate_start].min[axis] < sensor_box.min[axis]
						{
							candidate_start += 1;
						}
						for other_box in &self.overlap_candidates[candidate_start..] {
							if other_box.min[axis] > sensor_box.max[axis] {
								break;
							}
							test_pair(sensor_box, other_box);
						}
					}

					// Pass 2: pairs with other.min < sensor.min <= other.max (disjoint from Pass 1).
					let mut sensor_start = 0;
					for other_box in &self.overlap_candidates {
						while sensor_start < self.sensor_bounds.len()
							&& self.sensor_bounds[sensor_start].min[axis] <= other_box.min[axis]
						{
							sensor_start += 1;
						}
						for sensor_box in &self.sensor_bounds[sensor_start..] {
							if sensor_box.min[axis] > other_box.max[axis] {
								break;
							}
							test_pair(sensor_box, other_box);
						}
					}
				}
			}
		}
		self.current_overlaps
			.sort_unstable_by_key(|&(sensor, other)| (sensor.id(), other.id()));

		// Merge-diff previous and current sorted pair lists in one pass to emit Entered/Exited transitions.
		let (mut prev, mut curr) = (0, 0);
		while prev < self.active_overlaps.len() && curr < self.current_overlaps.len() {
			let (a, b) = (self.active_overlaps[prev], self.current_overlaps[curr]);
			match (a.0.id(), a.1.id()).cmp(&(b.0.id(), b.1.id())) {
				Ordering::Less => {
					self.overlaps.send(OverlapEvent::Exited { sensor: a.0, other: a.1 });
					prev += 1;
				}
				Ordering::Greater => {
					self.overlaps.send(OverlapEvent::Entered { sensor: b.0, other: b.1 });
					curr += 1;
				}
				Ordering::Equal => {
					prev += 1;
					curr += 1;
				}
			}
		}
		for &(sensor, other) in &self.active_overlaps[prev..] {
			self.overlaps.send(OverlapEvent::Exited { sensor, other });
		}
		for &(sensor, other) in &self.current_overlaps[curr..] {
			self.overlaps.send(OverlapEvent::Entered { sensor, other });
		}
		std::mem::swap(&mut self.active_overlaps, &mut self.current_overlaps);
	}

	/// Puts stationary bodies and their constrained islands to sleep and starts the next rest watch.
	fn settle(&mut self) {
		// The step that ends the watch listed the pairs that constraints hold.
		let solver = &mut self.solver;
		self.sleep
			.settle(self.bodies.get_mut(), self.sleeps, self.held.iter().copied(), |slot, body| {
				solver.fix(slot, body)
			});
	}

	/// Advances non-driven kinematic movers in creation order, publishes their transforms, and records disturbance bounds.
	///
	/// Each body's velocity becomes that of its move, so that contacts give what it pushes the speed of the push.
	/// Without it they would only shift a pushed body clear, and the body would stop as soon as the push ends.
	fn move_kinematic(&mut self, seconds: f32, transforms_tx: &impl Channel<TransformationUpdate>) {
		for mover in 0..self.movers.len() {
			let mover = &mut self.movers[mover];
			let Some(&index) = self.handles_to_bodies.get(&mover.handle) else {
				continue;
			};
			let bodies = self.bodies.get_mut();
			// A driven body neither falls nor sweeps; its driver places it.
			if bodies[index].driven.is_some() {
				continue;
			}
			let (obstacles, scratch) = (&mut self.obstacles, &mut self.scratch);
			let Some(at) = mover.advance(index.index(), bodies, self.gravity, seconds, obstacles, scratch) else {
				bodies[index].linear_velocity = Vector::zero();
				continue;
			};
			let body = &mut bodies[index];
			let before = body.bounds();
			let velocity = (at - body.position) / seconds;
			// A move across a huge distance in a short step can have no finite speed.
			body.linear_velocity = if velocity.length_squared().is_finite() {
				velocity
			} else {
				Vector::zero()
			};
			body.position = at;
			let transform = Transform::new(at, body.scale, body.orientation);
			transforms_tx.send(TransformationUpdate::new(body.handle, transform));
			let (handle, after) = (body.handle, body.bounds());
			if self.sleep.asleep() != 0 {
				self.disturb(handle, [before, after]);
				self.wake(index.index());
			}
		}
	}

	/// Registers created bodies and constraints, and applies authored transforms to the bodies they target.
	fn adopt_updates(&mut self, transforms_rx: &mut impl Listener<TransformationUpdate>) {
		self.created.clear();
		while let Some(message) = self.body_listener.read() {
			let handle = message.handle();
			let body = message.into_data();
			self.create_body(handle, body);
		}
		self.created.sort_unstable();
		// Like bodies, creation messages are upserts, so one handle always owns at most one constraint.
		while let Some(message) = self.constraint_listener.read() {
			let handle = message.handle();
			let constraint = message.into_data();
			// The constraint pulls on its bodies from now on, and the one it replaces no longer holds its own.
			let held = constraint.bodies();
			let replaced = self.constraints.insert(handle, constraint);
			self.wake_bodies(held);
			if let Some(replaced) = replaced {
				self.wake_bodies(replaced.bodies());
			}
		}
		while let Some(message) = transforms_rx.read() {
			let handle = message.handle();
			let Some(index) = self.handles_to_bodies.get(&handle).copied() else {
				continue;
			};
			let body = &mut self.bodies.get_mut()[index];
			// A driven body is placed where it is told, whatever its type.
			let driven = body.driven.is_some();
			let transform = message.transform();
			let placed = (transform.get_position(), transform.get_orientation(), transform.scale());
			if !math::is_finite(placed.0)
				|| !placed.2.x().is_finite()
				|| !placed.2.y().is_finite()
				|| !placed.2.z().is_finite()
			{
				continue;
			}
			// A kinematic body that has been placed turns as it is told, and moves toward the position in the next step.
			if body.body_type == BodyTypes::Kinematic
				&& !driven && let Some(mover) = self.movers.iter_mut().find(|mover| mover.handle == handle)
			{
				if mover.placed {
					(body.orientation, body.scale) = (placed.1, placed.2);
					mover.target = (placed.0 != body.position).then_some(placed.0);
					continue;
				}
				mover.placed = true;
			}
			// A transform that says where the body already is moves nothing, so it wakes nothing.
			if placed == (body.position, body.orientation, body.scale) {
				continue;
			}
			// Sensors do not disturb sleeping bodies when moved.
			if body.body_type == BodyTypes::Sensor {
				(body.position, body.orientation, body.scale) = placed;
				continue;
			}
			// Only a body that sleeps cares where others are moved.
			let before = (self.sleep.asleep() != 0).then(|| body.bounds());
			(body.position, body.orientation, body.scale) = placed;
			let Some(before) = before else {
				continue;
			};
			// Disturb both old and new AABBs (skip old for newly created bodies) so resting neighbors wake.
			let after = body.bounds();
			let created = self.created.binary_search(&(index.index() as u32)).is_ok();
			self.disturb(handle, (!created).then_some(before).into_iter().chain([after]));
			self.wake(index.index());
		}
	}

	/// Wakes the bodies that were created with `handles`, with the islands they sleep with.
	fn wake_bodies(&mut self, handles: [Handle; 2]) {
		for index in handles
			.map(|handle| self.handles_to_bodies.get(&handle).copied())
			.into_iter()
			.flatten()
		{
			self.wake(index.index());
		}
	}

	/// Records disturbed AABBs to wake nearby sleepers next step and immediately wakes constrained partners.
	fn disturb(&mut self, handle: Handle, bounds: impl IntoIterator<Item = AABB>) {
		if self.sleep.asleep() != 0 {
			self.disturbed.extend(bounds);
			self.wake_held_to(handle);
		}
	}

	/// Per-lane pre-step: applies gravity, snapshots solver body state, and collects swept bounds.
	fn start_share(&self, lane: &ConcreteLane<'_>, dt: MediaTime) {
		let mut share = self.shares.own(lane);
		let mut taken = self.solver.take_bodies(lane);
		let seconds = dt.as_seconds_f32();
		// Only a body that sleeps cares whether the bodies near it move.
		let sleepers = self.sleep.asleep() != 0;
		for (slot, body) in self.bodies.own(lane).items() {
			let Rest::Awake { strayed, .. } = body.rest else {
				// Sleepers keep their fixed solver state; inflate bounds by `WAKE_REACH` so moving bodies detect them.
				let (bounds, reach) = (body.bounds(), Vector::new(WAKE_REACH, WAKE_REACH, WAKE_REACH));
				share
					.bounds
					.push((slot, AABB::new(bounds.min() - reach, bounds.max() + reach)));
				continue;
			};
			if sleepers {
				// Check pre-gravity speed so resting bodies don't falsely stir neighbors.
				let moving = strayed || body.speed() > WAKE_SPEED;
				if let Rest::Awake { stirs, .. } = &mut body.rest {
					*stirs = moving;
				}
			}
			if body.body_type == BodyTypes::Dynamic && body.gravity && body.inv_mass != 0.0 {
				body.linear_velocity += self.gravity * seconds;
			}
			taken.take(slot, body);
			share.bounds.push((slot, body.swept_bounds(seconds)));
		}
	}

	/// Stages per-lane bounds in deterministic slot order, joins bodies for shared reads, and collects constrained pairs.
	fn stage_shares(&mut self, parts: usize) {
		let bounds = self.shares.iter_mut().flat_map(|share| share.bounds.drain(..));
		self.bounds.stage(bounds, parts);
		self.bodies.join();
		self.held.clear();
		let slot = |handle| Some(self.handles_to_bodies.get(&handle)?.index());
		self.jointed.clear();
		for constraint in self.constraints.iter() {
			let [first, second] = constraint.bodies();
			let (Some(first), Some(second)) = (slot(first), slot(second)) else {
				continue;
			};
			let pair = [first.min(second), first.max(second)];
			self.held.push(pair);
			if constraint.is_joint() {
				self.jointed.push(pair);
			}
		}
		self.held.sort_unstable();
		self.jointed.sort_unstable();
	}

	/// Detects contacts and woken sleepers in this lane's dynamically balanced broadphase share for `round`.
	fn detect_share_contacts(&self, lane: &ConcreteLane<'_>, lanes: usize, dt: MediaTime, round: u32) {
		let mut share = self.shares.own(lane);
		let share = &mut *share;
		// The part holds what an earlier step or round found.
		share.contacts.clear();
		let range = self.detection.range(lane.idx(), lanes, self.bounds.count());
		let positions = range.len();
		let started = Instant::now();
		let recycled = Recycled {
			manifolds: &self.manifolds,
			lane: lane.idx(),
			held: &self.held,
			jointed: &self.jointed,
		};
		detect_contacts(
			&self.bounds,
			self.bodies.all(),
			range,
			dt.as_seconds_f32(),
			round,
			recycled,
			share,
		);
		// A later round only tests the bodies that woke, which says little about how long a share takes.
		if round == 0 {
			share.detection = (positions, started.elapsed().as_nanos() as u64);
		}
	}

	/// Gathers per-lane contacts in lane order and wakes roused islands (applying gravity + retaking solver state); returns whether any woke.
	fn gather_share_contacts(&mut self, lanes: usize, round: u32, dt: MediaTime) -> bool {
		// Swap per-lane parts in lane order to preserve deterministic contact ordering and reuse allocations.
		let first_part = round as usize * lanes;
		for (lane, share) in self.shares.iter_mut().take(lanes).enumerate() {
			std::mem::swap(self.contacts.part_mut(first_part + lane), &mut share.contacts);
			self.roused.append(&mut share.roused);
		}
		let woke = !self.roused.is_empty();
		let (bodies, pull) = (self.bodies.get_mut(), self.gravity * dt.as_seconds_f32());
		for slot in self.roused.drain(..) {
			self.sleep.wake(bodies, slot as usize, round + 1, |slot, body| {
				if body.body_type == BodyTypes::Dynamic && body.gravity && body.inv_mass != 0.0 {
					body.linear_velocity += pull;
				}
				self.solver.retake(slot, body);
			});
		}
		if woke {
			let bodies = &*bodies;
			let awake = |slot| {
				bodies
					.get_slot(slot)
					.is_some_and(|body| body.active_since() != PhysicsBody::NEVER_ACTIVE)
			};
			self.contacts.release((round as usize + 1) * lanes, awake);
		}
		woke
	}

	/// Seals contacts, builds solver batches, splits bodies back per lane, and returns `(shared_batch_count, has_rest)`.
	fn batch_contacts(&mut self, lanes: usize, parts: usize) -> (u32, bool) {
		self.contacts.clear_from(parts);
		// A lane that did not run this step leaves nothing, which changes no share.
		let taken = self.shares.iter_mut().map(|share| std::mem::take(&mut share.detection));
		self.detection.record(taken);
		self.contacts.seal();
		self.solver.begin(&self.contacts, lanes, !self.constraints.is_empty());
		self.bodies.split(lanes);
		// Batches fill from the first one, so the large ones lead.
		let shared = (0..self.solver.batches())
			.take_while(|batch| self.solver.batch_contacts(*batch) >= SHARED_BATCH_CONTACTS)
			.count();
		(shared as u32, self.solver.has_rest(shared))
	}

	/// Prepares this lane's groups for `stage`'s batch, recording the batch boundary in `batch_ends`.
	fn prepare_share(&self, stage: &Stage<'_, '_>, dt: MediaTime) {
		let mut share = self.shares.own(stage.lane());
		self.solver
			.prepare_batch(&self.contacts, dt.as_seconds_f32(), stage, &mut share.groups);
		let end = share.groups.len();
		share.batch_ends.push(end);
	}

	/// Gets the constraints ready for the step, once [`Self::batch_contacts`] has begun the solver's.
	fn pre_solve_constraints(&mut self, dt: MediaTime) {
		// Constraints name their bodies by handle, so they hold whichever body has the handle in this step.
		let slots = &self.handles_to_bodies;
		let slot = |handle| slots.get(&handle).map(|body| body.index());
		self.constraints
			.pre_solve(self.bodies.get_mut(), slot, &self.contacts, &mut self.solver, dt.as_seconds_f32());
	}

	/// Prepares the contacts that follow the first `shared_batches` batches, which one lane then passes over in turn.
	fn prepare_rest(&mut self, shared_batches: u32, dt: MediaTime) {
		self.solver
			.prepare_rest(&self.contacts, dt.as_seconds_f32(), shared_batches as usize);
	}

	/// Passes once over the groups one lane prepared of the stage's batch.
	fn solve_share(&self, stage: &Stage<'_, '_>) {
		let share = self.shares.own(stage.lane());
		let batch = stage.key() as usize;
		let start = batch.checked_sub(1).map_or(0, |previous| share.batch_ends[previous]);
		self.solver.solve(stage, &share.groups[start..share.batch_ends[batch]]);
	}

	/// Per-lane post-step: applies solved velocities, and integrates dynamic bodies.
	fn move_share(&self, lane: &ConcreteLane<'_>, dt: MediaTime) {
		let solved = self.solver.solved();
		for (slot, body) in self.bodies.own(lane).items() {
			// Nothing moved a sleeping body, and what the solver has of it is from before it fell asleep.
			if body.is_asleep() {
				continue;
			}
			solved.give(slot, body);
			if body.body_type == BodyTypes::Dynamic {
				body.update(dt);
			}
		}
	}

	/// Puts the bodies that constraints hold back where they hold them, once [`Self::move_share`] has moved every body.
	fn correct_constrained(&mut self) {
		let slots = &self.handles_to_bodies;
		self.constraints
			.correct(self.bodies.get_mut(), |handle| slots.get(&handle).map(|body| body.index()));
	}

	/// Per-lane end of the step: saves warm-start impulses, watches which bodies stray, and batch-publishes transforms.
	fn finish_share(&self, lane: &ConcreteLane<'_>, transforms_tx: &impl Channel<TransformationUpdate>) {
		let mut share = self.shares.own(lane);
		self.solver.keep_pushes(&share.groups);
		share.groups.clear();
		share.batch_ends.clear();
		// One lane prepared and solved the contacts that are in no shared batch, so one lane keeps their impulses.
		if lane.idx() == 0 {
			self.solver.keep_rest_pushes();
		}

		for (slot, body) in self.bodies.own(lane).items() {
			let Rest::Awake { strayed, .. } = body.rest else {
				continue;
			};
			if body.body_type == BodyTypes::Dynamic {
				let transform = Transform::new(body.position, body.scale, body.orientation);
				share.transforms.push(TransformationUpdate::new(body.handle, transform));
				// While bodies may not sleep, none is watched.
				let moved = strayed || !self.sleeps || self.sleep.strays(slot, body);
				if let Rest::Awake { strayed, since, .. } = &mut body.rest {
					// The next step finds the body awake from its first round on.
					(*strayed, *since) = (moved, 0);
				}
			}
		}
		// One run for the whole share, so that lanes do not contend for a place in the channel with every body.
		transforms_tx.send_many(share.transforms.drain(..));
	}

	fn create_body(&mut self, handle: Handle, body: Body) {
		// Upsert semantics: replace any existing body while preserving its driven flag.
		self.remove_body(handle);

		let Body {
			body_type,
			shape: collision_shape,
			velocity: linear_velocity,
			mass,
			center_of_mass,
			elasticity,
			friction,
			rolling_friction,
			rotates,
			gravity,
		} = body;
		let inv_mass = if body_type == BodyTypes::Dynamic && mass.is_finite() && mass > 0.0 {
			let inv = 1.0 / mass;
			if inv.is_finite() { inv } else { 0.0 }
		} else {
			0.0
		};
		let linear_velocity = if linear_velocity.x().is_finite()
			&& linear_velocity.y().is_finite()
			&& linear_velocity.z().is_finite()
		{
			linear_velocity
		} else {
			Vector::zero()
		};
		let center_of_mass = if math::is_finite(center_of_mass) {
			center_of_mass
		} else {
			math::Point::origin()
		};
		let elasticity = if elasticity.is_finite() {
			elasticity.clamp(0.0, 1.0)
		} else {
			0.0
		};
		let friction = if friction.is_finite() && friction > 0.0 {
			friction
		} else {
			0.0
		};
		let collision_shape = sanitize_shape(collision_shape);
		let index = self.bodies.get_mut().push(PhysicsBody {
			body_type,
			// Spatial state arrives independently through TransformationUpdate.
			position: math::Point::origin(),
			orientation: math::Orientation::identity(),
			scale: Scale::identity(),
			linear_velocity,
			angular_velocity: Vector::zero(),
			collision_shape,
			inv_mass,
			center_of_mass,
			elasticity,
			friction,
			rolling_friction,
			rotates,
			gravity,
			handle,
			rest: Rest::default(),
			driven: None,
		});
		if body_type == BodyTypes::Kinematic {
			self.movers.push(Mover::new(handle));
		} else if body_type == BodyTypes::Sensor {
			self.sensors.push(handle);
		}
		// The slot may have held another body, whose contacts the solver still remembers.
		self.solver.forget(index.index());
		self.handles_to_bodies.insert(handle, index);
		self.created.push(index.index() as u32);
		// Wake constrained partners; the incoming transform will wake nearby sleepers.
		if self.sleep.asleep() != 0 {
			self.wake_held_to(handle);
		}
		// A body created for a driven entity is driven from the start, keeping what it was created with.
		if let Some(pending) = self.driven_without_body.iter().position(|&pending| pending == handle) {
			self.driven_without_body.swap_remove(pending);
			self.hold_driven(index);
		}
	}

	/// Removes the body and the constraint that were created with the handle of every pending deletion message.
	pub fn process_pending_deletions(&mut self) {
		while let Some(message) = self.delete_listener.read() {
			let handle = message.into_handle();
			self.remove_body(handle);
			// The bodies that the constraint held are free to move.
			if let Some(removed) = self.constraints.remove(handle) {
				self.wake_bodies(removed.bodies());
			}
		}
	}

	/// Removes and returns the body for `handle`, waking its sleep island and nearby sleepers.
	pub fn remove_body(&mut self, handle: Handle) -> Option<PhysicsBody> {
		let index = *self.handles_to_bodies.get(&handle)?;
		if let Some(body) = self.bodies.get_mut().get(index)
			&& body.body_type != BodyTypes::Sensor
		{
			let bounds = body.bounds();
			self.disturb(handle, [bounds]);
			self.wake(index.index());
		}
		self.handles_to_bodies.remove(&handle);
		self.movers.retain(|mover| mover.handle != handle);
		self.sensors.retain(|&sensor| sensor != handle);
		let removed = self.bodies.get_mut().remove(index);
		// The entity stays driven without its body, so a body created for it again is held from the start.
		if removed.as_ref().is_some_and(|body| body.driven.is_some()) {
			self.driven_without_body.push(handle);
		}
		removed
	}
}

/// Scans `range` of `bounds` for pairs active in `round`, recycling manifolds when valid and recording nearby sleepers stirred by moving bodies.
fn detect_contacts(
	bounds: &SweepBounds,
	bodies: &StableVec<PhysicsBody>,
	range: Range<usize>,
	dt: f32,
	round: u32,
	recycled: Recycled<'_>,
	share: &mut Share,
) {
	let Share {
		contacts: found,
		roused,
		scratch,
		manifolds: kept,
		..
	} = share;
	bounds.overlaps(range, |[first, second]| {
		// Canonicalize slot order so contacts are identical regardless of broadphase scan order.
		let [first, second] = if first < second { [first, second] } else { [second, first] };
		let (Some(a), Some(b)) = (bodies.get_slot(first), bodies.get_slot(second)) else {
			return;
		};
		if a.body_type == BodyTypes::Sensor || b.body_type == BodyTypes::Sensor {
			return;
		}
		if a.active_since().min(b.active_since()) != round {
			return;
		}
		if recycled.jointed.binary_search(&[first, second]).is_ok() {
			return;
		}
		// A body without mass is never changed by a contact, and a sleeping one only if it wakes.
		let mobility = |body: &PhysicsBody| match body.rest {
			Rest::Asleep { .. } => Mobility::Asleep,
			Rest::Awake { .. } if body.inv_mass != 0.0 => Mobility::Movable,
			Rest::Awake { .. } => Mobility::Fixed,
		};
		let mobilities = || [(first, mobility(a)), (second, mobility(b))];
		let find = |contacts: &mut Vec<Contact>| {
			if takes_search(a, b) && !recycle::outpaces(a, b, dt) {
				recycled.contacts((a, first), (b, second), dt, contacts, (kept, scratch));
			} else {
				intersect((a, first), (b, second), dt, contacts, scratch);
			}
		};
		found.find(find, mobilities);
		// Stirring bodies wake nearby sleepers even before touching (e.g. moving out from under them).
		for (sleeper, slot, other) in [(a, first, b), (b, second, a)] {
			if sleeper.is_asleep() && matches!(other.rest, Rest::Awake { stirs: true, .. }) {
				roused.push(slot as u32);
			}
		}
	});
}

/// Nearest hit for `query` across all non-sensor bodies (including sleepers), tightening `reach` and inflating bounds by `radius`.
fn first_hit(bodies: &StableVec<PhysicsBody>, query: &RayQuery) -> Option<RayHit> {
	let ray = query.ray();
	let radius = query.radius();
	let mut reach = query.max_distance();
	if !math::is_finite(ray.origin()) || !radius.is_finite() || radius < 0.0 || reach.is_nan() || reach < 0.0 {
		return None;
	}
	let grow = Vector::new(radius, radius, radius);
	let mut nearest = None;
	for body in bodies.iter() {
		if body.body_type == BodyTypes::Sensor || query.ignored() == Some(body.handle) {
			continue;
		}
		let bounds = body.bounds();
		let bounds = AABB::new(bounds.min() - grow, bounds.max() + grow);
		if !ray_aabb_intersection(&ray, &bounds).is_some_and(|entry| entry <= reach) {
			continue;
		}
		if let Some((distance, normal)) = body.ray_cast(&ray, reach, radius) {
			reach = distance;
			nearest = Some(RayHit::new(body.handle, &ray, distance, normal));
		}
	}
	nearest
}

/// The `OverlapBounds` struct caches one body's slot and world-space AABB during [`World::detect_overlaps`].
#[derive(Clone, Copy)]
struct OverlapBounds {
	slot: usize,
	min: [f32; 3],
	max: [f32; 3],
}

/// Returns whether two axis-aligned boxes overlap or touch on all three axes.
fn boxes_overlap(a_min: &[f32; 3], a_max: &[f32; 3], b_min: &[f32; 3], b_max: &[f32; 3]) -> bool {
	(0..3).all(|axis| a_min[axis] <= b_max[axis] && b_min[axis] <= a_max[axis])
}

/// Replaces non-finite or negative collider dimensions with zero so degenerate shapes cannot poison the world.
fn sanitize_shape(shape: crate::simulation::physics::collider::Shapes) -> crate::simulation::physics::collider::Shapes {
	use crate::simulation::physics::{LocalSpace, collider::Shapes};

	let non_neg = |value: f32| if value.is_finite() && value >= 0.0 { value } else { 0.0 };
	let abs_finite = |value: f32| if value.is_finite() { value.abs() } else { 0.0 };
	let finite_point = |point: math::Point<LocalSpace>| {
		if math::is_finite(point) {
			point
		} else {
			math::Point::origin()
		}
	};
	match shape {
		Shapes::Sphere { radius } => Shapes::Sphere {
			radius: non_neg(radius),
		},
		Shapes::Cube { size } => Shapes::Cube {
			size: Vector::new(abs_finite(size.x()), abs_finite(size.y()), abs_finite(size.z())),
		},
		Shapes::Capsule { radius, height, center } => Shapes::Capsule {
			radius: non_neg(radius),
			height: non_neg(height),
			center: finite_point(center),
		},
		Shapes::Cone { radius, height, apex } => Shapes::Cone {
			radius: non_neg(radius),
			height: non_neg(height),
			apex: finite_point(apex),
		},
		hull @ (Shapes::ConvexHull(_) | Shapes::HullSet(_)) => hull,
	}
}

/// The `Recycled` struct gives a search for contacts the manifolds of the last step that it may recycle.
#[derive(Clone, Copy)]
struct Recycled<'a> {
	manifolds: &'a [ManifoldPart],
	/// The lane that searches.
	lane: usize,
	/// Sorted constrained slot pairs (excluded from manifold recycling).
	held: &'a [[usize; 2]],
	/// The pairs of `held` that a joint connects, which have no contacts to search for.
	jointed: &'a [[usize; 2]],
}

impl Recycled<'_> {
	/// Reuses last step's manifold if still valid, else runs `intersect` and caches static (`toi == 0`) manifolds; outlined to keep fast-path detection compact.
	#[inline(never)]
	fn contacts(
		&self,
		(a, i): (&PhysicsBody, usize),
		(b, j): (&PhysicsBody, usize),
		dt: f32,
		contacts: &mut Vec<Contact>,
		(kept, scratch): (&mut ManifoldPart, &mut ContactScratch),
	) {
		let manifold = self.manifold([i, j]);
		if let Some(manifold) = manifold.filter(|manifold| manifold.recycle((a, i), (b, j), contacts)) {
			return kept.keep([i, j], *manifold);
		}
		let before = contacts.len();
		intersect((a, i), (b, j), dt, contacts, scratch);
		// Only cache static (`toi == 0`) manifolds; speculative TOI contacts depend on velocity.
		if contacts.get(before).is_some_and(|contact| contact.toi == 0.0) {
			kept.keep([i, j], Manifold::of(a, b, &contacts[before..]));
		}
	}

	/// Returns the manifold of the last step that the pair of bodies in `slots`, the lower first, may recycle.
	fn manifold(&self, slots: [usize; 2]) -> Option<&Manifold> {
		if self.held.binary_search(&slots).is_ok() {
			return None;
		}
		recycle::find(self.manifolds, self.lane, slots)
	}
}

/// Per-lane reusable scratch storage for each stage of a step (zero per-step allocations).
#[derive(Default)]
struct Share {
	/// The contacts found in a share of the swept bounds.
	contacts: ContactPart,
	/// The slots of the sleeping bodies that those contacts touch.
	roused: Vec<u32>,
	/// Working storage for finding those contacts.
	scratch: ContactScratch,
	/// Contact manifolds kept by this lane for next step's recycling.
	manifolds: ManifoldPart,
	/// How many scan positions of the swept bounds that share had, and how long it took, in nanoseconds.
	detection: (usize, u64),
	/// The bounds that the bodies in a share of the body slots sweep through during the step, with the slot of each.
	bounds: Vec<(usize, AABB)>,
	/// Where the dynamic bodies in a share of the body slots end the step, between working it out and publishing it.
	transforms: Vec<TransformationUpdate>,
	/// What solving the lane's share of each shared batch needs, batch after batch.
	groups: Vec<WideContact>,
	/// Where each shared batch's groups end in `groups`.
	batch_ends: Vec<usize>,
}

#[cfg(test)]
mod tests;
