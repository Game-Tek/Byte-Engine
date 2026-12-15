use std::{cmp::Ordering, ops::Range, time::Instant};

use math::{AABB, Scale, Vector, collision::ray_aabb_intersection};
use utils::{StableVec, StableVecHandle, hash::HashMap};

use crate::{
	core::{
		execution::alley::{Alley, ConcreteLane, Lane as _, LaneOwned, LaneRanges, Stage},
		messaging::channel::{Channel, DefaultChannel},
		factory::{CreateMessage, Factory},
		handle::Handle,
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

/// The fewest contacts a batch needs before [`World::update`] shares it between lanes.
///
/// Sharing a batch costs one more stage in every pass over the contacts, which every lane has to meet at. That is
/// more than a very small batch takes to solve on one lane. On an Apple M4, piles of 1,000 to 16,000 mixed boxes and
/// spheres stepped fastest with batches shared from about this size, and up to a third slower with none shared.
const SHARED_BATCH_CONTACTS: usize = 32;

/// How far apart, in meters, the bounds of a sleeping body may be from a body that moves for the sleeping body to
/// wake, or from where a body was moved from or to, created, or removed.
///
/// Bodies that lie on each other can be a little apart. A body that falls away from under a sleeping body is
/// still this near when it has fallen for two steps, which is when it is fast enough to wake it.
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
	/// The bounds of every body without mass before and after its author moved it, and of those that were added or
	/// removed, since the last step. Bodies that sleep near them wake as the next step begins.
	disturbed: Vec<AABB>,
	/// The slots of sleeping bodies that are about to be woken. Empty between uses, and kept so that waking does
	/// not allocate.
	roused: Vec<u32>,
	/// The slots of the bodies that were created since the last step, in order, while their transforms are adopted.
	/// Kept so that it does not allocate.
	created: Vec<u32>,
	/// The manifolds that the last step made or recycled, by the lane that kept them. Every lane reads them while it
	/// searches for contacts.
	manifolds: Vec<ManifoldPart>,
	/// The slots of every pair of bodies that a constraint holds, the lower slot first, in order, from the start of a
	/// step until the next one. The pairs' contacts are not recycled, because the constraint can press the bodies
	/// into each other however little they move, and the pairs make islands of the bodies that sleep together.
	held: Vec<[usize; 2]>,
	/// What the world keeps between steps about each kinematic body, in the order they were created, so that they
	/// move in that order.
	movers: Vec<Mover>,
	/// The slots of the bodies that a kinematic body may meet in its move. Empty between uses, and kept so that
	/// finding them does not allocate.
	obstacles: Vec<u32>,
	/// Working storage for the sweeps of kinematic bodies.
	scratch: ContactScratch,
	/// The entities an outside driver places that have no body yet, which are driven from their body's creation.
	/// A body that exists keeps whether it is driven itself, in [`PhysicsBody::driven`]. See [`Self::set_driven`].
	driven_without_body: Vec<Handle>,
}

impl World {
	/// Creates a Dynabit world that listens for the bodies, constraints, and ray queries that are created, and for
	/// the handles that are deleted. The world answers each ray query by creating a response in `ray_responses`.
	///
	/// Next, create [`Body`] and [`Constraint`] values through the factories the listeners come from, and call
	/// [`Self::update`] every step.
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
			movers: Vec::new(),
			obstacles: Vec::new(),
			scratch: ContactScratch::default(),
			driven_without_body: Vec::new(),
		}
	}

	/// Makes the body created with `handle` follow its transformation updates exactly while `driven`, as a
	/// [driven body](/docs/reference/physics#driven-bodies): no velocity, no gravity, and no mass for contacts to
	/// move. Releasing it gives its mass and gravity back, at rest. A handle without a body yet is driven from its
	/// body's creation.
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

	/// Replaces how many lanes [`Self::update`] runs a step on, which starts as
	/// [`StepLanes::for_machine`].
	///
	/// Use this when measurements on a machine show that other lane counts step faster there.
	pub fn set_step_lanes(&mut self, step_lanes: StepLanes) {
		self.step_lanes = step_lanes;
	}

	/// Replaces whether bodies that have come to rest go to sleep, which they do to start with. With `false`, every
	/// sleeping body wakes and every step simulates every body.
	///
	/// A step does nothing for a sleeping body: it does not move it and publishes no transform for it. A world
	/// whose bodies all sleep takes no time to step.
	///
	/// A body sleeps once it has stayed where it is for half a second, whatever the bodies that touch it do. A body
	/// counts as staying while it moves less than two and a half centimeters and turns less than a twentieth of a
	/// radian in that time, so a body that moves slower than that stops. Bodies that a [`Constraint`] holds
	/// together sleep as one island, once all of them have stayed.
	///
	/// To the bodies that are awake, a sleeping body is as fixed as one without mass: they lie on it and lean on it
	/// without moving it. It wakes in the step in which a body comes within five centimeters of it that moves faster
	/// than half a meter a second, or that has moved more than a body at rest may since the current half second
	/// began. So it is knocked away by a body that hits it, and falls once what it lies on moves away. A body that
	/// pushes into it slower than that is stopped by it, as by a wall.
	///
	/// A sleeping body also wakes when it is pushed with [`Self::apply_impulse`], given a transform that moves it,
	/// or taken hold of or let go by a constraint, and when a body near it is given a transform that moves it,
	/// created, or removed.
	///
	/// Keep bodies awake to measure what a step costs, or to compare a simulation step by step with another.
	pub fn set_sleeping(&mut self, sleeps: bool) {
		self.sleeps = sleeps;
		if !sleeps {
			for slot in 0..self.bodies.get_mut().slots_len() {
				self.wake(slot);
			}
		}
	}

	/// Applies a world-space linear impulse to the simulated body identified by `handle`.
	///
	/// Returns `false` when `handle` is not registered with this world, such as before
	/// creation is processed or after deletion. Use the lifecycle handle from the body's
	/// creation message; [`Self::update`] registers pending creations.
	pub fn apply_impulse(&mut self, handle: Handle, impulse: Vector) -> bool {
		debug_assert!(
			impulse.x().is_finite() && impulse.y().is_finite() && impulse.z().is_finite(),
			"Physics impulse is invalid. The most likely cause is non-finite force or mass data."
		);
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

	/// Wakes the body in `slot` and the island it sleeps with, between two steps.
	fn wake(&mut self, slot: usize) {
		self.sleep.wake(self.bodies.get_mut(), slot, 0, |_, _| ());
	}

	/// Wakes the bodies of the constraints that hold the body that was created with `handle`. Call it when that
	/// body appears, or is one without mass that moves or goes away, which the bodies it is held to sleep through
	/// otherwise.
	fn wake_held_to(&mut self, handle: Handle) {
		for bodies in self.constraints.bodies().filter(|bodies| bodies.contains(&handle)) {
			for index in bodies.iter().filter_map(|body| self.handles_to_bodies.get(body)) {
				self.sleep.wake(self.bodies.get_mut(), index.index(), 0, |_, _| ());
			}
		}
	}

	/// Wakes the bodies that sleep near where a body was moved from or to, appeared, or went away since the last
	/// step. They may lie on it, or be in its way.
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

	/// Processes entity updates, advances physics as one execution of `alley`, and publishes resulting transforms.
	///
	/// The world's [`StepLanes`] decide from the number of bodies how many of `alley`'s lanes run the step; the
	/// other lanes stay asleep. A step they give one lane runs on the calling thread, because waking a lane would
	/// cost more than it saves. Before the lanes start, the calling thread moves every kinematic body that has a new
	/// target or falls, sliding it along the static and kinematic bodies in its way, and publishes where each ends.
	/// Every running lane then runs the same step:
	///
	/// 1. Every lane applies gravity to its share of the bodies, gives the solver what it needs of them, and works
	///    out the bounds they sweep through.
	/// 2. One lane gathers the bounds while the others wait, every lane repairs its part of their order, one lane
	///    splits the order into the parts that every lane then merges, one lane lays out grid cells over the bounds,
	///    and every lane lists its part of the bounds in those cells.
	/// 3. Every lane finds the contacts in its share of the bounds, and one lane batches them. That lane also gets
	///    the constraints ready. Where a body that moves comes near a sleeping one, that lane first wakes the
	///    sleeping body's island, and every lane finds the contacts of the bodies that woke, in a second round. A
	///    pair whose contacts take a search over its shapes gets the contacts it had in the last step instead, moved
	///    with its bodies, for as long as they hardly move relative to each other.
	/// 4. The lanes prepare the contacts and pass over them several times, sharing every batch that is large
	///    enough, one batch to a stage. One lane takes the small ones. Before each pass, one lane solves the
	///    constraints in turn, so that the contacts have the last word on where bodies may be. After the last pass
	///    it keeps what the constraints start the next step from.
	/// 5. Every lane keeps the impulses of its contacts for the next step, gives its share of the bodies their new
	///    velocities, moves them, and publishes their transforms.
	///
	/// A step leaves out the bodies that sleep, and a step of a world in which no body with mass is awake does
	/// nothing after moving the kinematic bodies. After a step, the bodies that have come to rest go to sleep. See [`Self::set_sleeping`].
	///
	/// Contacts are prepared and solved in the same order whatever the number of lanes, so the simulation does not
	/// depend on it. The order transforms are published in does: each lane publishes the bodies of its share in slot
	/// order, and the lanes' runs follow each other as they finish.
	///
	/// After the step, even one that does nothing, the world answers the [`RayQuery`] values created since the last
	/// update, in the order they were created, against the bodies where the step left them.
	pub fn update(
		&mut self,
		time: Time,
		transforms_rx: &mut impl Listener<TransformationUpdate>,
		transforms_tx: &(impl Channel<TransformationUpdate> + Sync),
		alley: &mut Alley,
	) {
		// Listeners belong to the calling thread, so messages are adopted before the lanes start.
		self.adopt_updates(transforms_rx);
		self.move_kinematic(time.delta().as_seconds_f32(), transforms_tx);
		self.wake_disturbed();
		self.step(time, transforms_tx, alley);
		self.answer_ray_queries();
		self.detect_overlaps();
	}

	/// Runs the step that [`Self::update`] describes, once the world has adopted what was created and moved.
	fn step(&mut self, time: Time, transforms_tx: &(impl Channel<TransformationUpdate> + Sync), alley: &mut Alley) {
		let step = time.delta();
		let bodies = self.bodies.get_mut();
		// Nothing moves in a world whose bodies all sleep or have no mass. The search ends at the first body that
		// is awake, so it only takes long when it saves the step.
		if !bodies.iter().any(|body| body.active_since() == 0) {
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
			// The second round finds the contacts of the bodies that the first one woke. Those did not begin the step
			// moving, so they wake no others.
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
			let _ = lane.each_ref(world, |world, lane| world.finish_share(lane, step, transforms_tx));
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
		let bodies = self.bodies.get_mut();
		while let Some(message) = self.ray_queries.read() {
			let hit = first_hit(bodies, message.data());
			self.ray_responses.create(RayQueryResponse::new(message.handle(), hit));
		}
	}

	/// Tests every [`BodyTypes::Sensor`] against non-sensor bodies at their current transforms and publishes
	/// [`OverlapEvent`] transitions since the previous step.
	fn detect_overlaps(&mut self) {
		if self.sensors.is_empty() && self.active_overlaps.is_empty() {
			return;
		}
		self.current_overlaps.clear();
		let bodies = self.bodies.get_mut();
		for &sensor_handle in &self.sensors {
			let Some(&sensor_index) = self.handles_to_bodies.get(&sensor_handle) else {
				continue;
			};
			let Some(sensor) = bodies.get(sensor_index) else {
				continue;
			};
			let sensor_bounds = sensor.bounds();
			for other in bodies.iter() {
				if other.handle == sensor_handle {
					continue;
				}
				if aabb_overlap(&sensor_bounds, &other.bounds()) && bodies_overlap(sensor, other) {
					self.current_overlaps.push((sensor_handle, other.handle));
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

	/// Ends a watch for bodies at rest: puts the bodies to sleep that stayed where they were through it, with the
	/// islands they make, and begins the next watch.
	fn settle(&mut self) {
		// The step that ends the watch listed the pairs that constraints hold.
		let solver = &mut self.solver;
		self.sleep
			.settle(self.bodies.get_mut(), self.sleeps, self.held.iter().copied(), |slot, body| {
				solver.fix(slot, body)
			});
	}

	/// Moves every kinematic body that has a target or falls, in the order they were created, by `seconds` of
	/// gravity and toward its target, and publishes where each ends to `transforms_tx`. Notes where each was and
	/// is, so that the step wakes the bodies sleeping near there.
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
				continue;
			};
			let body = &mut bodies[index];
			let before = body.bounds();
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
			// A kinematic body that has been placed turns as it is told, and moves toward the position in the next step.
			if body.body_type == BodyTypes::Kinematic
				&& !driven
				&& let Some(mover) = self.movers.iter_mut().find(|mover| mover.handle == handle)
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
			// What lay on the body where it was has to fall, and what is in its way where it is now has to move. A
			// body that was only just created was nowhere before.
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

	/// Notes that the body that was created with `handle` appeared in, moved between, or went away from `bounds`,
	/// so that the next step begins by waking the bodies that sleep near them. Wakes the bodies that a constraint
	/// holds to that body right away.
	fn disturb(&mut self, handle: Handle, bounds: impl IntoIterator<Item = AABB>) {
		if self.sleep.asleep() != 0 {
			self.disturbed.extend(bounds);
			self.wake_held_to(handle);
		}
	}

	/// Starts the step for the bodies in one lane's share of the body slots: applies gravity, gives the solver what
	/// the step's contacts need of each body, and keeps the bounds each sweeps through in that lane's storage.
	fn start_share(&self, lane: &ConcreteLane<'_>, dt: MediaTime) {
		let mut share = self.shares.own(lane);
		let mut taken = self.solver.take_bodies(lane);
		let seconds = dt.as_seconds_f32();
		// Only a body that sleeps cares whether the bodies near it move.
		let sleepers = self.sleep.asleep() != 0;
		for (slot, body) in self.bodies.own(lane).items() {
			let Rest::Awake { strayed, .. } = body.rest else {
				// A sleeping body stays as it is, and the solver keeps it as it was when it fell asleep. Its bounds,
				// out to where a body that moves wakes it, are how bodies that are awake find it.
				let (bounds, reach) = (body.bounds(), Vector::new(WAKE_REACH, WAKE_REACH, WAKE_REACH));
				share
					.bounds
					.push((slot, AABB::new(bounds.min() - reach, bounds.max() + reach)));
				continue;
			};
			if sleepers {
				// How fast the body moves before gravity pulls it, which a body at rest only meets with what it lies
				// on, tells whether it wakes the sleeping bodies near it.
				let moving = strayed || body.speed() > WAKE_SPEED;
				if let Rest::Awake { stirs, .. } = &mut body.rest {
					*stirs = moving;
				}
			}
			if body.body_type == BodyTypes::Dynamic && body.gravity {
				body.apply_linear_impulse(self.gravity * body.mass() * seconds);
			}
			taken.take(slot, body);
			share.bounds.push((slot, body.swept_bounds(seconds)));
		}
	}

	/// Gathers the bounds that [`Self::start_share`] kept, and leaves their order to be repaired as `parts` parts,
	/// with [`SweepBounds::repair`]. From here until the contacts are batched, every lane reads every body.
	///
	/// Shares are consecutive ranges of the body slots, so taking them in lane order gives the bounds in slot order
	/// whatever the number of lanes.
	fn stage_shares(&mut self, parts: usize) {
		let bounds = self.shares.iter_mut().flat_map(|share| share.bounds.drain(..));
		self.bounds.stage(bounds, parts);
		self.bodies.join();
		self.held.clear();
		let slot = |handle| Some(self.handles_to_bodies.get(&handle)?.index());
		let held = self.constraints.bodies().filter_map(|[first, second]| {
			let (first, second) = (slot(first)?, slot(second)?);
			Some([first.min(second), first.max(second)])
		});
		self.held.extend(held);
		self.held.sort_unstable();
	}

	/// Finds the contacts that `round` of the step's search is for in the share of the swept bounds that one of
	/// `lanes` lanes has, and keeps them in that lane's storage, with the sleeping bodies that the search wakes.
	///
	/// Bodies in a dense part of a pile, or with shapes that cost more to test, take longer than others. The shares
	/// are sized by how long each took in the last step, so that no lane keeps the others waiting. The contacts come
	/// out in the same order whatever the shares are.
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

	/// Gathers the contacts that `round` of the step's search found in every share, and wakes the islands of the
	/// sleeping bodies that the search found a body that moves near. Returns whether any woke, which have contacts
	/// for the next round to find.
	///
	/// A body that wakes starts the step as the bodies that were awake did: gravity pulls it, the solver takes it as
	/// it is then, and the contacts that were found with it change it.
	fn gather_share_contacts(&mut self, lanes: usize, round: u32, dt: MediaTime) -> bool {
		// Shares are consecutive ranges of the swept bounds, so taking them in lane order keeps the order one scan
		// finds, round after round. Each share gets the storage its contacts had in an earlier step.
		let first_part = round as usize * lanes;
		for (lane, share) in self.shares.iter_mut().take(lanes).enumerate() {
			std::mem::swap(self.contacts.part_mut(first_part + lane), &mut share.contacts);
			self.roused.append(&mut share.roused);
		}
		let woke = !self.roused.is_empty();
		let (bodies, pull) = (self.bodies.get_mut(), self.gravity * dt.as_seconds_f32());
		for slot in self.roused.drain(..) {
			self.sleep.wake(bodies, slot as usize, round + 1, |slot, body| {
				body.apply_linear_impulse(pull * body.mass());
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

	/// Sorts the contacts that were gathered into the first `parts` parts into batches. Returns how many batches
	/// lanes should share, and whether any contacts are left for one lane to prepare and solve. From here on, each
	/// of `lanes` lanes has its own bodies again.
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

	/// Prepares one lane's share of the groups of the stage's batch and keeps them in that lane's storage, after the
	/// groups of the batches before it.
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
		let (bodies, slots) = (&*self.bodies.get_mut(), &self.handles_to_bodies);
		let body = |handle| {
			let index = *slots.get(&handle)?;
			Some((index.index(), bodies.get(index)?))
		};
		self.constraints.pre_solve(body, &mut self.solver, dt.as_seconds_f32());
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

	/// Ends the step for one lane's share of the work that follows the passes over the contacts.
	///
	/// The lane keeps the impulses of the contacts it prepared for the next step to start from. It then gives the
	/// bodies in its share of the body slots the velocities the passes left them with, moves the dynamic ones to
	/// where they are after `dt`, and publishes their transforms to `transforms_tx`, in slot order.
	fn finish_share(&self, lane: &ConcreteLane<'_>, dt: MediaTime, transforms_tx: &impl Channel<TransformationUpdate>) {
		let mut share = self.shares.own(lane);
		self.solver.keep_pushes(&share.groups);
		share.groups.clear();
		share.batch_ends.clear();
		// One lane prepared and solved the contacts that are in no shared batch, so one lane keeps their impulses.
		if lane.idx() == 0 {
			self.solver.keep_rest_pushes();
		}

		let solved = self.solver.solved();
		for (slot, body) in self.bodies.own(lane).items() {
			// Nothing moved a sleeping body, and what the solver has of it is from before it fell asleep.
			let Rest::Awake { strayed, .. } = body.rest else {
				continue;
			};
			solved.give(slot, body);
			if body.body_type == BodyTypes::Dynamic {
				body.update(dt);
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
		// Creation messages are upserts so one entity handle always owns at most one simulated body. A driven
		// body's handle stays driven for the body that replaces it.
		self.remove_body(handle);

		let Body {
			body_type,
			shape: collision_shape,
			velocity: linear_velocity,
			mass,
			center_of_mass,
			elasticity,
			friction,
			rotates,
			gravity,
		} = body;
		debug_assert!(
			body_type != BodyTypes::Dynamic || (mass.is_finite() && mass > 0.0),
			"Dynamic body mass is invalid. The most likely cause is creating a body with a nonpositive or non-finite mass."
		);
		let index = self.bodies.get_mut().push(PhysicsBody {
			body_type,
			// Spatial state arrives independently through TransformationUpdate.
			position: math::Point::origin(),
			orientation: math::Orientation::identity(),
			scale: Scale::identity(),
			linear_velocity,
			angular_velocity: Vector::zero(),
			collision_shape,
			inv_mass: if body_type == BodyTypes::Dynamic { 1.0 / mass } else { 0.0 },
			center_of_mass,
			elasticity,
			friction,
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
		// A constraint that waited for the body acts from now on. The transform that places the body wakes what
		// sleeps where it is.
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

	/// Removes and returns the physics body for `handle`.
	///
	/// The bodies that slept with it wake, and so do those that sleep near it, which may lie on it.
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

/// Adds to `found` the contacts that `round` of a step's search is for, between each body in `range` of the swept
/// `bounds` and the bodies after it. Adds to `roused` the slot of every sleeping body whose bounds reach a body that
/// stirs, as [`Rest::Awake`] tells, which may be there more than once.
///
/// A contact changes nothing unless one of its bodies is awake and has mass. The first round, zero, tests the pairs
/// with such a body. Each later round tests the pairs that only have one since the round before it woke bodies, so
/// every pair is tested once.
///
/// Ranges that cover every scan position find each contact once, in the same order whatever the ranges are.
///
/// A pair whose contacts take a search over its shapes gets the contacts that `recycled` keeps for it instead, when
/// they are close enough. `share` keeps the manifold of every such pair for the next step.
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
		// The body in the lower slot comes first, so that a pair's contacts are the same from step to step whichever
		// way the scan finds it.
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
		// A body that moves may be about to push into a sleeping body, or to leave it without what it lies on, so it
		// wakes it whether they touch yet or not.
		for (sleeper, slot, other) in [(a, first, b), (b, second, a)] {
			if sleeper.is_asleep() && matches!(other.rest, Rest::Awake { stirs: true, .. }) {
				roused.push(slot as u32);
			}
		}
	});
}

/// Returns where the ray of `query` first meets one of `bodies` within its length, sleeping ones included, skipping
/// sensors and the body the query ignores.
///
/// Every body is tested in turn. Each hit shortens how far the ray reaches, so the bodies whose bounds it no longer
/// reaches are passed over without casting against their shapes. A query with a radius sweeps a ball, which meets a
/// body where a point meets the body grown by that radius, so both the bounds and the shape grow by it.
fn first_hit(bodies: &StableVec<PhysicsBody>, query: &RayQuery) -> Option<RayHit> {
	let ray = query.ray();
	let radius = query.radius();
	let grow = Vector::new(radius, radius, radius);
	let mut nearest = None;
	let mut reach = query.max_distance();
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

/// Returns whether two axis-aligned boxes overlap or touch on all three axes.
fn aabb_overlap(a: &AABB, b: &AABB) -> bool {
	let (a_min, a_max) = (a.min().to_array(), a.max().to_array());
	let (b_min, b_max) = (b.min().to_array(), b.max().to_array());
	(0..3).all(|axis| a_min[axis] <= b_max[axis] && b_min[axis] <= a_max[axis])
}

/// The `Recycled` struct gives a search for contacts the manifolds of the last step that it may recycle.
#[derive(Clone, Copy)]
struct Recycled<'a> {
	manifolds: &'a [ManifoldPart],
	/// The lane that searches.
	lane: usize,
	/// The slots of the pairs that a constraint holds, the lower first, in order. Their contacts are found again in
	/// every step.
	held: &'a [[usize; 2]],
}

impl Recycled<'_> {
	/// Adds the contacts between `a`, in slot `i`, and `b`, in slot `j`, whose contacts take a search, to
	/// `contacts`: the ones of the last step's manifold of the pair, moved with the bodies, when they are close
	/// enough, and otherwise the ones a search finds. Keeps the pair's manifold in `kept` for the next step.
	// Made part of the search for contacts, where most pairs do not take this way, this made that search's steps
	// of every pile slower.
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
		// Bodies that only meet later in the step have contacts that change with how fast they move, so only
		// contacts where the bodies are now are kept. Bodies that move far enough in a step not to touch again where
		// they are move too far for them to be recycled.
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

/// The `Share` struct holds what one lane produces from its share of a stage until one lane collects it.
///
/// The storage is kept between steps so lanes do not allocate.
#[derive(Default)]
struct Share {
	/// The contacts found in a share of the swept bounds.
	contacts: ContactPart,
	/// The slots of the sleeping bodies that those contacts touch.
	roused: Vec<u32>,
	/// Working storage for finding those contacts.
	scratch: ContactScratch,
	/// The manifolds of the pairs whose contacts the lane found with a search or recycled in this step, for the next
	/// step to recycle.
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
