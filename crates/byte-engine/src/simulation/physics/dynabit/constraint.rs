//! Dynabit joint and distance constraints: [`Constraints`] builds Jacobian [`Row`]s via [`Joined`], warm-starts, and solves [`SOLVES`] times before each contact pass.

use std::{collections::hash_map::Entry, ops::Range};

use math::{Orientation, Point, Radians, UnitVector, Vector};
use utils::{StableVec, hash::HashMap};

use crate::{
	core::handle::Handle,
	simulation::physics::{
		LocalSpace,
		constraint::{Constraint, Kind, Resistance},
		dynabit::{
			body::PhysicsBody,
			contact::{Contact, Contacts},
			solver::{BodyMotion, BodyState, ContactSolver, OVERLAP_SLACK},
		},
	},
};

/// Max rows per constraint (hinge with everything: 3 pin, 2 align, 1 limit, 1 resistance, 1 friction).
const ROWS: usize = 8;

/// The range of impulses of a row that both pulls and pushes, as far as it takes.
const BOTH_WAYS: [f32; 2] = [f32::NEG_INFINITY, f32::INFINITY];

/// The range of impulses of a row that only pushes its bodies apart.
const PUSHES: [f32; 2] = [f32::NEG_INFINITY, 0.0];

/// Constraint Gauss-Seidel passes before each contact pass; warm-starting lets 4 passes hold heavy chains tight.
const SOLVES: usize = 4;

/// Passes over the rows of a constraint whose limit bounces its body back, in place of [`SOLVES`]. The bounce turns the
/// body around in one step, and its pin has to turn the body's speed around with its spin. With too few passes the two
/// disagree, and the next step brakes the body to make them agree.
const BOUNCE_SOLVES: usize = 16;

/// Clamps warm-start impulses (N·s) so runaway impulses don't explode bodies on the next step.
const MAX_KEPT_IMPULSE: f32 = 1e5;

/// Most passes over the constraints that put their bodies back in place after a step moved them. A body that lands takes
/// this many for its contacts and a chain of joints to agree. Passes stop once every body is in place.
const CORRECTIONS: usize = 10;

/// Deadband (meters / radians) below which position/angle error isn't corrected, avoiding jitter.
const ERROR_SLACK: f32 = 0.001;

/// How fast, in radians per second, a body must reach a limit to bounce off it. A slower one stops, so that a body that
/// leans on a limit rests there.
const BOUNCE_SPIN: f32 = 0.5;

/// World constraint store and solver; call [`Self::pre_solve`], [`Self::solve`] before each contact pass, [`Self::post_solve`] after, and [`Self::correct`] once the bodies have moved.
#[derive(Default)]
pub(crate) struct Constraints {
	/// The constraints, in the order they are solved in.
	held: Vec<Held>,
	/// Where each constraint is in `held`, by the handle it was created with.
	places: HashMap<Handle, usize>,
	/// Active step rows reused across steps to avoid allocation.
	rows: Vec<Row>,
	/// The ranges of `rows` whose constraint bounces its body off a limit in this step.
	bounces: Vec<Range<usize>>,
	/// The slots of the bodies that the step's rows hold, in order.
	moved: Vec<usize>,
	/// The step's contacts of those bodies.
	touches: Vec<Touch>,
}

/// The `Held` struct keeps one constraint with what the steps work out for it.
struct Held {
	handle: Handle,
	constraint: Constraint,
	/// Initial relative orientation of body 2 in body 1's frame (latched on first active step).
	rest: Option<Orientation>,
	/// The impulse the last step left each of the constraint's rows at, which the next one starts from.
	kept: [f32; ROWS],
}

impl Constraints {
	/// Returns whether the world has no constraints, so that a step has none to solve.
	pub(crate) fn is_empty(&self) -> bool {
		self.held.is_empty()
	}

	/// Inserts or replaces `constraint` under `handle`, returning any prior constraint.
	pub(crate) fn insert(&mut self, handle: Handle, constraint: Constraint) -> Option<Constraint> {
		let held = Held {
			handle,
			constraint,
			rest: None,
			kept: [0.0; ROWS],
		};
		match self.places.entry(handle) {
			Entry::Occupied(place) => Some(std::mem::replace(&mut self.held[*place.get()], held).constraint),
			Entry::Vacant(place) => {
				place.insert(self.held.len());
				self.held.push(held);
				None
			}
		}
	}

	/// Forgets the constraint that was kept under `handle`, if any, and returns it.
	pub(crate) fn remove(&mut self, handle: Handle) -> Option<Constraint> {
		let place = self.places.remove(&handle)?;
		let removed = self.held.swap_remove(place);
		// The last constraint took the place of the removed one.
		if let Some(moved) = self.held.get(place) {
			self.places.insert(moved.handle, place);
		}
		Some(removed.constraint)
	}

	/// Returns every constraint.
	pub(crate) fn iter(&self) -> impl Iterator<Item = &Constraint> + '_ {
		self.held.iter().map(|held| &held.constraint)
	}

	/// Builds active constraint rows for step `dt`, applies warm-start impulses to `solver`, and keeps those of the
	/// step's `contacts` that [`Self::correct`] needs.
	pub(crate) fn pre_solve(
		&mut self,
		bodies: &StableVec<PhysicsBody>,
		slot: impl Fn(Handle) -> Option<usize>,
		contacts: &Contacts,
		solver: &mut ContactSolver,
		dt: f32,
	) {
		self.rows.clear();
		self.bounces.clear();
		self.touches.clear();
		let body = |handle| slot(handle).and_then(|slot| Some((slot, bodies.get_slot(slot)?)));
		if !dt.is_finite() || dt <= 0.0 {
			return;
		}
		for (place, held) in self.held.iter_mut().enumerate() {
			// A row that does not act in this step starts the next one it acts in from nothing.
			let kept = std::mem::take(&mut held.kept);
			let [Some((first_slot, first)), Some((second_slot, second))] = held.constraint.bodies().map(&body) else {
				continue;
			};
			// A body keeps to itself whatever it is held to.
			if first_slot == second_slot {
				continue;
			}
			// Preserve warm-start impulses while sleeping so waking resumes cleanly.
			if first.is_asleep() || second.is_asleep() {
				held.kept = kept;
				continue;
			}
			let slots = [first_slot, second_slot];
			let [first_anchor, second_anchor] = held.constraint.anchors();
			let bodies = slots.map(|slot| solver.state(slot));
			let anchors = [first.to_world(first_anchor), second.to_world(second_anchor)];
			if !math::is_finite(anchors[0])
				|| !math::is_finite(anchors[1])
				|| !math::is_finite(bodies[0].center())
				|| !math::is_finite(bodies[1].center())
			{
				continue;
			}
			let joined = Joined {
				place,
				slots,
				bodies,
				anchors,
				turned: [first.orientation, second.orientation],
				errors: Errors::Leave {
					dt,
					spin: second.angular_velocity - first.angular_velocity,
					elasticity: held.constraint.elasticity(),
				},
			};

			let first_row = self.rows.len();
			let rest = *held.rest.get_or_insert_with(|| joined.turn());
			joined.hold(held.constraint.kind(), rest, &mut self.rows);
			// While velocities are solved, only a limit that bounces its body back is off.
			let bounces = self.rows[first_row..].iter().any(Row::is_off);
			if let Some(resistance) = held.constraint.resistance() {
				self.rows.extend(joined.resisted(6, rest, resistance, dt));
			}
			let spin = second.angular_velocity - first.angular_velocity;
			self.rows
				.extend(joined.rubbed(7, held.constraint.kind(), held.constraint.friction(), spin, dt));
			for row in &mut self.rows[first_row..] {
				// A row that only pulls or only pushes may have changed which since it left the impulse.
				let warm = kept[row.number];
				if warm.is_finite() {
					row.pull(solver.pair_mut(slots), warm.clamp(row.range[0], row.range[1]));
				}
			}
			if bounces {
				self.bounces.push(first_row..self.rows.len());
			}
		}

		let moved = &mut self.moved;
		moved.clear();
		moved.extend(self.rows.iter().flat_map(|row| row.slots));
		moved.sort_unstable();
		moved.dedup();
		let touches = contacts.iter().filter_map(|contact| {
			let slots = [contact.a.object as usize, contact.b.object as usize];
			let touches = slots.iter().any(|slot| moved.binary_search(slot).is_ok());
			touches
				.then(|| pair(bodies, slots))
				.flatten()
				.map(|pair| Touch::new(contact, pair))
		});
		self.touches.extend(touches);
	}

	/// Runs [`SOLVES`] sequential Gauss-Seidel passes over active rows on a single lane (coupled rows depend on order).
	pub(crate) fn solve(&mut self, solver: &mut ContactSolver) {
		for _ in 0..SOLVES {
			for row in &mut self.rows {
				row.solve(solver.pair_mut(row.slots));
			}
		}
		for bounce in &self.bounces {
			for _ in SOLVES..BOUNCE_SOLVES {
				for row in &mut self.rows[bounce.clone()] {
					row.solve(solver.pair_mut(row.slots));
				}
			}
		}
	}

	/// Saves clamped finite impulses (within [`MAX_KEPT_IMPULSE`]) for next-step warm-starting.
	pub(crate) fn post_solve(&mut self) {
		for row in self.rows.drain(..) {
			// Discard NaN/inf so a bad step never poisons subsequent warm-starts.
			self.held[row.place].kept[row.number] = if row.applied.is_finite() {
				row.applied.clamp(-MAX_KEPT_IMPULSE, MAX_KEPT_IMPULSE)
			} else {
				0.0
			};
		}
	}

	/// Moves and turns `bodies` back to where their constraints hold them, once the step has moved them, and leaves
	/// their velocities as they are. `slot` returns which of `bodies` has a handle.
	///
	/// Bodies move in a straight line through a step, however they turn, which takes the anchors of a turning body off
	/// what they are held to. Making up for that with velocity would add energy to the bodies, so this follows the
	/// nonlinear Gauss-Seidel position correction of Box2D (<https://box2d.org/posts/2024/02/solver2d/>). Contacts take
	/// part in it, and have the last word, so that no constraint pushes its body into what the body touches.
	pub(crate) fn correct(&mut self, bodies: &mut StableVec<PhysicsBody>, slot: impl Fn(Handle) -> Option<usize>) {
		let Self { held, rows, touches, .. } = self;
		for _ in 0..CORRECTIONS {
			let mut corrected = false;
			for held in held.iter() {
				let (Some(rest), [Some(first), Some(second)]) = (held.rest, held.constraint.bodies().map(&slot)) else {
					continue;
				};
				let slots = [first, second];
				let Some(pair) = pair(bodies, slots).filter(|pair| pair.iter().all(|body| !body.is_asleep())) else {
					continue;
				};
				let anchors = held.constraint.anchors();
				let anchors = [pair[0].to_world(anchors[0]), pair[1].to_world(anchors[1])];
				Joined::moved(slots, pair, anchors).hold(held.constraint.kind(), rest, rows);
				corrected |= displace(bodies, slots, rows);
			}
			for touch in touches.iter() {
				let (Some(pair), Some(anchors)) = (pair(bodies, touch.slots), touch.anchors(bodies)) else {
					continue;
				};
				let closing = touch.apart(anchors) - touch.least;
				rows.extend(Joined::moved(touch.slots, pair, anchors).along(0, touch.normal, closing, PUSHES));
				corrected |= displace(bodies, touch.slots, rows);
			}
			if !corrected {
				break;
			}
		}
	}
}

/// Returns the bodies in `slots`.
fn pair(bodies: &StableVec<PhysicsBody>, slots: [usize; 2]) -> Option<[&PhysicsBody; 2]> {
	Some([bodies.get_slot(slots[0])?, bodies.get_slot(slots[1])?])
}

/// Solves `rows` for how far the bodies in `slots` move, moves them, and empties `rows`. Returns whether they had to move.
fn displace(bodies: &mut StableVec<PhysicsBody>, slots: [usize; 2], rows: &mut Vec<Row>) -> bool {
	let off = rows.iter().any(Row::is_off);
	if off {
		let mut moves = [BodyMotion::default(); 2];
		for _ in 0..SOLVES {
			for row in rows.iter_mut() {
				row.solve(moves.each_mut());
			}
		}
		for (slot, moved) in slots.into_iter().zip(&moves) {
			let [travel, turn, _] = moved.parts();
			// Nothing moves a body that is static or asleep, not even by a rounding error.
			if let Some(body) = bodies.get_slot_mut(slot).filter(|_| travel != Vector::zero() || turn != Vector::zero()) {
				(body.position, body.orientation) = body.displaced(travel, turn);
			}
		}
	}
	rows.clear();
	off
}

/// The `Touch` struct keeps a contact of a body that a constraint holds, for [`Constraints::correct`] to respect.
struct Touch {
	/// The slots of the two bodies.
	slots: [usize; 2],
	/// From the first body toward the second.
	normal: Vector,
	/// Where each body touches the other, as the body has it.
	points: [Point<LocalSpace>; 2],
	/// How far apart the bodies are along the normal when `points` are at the same place.
	offset: f32,
	/// The least distance, negative for an overlap, that the step may leave the bodies apart. Contacts part bodies that
	/// started it deeper in each other over several steps, so it is as deep as they were.
	least: f32,
}

impl Touch {
	/// Returns the touch of `contact` between `pair`, which the step has not moved yet.
	fn new(contact: &Contact, pair: [&PhysicsBody; 2]) -> Self {
		let normal = Vector::from(contact.normal);
		let points = [contact.a.point, contact.b.point];
		Self {
			slots: [contact.a.object as usize, contact.b.object as usize],
			normal,
			points: std::array::from_fn(|side| {
				// The contact is where the bodies get to by the time they touch.
				let (position, orientation, _) = pair[side].moved(contact.toi);
				let offset = orientation.inverse().rotate_vector(points[side] - position);
				Point::from_array(offset.to_array())
			}),
			offset: -contact.depth - (points[1] - points[0]).dot(normal),
			least: (-contact.depth).min(-OVERLAP_SLACK),
		}
	}

	/// Returns where each body's point of the touch is now.
	fn anchors(&self, bodies: &StableVec<PhysicsBody>) -> Option<[Point; 2]> {
		let pair = pair(bodies, self.slots)?;
		Some([pair[0].to_world(self.points[0]), pair[1].to_world(self.points[1])])
	}

	/// Returns how far apart the bodies are with their points at `anchors`, negative for an overlap.
	fn apart(&self, anchors: [Point; 2]) -> f32 {
		self.offset + (anchors[1] - anchors[0]).dot(self.normal)
	}
}

/// What the [`Row`]s of a step do about bodies that are away from where their constraint holds them.
#[derive(Clone, Copy)]
enum Errors {
	/// They only keep the error from growing over a step of `dt` seconds: the rows solve velocities. A limit that the
	/// second body reaches in the step, as it turns by `spin` relative to the first, turns it back with the share
	/// `elasticity` of its speed.
	Leave { dt: f32, spin: Vector, elasticity: f32 },
	/// They take the error up at once: the rows solve how far the bodies move.
	TakeUp,
}

/// Per-step snapshot of a constraint's two bodies used to build its [`Row`]s.
struct Joined {
	/// Where the constraint is among the world's.
	place: usize,
	/// The slots of the two bodies.
	slots: [usize; 2],
	/// What the solver took of the two bodies.
	bodies: [BodyState; 2],
	/// Where each body's anchor is in the world.
	anchors: [Point; 2],
	/// How each body is turned.
	turned: [Orientation; 2],
	errors: Errors,
}

impl Joined {
	/// Returns the bodies in `slots`, which the step has moved, held at `anchors`.
	fn moved(slots: [usize; 2], pair: [&PhysicsBody; 2], anchors: [Point; 2]) -> Self {
		Self {
			place: 0,
			slots,
			bodies: pair.map(|body| {
				if body.is_asleep() {
					BodyState::fixed(body)
				} else {
					BodyState::of(body)
				}
			}),
			anchors,
			turned: pair.map(|body| body.orientation),
			errors: Errors::TakeUp,
		}
	}

	/// Returns how the second body is turned relative to the first.
	fn turn(&self) -> Orientation {
		self.turned[0].inverse().compose(self.turned[1])
	}

	/// Adds the rows that hold the bodies as `kind` says, where `rest` is the turn between them that it counts from.
	fn hold(&self, kind: Kind, rest: Orientation, rows: &mut Vec<Row>) {
		let pins = |axis| Pins::new(self.turned, rest, axis);
		// Rows 0..3 pin anchors; remaining rows constrain relative rotation.
		match kind {
			Kind::Distance { length } => rows.extend(self.rod(length)),
			Kind::Hinge { axis, limit } => {
				let pins = pins(axis);
				let stopped = limit.and_then(|limit| self.twist_stop(5, &pins, limit));
				rows.extend(self.pin().chain(self.aligned(&pins)).chain(stopped));
			}
			Kind::ConstantVelocity { axis, limit } => {
				let pins = pins(axis);
				let stopped = limit.and_then(|limit| self.lean_stop(4, &pins, limit));
				rows.extend(self.pin().chain(self.untwisted(3, &pins)).chain(stopped));
			}
			Kind::Ball { axis, lean, twist } => {
				let pins = pins(axis);
				let twist = twist.and_then(|limit| self.twist_stop(3, &pins, limit));
				let lean = lean.and_then(|limit| self.lean_stop(4, &pins, limit));
				rows.extend(self.pin().chain(twist).chain(lean));
			}
		}
	}

	/// Builds a distance row along the anchor-to-anchor axis (`None` if invalid, or zero-length and already coincident).
	fn rod(&self, length: f32) -> Option<Row> {
		if !length.is_finite() || length < 0.0 {
			return None;
		}
		let apart = self.anchors[1] - self.anchors[0];
		let distance = apart.length();
		if !distance.is_finite() {
			return None;
		}
		let direction = if distance > f32::EPSILON {
			apart / distance
		} else if length > 0.0 {
			// Anchors at the same place are as far from their length along every direction, so any one parts them.
			Vector::new(1.0, 0.0, 0.0)
		} else {
			return None;
		};
		self.along(0, direction, self.take_up(distance - length), BOTH_WAYS)
	}

	/// Builds 3 world-axis anchor pin rows (fixed axes keep warm-start impulses consistent across steps).
	fn pin(&self) -> impl Iterator<Item = Row> {
		let off = (self.anchors[1] - self.anchors[0]).to_array();
		let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
		(0..3).filter_map(move |axis| self.along(axis, Vector::from_array(axes[axis]), self.take_up(off[axis]), BOTH_WAYS))
	}

	/// Builds 2 rows keeping the second body's pin aligned with the first (hinge).
	fn aligned(&self, pins: &Pins) -> impl Iterator<Item = Row> {
		// Zero out second pin's components along two axes orthogonal to first pin.
		let second_pin = pins.world[1];
		let across = across(pins.axis).map(|across| to_world(pins.first, across));
		(3..).zip(across).filter_map(move |(number, across)| {
			self.about(
				number,
				second_pin.cross(across),
				self.take_up(across.dot(second_pin)),
				BOTH_WAYS,
			)
		})
	}

	/// Builds a row blocking twist about the pin (CV joint); `None` if folded 180°.
	fn untwisted(&self, number: usize, pins: &Pins) -> Option<Row> {
		self.about(number, pins.twists_about?, self.take_up(pins.twist), BOTH_WAYS)
	}

	/// Builds a one-sided row clamping twist to the nearer bound of `limit`; `None` if folded 180° or invalid.
	fn twist_stop(&self, number: usize, pins: &Pins, limit: [Radians; 2]) -> Option<Row> {
		let [back, on] = limit.map(Radians::value);
		if !back.is_finite() || !on.is_finite() || back > on || !pins.twist.is_finite() {
			return None;
		}
		// Clamp only against the nearer limit bound with a one-sided impulse range.
		let (end, range) = if pins.twist - back < on - pins.twist {
			(back, [f32::NEG_INFINITY, 0.0])
		} else {
			(on, [0.0, f32::INFINITY])
		};
		let about = pins.twists_about?;
		let closing = self.stop(pins.twist - end, (back..=on).contains(&pins.twist), about, range);
		self.about(number, about, closing, range)
	}

	/// Builds a one-sided row limiting pin lean to `limit`; `None` when pins are aligned or limit is invalid.
	fn lean_stop(&self, number: usize, pins: &Pins, limit: Radians) -> Option<Row> {
		let limit = limit.value();
		if !limit.is_finite() || limit < 0.0 {
			return None;
		}
		// The second pin leans away from the first by turning about the direction across both.
		let [first_pin, second_pin] = pins.world;
		let leans_about = first_pin.cross(second_pin);
		let sine = leans_about.length();
		if !sine.is_finite() || sine <= f32::EPSILON {
			return None;
		}
		let past = sine.atan2(first_pin.dot(second_pin)) - limit;
		let (about, range) = (leans_about / sine, [0.0, f32::INFINITY]);
		self.about(number, about, self.stop(past, past <= 0.0, about, range), range)
	}

	/// Builds a torque-capped resistive row opposing further rotation away from `rest` (`None` at rest).
	fn resisted(&self, number: usize, rest: Orientation, resistance: Resistance, dt: f32) -> Option<Row> {
		// Axis-angle deviation from rest; angular velocity along this axis changes the deviation angle.
		let turn = self.turn().compose(rest.inverse());
		let turn = turn.to_rotation_vector::<LocalSpace>();
		let angle = turn.length();
		if !angle.is_finite() || angle <= f32::EPSILON {
			return None;
		}
		// Cap one-sided impulse to torque * dt so resistance slows/stops without reversing motion.
		let most = resistance.torque(Radians::new(angle)) * dt;
		// A torque that is not finite, or that would push the body on, holds nothing back.
		if !most.is_finite() || most <= 0.0 {
			return None;
		}
		self.about(number, to_world(self.turned[0], turn / angle), 0.0, [0.0, most])
	}

	/// Builds a row that brakes the turn `spin` between the bodies with up to `torque` (`None` without a joint or a torque).
	///
	/// A hinge is braked about its pin both ways, which also holds it at rest. The other joints have no one direction to
	/// turn about, so they are braked about the one they turn in.
	fn rubbed(&self, number: usize, kind: Kind, torque: f32, spin: Vector, dt: f32) -> Option<Row> {
		let most = torque * dt;
		if !most.is_finite() || most <= 0.0 {
			return None;
		}
		match kind {
			Kind::Distance { .. } => None,
			Kind::Hinge { axis, .. } => {
				let pin = to_world(self.turned[0], axis.into_vector());
				self.about(number, pin, 0.0, [-most, most])
			}
			Kind::ConstantVelocity { .. } | Kind::Ball { .. } => {
				let speed = spin.length();
				if !speed.is_finite() || speed <= f32::EPSILON {
					return None;
				}
				self.about(number, spin / speed, 0.0, [0.0, most])
			}
		}
	}

	/// Builds a linear row along unit `direction` that closes `closing` within impulse `range`.
	fn along(&self, number: usize, direction: Vector, closing: f32, range: [f32; 2]) -> Option<Row> {
		// Lever arms mapping each body's angular velocity to anchor linear velocity along `direction`.
		let arms = [0, 1].map(|side| (self.anchors[side] - self.bodies[side].center()).cross(direction));
		self.row(number, direction, arms, closing, range)
	}

	/// Builds an angular row about `arm` targeting relative speed `closing` within impulse `range`.
	fn about(&self, number: usize, arm: Vector, closing: f32, range: [f32; 2]) -> Option<Row> {
		self.row(number, Vector::zero(), [arm; 2], closing, range)
	}

	/// Assembles a [`Row`], or `None` if neither body has nonzero effective mobility along it or any input is invalid.
	fn row(&self, number: usize, direction: Vector, arms: [Vector; 2], closing: f32, range: [f32; 2]) -> Option<Row> {
		let finite = |v: Vector| v.x().is_finite() && v.y().is_finite() && v.z().is_finite();
		if !closing.is_finite()
			|| !finite(direction)
			|| !finite(arms[0])
			|| !finite(arms[1])
			|| range[0].is_nan()
			|| range[1].is_nan()
			|| range[0] > range[1]
		{
			return None;
		}
		// Effective inverse mass = linear inverse masses + rotational inverse inertia projections.
		let turns = [0, 1].map(|side| self.bodies[side].turn(arms[side]));
		let inverse_mass = [0, 1].map(|side| self.bodies[side].inverse_mass());
		if !finite(turns[0])
			|| !finite(turns[1])
			|| !inverse_mass[0].is_finite()
			|| !inverse_mass[1].is_finite()
		{
			return None;
		}
		let resistance =
			direction.length_squared() * (inverse_mass[0] + inverse_mass[1]) + arms[0].dot(turns[0]) + arms[1].dot(turns[1]);
		// Two bodies that nothing moves or turns so, or mass or inertia data that is not valid.
		if !resistance.is_finite() || resistance <= f32::EPSILON {
			return None;
		}
		let mass = 1.0 / resistance;
		if !mass.is_finite() {
			return None;
		}
		Some(Row {
			place: self.place,
			number,
			slots: self.slots,
			direction,
			arms,
			turns,
			inverse_mass,
			mass,
			closing,
			range,
			applied: 0.0,
		})
	}

	/// Closing for a one-sided angular limit about `about` (`past` radians beyond bound), whose row takes impulses in `range`.
	fn stop(&self, past: f32, within: bool, about: Vector, range: [f32; 2]) -> f32 {
		if let Errors::Leave { dt, spin, elasticity } = self.errors {
			let speed = spin.dot(about);
			// The range has the sign of the way that leads past the limit.
			let toward = if range[1] > 0.0 { speed } else { -speed };
			let reach = if within { past.abs() / dt } else { 0.0 };
			if elasticity > 0.0 && toward > reach.max(BOUNCE_SPIN) {
				return elasticity * speed;
			}
		}
		match self.errors {
			// Allow motion up to the limit boundary within this step, but not past it.
			Errors::Leave { dt, .. } if within => past / dt,
			Errors::TakeUp if within => past,
			_ => self.take_up(past),
		}
	}

	/// Closing for error `off`: none while velocities are solved, or what is outside [`ERROR_SLACK`].
	fn take_up(&self, off: f32) -> f32 {
		match self.errors {
			Errors::Leave { .. } => 0.0,
			Errors::TakeUp => off.signum() * (off.abs() - ERROR_SLACK).max(0.0),
		}
	}
}

/// Joint pin orientations and twist decomposition relative to the initial rest pose.
struct Pins {
	/// How the first body is turned.
	first: Orientation,
	/// The direction of the pin as the first body has it.
	axis: Vector<LocalSpace>,
	/// Where each body's pin points in the world.
	world: [Vector; 2],
	/// Twist angle (radians, CCW around pin) from rest.
	twist: f32,
	/// Halfway-bisector twist Jacobian axis (keeps CV joint speeds equal); `None` when pins are antiparallel.
	twists_about: Option<Vector>,
}

impl Pins {
	/// Computes world pins and swing-twist decomposition about `axis` relative to `rest`.
	fn new(turned: [Orientation; 2], rest: Orientation, axis: UnitVector<LocalSpace>) -> Self {
		// Expected first-body orientation if it had rotated rigidly with body 2 since rest.
		let followed = turned[1].compose(rest.inverse());
		let axis = axis.into_vector();

		// Swing-twist decomposition: extract shortest-arc twist about `axis` from quaternion projection.
		let [x, y, z, w] = turned[0].inverse().compose(followed).to_array();
		let along = Vector::<LocalSpace>::new(x, y, z).dot(axis);
		let twist = 2.0 * (along * w.signum()).atan2(w.abs());

		let world = [to_world(turned[0], axis), to_world(followed, axis)];
		let alike = 1.0 + world[0].dot(world[1]);
		Self {
			first: turned[0],
			axis,
			world,
			twist,
			twists_about: (alike > f32::EPSILON).then(|| (world[0] + world[1]) / alike),
		}
	}
}

/// Returns where `local`, a direction of a body that is turned by `orientation`, points in the world.
fn to_world(orientation: Orientation, local: Vector<LocalSpace>) -> Vector {
	// Rotating a local direction into the world frame crosses a spatial math boundary.
	Vector::from_maths(orientation.into_maths() * local.into_maths())
}

/// Returns two unit vectors that are square to `axis`, a unit vector, and to each other.
fn across(axis: Vector<LocalSpace>) -> [Vector<LocalSpace>; 2] {
	// Cross with the least-aligned cardinal axis to avoid near-zero length.
	let [x, y, z] = axis.to_array().map(f32::abs);
	let least = if x <= y && x <= z {
		[1.0, 0.0, 0.0]
	} else if y <= z {
		[0.0, 1.0, 0.0]
	} else {
		[0.0, 0.0, 1.0]
	};
	let first = axis.cross(Vector::from_array(least));
	let first = first / first.length();
	[first, axis.cross(first)]
}

/// Precomputed 1-DOF constraint Jacobian row solved sequentially against two body motions.
struct Row {
	/// Where the row's constraint is among the world's, and which of that constraint's rows this is.
	place: usize,
	number: usize,
	/// The slots of the two bodies.
	slots: [usize; 2],
	/// Linear constraint axis from body 1 to body 2 (zero for purely angular rows).
	direction: Vector,
	/// For each body, how its spin adds to the speed the row limits.
	arms: [Vector; 2],
	/// For each body, how a unit impulse of the row changes its spin.
	turns: [Vector; 2],
	inverse_mass: [f32; 2],
	/// The impulse that changes the speed the row limits by one.
	mass: f32,
	/// Speed, or distance while correcting, that the row closes (negative when it may still open that far).
	closing: f32,
	/// Clamped impulse bounds (one bound is 0 for one-sided limits/resistance).
	range: [f32; 2],
	/// Accumulated impulse applied so far (positive pulls anchors together).
	applied: f32,
}

impl Row {
	/// Returns whether the bodies are away from where the row holds them, before it has done anything.
	fn is_off(&self) -> bool {
		self.closing.clamp(self.range[0], self.range[1]) != 0.0
	}

	/// Applies one clamped Gauss-Seidel impulse delta to `motions` toward `closing`.
	fn solve(&mut self, motions: [&mut BodyMotion; 2]) {
		let ([first_linear, first_angular, _], [second_linear, second_angular, _]) = (motions[0].parts(), motions[1].parts());
		let parting_speed = self.direction.dot(second_linear - first_linear) + second_angular.dot(self.arms[1])
			- first_angular.dot(self.arms[0]);
		let wanted = self.applied + (parting_speed + self.closing) * self.mass;
		if !wanted.is_finite() {
			return;
		}
		let delta = wanted.clamp(self.range[0], self.range[1]) - self.applied;
		if delta.is_finite() {
			self.pull(motions, delta);
		}
	}

	/// Applies `impulse` symmetrically to both bodies and updates `applied`.
	fn pull(&mut self, motions: [&mut BodyMotion; 2], impulse: f32) {
		// The first body goes along the direction, toward the second one, and the second body against it.
		for (side, (motion, toward)) in motions.into_iter().zip([1.0, -1.0]).enumerate() {
			motion.push(
				self.direction * (toward * impulse * self.inverse_mass[side]),
				self.turns[side] * (toward * impulse),
			);
		}
		self.applied += impulse;
	}
}
