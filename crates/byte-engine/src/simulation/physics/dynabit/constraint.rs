//! Dynabit joint and distance constraints: [`Constraints`] builds Jacobian [`Row`]s via [`Joined`], warm-starts, and solves [`SOLVES`] times before each contact pass.

use std::collections::hash_map::Entry;

use math::{Orientation, Point, Radians, UnitVector, Vector};
use utils::hash::HashMap;

use crate::{
	core::handle::Handle,
	simulation::physics::{
		LocalSpace,
		constraint::{Constraint, Kind, Resistance},
		dynabit::{
			body::PhysicsBody,
			solver::{BodyMotion, BodyState, ContactSolver},
		},
	},
};

/// Max rows per constraint (hinge with limit + resistance: 3 pin, 2 align, 1 limit, 1 resistance).
const ROWS: usize = 7;

/// The range of impulses of a row that both pulls and pushes, as far as it takes.
const BOTH_WAYS: [f32; 2] = [f32::NEG_INFINITY, f32::INFINITY];

/// Constraint Gauss-Seidel passes before each contact pass; warm-starting lets 4 passes hold heavy chains tight.
const SOLVES: usize = 4;

/// Clamps warm-start impulses (N·s) so runaway impulses don't explode bodies on the next step.
const MAX_KEPT_IMPULSE: f32 = 1e5;

/// Baumgarte position-error bias per step; kept low (0.05) so high-mass-ratio chains don't blow up.
const ERROR_SHARE: f32 = 0.05;

/// Deadband (meters / radians) below which position/angle error isn't corrected, avoiding jitter.
const ERROR_SLACK: f32 = 0.005;

/// World constraint store and solver; call [`Self::pre_solve`], [`Self::solve`] before each contact pass, and [`Self::post_solve`] after.
#[derive(Default)]
pub(crate) struct Constraints {
	/// The constraints, in the order they are solved in.
	held: Vec<Held>,
	/// Where each constraint is in `held`, by the handle it was created with.
	places: HashMap<Handle, usize>,
	/// Active step rows reused across steps to avoid allocation.
	rows: Vec<Row>,
}

/// The `Held` struct keeps one constraint with what the steps work out for it.
struct Held {
	handle: Handle,
	constraint: Constraint,
	/// Initial relative orientation of body 2 in body 1's frame (latched on first active step; `None` for rods).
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

	/// Builds active constraint rows for step `dt` and applies warm-start impulses to `solver`.
	pub(crate) fn pre_solve<'a>(
		&mut self,
		body: impl Fn(Handle) -> Option<(usize, &'a PhysicsBody)>,
		solver: &mut ContactSolver,
		dt: f32,
	) {
		self.rows.clear();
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
				dt,
			};

			let first_row = self.rows.len();
			let turned = [first.orientation, second.orientation];
			let mut rest = || *held.rest.get_or_insert_with(|| turned[0].inverse().compose(turned[1]));
			let mut pins = |axis| Pins::new(turned, rest(), axis);
			// Rows 0..3 pin anchors; remaining rows constrain relative rotation.
			match held.constraint.kind() {
				Kind::Distance { length } => self.rows.extend(joined.rod(length)),
				Kind::Hinge { axis, limit } => {
					let pins = pins(axis);
					let stopped = limit.and_then(|limit| joined.twist_stop(5, &pins, limit));
					self.rows.extend(joined.pin().chain(joined.aligned(&pins)).chain(stopped));
				}
				Kind::ConstantVelocity { axis, limit } => {
					let pins = pins(axis);
					let stopped = limit.and_then(|limit| joined.lean_stop(4, &pins, limit));
					self.rows
						.extend(joined.pin().chain(joined.untwisted(3, &pins)).chain(stopped));
				}
				Kind::Ball { axis, lean, twist } => {
					let pins = pins(axis);
					let twist = twist.and_then(|limit| joined.twist_stop(3, &pins, limit));
					let lean = lean.and_then(|limit| joined.lean_stop(4, &pins, limit));
					self.rows.extend(joined.pin().chain(twist).chain(lean));
				}
			}
			if let Some(resistance) = held.constraint.resistance() {
				self.rows.extend(joined.resisted(6, turned, rest(), resistance));
			}
			for row in &mut self.rows[first_row..] {
				// A row that only pulls or only pushes may have changed which since it left the impulse.
				let warm = kept[row.number];
				if warm.is_finite() {
					row.pull(solver.pair_mut(slots), warm.clamp(row.range[0], row.range[1]));
				}
			}
		}
	}

	/// Runs [`SOLVES`] sequential Gauss-Seidel passes over active rows on a single lane (coupled rows depend on order).
	pub(crate) fn solve(&mut self, solver: &mut ContactSolver) {
		for _ in 0..SOLVES {
			for row in &mut self.rows {
				row.solve(solver.pair_mut(row.slots));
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
	/// The length of the step in seconds.
	dt: f32,
}

impl Joined {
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
		self.along(0, direction, distance - length)
	}

	/// Builds 3 world-axis anchor pin rows (fixed axes keep warm-start impulses consistent across steps).
	fn pin(&self) -> impl Iterator<Item = Row> {
		let off = (self.anchors[1] - self.anchors[0]).to_array();
		let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
		(0..3).filter_map(move |axis| self.along(axis, Vector::from_array(axes[axis]), off[axis]))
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
		let closing = self.stop(pins.twist - end, (back..=on).contains(&pins.twist));
		self.about(number, pins.twists_about?, closing, range)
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
		self.about(number, leans_about / sine, self.stop(past, past <= 0.0), [0.0, f32::INFINITY])
	}

	/// Builds a torque-capped resistive row opposing further rotation away from `rest` (`None` at rest).
	fn resisted(&self, number: usize, turned: [Orientation; 2], rest: Orientation, resistance: Resistance) -> Option<Row> {
		// Axis-angle deviation from rest; angular velocity along this axis changes the deviation angle.
		let turn = turned[0].inverse().compose(turned[1]).compose(rest.inverse());
		let turn = turn.to_rotation_vector::<LocalSpace>();
		let angle = turn.length();
		if !angle.is_finite() || angle <= f32::EPSILON {
			return None;
		}
		// Cap one-sided impulse to torque * dt so resistance slows/stops without reversing motion.
		let most = resistance.torque(Radians::new(angle)) * self.dt;
		// A torque that is not finite, or that would push the body on, holds nothing back.
		if !most.is_finite() || most <= 0.0 {
			return None;
		}
		self.about(number, to_world(turned[0], turn / angle), 0.0, [0.0, most])
	}

	/// Builds a linear row along unit `direction` correcting anchor offset `off`.
	fn along(&self, number: usize, direction: Vector, off: f32) -> Option<Row> {
		// Lever arms mapping each body's angular velocity to anchor linear velocity along `direction`.
		let arms = [0, 1].map(|side| (self.anchors[side] - self.bodies[side].center()).cross(direction));
		self.row(number, direction, arms, self.take_up(off), BOTH_WAYS)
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

	/// Target closing speed for a one-sided angular limit (`past` radians beyond bound).
	fn stop(&self, past: f32, within: bool) -> f32 {
		if within {
			// Allow motion up to the limit boundary within this step, but not past it.
			self.speed_over(past)
		} else {
			self.take_up(past)
		}
	}

	/// Baumgarte bias velocity for error `off` outside [`ERROR_SLACK`].
	fn take_up(&self, off: f32) -> f32 {
		let beyond_slack = off.signum() * (off.abs() - ERROR_SLACK).max(0.0);
		self.speed_over(beyond_slack * ERROR_SHARE)
	}

	/// Velocity covering `distance` in `dt` (0 when paused).
	fn speed_over(&self, distance: f32) -> f32 {
		if self.dt > 0.0 { distance / self.dt } else { 0.0 }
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
	/// Target closing/bias speed (negative when anchors are already too close).
	closing: f32,
	/// Clamped impulse bounds (one bound is 0 for one-sided limits/resistance).
	range: [f32; 2],
	/// Accumulated impulse applied so far (positive pulls anchors together).
	applied: f32,
}

impl Row {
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
