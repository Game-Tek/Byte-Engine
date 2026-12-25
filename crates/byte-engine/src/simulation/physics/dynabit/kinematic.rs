//! Moves kinematic bodies the way a character controller moves a character: toward where their author sends them,
//! stopping at the static and kinematic bodies in the way and sliding along them.
//!
//! This is collide-and-slide, as Fauerby describes it in "Improved Collision detection and Response" (2003), with
//! the crease rule of Quake's `PM_SlideMove` for a move caught between two surfaces. [`Mover::advance`] only works
//! out where a body ends up; [`crate::simulation::physics::dynabit::World`] owns the bodies, keeps each [`Mover`],
//! and applies and publishes the result.

use math::{Point, UnitVector, Vector};
use smallvec::SmallVec;
use utils::StableVec;

use crate::{
	core::handle::Handle,
	simulation::physics::{body::BodyTypes, dynabit::body::PhysicsBody, epa::ContactScratch},
};

/// How far, in meters, a kinematic body keeps from the obstacles it stops at, so that the next move starts clear of
/// them instead of touching.
pub(crate) const SKIN: f32 = 0.01;

/// How many sweeps one move takes at most. Each sweep after the first follows the surface the previous one stopped
/// at.
const SLIDE_PASSES: usize = 4;

/// How far down, in meters, a body with gravity looks for ground after it moves. Ground within this keeps it
/// supported, so it follows the ground down instead of falling off every small drop.
const GROUND_SNAP: f32 = 0.1;

/// How much a surface's normal must point up for the surface to support a body: the cosine of the steepest
/// walkable slope, about 45 degrees.
const WALKABLE: f32 = 0.7;

/// The `Mover` struct keeps what a world knows about one kinematic body between steps: where its author last sent
/// it, and how it falls.
///
/// [`crate::simulation::physics::dynabit::World`] keeps one for every kinematic body, takes each authored transform
/// after the first as the [`Self::target`], and moves the body to where [`Self::advance`] says.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mover {
	/// The body this moves.
	pub(crate) handle: Handle,
	/// Whether the body has been placed. The first authored transform places it, and the later ones are targets.
	pub(crate) placed: bool,
	/// Where the author last sent the body, until the next step moves it there.
	pub(crate) target: Option<Point>,
	/// How fast the body falls, in meters per second, for a body with gravity.
	pub(crate) fall: Vector,
	/// Whether ground held the body up at the end of its last move.
	pub(crate) supported: bool,
}

impl Mover {
	/// Returns the state of a kinematic body that has just been created: not yet placed, at rest, and not
	/// supported, so that one with gravity looks for ground in the first step.
	pub(crate) fn new(handle: Handle) -> Self {
		Self {
			handle,
			placed: false,
			target: None,
			fall: Vector::zero(),
			supported: false,
		}
	}

	/// Returns where the body in `slot` of `bodies` ends this step, which lasts `seconds`, and takes its target.
	/// Returns `None` for a body with nowhere to go: no target, and either no gravity or ground under it.
	///
	/// The body pushes out of what it starts in, slides toward its target plus its fall, and, with gravity, looks for
	/// ground under where it ends. `obstacles` and `scratch` are working storage, kept so a move does not allocate.
	pub(crate) fn advance(
		&mut self,
		slot: usize,
		bodies: &StableVec<PhysicsBody>,
		gravity: Vector,
		seconds: f32,
		obstacles: &mut Vec<u32>,
		scratch: &mut ContactScratch,
	) -> Option<Point> {
		if !seconds.is_finite() || seconds <= 0.0 {
			return None;
		}
		let body = bodies.get_slot(slot)?;
		if !math::is_finite(body.position) {
			self.target = None;
			return None;
		}
		let falls = body.gravity && !self.supported;
		let target = self.target.take();
		if let Some(target) = target
			&& !math::is_finite(target)
		{
			return None;
		}
		if target.is_none() && !falls {
			return None;
		}
		if falls {
			let next_fall = self.fall + gravity * seconds;
			if is_finite_vector(next_fall) {
				self.fall = next_fall;
			}
		}
		let travel = target.map_or(Vector::zero(), |target| target - body.position) + self.fall * seconds;
		if !is_finite_vector(travel) {
			return None;
		}

		// No slide is longer than the move it starts from, so only the static and kinematic bodies within the move,
		// the skin, and the ground snap distance of the body can stop it. Dynamic ones are pushed aside by the step's
		// contacts, as by a body without mass.
		let grow = vector_length_f64(travel) + f64::from(SKIN) + if body.gravity { f64::from(GROUND_SNAP) } else { 0.0 };
		let bounds = body.bounds();
		let (low, high) = (bounds.min().to_array(), bounds.max().to_array());
		let near = |other: &PhysicsBody| {
			let bounds = other.bounds();
			let (min, max) = (bounds.min().to_array(), bounds.max().to_array());
			(0..3).all(|axis| {
				f64::from(low[axis]) - grow <= f64::from(max[axis]) && f64::from(min[axis]) <= f64::from(high[axis]) + grow
			})
		};
		obstacles.clear();
		obstacles.extend(
			bodies
				.indexed_iter()
				.filter(|&(other, body)| {
					other != slot && matches!(body.body_type, BodyTypes::Static | BodyTypes::Kinematic) && near(body)
				})
				.map(|(other, _)| other as u32),
		);
		let found = obstacles.iter().filter_map(|&other| bodies.get_slot(other as usize));

		let at = push_out(body, body.position, found.clone(), scratch);
		let mut at = slide(body, at, travel, found.clone(), scratch);
		if body.gravity && self.fall.y() <= 0.0 {
			match ground(body, at, found, scratch) {
				Some(drop) if drop.is_finite() => {
					let snapped = at - Vector::new(0.0, drop, 0.0);
					if math::is_finite(snapped) {
						at = snapped;
					}
					(self.supported, self.fall) = (true, Vector::zero());
				}
				_ => self.supported = false,
			}
		}
		math::is_finite(at).then_some(at)
	}
}

/// Returns whether every component of `vector` is finite.
fn is_finite_vector(vector: Vector) -> bool {
	vector.x().is_finite() && vector.y().is_finite() && vector.z().is_finite()
}

/// Computes Euclidean length in `f64` so large finite `f32` moves (e.g. `1e20`) do not overflow `x*x + y*y + z*z`.
fn vector_length_f64(vector: Vector) -> f64 {
	let [x, y, z] = vector.to_array().map(f64::from);
	(x * x + y * y + z * z).sqrt()
}

/// Returns `at` moved so that `body`'s shape there is at least half a skin clear of every one of `obstacles`.
///
/// A body that is closer than that to an obstacle, or in it, moves out along the contact normal to one skin from
/// it. Each obstacle pushes once, in turn.
fn push_out<'a>(
	body: &PhysicsBody,
	mut at: Point,
	obstacles: impl Iterator<Item = &'a PhysicsBody>,
	scratch: &mut ContactScratch,
) -> Point {
	for obstacle in obstacles {
		let Some(contact) = body.contact_at(at, obstacle, SKIN, scratch) else {
			continue;
		};
		// The depth is how far the shapes overlap, or less than zero by how far apart they are.
		let short = contact.depth() + SKIN;
		if short.is_finite() && short > SKIN * 0.5 {
			let next = at - contact.normal() * short;
			if math::is_finite(next) {
				at = next;
			}
		}
	}
	at
}

/// Returns where `body`'s shape ends when it moves from `at` by `travel` and slides along the first of `obstacles`
/// it meets, for up to [`SLIDE_PASSES`] sweeps.
///
/// Each sweep stops one skin short of the nearest obstacle along the way. What's left of the move loses its part
/// into that obstacle's surface. When that leads back into a surface an earlier sweep stopped at, the rest follows
/// the crease where both meet, and when it then leads into a third, the body stops.
fn slide<'a>(
	body: &PhysicsBody,
	mut at: Point,
	mut travel: Vector,
	obstacles: impl Iterator<Item = &'a PhysicsBody> + Clone,
	scratch: &mut ContactScratch,
) -> Point {
	/// The shortest move worth a sweep, in meters.
	const STILL: f32 = 1e-6;
	let mut stopped_by: SmallVec<[UnitVector; SLIDE_PASSES]> = SmallVec::new();
	for _ in 0..SLIDE_PASSES {
		let length = vector_length_f64(travel) as f32;
		if !length.is_finite() || length <= STILL {
			break;
		}
		let Some((share, normal)) = first_obstacle(body, at, travel, obstacles.clone(), scratch) else {
			let next = at + travel;
			return if math::is_finite(next) { next } else { at };
		};
		let kept = (share - SKIN / length).max(0.0);
		let next = at + travel * kept;
		if !math::is_finite(next) {
			break;
		}
		at = next;
		let left = travel * (1.0 - kept);
		// Only the part that presses into the surface goes. A move away from it keeps all of itself.
		travel = left - normal * normal.dot(left).min(0.0);
		if let Some(&earlier) = stopped_by.iter().find(|earlier| earlier.dot(travel) < 0.0) {
			travel = match normal.cross(earlier).normalized() {
				Ok(crease) => crease * crease.dot(left),
				// Two surfaces that face the same way make no crease, and the first already stopped the move.
				Err(_) => Vector::zero(),
			};
			if stopped_by.iter().any(|surface| surface.dot(travel) < -STILL) {
				travel = Vector::zero();
			}
		}
		stopped_by.push(normal);
	}
	at
}

/// Returns how far below `at` walkable ground lies under `body`'s shape, less the skin, when it lies within
/// [`GROUND_SNAP`]. Returns `None` when there is no ground that near, or the nearest surface below is too steep to
/// stand on.
fn ground<'a>(
	body: &PhysicsBody,
	at: Point,
	obstacles: impl Iterator<Item = &'a PhysicsBody>,
	scratch: &mut ContactScratch,
) -> Option<f32> {
	let (share, normal) = first_obstacle(body, at, Vector::new(0.0, -GROUND_SNAP, 0.0), obstacles, scratch)?;
	(normal.y() >= WALKABLE).then(|| (share * GROUND_SNAP - SKIN).max(0.0))
}

/// Returns the share of `travel` at which `body`'s shape, moving from `at`, first meets one of `obstacles`, and that
/// obstacle's outward normal there.
fn first_obstacle<'a>(
	body: &PhysicsBody,
	at: Point,
	travel: Vector,
	obstacles: impl Iterator<Item = &'a PhysicsBody>,
	scratch: &mut ContactScratch,
) -> Option<(f32, UnitVector)> {
	obstacles
		.filter_map(|obstacle| body.sweep(at, travel, obstacle, scratch))
		.min_by(|(a, _), (b, _)| a.total_cmp(b))
}
