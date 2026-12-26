//! SIMD contact solver for Dynabit using [`PairBatches`] graph coloring so disjoint contacts solve in parallel across lanes.

use std::{
	ops::{Add, Mul, Sub},
	simd::{
		Select as _, StdFloat as _,
		cmp::{SimdPartialEq as _, SimdPartialOrd as _},
		f32x4, mask32x4,
		num::SimdFloat as _,
		simd_swizzle,
	},
	sync::atomic::{AtomicU32, AtomicU64, Ordering},
};

use math::{Point, Vector};

use crate::{
	core::execution::alley::{AlleyId, BatchOwned, Claim, ConcreteLane, LaneCells, LaneRanges, PairBatches, RangeOwned, Stage},
	simulation::physics::{
		collider::Shapes,
		dynabit::{
			body::PhysicsBody,
			contact::{Contact, Contacts, Side},
		},
	},
};

/// The number of contacts one [`WideContact`] holds.
const WIDTH: usize = 4;

/// The `WideVector` struct holds one vector for each contact of a group, so vector math runs on the whole group.
#[derive(Clone, Copy)]
struct WideVector {
	x: f32x4,
	y: f32x4,
	z: f32x4,
}

impl WideVector {
	/// Builds the vectors from one vector for each lane.
	#[inline]
	fn from_lanes(lanes: [[f32; 3]; WIDTH]) -> Self {
		Self {
			x: f32x4::from_array(lanes.map(|lane| lane[0])),
			y: f32x4::from_array(lanes.map(|lane| lane[1])),
			z: f32x4::from_array(lanes.map(|lane| lane[2])),
		}
	}

	#[inline]
	fn dot(self, other: Self) -> f32x4 {
		self.x * other.x + self.y * other.y + self.z * other.z
	}

	#[inline]
	fn cross(self, other: Self) -> Self {
		Self {
			x: self.y * other.z - self.z * other.y,
			y: self.z * other.x - self.x * other.z,
			z: self.x * other.y - self.y * other.x,
		}
	}
}

impl Add for WideVector {
	type Output = Self;

	#[inline]
	fn add(self, other: Self) -> Self {
		Self {
			x: self.x + other.x,
			y: self.y + other.y,
			z: self.z + other.z,
		}
	}
}

impl Sub for WideVector {
	type Output = Self;

	#[inline]
	fn sub(self, other: Self) -> Self {
		Self {
			x: self.x - other.x,
			y: self.y - other.y,
			z: self.z - other.z,
		}
	}
}

impl Mul<f32x4> for WideVector {
	type Output = Self;

	#[inline]
	fn mul(self, scale: f32x4) -> Self {
		Self {
			x: self.x * scale,
			y: self.y * scale,
			z: self.z * scale,
		}
	}
}

/// Multiplies the matrix with rows `rows` by `vector`.
#[inline]
fn transform(rows: &[WideVector; 3], vector: WideVector) -> WideVector {
	WideVector {
		x: rows[0].dot(vector),
		y: rows[1].dot(vector),
		z: rows[2].dot(vector),
	}
}

/// Cache-line-packed immutable body properties read by contacts (initial angular velocity lives in [`BodyMotion`] to fit 64 bytes).
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
pub(super) struct BodyState {
	/// The center of mass in world space, followed by the inverse mass.
	center: f32x4,
	/// The diagonal of the inverse inertia tensor in world space, followed by the body's elasticity.
	moments: f32x4,
	/// Off-diagonal symmetric world inverse inertia `(xy, xz, yz)`, followed by friction.
	products: f32x4,
	/// The linear velocity the body has before any contact changes it, followed by the lever, in meters, that the push
	/// on the body holds it back from rolling with.
	linear_velocity: f32x4,
}

impl BodyState {
	/// Computes world-space `BodyState`; forced inline so per-body setup loops stay fast.
	#[inline(always)]
	pub(super) fn of(body: &PhysicsBody) -> Self {
		let inverse_moments = body.inverse_moments();
		let offset = body.center_of_mass.to_array();
		// Fast path for isotropic inertia (spheres, non-rotating bodies) with zero CoM offset.
		let even = inverse_moments[0] == inverse_moments[1] && inverse_moments[1] == inverse_moments[2];
		let (offset, moments, products) = if even && offset == [0.0; 3] {
			(offset, inverse_moments, [0.0; 3])
		} else {
			// The rotation matrix of the body's orientation, by rows.
			let [x, y, z, w] = body.orientation.to_array();
			let rotation = [
				[
					1.0 - 2.0 * y * y - 2.0 * z * z,
					2.0 * x * y - 2.0 * z * w,
					2.0 * x * z + 2.0 * y * w,
				],
				[
					2.0 * x * y + 2.0 * z * w,
					1.0 - 2.0 * x * x - 2.0 * z * z,
					2.0 * y * z - 2.0 * x * w,
				],
				[
					2.0 * x * z - 2.0 * y * w,
					2.0 * y * z + 2.0 * x * w,
					1.0 - 2.0 * x * x - 2.0 * y * y,
				],
			];
			// Rotate diagonal local inverse inertia into world space: `R * diag(inv_I) * R^T`.
			let entry = |row: usize, column: usize| {
				(0..3)
					.map(|axis| rotation[row][axis] * inverse_moments[axis] * rotation[column][axis])
					.sum::<f32>()
			};
			(
				rotation.map(|row| row[0] * offset[0] + row[1] * offset[1] + row[2] * offset[2]),
				[entry(0, 0), entry(1, 1), entry(2, 2)],
				[entry(0, 1), entry(0, 2), entry(1, 2)],
			)
		};

		let position = body.position.to_array();
		let elasticity = if body.elasticity.is_finite() {
			body.elasticity.clamp(0.0, 1.0)
		} else {
			0.0
		};
		let friction = if body.friction.is_finite() && body.friction > 0.0 {
			body.friction
		} else {
			0.0
		};
		// Only round shapes roll, about the middle of the round part that touches.
		let radius = match &body.collision_shape {
			Shapes::Sphere { radius } | Shapes::Capsule { radius, .. } => *radius,
			_ => 0.0,
		};
		let lever = body.rolling_friction * radius;
		let lever = if lever.is_finite() { lever.max(0.0) } else { 0.0 };
		let with = |[x, y, z]: [f32; 3], last: f32| f32x4::from_array([x, y, z, last]);
		Self {
			center: with(
				[position[0] + offset[0], position[1] + offset[1], position[2] + offset[2]],
				body.inv_mass,
			),
			moments: with(moments, elasticity),
			products: with(products, friction),
			linear_velocity: with(body.linear_velocity.to_array(), lever),
		}
	}

	/// Returns the state of `body` as one that nothing moves, such as while it sleeps.
	pub(super) fn fixed(body: &PhysicsBody) -> Self {
		let state = Self::of(body);
		// Zero inertia/mass/velocity while preserving elasticity and friction for awake bodies contacting it.
		let keep_last = |vector: f32x4| vector * f32x4::from_array([0.0, 0.0, 0.0, 1.0]);
		Self {
			center: state.center * f32x4::from_array([1.0, 1.0, 1.0, 0.0]),
			moments: keep_last(state.moments),
			products: keep_last(state.products),
			linear_velocity: f32x4::splat(0.0),
		}
	}

	/// Returns the center of mass in world space.
	pub(super) fn center(&self) -> Point {
		let [x, y, z, _] = self.center.to_array();
		Point::new(x, y, z)
	}

	/// Returns the inverse mass, which is zero for a body that nothing moves.
	pub(super) fn inverse_mass(&self) -> f32 {
		self.center[3]
	}

	/// Angular velocity delta from an impulse `moment` (`r x J`) about the center of mass.
	pub(super) fn turn(&self, moment: Vector) -> Vector {
		let [xx, yy, zz, _] = self.moments.to_array();
		let [xy, xz, yz, _] = self.products.to_array();
		let [x, y, z] = moment.to_array();
		Vector::new(xx * x + xy * y + xz * z, xy * x + yy * y + yz * z, xz * x + yz * y + zz * z)
	}
}

/// The `WideSide` struct holds the state [`prepare`] reads from one body of each contact in a group.
struct WideSide {
	/// The center of mass in world space.
	center: WideVector,
	linear_velocity: WideVector,
	angular_velocity: WideVector,
	inverse_mass: f32x4,
	/// The rows of the inverse inertia tensor in world space.
	inverse_inertia: [WideVector; 3],
	elasticity: f32x4,
	friction: f32x4,
	/// See [`BodyState::linear_velocity`].
	lever: f32x4,
	/// The contact point on this body.
	point: WideVector,
}

impl WideSide {
	/// Gathers [`BodyState`] and initial angular velocity from `motions` for [`WIDTH`] contact sides.
	#[inline]
	fn gather(states: &[BodyState], motions: [&BodyMotion; WIDTH], sides: [&Side; WIDTH]) -> Self {
		let bodies = sides.map(|side| states[side.object as usize]);
		let [x, y, z, inverse_mass] = columns(bodies.map(|body| body.center));
		let [xx, yy, zz, elasticity] = columns(bodies.map(|body| body.moments));
		let [xy, xz, yz, friction] = columns(bodies.map(|body| body.products));
		let [vx, vy, vz, lever] = columns(bodies.map(|body| body.linear_velocity));
		Self {
			center: WideVector { x, y, z },
			linear_velocity: WideVector { x: vx, y: vy, z: vz },
			angular_velocity: coordinates(motions.map(|motion| motion.0[3])),
			inverse_mass,
			inverse_inertia: [
				WideVector { x: xx, y: xy, z: xz },
				WideVector { x: xy, y: yy, z: yz },
				WideVector { x: xz, y: yz, z: zz },
			],
			elasticity,
			friction,
			lever,
			point: WideVector::from_lanes(sides.map(|side| side.point.to_array())),
		}
	}
}

/// Cache-line-packed solver motion `[linear, angular, overlap_shift, initial_angular]` accessed disjointly per batch via [`Claim`].
/// Stored as 4 SIMD vectors so gather/scatter uses whole-vector loads instead of scalar reads.
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
pub(super) struct BodyMotion([f32x4; 4]);

impl BodyMotion {
	/// Returns the motion of a body that starts the step's contacts at these velocities, with no shift.
	fn starting(linear: f32x4, angular: f32x4) -> Self {
		Self([linear, angular, f32x4::splat(0.0), angular])
	}

	/// Returns the linear velocity, the angular velocity, and the shift, in that order.
	pub(super) fn parts(&self) -> [Vector; 3] {
		[self.0[0], self.0[1], self.0[2]].map(|vector| {
			let [x, y, z, _] = vector.to_array();
			Vector::new(x, y, z)
		})
	}

	/// Adds `linear` to the linear velocity and `angular` to the angular velocity.
	pub(super) fn push(&mut self, linear: Vector, angular: Vector) {
		// The shift, and the angular velocity from before the step, stay as they are.
		for (part, change) in self.0.iter_mut().zip([linear, angular]) {
			let [x, y, z] = change.to_array();
			*part += f32x4::from_array([x, y, z, 0.0]);
		}
	}

	/// Gives `body` these velocities, and shifts it out of overlap.
	fn give(&self, body: &mut PhysicsBody) {
		// A body that contacts cannot move is left as it is.
		if body.inv_mass == 0.0 {
			return;
		}
		let [linear, angular, shift] = self.parts();
		body.position += shift;
		body.linear_velocity = linear;
		// Clamp angular speed to prevent lever-arm contacts from destabilizing integration.
		let speed_squared = angular.length_squared();
		body.angular_velocity = if speed_squared > MAX_ANGULAR_SPEED * MAX_ANGULAR_SPEED {
			angular * (MAX_ANGULAR_SPEED / speed_squared.sqrt())
		} else {
			angular
		};
	}
}

/// The `WideMotion` struct holds the velocities and the shift of one body of each contact in a group.
#[derive(Clone, Copy)]
struct WideMotion {
	linear: WideVector,
	angular: WideVector,
	/// How far contacts move the body out of overlap this step, in meters.
	shift: WideVector,
}

/// Returns four bodies' vectors as one vector for each of their four lanes, with a lane for each body.
#[inline]
fn columns(bodies: [f32x4; WIDTH]) -> [f32x4; 4] {
	// 4x4 SIMD transpose via two interleave stages.
	let (low_first, low_second) = bodies[0].interleave(bodies[1]);
	let (high_first, high_second) = bodies[2].interleave(bodies[3]);
	[
		simd_swizzle!(low_first, high_first, [0, 1, 4, 5]),
		simd_swizzle!(low_first, high_first, [2, 3, 6, 7]),
		simd_swizzle!(low_second, high_second, [0, 1, 4, 5]),
		simd_swizzle!(low_second, high_second, [2, 3, 6, 7]),
	]
}

/// Transposes first 3 lanes of 4 body vectors into SoA `WideVector`.
#[inline]
fn coordinates(bodies: [f32x4; WIDTH]) -> WideVector {
	let [x, y, z, _] = columns(bodies);
	WideVector { x, y, z }
}

/// Transposes SoA `WideVector` back to 4 per-body `f32x4` vectors (lane 3 = 0).
#[inline]
fn per_body(coordinates: WideVector) -> [f32x4; WIDTH] {
	// `xz` holds the x and z of one body and then of the next, and `y` their y, each followed by zero.
	let (low_xz, high_xz) = coordinates.x.interleave(coordinates.z);
	let (low_y, high_y) = coordinates.y.interleave(f32x4::splat(0.0));
	let (first, second) = low_xz.interleave(low_y);
	let (third, fourth) = high_xz.interleave(high_y);
	[first, second, third, fourth]
}

/// Returns the motions of the two bodies of each contact of a group as one vector for each coordinate.
#[inline]
fn gather(motions: [[&BodyMotion; WIDTH]; 2]) -> [WideMotion; 2] {
	motions.map(|bodies| WideMotion {
		linear: coordinates(bodies.map(|motion| motion.0[0])),
		angular: coordinates(bodies.map(|motion| motion.0[1])),
		shift: coordinates(bodies.map(|motion| motion.0[2])),
	})
}

/// Writes solved `motions` back to movable bodies in `claim`; forced inline for solver pass hot loops.
#[inline(always)]
fn scatter(bodies: &mut BatchOwned<'_, BodyMotion, WIDTH>, claim: &Claim<WIDTH>, motions: [WideMotion; 2]) {
	let motions = motions.map(|motion| [per_body(motion.linear), per_body(motion.angular), per_body(motion.shift)]);
	bodies.write(claim, |side, place, body| {
		let [linear, angular, shift] = &motions[side];
		// The angular velocity from before the contacts stays as it is.
		body.0[..3].copy_from_slice(&[linear[place], angular[place], shift[place]]);
	});
}

/// The fastest a contact may leave a body spinning, in radians per second.
const MAX_ANGULAR_SPEED: f32 = 30.0;

/// Solver passes per step so multi-contact loads propagate through stacks.
pub(crate) const ITERATIONS: usize = 4;

/// Minimum closing speed (m/s) for restitution; prevents resting contacts from jittering under gravity.
const BOUNCE_SPEED: f32 = 1.0;

/// Fraction of overlap resolved per step; full resolution causes stacked bodies to jitter.
const OVERLAP_SHARE: f32 = 0.2;

/// The overlap, in meters, that contacts leave alone, so that resting bodies stay in contact from step to step.
pub(super) const OVERLAP_SLACK: f32 = 0.005;

/// Max positional shift (meters) per contact per step so deep overlaps separate smoothly.
const MAX_SHIFT: f32 = 0.05;

/// Precomputed SIMD constraint data for up to [`WIDTH`] contacts (1 normal + 2 friction axes) built by [`prepare`].
pub(crate) struct WideContact {
	/// Body slot pairs and exclusive batch-write claim for movable bodies.
	bodies: Claim<WIDTH>,
	/// Which of the contacts between its two bodies each contact is.
	corners: [u8; WIDTH],
	/// The lanes that hold a contact, one bit per lane.
	in_use: u64,
	/// The normal, from the first body toward the second, and the two friction directions.
	directions: [WideVector; 3],
	/// For each body and direction, how the body's spin moves the contact point along the direction.
	arms: [[WideVector; 3]; 2],
	/// For each body and direction, how a unit impulse along the direction changes the body's spin.
	turns: [[WideVector; 3]; 2],
	inverse_mass: [f32x4; 2],
	/// Effective mass per direction (0 if unsolvable, making the contact a no-op).
	masses: [f32x4; 3],
	friction: f32x4,
	/// Target parting speed: bounce when touching, or negative allowed closing speed for future TOI contacts.
	parting: f32x4,
	/// How far the bodies should be shifted apart this step, in meters.
	overlap: f32x4,
	/// The share of a shift each body takes, by how easily it moves. Zero for a contact that cannot be solved.
	shares: [f32x4; 2],
	/// Accumulated `[normal, tangent0, tangent1, shift]` impulses so later passes can clamp/undo excess.
	applied: [[AtomicU32; WIDTH]; 4],
	/// What holds the bodies back from rolling, for a group with a body that has rolling friction.
	rolling: Option<WideRolling>,
}

/// The `WideRolling` struct holds what [`solve`] needs to keep the bodies of a group of contacts from rolling over each
/// other, about the group's two friction directions.
///
/// It follows the rolling resistance of Box2D (<https://box2d.org/documentation/md_simulation.html>).
struct WideRolling {
	/// How much of a turning push, in newton-meters for each newton, the push that holds the bodies apart allows.
	lever: f32x4,
	/// For each body and direction, how a unit turning push about the direction changes the body's spin.
	turns: [[WideVector; 2]; 2],
	/// Effective inertia about any axis across the normal, or zero when neither body turns about one.
	mass: f32x4,
	/// Accumulated turning pushes, as in [`WideContact::applied`].
	applied: [[AtomicU32; WIDTH]; 2],
}

impl WideContact {
	/// Yields `(body_slots, corner, [normal, t0, t1])` impulses for next-step warm starting.
	fn pushes<'a>(&'a self, batches: &'a PairBatches) -> impl Iterator<Item = ([usize; 2], u8, [f32; 3])> + 'a {
		(0..WIDTH).filter(|lane| (self.in_use >> lane) & 1 == 1).map(|lane| {
			let push = [0, 1, 2].map(|direction| f32::from_bits(self.applied[direction][lane].load(Ordering::Relaxed)));
			(
				[batches.entry(&self.bodies, 0, lane), batches.entry(&self.bodies, 1, lane)],
				self.corners[lane],
				push,
			)
		})
	}
}

/// Precomputes effective masses/targets for up to [`WIDTH`] contacts and applies warm-start normal + friction impulses.
/// Warm-starting friction prevents deep piles from creeping when few solver iterations run.
fn prepare(
	states: &[BodyState],
	motions: &mut BatchOwned<'_, BodyMotion, WIDTH>,
	contacts: &Contacts,
	bodies: Claim<WIDTH>,
	group: &[u32],
	dt: f32,
	last_push: impl Fn([usize; 2], u8) -> [f32; 3],
) -> WideContact {
	debug_assert!(
		!group.is_empty() && group.len() <= WIDTH,
		"Contact group size is invalid. The most likely cause is a batch that was not split into groups of {WIDTH}."
	);
	// Unused lanes repeat the last contact so that every lane reads real bodies. Nothing is written for them.
	let contacts: [&Contact; WIDTH] = std::array::from_fn(|lane| contacts.get(group[lane.min(group.len() - 1)] as usize));
	let in_use = mask32x4::from_array(std::array::from_fn(|lane| lane < group.len()));
	let sides = [contacts.map(|contact| &contact.a), contacts.map(|contact| &contact.b)];
	let before = motions.get(&bodies);
	let [a, b] = [
		WideSide::gather(states, before[0], sides[0]),
		WideSide::gather(states, before[1], sides[1]),
	];
	// Start the bodies off from where they are, before the claim on them moves into what is prepared.
	let mut started = gather(before);
	let (zero, one) = (f32x4::splat(0.0), f32x4::splat(1.0));

	// The normal must point from A toward B.
	let normal = WideVector::from_lanes(contacts.map(|contact| contact.normal.into_vector().to_array()));
	let flipped = (b.center - a.center).dot(normal).simd_lt(zero);
	let normal = normal * flipped.select(f32x4::splat(-1.0), one);
	// Build an orthonormal tangent basis by crossing normal with the axis it is least aligned with.
	let leans_on_x = normal.x.abs().simd_gt(f32x4::splat(0.57));
	let axis = WideVector {
		x: leans_on_x.select(zero, one),
		y: leans_on_x.select(one, zero),
		z: zero,
	};
	let across = normal.cross(axis);
	let across = across * (one / across.dot(across).sqrt());
	// Canonical body-slot order keeps tangent directions consistent across steps for friction warm-starting.
	let directions = [normal, across, normal.cross(across)];

	let inverse_mass_sum = a.inverse_mass + b.inverse_mass;
	let (a_arm, b_arm) = (a.point - a.center, b.point - b.center);
	let arms = [
		directions.map(|direction| a_arm.cross(direction)),
		directions.map(|direction| b_arm.cross(direction)),
	];
	let turns = [
		arms[0].map(|arm| transform(&a.inverse_inertia, arm)),
		arms[1].map(|arm| transform(&b.inverse_inertia, arm)),
	];
	// A contact whose bodies cannot take an impulse, or whose mass or inertia data is invalid, changes nothing.
	let movable = in_use & inverse_mass_sum.simd_ne(zero);
	let mut solvable = [movable; 3];
	let masses = std::array::from_fn(|direction| {
		let resistance =
			inverse_mass_sum + arms[0][direction].dot(turns[0][direction]) + arms[1][direction].dot(turns[1][direction]);
		solvable[direction] &= resistance.is_finite() & resistance.simd_gt(f32x4::splat(f32::EPSILON));
		solvable[direction].select(one / resistance, zero)
	});

	let closing_speed = (a.linear_velocity - b.linear_velocity).dot(normal) + a.angular_velocity.dot(arms[0][0])
		- b.angular_velocity.dot(arms[1][0]);
	// Touching contacts bounce/depenetrate; future TOI contacts cap closing speed so fast bodies meet at step end.
	let time = f32x4::from_array(contacts.map(|contact| contact.toi));
	let touching = time.simd_le(zero);
	let bounces = touching & closing_speed.simd_gt(f32x4::splat(BOUNCE_SPEED));
	let depth = f32x4::from_array(contacts.map(|contact| contact.depth));
	// Negative depth is a remaining separation gap allowed to close within `dt`.
	let gap = (zero - depth).simd_max(zero);
	let allowance = if dt.is_finite() && dt > 0.0 {
		(closing_speed.simd_max(zero) * time + gap) / f32x4::splat(dt)
	} else {
		zero
	};
	let overlapping = touching & movable;
	let overlap =
		((depth - f32x4::splat(OVERLAP_SLACK)).simd_max(zero) * f32x4::splat(OVERLAP_SHARE)).simd_min(f32x4::splat(MAX_SHIFT));

	let corners = contacts.map(|contact| contact.corner);
	let last: [[f32; 3]; WIDTH] = std::array::from_fn(|lane| {
		if lane < group.len() {
			last_push([sides[0][lane].object as usize, sides[1][lane].object as usize], corners[lane])
		} else {
			[0.0; 3]
		}
	});
	let raw_pushes = f32x4::from_array(last.map(|last| last[0]));
	let pushes = (solvable[0] & raw_pushes.is_finite()).select(raw_pushes.simd_max(zero), zero);
	// Friction starts from what it held the bodies with in the last step, as far as the push it starts with allows.
	let raw_friction = a.friction * b.friction;
	let friction = raw_friction.is_finite().select(raw_friction.simd_max(zero), zero);
	let held = [1, 2].map(|direction| {
		let raw = f32x4::from_array(last.map(|last| last[direction]));
		(solvable[direction] & raw.is_finite()).select(raw, zero)
	});
	let held = limited(held, friction * pushes);
	let raw_elasticity = a.elasticity * b.elasticity;
	let elasticity = raw_elasticity
		.is_finite()
		.select(raw_elasticity.simd_max(zero).simd_min(one), zero);
	let lever = a.lever.simd_max(b.lever);
	let rolling = lever.simd_gt(zero).any().then(|| {
		let about = [across, directions[2]];
		let turns = [
			about.map(|direction| transform(&a.inverse_inertia, direction)),
			about.map(|direction| transform(&b.inverse_inertia, direction)),
		];
		// A push about one direction also turns a capsule that lies at an angle to it about the other, by almost as
		// much. Solving each with its own inertia overshoots there and keeps limbs turning, so both take one that
		// covers the two together.
		let ease = about[0].dot(turns[0][0] + turns[1][0]) + about[1].dot(turns[0][1] + turns[1][1]);
		let turnable = movable & ease.is_finite() & ease.simd_gt(f32x4::splat(f32::EPSILON));
		WideRolling {
			lever,
			turns,
			mass: turnable.select(one / ease, zero),
			applied: Default::default(),
		}
	});
	let contact = WideContact {
		bodies,
		corners,
		in_use: in_use.to_bitmask(),
		directions,
		arms,
		turns,
		inverse_mass: [a.inverse_mass, b.inverse_mass],
		masses,
		friction,
		parting: bounces.select(elasticity * closing_speed, zero) - allowance,
		overlap: overlapping.select(overlap, zero),
		shares: [
			movable.select(a.inverse_mass / inverse_mass_sum, zero),
			movable.select(b.inverse_mass / inverse_mass_sum, zero),
		],
		applied: [
			pushes.to_array().map(|push| AtomicU32::new(push.to_bits())),
			held[0].to_array().map(|push| AtomicU32::new(push.to_bits())),
			held[1].to_array().map(|push| AtomicU32::new(push.to_bits())),
			Default::default(),
		],
		rolling,
	};

	// What held the bodies in the last step is where the passes start from.
	for (direction, impulse) in [pushes, held[0], held[1]].into_iter().enumerate() {
		push(&contact, &mut started, direction, impulse);
	}
	scatter(motions, &contact.bodies, started);
	contact
}

/// Returns the pushes along two directions across each other, shortened together where they are longer than `limit`.
#[inline]
fn limited(pushes: [f32x4; 2], limit: f32x4) -> [f32x4; 2] {
	let zero = f32x4::splat(0.0);
	let limit = limit.simd_max(zero);
	let length = (pushes[0] * pushes[0] + pushes[1] * pushes[1]).sqrt();
	let scale = (length.simd_gt(zero) & length.simd_gt(limit)).select(limit / length, f32x4::splat(1.0));
	pushes.map(|push| push * scale)
}

/// Returns the impulses that `lanes` keep between passes.
#[inline]
fn load<const N: usize>(lanes: &[[AtomicU32; WIDTH]; N]) -> [f32x4; N] {
	lanes
		.each_ref()
		.map(|lanes| f32x4::from_array(lanes.each_ref().map(|value| f32::from_bits(value.load(Ordering::Relaxed)))))
}

/// Keeps `impulses` in `lanes` for the next pass.
#[inline]
fn store<const N: usize>(lanes: &[[AtomicU32; WIDTH]; N], impulses: [f32x4; N]) {
	for (lanes, impulses) in lanes.iter().zip(impulses) {
		for (lane, impulse) in lanes.iter().zip(impulses.to_array()) {
			lane.store(impulse.to_bits(), Ordering::Relaxed);
		}
	}
}

/// Runs one projected Gauss-Seidel pass on `contact`: clamps normal impulse >= 0, friction to Coulomb cone, and rolling to its lever, and shifts overlaps without adding velocity.
fn solve(contact: &WideContact, bodies: &mut BatchOwned<'_, BodyMotion, WIDTH>) {
	let zero = f32x4::splat(0.0);
	let mut motions = gather(bodies.get(&contact.bodies));
	let mut applied = load(&contact.applied);

	let pushed = (applied[0] + (closing_speed(contact, &motions, 0) + contact.parting) * contact.masses[0]).simd_max(zero);
	push(contact, &mut motions, 0, pushed - applied[0]);
	applied[0] = pushed;

	// Friction acts in a plane, so the two directions are limited together, by length.
	let wanted =
		[1, 2].map(|direction| applied[direction] + closing_speed(contact, &motions, direction) * contact.masses[direction]);
	for (held, direction) in limited(wanted, contact.friction * applied[0]).into_iter().zip([1, 2]) {
		push(contact, &mut motions, direction, held - applied[direction]);
		applied[direction] = held;
	}

	// Rolling is held back the same way, by turning pushes about the directions that friction acts along.
	if let Some(rolling) = &contact.rolling {
		let applied_turns = load(&rolling.applied);
		let spin = motions[0].angular - motions[1].angular;
		let wanted =
			[0, 1].map(|direction| applied_turns[direction] + spin.dot(contact.directions[direction + 1]) * rolling.mass);
		let held = limited(wanted, rolling.lever * applied[0]);
		for direction in 0..2 {
			let turn = held[direction] - applied_turns[direction];
			motions[0].angular = motions[0].angular - rolling.turns[0][direction] * turn;
			motions[1].angular = motions[1].angular + rolling.turns[1][direction] * turn;
		}
		store(&rolling.applied, held);
	}

	// The bodies' shifts so far may already have closed part of the overlap, or opened it further.
	let normal = contact.directions[0];
	let closed = (motions[1].shift - motions[0].shift).dot(normal);
	let shifted = (applied[3] + contact.overlap - closed).simd_max(zero);
	let shift = shifted - applied[3];
	motions[0].shift = motions[0].shift - normal * (shift * contact.shares[0]);
	motions[1].shift = motions[1].shift + normal * (shift * contact.shares[1]);
	applied[3] = shifted;

	store(&contact.applied, applied);
	scatter(bodies, &contact.bodies, motions);
}

/// Returns how fast the two bodies of each contact close along one of its directions.
#[inline]
fn closing_speed(contact: &WideContact, motions: &[WideMotion; 2], direction: usize) -> f32x4 {
	(motions[0].linear - motions[1].linear).dot(contact.directions[direction])
		+ motions[0].angular.dot(contact.arms[0][direction])
		- motions[1].angular.dot(contact.arms[1][direction])
}

/// Applies `impulse` along one of the contacts' directions: against it on the first body and along it on the second.
#[inline]
fn push(contact: &WideContact, motions: &mut [WideMotion; 2], direction: usize, impulse: f32x4) {
	let along = contact.directions[direction];
	motions[0].linear = motions[0].linear - along * (impulse * contact.inverse_mass[0]);
	motions[0].angular = motions[0].angular - contact.turns[0][direction] * impulse;
	motions[1].linear = motions[1].linear + along * (impulse * contact.inverse_mass[1]);
	motions[1].angular = motions[1].angular + contact.turns[1][direction] * impulse;
}

/// Lock-free open-addressed warm-start impulse table keyed by [`pair_key`]; step stamps allow concurrent inserts without clearing.
/// Call [`Self::turn`] per step, read via [`Self::get`], then [`Self::insert`] new impulses once reads finish.
#[derive(Default)]
struct LastPushes {
	/// The slots. Their number is a power of two, or zero.
	slots: Vec<PushSlot>,
	/// The stamp of the impulses that [`Self::get`] reads. [`Self::insert`] stamps with the one after it.
	read: u32,
}

/// Cache-line-friendly warm-start entry pairing key, impulses, and step stamp.
#[derive(Default)]
struct PushSlot {
	key: AtomicU64,
	/// The impulse that holds the bodies apart and the two of friction, each as the bits of an `f32`.
	push: [AtomicU32; 3],
	/// The step whose impulses the slot holds. A slot with another stamp than the one asked for is empty.
	stamp: AtomicU32,
}

impl LastPushes {
	/// Linear probe sequence starting from `key`'s hash slot (table stays <= 50% full).
	fn slots(&self, key: u64) -> impl Iterator<Item = &PushSlot> {
		let slots = self.slots.len();
		// The product spreads keys that differ in few bits over the table, and its top bits pick the slot.
		let first = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 1) as usize >> (usize::BITS - 1 - slots.trailing_zeros());
		(0..slots).map(move |step| &self.slots[(first + step) & (slots - 1)])
	}

	/// Returns the impulses the last step kept for `key`, or zeros.
	#[inline]
	fn get(&self, key: u64) -> [f32; 3] {
		for slot in self.slots(key) {
			if slot.stamp.load(Ordering::Relaxed) != self.read {
				break;
			}
			if slot.key.load(Ordering::Relaxed) == key {
				return slot.push.each_ref().map(|push| f32::from_bits(push.load(Ordering::Relaxed)));
			}
		}
		[0.0; 3]
	}

	/// Atomically inserts this step's `push` for unique `key`; safe concurrently across lanes once [`Self::get`] finishes.
	fn insert(&self, key: u64, push: [f32; 3]) {
		let stamp = self.read + 1;
		for slot in self.slots(key) {
			// The lane that changes a slot's stamp to this step's has the slot. A slot that already has it is taken.
			let found = slot.stamp.load(Ordering::Relaxed);
			let claim = |found| {
				slot.stamp
					.compare_exchange(found, stamp, Ordering::Relaxed, Ordering::Relaxed)
			};
			if found != stamp && claim(found).is_ok() {
				slot.key.store(key, Ordering::Relaxed);
				for (slot, push) in slot.push.iter().zip(push) {
					slot.store(push.to_bits(), Ordering::Relaxed);
				}
				return;
			}
		}
		debug_assert!(
			false,
			"Contact impulse table is full. The most likely cause is a step with more contacts than the table was turned for."
		);
	}

	/// Advances the step stamp so last step's inserts become readable and resizes if needed for `count` new contacts.
	fn turn(&mut self, count: usize) {
		self.read += 1;
		// Stamps would repeat after this many steps, so the table starts over, without impulses for one step.
		if self.read == u32::MAX {
			self.slots.iter_mut().for_each(|slot| *slot.stamp.get_mut() = 0);
			self.read = 1;
		}
		// At least half of the table stays empty.
		let slots = (count * 2).next_power_of_two();
		if slots <= self.slots.len() {
			return;
		}
		let kept = std::mem::take(&mut self.slots);
		self.slots.resize_with(slots, Default::default);
		// The impulses to read move to the larger table as if they were inserted in the step before this one.
		self.read -= 1;
		for mut slot in kept {
			if *slot.stamp.get_mut() == self.read + 1 {
				self.insert(
					*slot.key.get_mut(),
					slot.push.each_mut().map(|push| f32::from_bits(*push.get_mut())),
				);
			}
		}
		self.read += 1;
	}

	/// Zeroes readable warm-start impulses where `keep` returns `false`.
	fn retain(&mut self, keep: impl Fn(u64) -> bool) {
		for slot in &mut self.slots {
			if *slot.stamp.get_mut() == self.read && !keep(*slot.key.get_mut()) {
				slot.push = Default::default();
			}
		}
	}
}

/// Per-step batched SIMD contact solver; drives `reserve` -> `take_bodies` -> `begin` -> `prepare_*` -> [`ITERATIONS`] `solve*` -> `end_passes` -> `solved` + `keep_*_pushes`.
#[derive(Default)]
pub(crate) struct ContactSolver {
	/// Serial groups from small batches and unbatched contacts that share bodies.
	rest: Vec<WideContact>,
	/// Immutable per-body solver state filled in parallel by slot range.
	states: LaneRanges<LaneCells<BodyState>>,
	/// Mutable per-body solver motions initialized in parallel alongside `states`.
	motions: LaneRanges<LaneCells<BodyMotion>>,
	/// The impulses that held each pair of bodies at each of their contacts in the last step.
	pushes: LastPushes,
	/// The slots whose body was replaced since the last step. Their pairs' impulses belonged to other bodies.
	replaced: Vec<usize>,
	/// Whether the step has contacts or constraints, which change the bodies' motions.
	active: bool,
}

/// Per-lane writer for populating a slice of [`ContactSolver`] body slots.
pub(crate) struct TakenBodies<'a> {
	states: RangeOwned<'a, LaneCells<BodyState>>,
	motions: RangeOwned<'a, LaneCells<BodyMotion>>,
	/// The first slot of the lane's range.
	first: usize,
}

impl TakenBodies<'_> {
	/// Snapshots `body` at `slot` for this step; panics if `slot` is outside this lane's range.
	pub(crate) fn take(&mut self, slot: usize, body: &PhysicsBody) {
		let place = slot - self.first;
		(self.states[place], self.motions[place]) = taken(body);
	}
}

/// Builds initial `(BodyState, BodyMotion)` for `body`; forced inline for per-body setup loops.
#[inline(always)]
fn taken(body: &PhysicsBody) -> (BodyState, BodyMotion) {
	let state = BodyState::of(body);
	let [x, y, z] = body.angular_velocity.to_array();
	// Every body starts the step's contacts at its own velocities.
	(
		state,
		BodyMotion::starting(state.linear_velocity, f32x4::from_array([x, y, z, 0.0])),
	)
}

/// Read-only view of solved body motions returned by [`ContactSolver::solved`].
pub(crate) struct SolvedBodies<'a> {
	/// The motion of every body, by body slot. None for a step without contacts, where no pass changed a body.
	motions: Option<&'a [BodyMotion]>,
}

impl SolvedBodies<'_> {
	/// Gives `body`, the one in `slot`, the velocities the passes left it with, and shifts it out of overlap.
	pub(crate) fn give(&self, slot: usize, body: &mut PhysicsBody) {
		// Without contacts each body keeps the velocities it has.
		if let Some(motions) = self.motions {
			motions[slot].give(body);
		}
	}
}

impl ContactSolver {
	/// Marks `slot` as replaced so warm-start impulses from the previous body are discarded.
	pub(crate) fn forget(&mut self, slot: usize) {
		self.replaced.push(slot);
	}

	/// Resizes state/motion storage for `slots` and splits them across `lanes` of `alley`.
	pub(crate) fn reserve(&mut self, slots: usize, alley: AlleyId, lanes: usize) {
		self.states.get_mut().resize(slots, BodyState::default());
		self.motions.get_mut().resize(slots, BodyMotion::default());
		self.states.lend(alley);
		self.motions.lend(alley);
		self.states.split(lanes);
		self.motions.split(lanes);
	}

	/// Returns this lane's disjoint body-slot writer; all lanes must finish before [`Self::begin`].
	pub(crate) fn take_bodies(&self, lane: &ConcreteLane<'_>) -> TakenBodies<'_> {
		let states = self.states.own(lane);
		TakenBodies {
			first: states.range().start,
			states,
			motions: self.motions.own(lane),
		}
	}

	/// Re-snapshots `body` on a single lane before [`Self::begin`] (e.g. after waking mid-step).
	pub(crate) fn retake(&mut self, slot: usize, body: &PhysicsBody) {
		(self.states.get_mut()[slot], self.motions.get_mut()[slot]) = taken(body);
	}

	/// Snapshots a sleeping `body` as infinite-mass (keeping elasticity/friction) until it wakes.
	pub(crate) fn fix(&mut self, slot: usize, body: &PhysicsBody) {
		let still = f32x4::splat(0.0);
		(self.states.get_mut()[slot], self.motions.get_mut()[slot]) =
			(BodyState::fixed(body), BodyMotion::starting(still, still));
	}

	/// Rotates warm-start impulses, builds parallel contact batches, and switches `states` to read-only / `motions` to batch-owned.
	pub(crate) fn begin(&mut self, contacts: &Contacts, lanes: usize, constrained: bool) {
		self.rest.clear();
		// The impulses kept in the last step are the ones this step starts from.
		self.pushes.turn(contacts.len());
		if !self.replaced.is_empty() {
			self.replaced.sort_unstable();
			let replaced = |slot: u64| self.replaced.binary_search(&(slot as usize)).is_ok();
			self.pushes
				.retain(|pair| pair_slots(pair).into_iter().all(|slot| !replaced(slot)));
			self.replaced.clear();
		}
		self.active = contacts.len() != 0 || constrained;
		// Rebuild graph-colored batches from contact body pairs, then expose states read-only and motions per-batch.
		let slots = self.states.get_mut().len();
		self.motions.batches_mut().rebuild(slots, contacts.bodies());
		// Lock states to shared reads and split motions by batch claims until passes end.
		self.states.join();
		self.motions.split_by(lanes);
	}

	/// Number of contact batches (largest batches first).
	pub(crate) fn batches(&self) -> usize {
		self.motions.batches().len()
	}

	/// Returns the number of contacts in `batch`.
	pub(crate) fn batch_contacts(&self, batch: usize) -> usize {
		self.motions.batches().batch(batch).len()
	}

	/// Returns whether any contact is left for [`Self::prepare_rest`] once the first `batches` batches are prepared.
	pub(crate) fn has_rest(&self, batches: usize) -> bool {
		batches < self.motions.batches().len() || !self.motions.batches().leftover().is_empty()
	}

	/// Prepares this lane's share of `stage`'s batch (batches must run in order because warm-start mutates motions).
	pub(crate) fn prepare_batch(&self, contacts: &Contacts, dt: f32, stage: &Stage<'_, '_>, prepared: &mut Vec<WideContact>) {
		let (states, mut motions) = (self.states.all(), self.motions.batch(stage));
		let last_push = |pair, corner| self.pushes.get(pair_key(pair, corner));
		let groups = self.motions.share(stage);
		prepared.reserve(groups.size_hint().0);
		for (bodies, group) in groups {
			prepared.push(prepare(states, &mut motions, contacts, bodies, group, dt, last_push));
		}
	}

	/// Prepares remaining small batches (`first_batch..`) and unbatched contacts for serial [`Self::solve_rest`].
	pub(crate) fn prepare_rest(&mut self, contacts: &Contacts, dt: f32, first_batch: usize) {
		let (states, mut motions) = (self.states.all(), self.motions.batch_mut());
		let batches = motions.batches();
		let last_push = |pair, corner| self.pushes.get(pair_key(pair, corner));
		for batch in first_batch..batches.len() {
			for (bodies, group) in batches.batch_groups(batch) {
				self.rest
					.push(prepare(states, &mut motions, contacts, bodies, group, dt, last_push));
			}
		}
		// Contacts that fit in no batch share bodies, so each one is a group of its own and they are solved in turn.
		for (bodies, group) in batches.leftover_groups() {
			self.rest
				.push(prepare(states, &mut motions, contacts, bodies, group, dt, last_push));
		}
	}

	/// Runs one solver pass over this lane's `groups` for `stage`'s batch.
	pub(crate) fn solve(&self, stage: &Stage<'_, '_>, groups: &[WideContact]) {
		let mut motions = self.motions.batch(stage);
		for group in groups {
			solve(group, &mut motions);
		}
	}

	/// Passes once over the groups [`Self::prepare_rest`] prepared.
	pub(crate) fn solve_rest(&mut self) {
		let mut motions = self.motions.batch_mut();
		for group in &self.rest {
			solve(group, &mut motions);
		}
	}

	/// Returns immutable [`BodyState`] for `slot` (valid after [`Self::begin`]).
	pub(super) fn state(&self, slot: usize) -> BodyState {
		self.states.all()[slot]
	}

	/// Borrows two distinct body motions on a single lane for constraint solving; panics if slots are equal or out of range.
	pub(super) fn pair_mut(&mut self, slots: [usize; 2]) -> [&mut BodyMotion; 2] {
		self.motions.get_mut().get_disjoint_mut(slots).expect(
			"Body slots do not name two bodies. The most likely cause is a constraint between a body and itself, or one made ready before a body was removed.",
		)
	}

	/// Joins batch-owned motions back into a shared slice for [`Self::solved`].
	pub(crate) fn end_passes(&mut self) {
		self.motions.join();
	}

	/// Returns read-only solved motions for parallel [`SolvedBodies::give`] across lanes.
	pub(crate) fn solved(&self) -> SolvedBodies<'_> {
		SolvedBodies {
			motions: self.active.then(|| &self.motions.all()[..]),
		}
	}

	/// Records solved impulses from `groups` into the warm-start table (safe concurrently across lanes after passes end).
	pub(crate) fn keep_pushes(&self, groups: &[WideContact]) {
		for (pair, corner, push) in groups.iter().flat_map(|group| group.pushes(self.motions.batches())) {
			self.pushes.insert(pair_key(pair, corner), push);
		}
	}

	/// Records solved impulses from serial `rest` groups into the warm-start table.
	pub(crate) fn keep_rest_pushes(&self) {
		self.keep_pushes(&self.rest);
	}
}

/// The bits of a [`pair_key`] that hold one body slot, which leaves two bits for the contact's number.
const SLOT_BITS: u32 = 31;

/// Order-independent key packing two 31-bit body slots and a 2-bit contact `corner`.
pub(crate) fn pair_key([first, second]: [usize; 2], corner: u8) -> u64 {
	debug_assert!(
		first.max(second) >> SLOT_BITS == 0 && corner < 4,
		"Contact key is out of range. The most likely cause is a pair with more than four contacts."
	);
	(first.min(second) as u64) << (SLOT_BITS + 2) | (first.max(second) as u64) << 2 | u64::from(corner)
}

/// Returns the two body slots of a [`pair_key`].
fn pair_slots(key: u64) -> [u64; 2] {
	[key >> (SLOT_BITS + 2), (key >> 2) & ((1 << SLOT_BITS) - 1)]
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn impulses_are_read_in_the_step_after_they_are_kept() {
		let mut pushes = LastPushes::default();
		let keys = (0..100usize).map(|body| pair_key([body, body + 1], (body % 4) as u8));
		let holds = |pushes: &LastPushes, kept: &dyn Fn(usize) -> f32| {
			(keys.clone().enumerate()).all(|(index, key)| pushes.get(key) == [kept(index); 3])
		};

		pushes.turn(100);
		for (index, key) in keys.clone().enumerate() {
			pushes.insert(key, [index as f32; 3]);
		}
		// The step that keeps an impulse does not read it.
		assert!(holds(&pushes, &|_| 0.0));

		// The next step does, also when it needs a larger table.
		pushes.turn(10_000);
		assert!(holds(&pushes, &|index| index as f32));
		// A pair without an impulse starts from none.
		assert_eq!(pushes.get(pair_key([3, 500], 0)), [0.0; 3]);

		pushes.retain(|key| pair_slots(key)[0] >= 50);
		assert!(holds(&pushes, &|index| if index < 50 { 0.0 } else { index as f32 }));

		// A step keeps only the impulses of its own contacts.
		pushes.insert(pair_key([7, 8], 3), [5.0; 3]);
		pushes.turn(1);
		assert!(holds(&pushes, &|index| if index == 7 { 5.0 } else { 0.0 }));
	}

	#[test]
	fn threads_keep_impulses_at_the_same_time() {
		let mut pushes = LastPushes::default();
		pushes.turn(4_000);
		std::thread::scope(|scope| {
			for thread in 0..4usize {
				let pushes = &pushes;
				scope.spawn(move || {
					for body in (thread..4_000).step_by(4) {
						pushes.insert(pair_key([body, body + 7], 1), [body as f32; 3]);
					}
				});
			}
		});
		pushes.turn(0);

		assert!((0..4_000usize).all(|body| pushes.get(pair_key([body, body + 7], 1)) == [body as f32; 3]));
	}

	#[test]
	fn every_contact_of_a_pair_has_a_key_of_its_own() {
		let keys: Vec<u64> = (0..4).map(|corner| pair_key([7, 3], corner)).collect();

		for (corner, key) in keys.iter().enumerate() {
			assert_eq!(keys.iter().filter(|other| *other == key).count(), 1);
			// The same whichever body is listed first, and its slots can be read back.
			assert_eq!(*key, pair_key([3, 7], corner as u8));
			assert_eq!(pair_slots(*key), [3, 7]);
		}
		assert_ne!(pair_key([7, 3], 0), pair_key([7, 4], 0));

		let last = (1 << SLOT_BITS) - 1;
		assert_eq!(pair_slots(pair_key([last, last - 1], 3)), [last as u64 - 1, last as u64]);
	}
}
