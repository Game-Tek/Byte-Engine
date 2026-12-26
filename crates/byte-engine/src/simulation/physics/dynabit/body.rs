use math::{
	AABB, Capsule, Orientation, OrientedBox, Point, Ray, Scale, Sphere, UnitVector, Vector,
	collision::{
		Intersection, ObbSeparation, aabb_vs_aabb, capsule_vs_aabb, capsule_vs_capsule, capsule_vs_sphere, obb_overlap,
		sphere_vs_aabb, sphere_vs_sphere, sphere_vs_sphere_dynamic,
	},
};
use smallvec::SmallVec;

use crate::{
	core::handle::Handle,
	simulation::physics::{
		LocalSpace,
		body::BodyTypes,
		collider::{Shapes, capsule_reach, sphere_moment},
		contact_patch::{FEATURE_SLACK, Feature, PatchCorner, box_side_patch, patch_corners},
		dynabit::contact::Contact,
		epa::ContactScratch,
		gjk::{rounded_shape_ray_cast, rounded_shapes_contact, rounded_shapes_overlap},
	},
	simulation::time::MediaTime,
};

/// The `PhysicsBody` struct stores the mutable world-space state used by Dynabit.
pub struct PhysicsBody {
	pub(crate) body_type: BodyTypes,
	pub(crate) collision_shape: Shapes,
	pub(crate) position: Point,
	pub(crate) orientation: Orientation,
	pub(crate) scale: Scale,
	pub(crate) linear_velocity: Vector,
	pub(crate) angular_velocity: Vector,
	/// Reciprocal mass in kilograms.
	pub(crate) inv_mass: f32,
	/// Center of mass relative to the collider origin.
	pub(crate) center_of_mass: Point<LocalSpace>,
	pub(crate) elasticity: f32,
	pub(crate) friction: f32,
	/// See [`crate::simulation::physics::Body::with_rolling_friction`].
	pub(crate) rolling_friction: f32,
	/// Whether contacts turn the body and its shape follows orientation; see [`crate::simulation::physics::Body::with_rotation`].
	pub(crate) rotates: bool,
	/// Whether gravity pulls the body. See [`crate::simulation::physics::Body::with_gravity`].
	pub(crate) gravity: bool,
	pub(crate) handle: Handle,
	/// Whether the world simulates the body or lets it sleep.
	pub(crate) rest: Rest,
	/// Saved `(inv_mass, gravity)` while externally driven (restored on release); see [`crate::simulation::physics::dynabit::World::set_driven`].
	pub(crate) driven: Option<(f32, bool)>,
}

/// Sleep state managed by [`crate::simulation::physics::dynabit::sleep::Sleep`] so stationary bodies skip simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rest {
	/// The body is simulated.
	Awake {
		/// Whether the body moved out of its rest tolerance since the current watch began.
		strayed: bool,
		/// Whether the body woke, or was created, during the current watch, which it then stays awake through.
		woke: bool,
		/// First contact-search round this step where this body is active (0 if awake at start, else round after wake).
		since: u32,
		/// True if the body started the step moving and can wake nearby sleepers (newly woken bodies cannot).
		stirs: bool,
	},
	/// Stationary until woken (treated as infinite mass by awake bodies); constrained islands sleep/wake together via `next`.
	Asleep {
		/// The slot of the next body of the island, which leads around the island and back to this body.
		next: u32,
	},
}

impl Default for Rest {
	/// Returns the state a new body starts in: awake, and with a whole watch ahead of it before it may sleep.
	fn default() -> Self {
		Self::Awake {
			strayed: true,
			woke: true,
			since: 0,
			stirs: false,
		}
	}
}

impl PhysicsBody {
	/// The [`Self::active_since`] of a body that a step does not move.
	pub(crate) const NEVER_ACTIVE: u32 = u32::MAX;

	/// Returns whether the body sleeps.
	pub(crate) fn is_asleep(&self) -> bool {
		matches!(self.rest, Rest::Asleep { .. })
	}

	/// First contact-search round this step where this body can move, or [`Self::NEVER_ACTIVE`] if asleep/static (pairs test only in `min` round).
	#[inline]
	pub(crate) fn active_since(&self) -> u32 {
		match self.rest {
			Rest::Awake { since, .. } if self.inv_mass != 0.0 => since,
			_ => Self::NEVER_ACTIVE,
		}
	}

	/// Applies a world-space linear impulse.
	pub fn apply_linear_impulse(&mut self, impulse: Vector) {
		if self.inv_mass != 0.0 {
			self.linear_velocity += impulse * self.inv_mass;
		}
	}

	/// Returns the mass in kilograms.
	pub fn mass(&self) -> f32 {
		1.0 / self.inv_mass
	}

	/// Local-axis inverse inertia (`inv_mass / principal_inertia`), or zeros if non-rotating, static, or degenerate.
	// Kept `inline(always)` for the solver hot loop; outlining regressed sphere-pile steps ~4% on Apple M4.
	#[inline(always)]
	pub(crate) fn inverse_moments(&self) -> [f32; 3] {
		if !self.rotates || self.inv_mass == 0.0 || !self.inv_mass.is_finite() {
			return [0.0; 3];
		}
		let invert = |moment: f32| {
			if moment.is_finite() && moment > f32::EPSILON {
				let inv = self.inv_mass / moment;
				if inv.is_finite() { inv } else { 0.0 }
			} else {
				0.0
			}
		};
		match self.collision_shape {
			Shapes::Sphere { radius } => [invert(sphere_moment(radius)); 3],
			_ => {
				let moments = self.collision_shape.principal_inertia();
				[invert(moments.x), invert(moments.y), invert(moments.z)]
			}
		}
	}

	/// Whether collision must orient this shape; false for spheres, non-rotating bodies, and axis-aligned static bodies to allow fast AABB tests.
	pub(crate) fn turns_shape(&self) -> bool {
		self.rotates && !matches!(self.collision_shape, Shapes::Sphere { .. }) && self.is_or_can_be_turned()
	}

	/// Returns whether a body that rotates is turned now or can be turned by a contact later.
	fn is_or_can_be_turned(&self) -> bool {
		self.inv_mass != 0.0 || self.orientation.to_array() != Orientation::identity().to_array()
	}

	/// Returns whether contacts turn the body.
	fn is_turned_by_contacts(&self) -> bool {
		self.rotates && self.inv_mass != 0.0
	}

	/// Returns the center of mass in world coordinates.
	pub fn world_space_center_of_mass(&self) -> Point {
		self.to_world(self.center_of_mass)
	}

	/// Transforms a body-local point into world space.
	pub fn to_world(&self, local: Point<LocalSpace>) -> Point {
		let local_offset = local - Point::origin();
		// Rotating a local offset into the world frame crosses a spatial math boundary.
		self.position + Vector::from_maths(self.orientation.into_maths() * local_offset.into_maths())
	}

	/// Predicts `(position, orientation, angular_velocity)` after `seconds` of free motion; used by [`Self::update`] and swept placement.
	pub(crate) fn moved(&self, seconds: f32) -> (Point, Orientation, Vector) {
		// Apply gyroscopic torque-free precession in body frame (diagonal inertia) when spinning.
		let angular_velocity = if self.angular_velocity.to_array() == [0.0; 3] {
			self.angular_velocity
		} else {
			let raw_moments = self.collision_shape.principal_inertia();
			let sanitize = |moment: f32| if moment.is_finite() && moment > f32::EPSILON { moment } else { 0.0 };
			let moments = maths_rs::Vec3f::new(
				sanitize(raw_moments.x),
				sanitize(raw_moments.y),
				sanitize(raw_moments.z),
			);
			let local_velocity = self.orientation.inverse().rotate_vector(self.angular_velocity).into_maths();
			let torque = maths_rs::cross(local_velocity * moments, local_velocity);
			let safe_div = |num: f32, den: f32| {
				if den > f32::EPSILON {
					let value = num / den;
					if value.is_finite() { value } else { 0.0 }
				} else {
					0.0
				}
			};
			let local_acceleration = maths_rs::Vec3f::new(
				safe_div(torque.x, moments.x),
				safe_div(torque.y, moments.y),
				safe_div(torque.z, moments.z),
			);
			self.angular_velocity + self.orientation.rotate_vector(Vector::from_maths(local_acceleration)) * seconds
		};

		let (position, orientation) = self.displaced(self.linear_velocity * seconds, angular_velocity * seconds);
		(position, orientation, angular_velocity)
	}

	/// Returns `(position, orientation)` after the center of mass moves by `travel` and the body turns about it by the
	/// rotation vector `turn`.
	pub(crate) fn displaced(&self, travel: Vector, turn: Vector) -> (Point, Orientation) {
		let position = self.position + travel;
		let center_of_mass = self.world_space_center_of_mass() + travel;
		// A turn that is not finite turns the body by nothing.
		let turn = Orientation::try_from_rotation_vector(turn).unwrap_or_else(|_| Orientation::identity());
		(
			center_of_mass + turn.rotate_vector(position - center_of_mass),
			turn.compose(self.orientation),
		)
	}

	/// Advances the body by `dt` using its current linear and angular velocities.
	pub fn update(&mut self, dt: MediaTime) {
		(self.position, self.orientation, self.angular_velocity) = self.moved(dt.as_seconds_f32());
	}

	/// World-space AABB; forced inline so broadphase hot loops don't pay call overhead.
	#[inline(always)]
	pub fn bounds(&self) -> AABB {
		if self.turns_shape() {
			return self.turned_bounds();
		}
		let local = self.collision_shape.bounds();
		// Crossing from authored local geometry to world simulation requires an explicit raw boundary conversion.
		AABB::new(
			self.position + Vector::from_maths(local.min().into_maths()),
			self.position + Vector::from_maths(local.max().into_maths()),
		)
	}

	/// Returns the world-space bounds of a shape that is turned the way the body is.
	fn turned_bounds(&self) -> AABB {
		// Express each shape as an oriented box `(middle, half_sizes)` expanded by `radius`.
		let (middle, half_sizes, radius) = match &self.collision_shape {
			Shapes::Sphere { radius } => (Point::origin(), Vector::zero(), *radius),
			Shapes::Cube { size } => (Point::origin(), *size, 0.0),
			Shapes::Capsule { radius, height, center } => {
				(*center, Vector::new(0.0, capsule_reach(*radius, *height), 0.0), *radius)
			}
			Shapes::ConvexHull(hull) => (hull.bounds().center(), hull.bounds().half_extents(), 0.0),
			Shapes::HullSet(set) => (set.bounds().center(), set.bounds().half_extents(), 0.0),
			Shapes::Cone { radius, height, apex } => (
				*apex + Vector::new(0.0, 0.0, height * 0.5),
				Vector::new(*radius, *radius, height * 0.5),
				0.0,
			),
		};

		// Project oriented half-extents onto world axes via absolute dot products.
		let axes: [UnitVector; 3] = self.orientation.axes();
		let (half_sizes, middle) = (half_sizes.to_array(), middle.to_array());
		let (mut reach, mut center) = (Vector::new(radius, radius, radius), self.position);
		for axis in 0..3 {
			let side = axes[axis] * half_sizes[axis];
			reach += Vector::new(side.x().abs(), side.y().abs(), side.z().abs());
			center += axes[axis] * middle[axis];
		}
		AABB::from_center_and_half_extents(center, reach)
	}

	/// Squared max distance from center of mass to any spinning point (shape corner if rotating, else origin offset).
	fn swing_squared(&self) -> f32 {
		let center_of_mass = self.center_of_mass.to_array();
		if !self.turns_shape() {
			return center_of_mass.iter().map(|offset| offset * offset).sum();
		}
		self.reach_squared(center_of_mass)
	}

	/// Squared max distance from local `pivot` to the furthest bounding-box corner (rotation-invariant bound).
	pub(crate) fn reach_squared(&self, pivot: [f32; 3]) -> f32 {
		let bounds = self.collision_shape.bounds();
		let (center, half_sizes) = (bounds.center().to_array(), bounds.half_extents().to_array());
		(0..3)
			.map(|axis| {
				let furthest = (center[axis] - pivot[axis]).abs() + half_sizes[axis];
				furthest * furthest
			})
			.sum()
	}

	/// Upper bound on linear speed contributed by angular velocity along `direction` (or any direction if `None`).
	fn spin_speed(&self, direction: Option<UnitVector>) -> f32 {
		// Bound `|r x w · d| = |r · (w x d)| <= swing * |d x w|`.
		let across = direction.map_or(self.angular_velocity, |direction| direction.cross(self.angular_velocity));
		(self.swing_squared() * across.length_squared()).sqrt()
	}

	/// True when the body moves more than half its thinnest reach in `dt`, requiring swept CCD in [`intersect`] to prevent tunneling.
	pub fn outruns_its_shape(&self, dt: f32) -> bool {
		dt.is_finite() && dt > 0.0 && self.speed() * dt > self.collision_shape.thinnest_reach() * 0.5
	}

	/// Casts `ray` (or a sphere of `radius`) against this shape up to `max_distance`; returns `(distance, outward_normal)` (0 if starting inside).
	pub fn ray_cast(&self, ray: &Ray, max_distance: f32, radius: f32) -> Option<(f32, UnitVector)> {
		// The nearest hit over the shape's parts: one for every shape but a hull set.
		Placement::of(self)
			.parts()
			.filter_map(|part| {
				rounded_shape_ray_cast(
					|direction| part.core_support(direction),
					core_radius(part.shape) + radius,
					ray,
					max_distance,
				)
			})
			.min_by(|(near, _), (far, _)| near.total_cmp(far))
	}

	/// Sweeps this shape along `from -> from + travel` against `other`; returns `(toi_fraction, other_normal)` if approaching, never overshooting.
	pub(crate) fn sweep(
		&self,
		from: Point,
		travel: Vector,
		other: &PhysicsBody,
		scratch: &mut ContactScratch,
	) -> Option<(f32, UnitVector)> {
		let place = |share: f32| (Placement::at(self, from + travel * share), Placement::of(other));
		let closing_speed = |toward_other: UnitVector| toward_other.dot(travel);
		let [x, y, z] = travel.to_array().map(f64::from);
		let top_speed = (x * x + y * y + z * z).sqrt() as f32;
		let (share, nearest, ..) = advance_until_touching(place, top_speed, closing_speed, 1.0, scratch)?;
		// Shapes that already touch where the move starts only stop it if it presses them together.
		(closing_speed(nearest.normal()) > 0.0).then(|| (share, -nearest.normal()))
	}

	/// Computes contact between this shape at `at` and `other` (including separations up to `within` as negative depth) for kinematic depenetration.
	pub(crate) fn contact_at(
		&self,
		at: Point,
		other: &PhysicsBody,
		within: f32,
		scratch: &mut ContactScratch,
	) -> Option<Intersection> {
		Placement::at(self, at)
			.nearest_with(&Placement::of(other), within, scratch)
			.map(|(nearest, ..)| nearest)
	}

	/// Upper bound on world-space speed of any point on the shape (linear + spin).
	pub(crate) fn speed(&self) -> f32 {
		self.linear_velocity.length() + self.spin_speed(None)
	}

	/// Broadphase AABB for the next `dt` seconds: exact [`Self::bounds`] for slow bodies, or velocity+spin swept AABB if [`Self::outruns_its_shape`].
	pub fn swept_bounds(&self, dt: f32) -> AABB {
		let current = self.bounds();
		if !dt.is_finite() || dt <= 0.0 || !self.outruns_its_shape(dt) {
			return current;
		}
		const MARGIN: f32 = 0.01;
		// Spinning moves no point of the shape further than this from where the body's travel alone takes it.
		let spun = self.spin_speed(None) * dt;
		let reach = Vector::new(MARGIN + spun, MARGIN + spun, MARGIN + spun);
		let travel = self.linear_velocity * dt;
		let min = maths_rs::min(current.min().into_maths(), (current.min() + travel).into_maths());
		let max = maths_rs::max(current.max().into_maths(), (current.max() + travel).into_maths());
		AABB::new(Point::from_maths(min) - reach, Point::from_maths(max) + reach)
	}
}

/// Gap tolerance (meters) at which conservative advancement treats two shapes as touching.
const TOUCH_GAP: f32 = 0.001;

/// Max conservative-advancement GJK iterations before stopping conservatively short of contact.
const ADVANCES: usize = 10;

/// Appends static contacts (1 point, or up to 4 patch corners for rotating bodies) or swept CCD contacts if either body outruns its shape.
// Outlined so the broadphase loop stays compact and inlined.
#[inline(never)]
pub fn intersect(
	(a, i): (&PhysicsBody, usize),
	(b, j): (&PhysicsBody, usize),
	dt: f32,
	contacts: &mut Vec<Contact>,
	scratch: &mut ContactScratch,
) {
	let before = contacts.len();
	match own_contact((a, i), (b, j)) {
		Some(contact) => contacts.extend(contact),
		None => convex_contacts((a, i), (b, j), contacts, scratch),
	}
	if contacts.len() == before && (a.outruns_its_shape(dt) || b.outruns_its_shape(dt)) {
		meeting_contacts((a, i), (b, j), dt, contacts, scratch);
	}
}

/// Appends swept CCD contacts (analytic for spheres, conservative advancement otherwise), mapping contact points back to `t = 0`.
// Outlined so slow-body `intersect` calls stay fast (~2-3% faster on Apple M4).
#[inline(never)]
fn meeting_contacts(
	(a, i): (&PhysicsBody, usize),
	(b, j): (&PhysicsBody, usize),
	dt: f32,
	contacts: &mut Vec<Contact>,
	scratch: &mut ContactScratch,
) {
	if let (Shapes::Sphere { radius: a_radius }, Shapes::Sphere { radius: b_radius }) = (&a.collision_shape, &b.collision_shape)
	{
		let (a_sphere, b_sphere) = (Sphere::new(a.position, *a_radius), Sphere::new(b.position, *b_radius));
		let impact = sphere_vs_sphere_dynamic(&a_sphere, &b_sphere, a.linear_velocity, b.linear_velocity, dt);
		contacts.extend(impact.map(|impact| {
			let mut contact = Contact::from_dynamic(i, j, impact);
			// Map impact points back to `t = 0` because the solver operates at current positions.
			contact.a.point = contact.a.point - a.linear_velocity * contact.toi;
			contact.b.point = contact.b.point - b.linear_velocity * contact.toi;
			contact
		}));
		return;
	}

	let held_at_corners = a.is_turned_by_contacts() || b.is_turned_by_contacts();
	// Direction-independent upper bound on relative approach speed (linear + both spins).
	let top_speed = (a.linear_velocity - b.linear_velocity).length() + a.spin_speed(None) + b.spin_speed(None);
	let place = |time: f32| {
		if time == 0.0 {
			(Placement::of(a), Placement::of(b))
		} else {
			(Placement::after(a, time), Placement::after(b, time))
		}
	};
	// Conservative upper bound on closing speed along fixed `toward_b` (linear + both spin projections).
	let closing_speed = |toward_b: UnitVector| {
		toward_b.dot(a.linear_velocity - b.linear_velocity) + a.spin_speed(Some(toward_b)) + b.spin_speed(Some(toward_b))
	};
	let Some((time, nearest, placed_a, placed_b)) = advance_until_touching(place, top_speed, closing_speed, dt, scratch) else {
		return;
	};
	let first = contacts.len();
	hold_at_features(contacts, (i, j), (&placed_a, &placed_b), nearest, held_at_corners);
	// Contacts are solved from where the bodies are now, so each point moves back with its body.
	let (now_a, now_b) = (Placement::of(a), Placement::of(b));
	for contact in &mut contacts[first..] {
		contact.toi = time;
		contact.a.point = now_a.to_world(placed_a.to_shape_point(contact.a.point));
		contact.b.point = now_b.to_world(placed_b.to_shape_point(contact.b.point));
	}
}

/// Conservative advancement via GJK: steps `t` forward by `gap / closing_speed` until touching (`gap <= TOUCH_GAP`) or `end`.
/// Returns `None` if separated past `end`; if iterations exhaust, returns the last conservative time without tunneling.
#[inline]
fn advance_until_touching<'a>(
	place: impl Fn(f32) -> (Placement<'a>, Placement<'a>),
	top_speed: f32,
	closing_speed: impl Fn(UnitVector) -> f32,
	end: f32,
	scratch: &mut ContactScratch,
) -> Option<(f32, Intersection, Placement<'a>, Placement<'a>)> {
	let mut time = 0.0;
	let mut advance = 0;
	loop {
		let (placed_a, placed_b) = place(time);
		// Early-out if separation exceeds maximum possible closure in the remaining time.
		// Of a hull set, the pieces that are nearest now stand for the whole from here on.
		let (nearest, placed_a, placed_b) = placed_a.nearest_with(&placed_b, top_speed * (end - time), scratch)?;
		let gap = -nearest.depth();
		if gap <= TOUCH_GAP || advance == ADVANCES {
			return Some((time, nearest, placed_a, placed_b));
		}
		// Bail if diverging or NaN.
		let closing = closing_speed(nearest.normal());
		if closing.is_nan() || closing <= 0.0 {
			return None;
		}
		time += gap / closing;
		if time.is_nan() || time > end {
			return None;
		}
		advance += 1;
	}
}

/// `sin^2(angle / 2)` between two orientations.
pub(crate) fn half_turn_squared(from: Orientation, to: Orientation) -> f32 {
	// Two orientations an angle apart have the cosine of half of it as their product, with either sign.
	let alike = from.dot(to);
	(1.0 - alike * alike).max(0.0)
}

/// True if narrowphase uses GJK/OBB (hulls, cones, or oriented shapes) rather than fast axis-aligned tests.
pub(crate) fn takes_search(a: &PhysicsBody, b: &PhysicsBody) -> bool {
	let search_shape = |body: &PhysicsBody| {
		matches!(
			body.collision_shape,
			Shapes::ConvexHull(_) | Shapes::HullSet(_) | Shapes::Cone { .. }
		)
	};
	search_shape(a) || search_shape(b) || a.turns_shape() || b.turns_shape()
}

/// Returns whether the shapes of two bodies overlap at their current transforms.
pub(crate) fn bodies_overlap(a: &PhysicsBody, b: &PhysicsBody) -> bool {
	let (placed_a, placed_b) = (Placement::of(a), Placement::of(b));
	// Bodies overlap when any part of one overlaps any part of the other.
	placed_a.parts().any(|pa| {
		placed_b.parts().any(|pb| {
			rounded_shapes_overlap(
				|direction| pa.core_support(direction),
				core_radius(pa.shape),
				|direction| pb.core_support(direction),
				core_radius(pb.shape),
				Some(pb.position - pa.position),
			)
		})
	})
}

/// Fast analytic test for upright/sphere pairs; returns `None` if the pair needs GJK/OBB.
// Returning `Option` instead of pushing directly kept pile steps 2-3% faster on Apple M4.
fn own_contact((a, i): (&PhysicsBody, usize), (b, j): (&PhysicsBody, usize)) -> Option<Option<Contact>> {
	let touching = match (&a.collision_shape, &b.collision_shape) {
		(Shapes::Sphere { radius: a_radius }, Shapes::Sphere { radius: b_radius }) => {
			sphere_vs_sphere(&Sphere::new(a.position, *a_radius), &Sphere::new(b.position, *b_radius))
		}
		(Shapes::ConvexHull(_), _)
		| (_, Shapes::ConvexHull(_))
		| (Shapes::HullSet(_), _)
		| (_, Shapes::HullSet(_))
		| (Shapes::Cone { .. }, _)
		| (_, Shapes::Cone { .. }) => {
			return None;
		}
		_ if a.turns_shape() || b.turns_shape() => return None,
		(Shapes::Cube { size: a_size }, Shapes::Cube { size: b_size }) => {
			aabb_vs_aabb(&upright_box(a.position, *a_size), &upright_box(b.position, *b_size))
		}
		(Shapes::Sphere { radius }, Shapes::Cube { size }) => {
			sphere_vs_aabb(&Sphere::new(a.position, *radius), &upright_box(b.position, *size))
		}
		(Shapes::Cube { size }, Shapes::Sphere { radius }) => {
			sphere_vs_aabb(&Sphere::new(b.position, *radius), &upright_box(a.position, *size)).map(Intersection::swap)
		}
		(Shapes::Capsule { radius, height, center }, _) => {
			capsule_contact(&world_capsule(a.position, *radius, *height, *center), b)
		}
		(_, Shapes::Capsule { radius, height, center }) => {
			capsule_contact(&world_capsule(b.position, *radius, *height, *center), a).map(Intersection::swap)
		}
	};
	Some(touching.map(|touching| Contact::from_static(i, j, touching)))
}

/// Analytic test for an upright `capsule` against a non-hull, non-rotating `other`.
fn capsule_contact(capsule: &Capsule, other: &PhysicsBody) -> Option<Intersection> {
	match &other.collision_shape {
		Shapes::Sphere { radius } => capsule_vs_sphere(capsule, &Sphere::new(other.position, *radius)),
		Shapes::Cube { size } => capsule_vs_aabb(capsule, &upright_box(other.position, *size)),
		Shapes::Capsule { radius, height, center } => {
			capsule_vs_capsule(capsule, &world_capsule(other.position, *radius, *height, *center))
		}
		Shapes::ConvexHull(_) | Shapes::HullSet(_) | Shapes::Cone { .. } => unreachable!(
			"A capsule was tested against a hull or cone directly. The most likely cause is a change to `intersect` that no longer sends every pair with a hull or cone through GJK first."
		),
	}
}

/// Narrowphase for oriented shapes, hulls, and cones using OBB SAT (box-box) or GJK/EPA + patch clipping.
fn convex_contacts(
	(a, i): (&PhysicsBody, usize),
	(b, j): (&PhysicsBody, usize),
	contacts: &mut Vec<Contact>,
	scratch: &mut ContactScratch,
) {
	// Only rotating bodies need multi-point patch contacts to prevent rocking.
	let held_at_corners = a.is_turned_by_contacts() || b.is_turned_by_contacts();
	if let (Shapes::Cube { size: a_size }, Shapes::Cube { size: b_size }) = (&a.collision_shape, &b.collision_shape) {
		// Cheap bounding-sphere reject before building OBB axes.
		let reach = a_size.length() + b_size.length();
		if (b.position - a.position).length_squared() > reach * reach {
			return;
		}
		let (placed_a, placed_b) = (Placement::of(a), Placement::of(b));
		let (box_a, box_b) = (placed_a.oriented_box(*a_size), placed_b.oriented_box(*b_size));
		let Some(overlap) = obb_overlap(&box_a, &box_b) else {
			return;
		};
		// Boxes touch over a patch when a side of one faces the other. Edges that cross touch at one point.
		let corners = match overlap.separation() {
			_ if !held_at_corners => SmallVec::new(),
			ObbSeparation::SideOfA(axis) => box_side_patch(&box_a, axis, overlap.normal(), &box_b, true),
			ObbSeparation::SideOfB(axis) => box_side_patch(&box_b, axis, -overlap.normal(), &box_a, false),
			ObbSeparation::Edges(..) => SmallVec::new(),
		};
		if corners.is_empty() {
			contacts.push(Contact::from_static(i, j, overlap.contact(&box_a, &box_b)));
		}
		return hold(contacts, (i, j), overlap.normal(), corners);
	}

	let (placed_a, placed_b) = (Placement::of(a), Placement::of(b));
	if placed_a.is_set() || placed_b.is_set() {
		return hull_set_contacts((&placed_a, i), (&placed_b, j), held_at_corners, contacts, scratch);
	}
	if let Some(deepest) = placed_a.contact_with(&placed_b, 0.0, scratch) {
		hold_at_features(contacts, (i, j), (&placed_a, &placed_b), deepest, held_at_corners);
	}
}

/// The most contacts two bodies hold in a step. The solver numbers a pair's contacts with two bits, see
/// [`crate::simulation::physics::dynabit::solver::pair_key`].
const PAIR_CONTACTS: usize = 4;

/// Narrowphase for a pair with a hull set: the contacts of every pair of parts that touch, cut down to
/// [`PAIR_CONTACTS`].
// Outlined so pairs of single shapes don't carry the loops.
#[inline(never)]
fn hull_set_contacts(
	(placed_a, i): (&Placement, usize),
	(placed_b, j): (&Placement, usize),
	held_at_corners: bool,
	contacts: &mut Vec<Contact>,
	scratch: &mut ContactScratch,
) {
	let first = contacts.len();
	placed_a.near_parts(placed_b, 0.0, |part_a, part_b| {
		if let Some(deepest) = part_a.contact_with(&part_b, 0.0, scratch) {
			hold_at_features(contacts, (i, j), (&part_a, &part_b), deepest, held_at_corners);
		}
	});
	keep_widest(contacts, first);
	for (number, contact) in contacts[first..].iter_mut().enumerate() {
		contact.corner = number as u8;
	}
}

/// Cuts `contacts[first..]` down to [`PAIR_CONTACTS`], keeping the deepest one and the others that span the most
/// area, so a body resting across several pieces stays held near its rim.
///
/// This is the contact reduction of Dirk Gregorius, "Robust Contact Creation for Physics Simulations" (GDC 2015):
/// the deepest point, the point furthest from it, the point that makes the largest triangle with those two, and
/// the point furthest outside that triangle. With no point outside the triangle, three contacts are kept.
fn keep_widest(contacts: &mut Vec<Contact>, first: usize) {
	if contacts.len() <= first + PAIR_CONTACTS {
		return;
	}
	let found = &mut contacts[first..];
	// Moves the contact that scores highest, of those not kept yet, into the next kept place.
	let keep = |found: &mut [Contact], place: usize, score: &dyn Fn(Point) -> f32| {
		let mut best = (place, f32::NEG_INFINITY);
		for (index, contact) in found.iter().enumerate().skip(place) {
			let scored = score(contact.a.point);
			if scored > best.1 {
				best = (index, scored);
			}
		}
		found.swap(place, best.0);
	};

	let mut deepest = 0;
	for (index, contact) in found.iter().enumerate() {
		if contact.depth > found[deepest].depth {
			deepest = index;
		}
	}
	found.swap(0, deepest);
	let a = found[0].a.point;
	keep(found, 1, &|point| (point - a).length_squared());
	let b = found[1].a.point;
	keep(found, 2, &|point| (b - a).cross(point - a).length_squared());
	let c = found[2].a.point;

	// A point is outside the triangle when it is on the other side of an edge than the corner across from it.
	let normal = (b - a).cross(c - a);
	let beyond = |point: Point| {
		[(a, b, c), (b, c, a), (c, a, b)]
			.into_iter()
			.map(|(from, to, across)| {
				let side = |of: Point| (to - from).cross(of - from).dot(normal);
				if side(point) * side(across) < 0.0 { side(point).abs() } else { 0.0 }
			})
			.fold(0.0, f32::max)
	};
	keep(found, 3, &beyond);
	let kept = if beyond(found[3].a.point) > 0.0 { PAIR_CONTACTS } else { PAIR_CONTACTS - 1 };
	contacts.truncate(first + kept);
}

/// Emits up to 4 patch-corner contacts when `held_at_corners` and features form a manifold, else emits `nearest`.
#[inline]
fn hold_at_features(
	contacts: &mut Vec<Contact>,
	(i, j): (usize, usize),
	(placed_a, placed_b): (&Placement, &Placement),
	nearest: Intersection,
	held_at_corners: bool,
) {
	// Fall back to GJK's single point unless both shapes expose multi-vertex contact features.
	let mut corners = SmallVec::new();
	if held_at_corners {
		let reach = nearest.depth() + FEATURE_SLACK;
		let feature_a = placed_a.core_feature(nearest.normal().into(), reach);
		let feature_b = placed_b.core_feature(-nearest.normal().into_vector(), reach);
		if feature_a.len() > 1 && feature_b.len() > 1 {
			let (radius_a, radius_b) = (core_radius(placed_a.shape), core_radius(placed_b.shape));
			corners = patch_corners(&feature_a, radius_a, &feature_b, radius_b, nearest.normal());
		}
	}
	let normal = nearest.normal();
	if corners.is_empty() {
		contacts.push(Contact::from_static(i, j, nearest));
	}
	hold(contacts, (i, j), normal, corners);
}

/// Appends one contact per manifold corner along `normal`.
fn hold(
	contacts: &mut Vec<Contact>,
	(i, j): (usize, usize),
	normal: UnitVector,
	corners: SmallVec<[PatchCorner<math::WorldSpace>; 4]>,
) {
	contacts.extend(corners.into_iter().map(|held| Contact {
		corner: held.number,
		..Contact::from_static(i, j, Intersection::new(normal, held.depth, held.on_a, held.on_b))
	}));
}

/// World-space shape core placement (expanded by [`core_radius`]); caches basis axes to avoid per-support quaternion math.
#[derive(Clone)]
struct Placement<'a> {
	shape: &'a Shapes,
	/// Where the body is, which the shape is placed at.
	position: Point,
	/// Cached local basis axes in world space when oriented (cheaper than quaternion rotation per support query).
	axes: Option<[UnitVector; 3]>,
}

impl<'a> Placement<'a> {
	/// Places the shape of `body` where the body is now.
	fn of(body: &'a PhysicsBody) -> Self {
		Self {
			shape: &body.collision_shape,
			position: body.position,
			axes: body.turns_shape().then(|| body.orientation.axes()),
		}
	}

	/// Places the shape of `body` at `position`, turned the way the body is now.
	fn at(body: &'a PhysicsBody, position: Point) -> Self {
		Self {
			shape: &body.collision_shape,
			position,
			axes: body.turns_shape().then(|| body.orientation.axes()),
		}
	}

	/// Places the shape of `body` where the body is once it has moved for `seconds` at its current velocities.
	fn after(body: &'a PhysicsBody, seconds: f32) -> Self {
		let (position, orientation, _) = body.moved(seconds);
		Self {
			shape: &body.collision_shape,
			position,
			axes: body.turns_shape().then(|| orientation.axes()),
		}
	}

	/// Returns whether the shape is a hull set, whose parts are placed and tested one by one.
	#[inline]
	fn is_set(&self) -> bool {
		matches!(self.shape, Shapes::HullSet(_))
	}

	/// Places each convex part of the shape where the shape is: the pieces of a hull set, and the shape itself
	/// otherwise.
	#[inline]
	fn parts(&self) -> impl Iterator<Item = Placement<'a>> + use<'a> {
		let (position, axes) = (self.position, self.axes);
		self.shape.parts().iter().map(move |shape| Placement { shape, position, axes })
	}

	/// Returns the middle and the radius of a ball around the shape, whichever way it is turned.
	fn ball(&self) -> (Point, f32) {
		let bounds = self.shape.bounds();
		(self.to_world(bounds.center()), bounds.half_extents().length())
	}

	/// Calls `visit` with each part of `self` and each part of `other` that can be within `within` of each other.
	///
	/// A pair of single shapes is always visited. Pieces of a hull set are first sorted out by the balls around
	/// them, so a small body on a large set only searches the pieces near it.
	#[inline]
	fn near_parts(&self, other: &Self, within: f32, mut visit: impl FnMut(Placement<'a>, Placement<'a>)) {
		if !self.is_set() && !other.is_set() {
			return visit(self.clone(), other.clone());
		}
		for part in self.parts() {
			let (middle, radius) = part.ball();
			for other_part in other.parts() {
				let (other_middle, other_radius) = other_part.ball();
				let reach = radius + other_radius + within.max(0.0);
				if (other_middle - middle).length_squared() <= reach * reach {
					visit(part.clone(), other_part);
				}
			}
		}
	}

	/// Returns the contact between the nearest parts of `self` and `other`, with those parts, as
	/// [`Self::contact_with`] finds it for a pair of single shapes.
	#[inline]
	fn nearest_with(
		&self,
		other: &Self,
		within: f32,
		scratch: &mut ContactScratch,
	) -> Option<(Intersection, Placement<'a>, Placement<'a>)> {
		let mut nearest: Option<(Intersection, Placement<'a>, Placement<'a>)> = None;
		self.near_parts(other, within, |part, other_part| {
			let Some(found) = part.contact_with(&other_part, within, scratch) else {
				return;
			};
			if nearest.as_ref().is_none_or(|(best, ..)| found.depth() > best.depth()) {
				nearest = Some((found, part, other_part));
			}
		});
		nearest
	}

	/// GJK/EPA contact against `other` (returning negative depth if separated by <= `within`).
	#[inline]
	fn contact_with(&self, other: &Self, within: f32, scratch: &mut ContactScratch) -> Option<Intersection> {
		rounded_shapes_contact(
			|direction| self.core_support(direction),
			core_radius(self.shape),
			|direction| other.core_support(direction),
			core_radius(other.shape),
			Some(other.position - self.position),
			Some(self.extent_with(other)),
			within,
			scratch,
		)
	}

	/// Returns the body's box, for a collider that is a [`Shapes::Cube`] with these half sizes.
	fn oriented_box(&self, half_sizes: Vector<LocalSpace>) -> OrientedBox {
		let axes = self
			.axes
			.unwrap_or([UnitVector::x_axis(), UnitVector::y_axis(), UnitVector::z_axis()]);
		OrientedBox::from_axes(self.position, half_sizes.to_array(), axes)
	}

	/// Rotation-invariant upper bound on coordinate distance between any two points of `self` and `other`.
	fn extent_with(&self, other: &Self) -> f32 {
		let reach = |shape: &Shapes| {
			let bounds = shape.bounds();
			(bounds.center() - Point::origin()).length() + bounds.half_extents().length()
		};
		let apart = (other.position - self.position).to_array();
		apart.iter().fold(0.0, |most: f32, part| most.max(part.abs())) + reach(self.shape) + reach(other.shape)
	}

	/// Returns a world-space direction in the shape's own frame.
	fn to_shape(&self, direction: Vector) -> Vector<LocalSpace> {
		match self.axes {
			Some([x, y, z]) => Vector::new(x.dot(direction), y.dot(direction), z.dot(direction)),
			// Crossing from world simulation to authored local geometry requires an explicit raw boundary conversion.
			None => Vector::from_maths(direction.into_maths()),
		}
	}

	/// Returns where a world-space point is in the shape's own frame, which [`Self::to_world`] undoes.
	fn to_shape_point(&self, world: Point) -> Point<LocalSpace> {
		Point::origin() + self.to_shape(world - self.position)
	}

	/// Returns the world-space position of a point of the shape.
	fn to_world(&self, local: Point<LocalSpace>) -> Point {
		self.position
			+ match self.axes {
				Some([x, y, z]) => x * local.x() + y * local.y() + z * local.z(),
				// Crossing from authored local geometry to world simulation requires an explicit raw boundary conversion.
				None => Vector::from_maths(local.into_maths()),
			}
	}

	/// Returns the point of the core that is furthest along `direction`.
	fn core_support(&self, direction: Vector) -> Point {
		let direction = self.to_shape(direction);
		self.to_world(match self.shape {
			Shapes::Sphere { .. } => Point::origin(),
			Shapes::Cube { size } => {
				let corner = |half_extent: f32, along: f32| half_extent.abs().copysign(along);
				Point::new(
					corner(size.x(), direction.x()),
					corner(size.y(), direction.y()),
					corner(size.z(), direction.z()),
				)
			}
			Shapes::Capsule { radius, height, center } => {
				*center + Vector::new(0.0, capsule_reach(*radius, *height).copysign(direction.y()), 0.0)
			}
			Shapes::ConvexHull(hull) => hull.core_support(direction),
			Shapes::HullSet(_) => unreachable!(
				"A hull set was searched as one convex shape. The most likely cause is a narrow-phase path that places a body's shape without going through `Placement::parts`."
			),
			Shapes::Cone { radius, height, apex } => {
				let radial = direction.x().hypot(direction.y());
				if direction.z() * height + radius * radial > 0.0 {
					if radial > f32::EPSILON {
						*apex + Vector::new(radius * direction.x() / radial, radius * direction.y() / radial, *height)
					} else {
						*apex + Vector::new(0.0, 0.0, *height)
					}
				} else {
					*apex
				}
			}
		})
	}

	/// Core vertices within `reach` of the support plane along `direction` for contact patch clipping.
	fn core_feature(&self, direction: Vector, reach: f32) -> Feature<math::WorldSpace> {
		let direction = self.to_shape(direction);
		let along = |corner: Point<LocalSpace>| direction.dot(corner - Point::origin());
		let mut feature = Feature::new();
		match self.shape {
			Shapes::Sphere { .. } => feature.push(self.to_world(Point::origin())),
			Shapes::Cube { size } => {
				// A corner is short of the furthest one by what each axis on which it is on the far side adds up to.
				let half = size.to_array().map(f32::abs);
				let lead = [direction.x(), direction.y(), direction.z()];
				for corner in 0..8 {
					let mut short = 0.0;
					let mut place = [0.0; 3];
					for axis in 0..3 {
						let near = (corner >> axis & 1 == 1) == (lead[axis] >= 0.0);
						place[axis] = if corner >> axis & 1 == 1 { half[axis] } else { -half[axis] };
						if !near {
							short += 2.0 * half[axis] * lead[axis].abs();
						}
					}
					if short <= reach {
						feature.push(self.to_world(Point::from_array(place)));
					}
				}
			}
			Shapes::Capsule { radius, height, center } => {
				let reach_along = Vector::new(0.0, capsule_reach(*radius, *height), 0.0);
				let ends = [*center - reach_along, *center + reach_along];
				let furthest = along(ends[0]).max(along(ends[1]));
				feature.extend(
					ends.into_iter()
						.filter(|&end| along(end) >= furthest - reach)
						.map(|end| self.to_world(end)),
				);
			}
			Shapes::ConvexHull(hull) => {
				let furthest = along(hull.core_support(direction));
				feature.extend(
					hull.core_vertices()
						.iter()
						.filter(|&&corner| along(corner) >= furthest - reach)
						.map(|&corner| self.to_world(corner)),
				);
			}
			Shapes::HullSet(_) => unreachable!(
				"A hull set was searched as one convex shape. The most likely cause is a narrow-phase path that places a body's shape without going through `Placement::parts`."
			),
			Shapes::Cone { radius, height, apex } => {
				let radial = direction.x().hypot(direction.y());
				let base_dot = direction.z() * height + radius * radial;
				let furthest = base_dot.max(0.0);
				if 0.0 >= furthest - reach {
					feature.push(self.to_world(*apex));
				}
				if base_dot >= furthest - reach {
					if radial > f32::EPSILON {
						feature.push(self.to_world(
							*apex + Vector::new(radius * direction.x() / radial, radius * direction.y() / radial, *height),
						));
					} else {
						// Direction points straight along the cone axis toward the base: emit 4 rim points for a flat patch.
						for (x, y) in [(*radius, 0.0), (-*radius, 0.0), (0.0, *radius), (0.0, -*radius)] {
							feature.push(self.to_world(*apex + Vector::new(x, y, *height)));
						}
					}
				}
			}
		}
		feature
	}
}

/// Rounding radius outside the shape's core (radius for sphere/capsule, margin for hull, 0 for box/cone).
fn core_radius(shape: &Shapes) -> f32 {
	match shape {
		Shapes::Sphere { radius } | Shapes::Capsule { radius, .. } => *radius,
		Shapes::ConvexHull(hull) => hull.margin(),
		// Each piece is rounded by its own margin, which its part's shape answers for.
		Shapes::Cube { .. } | Shapes::Cone { .. } | Shapes::HullSet(_) => 0.0,
	}
}

/// World-space AABB for a non-rotating [`Shapes::Cube`] (ignores orientation).
fn upright_box(position: Point, half_sizes: Vector<LocalSpace>) -> AABB {
	// Crossing from authored local geometry to world simulation requires an explicit raw boundary conversion.
	AABB::from_center_and_half_extents(position, Vector::from_maths(half_sizes.into_maths()))
}

/// World-space upright [`Capsule`] for a non-rotating body (ignores orientation).
fn world_capsule(position: Point, radius: f32, height: f32, center: Point<LocalSpace>) -> Capsule {
	// Crossing from authored local geometry to world simulation requires an explicit raw boundary conversion.
	let middle = position + Vector::from_maths(center.into_maths());
	let reach = Vector::new(0.0, capsule_reach(radius, height), 0.0);
	Capsule::new(middle - reach, middle + reach, radius)
}

#[cfg(test)]
mod tests {
	use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, SQRT_2};

	use super::*;
	use crate::simulation::physics::{Shapes, build_convex_hull, build_hull_set, convex_hull::box_hull};

	fn touches(a: (&PhysicsBody, usize), b: (&PhysicsBody, usize), dt: f32) -> Vec<Contact> {
		let mut contacts = Vec::new();
		intersect(a, b, dt, &mut contacts, &mut ContactScratch::default());
		contacts
	}

	fn touch(a: (&PhysicsBody, usize), b: (&PhysicsBody, usize), dt: f32) -> Option<Contact> {
		let mut contacts = touches(a, b, dt);
		assert!(contacts.len() <= 1, "expected <= 1 contact, got {}", contacts.len());
		contacts.pop()
	}

	fn body() -> PhysicsBody {
		PhysicsBody {
			body_type: BodyTypes::Dynamic,
			collision_shape: Shapes::Sphere { radius: 1.0 },
			position: Point::origin(),
			orientation: Orientation::identity(),
			scale: Scale::identity(),
			linear_velocity: Vector::zero(),
			angular_velocity: Vector::new(0.0, 1.0, 0.0),
			inv_mass: 1.0,
			center_of_mass: Point::origin(),
			elasticity: 0.0,
			friction: 1.0,
			rolling_friction: 0.0,
			rotates: false,
			gravity: true,
			handle: crate::core::standalone::factory::<()>().create(()),
			rest: Rest::default(),
			driven: None,
		}
	}

	fn body_with(shape: Shapes) -> PhysicsBody {
		let mut b = body();
		b.collision_shape = shape;
		b
	}

	fn static_body(shape: Shapes, position: [f32; 3]) -> PhysicsBody {
		let mut b = body_with(shape);
		b.body_type = BodyTypes::Static;
		b.position = Point::from_array(position);
		b.angular_velocity = Vector::zero();
		b.inv_mass = 0.0;
		b
	}

	fn character_capsule() -> Shapes {
		Shapes::capsule(0.3, 1.8, Point::new(0.0, 0.9, 0.0))
	}

	fn about_z(angle: f32) -> Orientation {
		Orientation::try_from_rotation_vector(Vector::<math::WorldSpace>::new(0.0, 0.0, angle)).unwrap()
	}

	/// Static wall 0.1 thick whose -X face sits at `face`.
	fn thin_wall(face: f32) -> PhysicsBody {
		static_body(Shapes::cube(Vector::new(0.05, 4.0, 4.0)), [face + 0.05, 0.0, 0.0])
	}

	/// Static floor whose top sits at y = 0.
	fn floor() -> PhysicsBody {
		static_body(Shapes::cube(Vector::new(4.0, 0.5, 4.0)), [0.0, -0.5, 0.0])
	}

	/// Unit octahedron convex hull with corners at ±1 along each axis.
	fn diamond() -> Shapes {
		let tips = [
			[1.0, 0.0, 0.0],
			[-1.0, 0.0, 0.0],
			[0.0, 1.0, 0.0],
			[0.0, -1.0, 0.0],
			[0.0, 0.0, 1.0],
			[0.0, 0.0, -1.0],
		]
		.map(Point::from_array);
		Shapes::convex_hull(build_convex_hull(&tips).expect("valid hull"))
	}

	fn diamond_margin() -> f32 {
		let Shapes::ConvexHull(hull) = diamond() else {
			unreachable!();
		};
		hull.margin()
	}

	/// Tip inset caused by rounding the four faces meeting at a diamond corner.
	fn diamond_tip_rounding() -> f32 {
		diamond_margin() * (3f32.sqrt() - 1.0)
	}

	/// Static two-piece step: slab top at y = 1 (x in [-1, 1]) and block top at y = 2 (x in [1, 3]).
	fn step_set() -> PhysicsBody {
		static_body(
			Shapes::hull_set(
				build_hull_set([
					box_hull([1.0, 0.5, 1.0], [0.0, 0.5, 0.0]),
					box_hull([1.0, 1.0, 1.0], [2.0, 1.0, 0.0]),
				])
				.expect("valid hull set"),
			),
			[0.0; 3],
		)
	}

	fn ball_at(position: [f32; 3]) -> PhysicsBody {
		let mut ball = body_with(Shapes::sphere(0.5));
		ball.position = Point::from_array(position);
		ball.angular_velocity = Vector::zero();
		ball
	}

	fn assert_near(actual: f32, expected: f32, eps: f32) {
		assert!((actual - expected).abs() <= eps, "{actual} != {expected} (eps {eps})");
	}

	fn assert_point_close(actual: Point, expected: [f32; 3], eps: f32) {
		let expected = Point::from_array(expected);
		assert!((actual - expected).length() <= eps, "{actual:?} != {expected:?}");
	}

	fn assert_vec_close(actual: Vector, expected: [f32; 3], eps: f32) {
		let expected = Vector::new(expected[0], expected[1], expected[2]);
		assert!((actual - expected).length() <= eps, "{actual:?} != {expected:?}");
	}

	fn assert_hit(hit: Option<(f32, UnitVector)>, distance: f32, normal: [f32; 3]) {
		let (found, found_normal) = hit.expect("expected ray hit");
		assert_near(found, distance, 1e-4);
		let normal = Vector::new(normal[0], normal[1], normal[2]).normalized().unwrap();
		assert!(
			(found_normal.into_vector() - normal.into_vector()).length() <= 1e-4,
			"{found_normal:?} != {normal:?}"
		);
	}

	#[test]
	fn swept_bounds_expand_for_fast_bodies_and_stay_tight_for_slow_ones() {
		let mut sphere = body();
		sphere.position = Point::new(-5.0, -5.0, -5.0);
		sphere.linear_velocity = Vector::new(10.0, 10.0, 10.0);

		let swept = sphere.swept_bounds(1.0);
		for axis in 0..3 {
			assert!(swept.min().to_array()[axis] <= -6.0 && swept.max().to_array()[axis] >= 6.0);
		}

		// Bodies moving less than half their smallest extent are not swept.
		sphere.linear_velocity = Vector::new(0.3, 0.0, 0.0);
		let mut slow_box = body_with(Shapes::cube(Vector::new(0.5, 1.0, 1.5)));
		slow_box.linear_velocity = Vector::new(0.2, 0.0, 0.0);
		for slow in [sphere, slow_box] {
			let swept = slow.swept_bounds(1.0);
			assert_eq!((swept.min(), swept.max()), (slow.bounds().min(), slow.bounds().max()));
		}
	}

	#[test]
	fn slow_spheres_collide_only_at_current_position() {
		let mut first = body();
		first.linear_velocity = Vector::new(0.3, 0.0, 0.0);
		let mut apart = body();
		apart.position = Point::new(2.2, 0.0, 0.0);
		let mut overlapping = body();
		overlapping.position = Point::new(1.5, 0.0, 0.0);

		assert!(touch((&first, 0), (&apart, 1), 1.0).is_none());
		let contact = touch((&first, 0), (&overlapping, 1), 1.0).expect("overlapping spheres");
		assert_eq!(contact.toi, 0.0);
		assert_near(contact.depth, 0.5, 1e-6);
	}

	#[test]
	fn fast_sphere_sweeps_to_time_of_impact() {
		let mut first = body();
		first.linear_velocity = Vector::new(4.0, 0.0, 0.0);
		let mut apart = body();
		apart.position = Point::new(4.0, 0.0, 0.0);

		let contact = touch((&first, 0), (&apart, 1), 1.0).expect("swept hit");
		assert_near(contact.toi, 0.5, 1e-6);
		assert_point_close(contact.a.point, [1.0, 0.0, 0.0], 1e-5);
		assert_point_close(contact.b.point, [3.0, 0.0, 0.0], 1e-5);
	}

	#[test]
	fn swept_bounds_contain_rotating_box_along_entire_step() {
		let make_box = || {
			let mut b = body_with(Shapes::cube(Vector::new(0.5, 1.0, 1.5)));
			b.rotates = true;
			b.position = Point::new(2.0, 0.0, 0.0);
			b.linear_velocity = Vector::new(10.0, -4.0, 0.0);
			b.angular_velocity = Vector::new(0.0, 0.0, 3.0);
			b
		};
		let swept = make_box().swept_bounds(1.0);

		for tenth in 0..=10 {
			let mut step = make_box();
			(step.position, step.orientation, _) = make_box().moved(tenth as f32 * 0.1);
			let bounds = step.bounds();
			for axis in 0..3 {
				assert!(swept.min().to_array()[axis] <= bounds.min().to_array()[axis]);
				assert!(swept.max().to_array()[axis] >= bounds.max().to_array()[axis]);
			}
		}
	}

	#[test]
	fn fast_shapes_sweep_against_thin_wall_symmetrically() {
		let shapes = [
			(Shapes::sphere(0.5), 0.5),
			(Shapes::cube(Vector::new(0.5, 0.5, 0.5)), 0.5),
			(Shapes::capsule(0.5, 2.0, Point::origin()), 0.5),
			(diamond(), 1.0 - diamond_tip_rounding()),
		];
		let wall = thin_wall(5.0);

		for (shape, reach) in shapes {
			let mut fast = body_with(shape.clone());
			fast.linear_velocity = Vector::new(20.0, 0.0, 0.0);

			let contact = touch((&fast, 0), (&wall, 1), 0.5).expect("swept wall hit");
			assert_near(contact.toi, (5.0 - reach) / 20.0, 1e-4);
			assert_vec_close(contact.normal.into_vector(), [1.0, 0.0, 0.0], 1e-4);
			assert_near(contact.a.point.x(), reach, 2e-3);
			assert_near(contact.b.point.x(), 5.0, 2e-3);
			assert!(contact.depth.abs() <= 2e-3, "{shape:?}: {contact:?}");

			let backward = touch((&wall, 0), (&fast, 1), 0.5).expect("reverse swept hit");
			assert_near(backward.toi, contact.toi, 1e-4);
			assert_near(backward.a.point.x(), 5.0, 2e-3);
			assert_near(backward.b.point.x(), reach, 2e-3);
		}
	}

	#[test]
	fn fast_box_misses_wall_when_short_away_parallel_or_above() {
		let fast_box = |velocity: [f32; 3], pos: [f32; 3]| {
			let mut cube = body_with(Shapes::cube(Vector::new(0.5, 0.5, 0.5)));
			cube.linear_velocity = Vector::new(velocity[0], velocity[1], velocity[2]);
			cube.position = Point::from_array(pos);
			cube
		};
		let wall = thin_wall(5.0);

		assert!(touches((&fast_box([20.0, 0.0, 0.0], [0.0; 3]), 0), (&wall, 1), 0.2).is_empty());
		assert!(touches((&fast_box([-20.0, 0.0, 0.0], [0.0; 3]), 0), (&wall, 1), 0.5).is_empty());
		assert!(touches((&fast_box([0.0, 20.0, 0.0], [0.0; 3]), 0), (&wall, 1), 0.5).is_empty());
		assert!(touches((&fast_box([20.0, 0.0, 0.0], [0.0, 4.6, 0.0]), 0), (&wall, 1), 0.5).is_empty());
	}

	#[test]
	fn fast_rotating_box_hits_wall_at_four_face_corners() {
		let mut cube = body_with(Shapes::cube(Vector::new(0.5, 0.5, 0.5)));
		cube.rotates = true;
		cube.angular_velocity = Vector::zero();
		cube.linear_velocity = Vector::new(20.0, 0.0, 0.0);

		let contacts = touches((&cube, 0), (&thin_wall(5.0), 1), 0.5);
		assert_eq!(contacts.len(), 4);
		let mut corners: Vec<_> = contacts.iter().map(|c| c.corner).collect();
		corners.sort_unstable();
		assert_eq!(corners, [0, 1, 2, 3]);
		for contact in &contacts {
			assert_near(contact.toi, 0.225, 1e-4);
			let p = contact.a.point.to_array();
			assert_near(p[0], 0.5, 2e-3);
			assert_near(p[1].abs(), 0.5, 1e-3);
			assert_near(p[2].abs(), 0.5, 1e-3);
		}
	}

	#[test]
	fn fast_spinning_bar_sweeps_into_wall_while_slow_bar_does_not() {
		let mut bar = body_with(Shapes::cube(Vector::new(1.0, 0.05, 0.05)));
		bar.rotates = true;
		bar.angular_velocity = Vector::new(0.0, 0.0, 20.0);
		let wall = static_body(Shapes::cube(Vector::new(4.0, 0.5, 4.0)), [0.0, 1.0, 0.0]);

		let contacts = touches((&bar, 0), (&wall, 1), 0.1);
		// Upper corner reaches y = 0.5 at sin(a) + 0.05 cos(a) = 0.5 => a = 0.47292 rad.
		let meets = 0.47292 / 20.0;
		assert!(!contacts.is_empty());
		for contact in &contacts {
			assert!(contact.toi <= meets + 1e-5 && contact.toi >= meets - 2e-4, "{contact:?}");
			assert_vec_close(contact.normal.into_vector(), [0.0, 1.0, 0.0], 1e-3);
			let p = contact.a.point.to_array();
			assert_near(p[0], 1.0, 2e-3);
			assert_near(p[1], 0.05, 2e-3);
			assert!(p[2].abs() <= 0.05 + 1e-3);
		}

		bar.angular_velocity = Vector::new(0.0, 0.0, 0.2);
		assert!(!bar.outruns_its_shape(0.1));
		assert!(touches((&bar, 0), (&wall, 1), 0.1).is_empty());
	}

	#[test]
	fn non_rotating_capsule_stays_upright_regardless_of_orientation() {
		let mut character = body_with(character_capsule());
		character.position = Point::new(2.0, 1.0, 0.0);
		character.orientation = about_z(FRAC_PI_2);

		assert_point_close(character.bounds().min(), [1.7, 1.0, -0.3], 1e-5);
		assert_point_close(character.bounds().max(), [2.3, 2.8, 0.3], 1e-5);

		let mut floor = body_with(Shapes::cube(Vector::new(4.0, 0.5, 4.0)));
		floor.position = Point::new(0.0, 0.55, 0.0);
		let contact = touch((&character, 0), (&floor, 1), 1.0 / 60.0).expect("floor contact");
		assert_point_close(contact.a.point, [2.0, 1.0, 0.0], 1e-5);
		assert_point_close(contact.b.point, [2.0, 1.05, 0.0], 1e-5);
		assert_near(contact.depth, 0.05, 1e-5);
	}

	#[test]
	fn capsule_contacts_are_symmetric_across_body_order() {
		let capsule = body_with(character_capsule());
		let mut sphere = body();
		sphere.position = Point::new(1.0, 1.0, 0.0);
		let mut cube = body_with(Shapes::cube(Vector::new(0.5, 0.5, 0.5)));
		cube.position = Point::new(-0.7, 1.0, 0.0);

		for other in [&sphere, &cube] {
			let forward = touch((&capsule, 0), (other, 1), 1.0 / 60.0).expect("overlap");
			let backward = touch((other, 0), (&capsule, 1), 1.0 / 60.0).expect("overlap");
			assert_eq!(forward.normal, -backward.normal);
			assert_eq!(forward.depth, backward.depth);
			assert_eq!((forward.a.point, forward.b.point), (backward.b.point, backward.a.point));
			assert!(forward.depth > 0.0 && forward.depth <= 0.3 + 1e-6);
		}
	}

	#[test]
	fn gyroscopic_update_preserves_angular_momentum() {
		let mut cube = body_with(Shapes::cube(Vector::new(0.5, 1.0, 1.5)));
		cube.angular_velocity = Vector::new(1.0, 1.0, 0.0);
		cube.update(MediaTime::from_seconds_f32(0.01));
		// (13/12 - 10/12) / (5/12) = 0.6 rad/s^2 => 0.006 after 0.01s.
		assert_near(cube.angular_velocity.z(), 0.006, 1e-5);
	}

	#[test]
	fn convex_hull_tip_collides_symmetrically_with_primitives() {
		let hull = body_with(diamond());
		let tip = 1.0 - diamond_tip_rounding();
		let mut sphere = body();
		sphere.position = Point::new(1.75, 0.0, 0.0);
		let mut cube = body_with(Shapes::cube(Vector::new(0.5, 0.5, 0.5)));
		cube.position = Point::new(1.25, -0.25, 0.25);
		let mut capsule = body_with(character_capsule());
		capsule.position = Point::new(1.05, -1.0, 0.0);

		for other in [&sphere, &cube, &capsule] {
			let contact = touch((&hull, 0), (other, 1), 1.0 / 60.0).expect("tip overlap");
			assert_vec_close(contact.normal.into_vector(), [1.0, 0.0, 0.0], 1e-5);
			assert_near(contact.depth, tip - 0.75, 1e-5);
			assert_point_close(contact.a.point, [tip, 0.0, 0.0], 1e-5);
			assert_point_close(contact.b.point, [0.75, 0.0, 0.0], 1e-5);
			assert_eq!(contact.toi, 0.0);

			let backward = touch((other, 0), (&hull, 1), 1.0 / 60.0).expect("reverse overlap");
			assert!((backward.normal.into_vector() + contact.normal.into_vector()).length() <= 1e-5);
			assert_near(backward.depth, contact.depth, 1e-5);
			assert!((backward.a.point - contact.b.point).length() <= 1e-5);
			assert!((backward.b.point - contact.a.point).length() <= 1e-5);
		}

		for other in [&mut sphere, &mut cube, &mut capsule] {
			other.position += Vector::new(0.3, 0.0, 0.0);
			assert!(touch((&hull, 0), (other, 1), 1.0 / 60.0).is_none());
			assert!(touch((other, 0), (&hull, 1), 1.0 / 60.0).is_none());
		}
	}

	#[test]
	fn convex_hulls_resolve_along_shallowest_face_normal() {
		let first = body_with(diamond());
		let mut second = body_with(diamond());
		second.position = Point::new(1.5, 0.0, 0.0);

		let contact = touch((&first, 0), (&second, 1), 1.0 / 60.0).expect("hull overlap");
		let slant = 1.0 / 3f32.sqrt();
		assert_near(contact.depth, 0.5 * slant, 1e-5);
		let n = contact.normal.into_vector().to_array();
		assert_near(n[0], slant, 1e-5);
		assert_near(n[1].abs(), slant, 1e-5);
		assert!((contact.a.point - contact.b.point - contact.normal.into_vector() * contact.depth).length() <= 1e-5);

		second.position = Point::new(2.1, 0.0, 0.0);
		assert!(touch((&first, 0), (&second, 1), 1.0 / 60.0).is_none());
	}

	#[test]
	fn non_rotating_hull_ignores_orientation_for_contacts_and_bounds() {
		let mut hull = body_with(diamond());
		hull.position = Point::new(2.0, 1.0, 0.0);
		let mut floor = body_with(Shapes::cube(Vector::new(4.0, 0.5, 4.0)));
		floor.position = Point::new(0.0, -0.4, 0.0);
		let upright = touch((&hull, 0), (&floor, 1), 1.0 / 60.0).expect("floor contact");

		hull.orientation = about_z(FRAC_PI_4);
		let turned = touch((&hull, 0), (&floor, 1), 1.0 / 60.0).expect("turned contact");

		assert_near(upright.depth, 0.1 - diamond_tip_rounding(), 1e-5);
		assert_eq!(
			(turned.depth, turned.a.point, turned.b.point),
			(upright.depth, upright.a.point, upright.b.point)
		);
		assert_eq!(hull.bounds().min(), Point::new(1.0, 0.0, -1.0));
		assert_eq!(hull.bounds().max(), Point::new(3.0, 2.0, 1.0));
		assert_eq!(hull.swept_bounds(1.0).min(), hull.bounds().min());
	}

	#[test]
	fn hull_set_collides_per_piece_not_convex_envelope() {
		let step = step_set();

		// Empty air above the lower slab where a single convex hull would bridge.
		assert!(touch((&ball_at([0.0, 1.9, 0.0]), 0), (&step, 1), 0.0).is_none());
		assert!(!bodies_overlap(&ball_at([0.0, 1.9, 0.0]), &step));

		let resting = touch((&ball_at([0.0, 1.4, 0.0]), 0), (&step, 1), 0.0).expect("slab contact");
		assert_near(resting.depth, 0.1, 1e-3);
		assert!(resting.normal.y() < -0.999);
		assert!(bodies_overlap(&ball_at([0.0, 1.4, 0.0]), &step));
	}

	#[test]
	fn hull_set_inner_corner_reports_contacts_on_both_pieces() {
		let step = step_set();

		for flipped in [false, true] {
			let ball = ball_at([0.55, 1.45, 0.0]);
			let contacts = if flipped {
				touches((&step, 1), (&ball, 0), 0.0)
			} else {
				touches((&ball, 0), (&step, 1), 0.0)
			};

			assert_eq!(contacts.len(), 2);
			assert_eq!([contacts[0].corner, contacts[1].corner], [0, 1]);
			let sign = if flipped { -1.0 } else { 1.0 };
			assert!(contacts.iter().any(|c| c.normal.y() * sign < -0.999));
			assert!(contacts.iter().any(|c| c.normal.x() * sign > 0.999));
			for contact in &contacts {
				assert_near(contact.depth, 0.05, 1e-3);
			}
		}
	}

	#[test]
	fn hull_set_reduces_multi_piece_contacts_to_four_spread_points() {
		let tiles = static_body(
			Shapes::hull_set(
				build_hull_set([-2.0, 0.0, 2.0].map(|x| box_hull([1.0, 0.5, 1.0], [x, -0.5, 0.0])))
					.expect("valid tiles"),
			),
			[0.0; 3],
		);
		let mut plank = body_with(Shapes::cube(Vector::new(2.9, 0.5, 0.9)));
		plank.rotates = true;
		plank.angular_velocity = Vector::zero();
		plank.position = Point::new(0.0, 0.45, 0.0);

		let contacts = touches((&plank, 0), (&tiles, 1), 0.0);
		assert_eq!(contacts.len(), 4);
		let mut corners: Vec<u8> = contacts.iter().map(|c| c.corner).collect();
		corners.sort_unstable();
		assert_eq!(corners, [0, 1, 2, 3]);
		let min_x = contacts.iter().map(|c| c.a.point.x()).fold(f32::INFINITY, f32::min);
		let max_x = contacts.iter().map(|c| c.a.point.x()).fold(f32::NEG_INFINITY, f32::max);
		assert!(min_x < -1.5 && max_x > 1.5);
	}

	#[test]
	fn ray_cast_hits_nearest_piece_of_hull_set() {
		let step = step_set();
		let down = |x: f32| Ray::new(Point::new(x, 10.0, 0.0), -UnitVector::y_axis());

		assert_hit(step.ray_cast(&down(0.0), f32::INFINITY, 0.0), 9.0, [0.0, 1.0, 0.0]);
		assert_hit(step.ray_cast(&down(2.0), f32::INFINITY, 0.0), 8.0, [0.0, 1.0, 0.0]);
		assert!(step.ray_cast(&down(5.0), f32::INFINITY, 0.0).is_none());
	}

	#[test]
	fn inverse_moments_are_nonzero_only_when_rotates_is_enabled() {
		let mut sphere = body();
		assert_eq!(sphere.inverse_moments(), [0.0; 3]);
		sphere.rotates = true;
		assert_eq!(sphere.inverse_moments(), [2.5; 3]);

		let mut cube = body_with(Shapes::cube(Vector::new(0.5, 1.0, 1.5)));
		cube.inv_mass = 2.0;
		assert_eq!(cube.inverse_moments(), [0.0; 3]);
		cube.rotates = true;
		let m = cube.inverse_moments();
		assert_near(m[0], 24.0 / 13.0, 1e-5);
		assert_near(m[1], 2.4, 1e-5);
		assert_near(m[2], 4.8, 1e-5);
	}

	#[test]
	fn rotating_body_bounds_follow_orientation() {
		let mut cube = body_with(Shapes::cube(Vector::new(1.0, 0.5, 0.25)));
		cube.position = Point::new(3.0, 0.0, 0.0);
		cube.orientation = about_z(FRAC_PI_2);
		assert_point_close(cube.bounds().max(), [4.0, 0.5, 0.25], 1e-6);

		cube.rotates = true;
		assert_point_close(cube.bounds().min(), [2.5, -1.0, -0.25], 1e-5);
		assert_point_close(cube.bounds().max(), [3.5, 1.0, 0.25], 1e-5);

		let mut capsule = body_with(character_capsule());
		capsule.orientation = about_z(-FRAC_PI_2);
		capsule.rotates = true;
		assert_point_close(capsule.bounds().min(), [0.0, -0.3, -0.3], 1e-5);
		assert_point_close(capsule.bounds().max(), [1.8, 0.3, 0.3], 1e-5);
	}

	#[test]
	fn rotating_box_collides_with_turned_edge() {
		let mut cube = body_with(Shapes::cube(Vector::new(1.0, 1.0, 1.0)));
		cube.orientation = about_z(FRAC_PI_4);
		let mut sphere = body_with(Shapes::sphere(0.5));
		sphere.position = Point::new(0.0, SQRT_2 + 0.4, 0.25);

		assert!(touch((&cube, 0), (&sphere, 1), 1.0 / 60.0).is_none());

		cube.rotates = true;
		let contact = touch((&cube, 0), (&sphere, 1), 1.0 / 60.0).expect("edge overlap");
		assert_vec_close(contact.normal.into_vector(), [0.0, 1.0, 0.0], 1e-5);
		assert_near(contact.depth, 0.1, 1e-5);
		assert_point_close(contact.a.point, [0.0, SQRT_2, 0.25], 1e-5);

		let backward = touch((&sphere, 0), (&cube, 1), 1.0 / 60.0).expect("reverse overlap");
		assert!((backward.normal.into_vector() + contact.normal.into_vector()).length() <= 1e-5);
		assert_near(backward.depth, contact.depth, 1e-5);
	}

	#[test]
	fn rotating_shapes_generate_multi_point_floor_manifolds() {
		let margin = diamond_margin();
		let shaped = |shape: Shapes, turn: f32, position: [f32; 3]| {
			let mut b = body_with(shape);
			(b.orientation, b.position, b.rotates) = (about_z(turn), Point::from_array(position), true);
			b
		};
		let cube = || Shapes::cube(Vector::new(0.5, 0.5, 0.5));
		let cube_hull = box_hull([0.5; 3], [0.0; 3]);
		let cube_margin = cube_hull.margin();
		let edge_end = (1.0 - margin * 3f32.sqrt()) * FRAC_1_SQRT_2;

		let cases = [
			(
				"box on a side",
				shaped(cube(), 0.0, [1.0, 0.495, -2.0]),
				0.005,
				vec![[0.5, -2.5], [1.5, -2.5], [1.5, -1.5], [0.5, -1.5]],
			),
			(
				"box on an edge",
				shaped(cube(), FRAC_PI_4, [0.0, FRAC_1_SQRT_2 - 0.01, 0.0]),
				0.01,
				vec![[0.0, -0.5], [0.0, 0.5]],
			),
			(
				"capsule",
				shaped(Shapes::capsule(0.3, 1.8, Point::origin()), FRAC_PI_2, [0.0, 0.29, 1.0]),
				0.01,
				vec![[-0.6, 1.0], [0.6, 1.0]],
			),
			(
				"hull on an edge",
				shaped(diamond(), FRAC_PI_4, [0.0, FRAC_1_SQRT_2 - 0.01, 0.0]),
				0.01 - margin * (1.5f32.sqrt() - 1.0),
				vec![[-edge_end, 0.0], [edge_end, 0.0]],
			),
			(
				"hull on a side",
				shaped(Shapes::convex_hull(cube_hull), 0.0, [0.0, 0.49, 0.0]),
				0.01,
				[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
					.map(|c| c.map(|s| s * (0.5 - cube_margin)))
					.to_vec(),
			),
		];

		let floor = floor();
		for (case, lying, depth, held) in cases {
			let contacts = touches((&lying, 0), (&floor, 1), 1.0 / 60.0);
			assert_eq!(contacts.len(), held.len(), "{case}: {contacts:?}");
			for [x, z] in held {
				assert!(
					contacts.iter().any(|c| (c.b.point - Point::new(x, 0.0, z)).length() <= 1e-4
						&& (c.depth - depth).abs() <= 1e-4
						&& (c.normal.into_vector() - Vector::new(0.0, -1.0, 0.0)).length() <= 1e-5),
					"{case}: missing contact at ({x}, {z}): {contacts:?}"
				);
			}
			let mut corners: Vec<u8> = contacts.iter().map(|c| c.corner).collect();
			corners.sort_unstable();
			corners.dedup();
			assert_eq!(corners.len(), contacts.len(), "{case}");
			assert!(lying.bounds().min().y() <= -depth + 1e-5, "{case}");
		}

		// Non-rotating bodies collapse to a single floor contact and keep capsules upright.
		let mut non_rot_cube = shaped(cube(), 0.0, [1.0, 0.495, -2.0]);
		non_rot_cube.rotates = false;
		assert_eq!(touches((&non_rot_cube, 0), (&floor, 1), 1.0 / 60.0).len(), 1);
		let mut non_rot_capsule = shaped(Shapes::capsule(0.3, 1.8, Point::origin()), FRAC_PI_2, [0.0, 0.29, 1.0]);
		non_rot_capsule.rotates = false;
		let contact = touch((&non_rot_capsule, 0), (&floor, 1), 1.0 / 60.0).expect("standing capsule");
		assert_near(contact.depth, 0.61, 1e-5);
	}

	#[test]
	fn ray_cast_respects_rotation_upright_capsule_and_hull_rounding() {
		let down = |x: f32, z: f32| Ray::new(Point::new(x, 10.0, z), -UnitVector::y_axis());

		let mut cube = body_with(Shapes::cube(Vector::new(1.0, 1.0, 1.0)));
		cube.position = Point::new(0.0, 2.0, 0.0);
		cube.orientation = about_z(FRAC_PI_4);
		cube.rotates = true;
		assert_hit(
			cube.ray_cast(&down(0.3, 0.0), f32::INFINITY, 0.0),
			10.0 - (2.0 + SQRT_2 - 0.3),
			[1.0, 1.0, 0.0],
		);
		cube.rotates = false;
		assert_hit(cube.ray_cast(&down(0.3, 0.0), f32::INFINITY, 0.0), 7.0, [0.0, 1.0, 0.0]);

		let mut character = body_with(character_capsule());
		character.position = Point::new(0.0, 1.0, 0.0);
		character.orientation = about_z(FRAC_PI_2);
		let from_side = Ray::new(Point::new(5.0, 2.0, 0.0), -UnitVector::x_axis());
		assert_hit(character.ray_cast(&from_side, f32::INFINITY, 0.0), 4.7, [1.0, 0.0, 0.0]);
		assert_hit(character.ray_cast(&down(0.0, 0.0), f32::INFINITY, 0.0), 7.2, [0.0, 1.0, 0.0]);

		let hull = body_with(diamond());
		assert_hit(hull.ray_cast(&down(0.2, 0.2), f32::INFINITY, 0.0), 9.4, [1.0, 1.0, 1.0]);
		assert_hit(
			hull.ray_cast(&down(0.0, 0.0), f32::INFINITY, 0.0),
			9.0 + diamond_tip_rounding(),
			[0.0, 1.0, 0.0],
		);
	}

	#[test]
	fn cone_sensor_overlaps_within_angle_range_and_rotation() {
		let mut cone = body_with(Shapes::cone(10.0, 10.0, Point::new(0.0, 1.6, 0.0)));
		cone.body_type = BodyTypes::Sensor;
		cone.rotates = true;

		let mut target = body_with(character_capsule());
		target.body_type = BodyTypes::Kinematic;

		for (pos, expected) in [
			([0.0, 0.0, 5.0], true),
			([5.5, 0.0, 6.0], true),
			([4.0, 0.0, 3.0], false),
			([0.0, 0.0, 11.0], false),
			([0.0, 0.0, -2.0], false),
		] {
			target.position = Point::from_array(pos);
			assert_eq!(bodies_overlap(&cone, &target), expected, "pos {pos:?}");
		}

		// Rotating +90 degrees around Y aims +Z along +X.
		cone.orientation = Orientation::try_from_axis_angle(
			UnitVector::<math::WorldSpace>::y_axis(),
			math::Radians::new(FRAC_PI_2),
		)
		.unwrap();
		target.position = Point::new(5.0, 0.0, 0.0);
		assert!(bodies_overlap(&cone, &target));
		target.position = Point::new(0.0, 0.0, 5.0);
		assert!(!bodies_overlap(&cone, &target));
	}
}
