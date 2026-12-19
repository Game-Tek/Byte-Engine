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

	/// Local-axis inverse inertia (`inv_mass / principal_inertia`), or zeros if non-rotating.
	// Kept `inline(always)` for the solver hot loop; outlining regressed sphere-pile steps ~4% on Apple M4.
	#[inline(always)]
	pub(crate) fn inverse_moments(&self) -> [f32; 3] {
		match self.collision_shape {
			_ if !self.rotates => [0.0; 3],
			Shapes::Sphere { radius } => [self.inv_mass / sphere_moment(radius); 3],
			_ => {
				let moments = self.collision_shape.principal_inertia();
				[
					self.inv_mass / moments.x,
					self.inv_mass / moments.y,
					self.inv_mass / moments.z,
				]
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
		let travel = self.linear_velocity * seconds;
		let position = self.position + travel;
		let center_of_mass = self.world_space_center_of_mass() + travel;
		let center_offset = position - center_of_mass;

		// Apply gyroscopic torque-free precession in body frame (diagonal inertia) when spinning.
		let angular_velocity = if self.angular_velocity.to_array() == [0.0; 3] {
			self.angular_velocity
		} else {
			let moments = self.collision_shape.principal_inertia();
			let local_velocity = self.orientation.inverse().rotate_vector(self.angular_velocity).into_maths();
			let local_acceleration = maths_rs::cross(local_velocity * moments, local_velocity) / moments;
			self.angular_velocity + self.orientation.rotate_vector(Vector::from_maths(local_acceleration)) * seconds
		};

		// A spin that is not finite turns the body by nothing.
		let delta_orientation =
			Orientation::try_from_rotation_vector(angular_velocity * seconds).unwrap_or_else(|_| Orientation::identity());
		(
			center_of_mass + delta_orientation.rotate_vector(center_offset),
			delta_orientation.compose(self.orientation),
			angular_velocity,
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
		self.speed() * dt > self.collision_shape.thinnest_reach() * 0.5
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
		let (share, nearest, ..) = advance_until_touching(place, travel.length(), closing_speed, 1.0, scratch)?;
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
		debug_assert!(
			dt.is_finite() && dt >= 0.0,
			"Swept bounds interval is invalid. The most likely cause is passing a negative or non-finite frame interval."
		);
		let current = self.bounds();
		if !self.outruns_its_shape(dt) {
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
	use super::*;
	use crate::simulation::physics::Shapes;

	/// Returns the contacts between two bodies over a step of `dt` seconds.
	fn touches(a: (&PhysicsBody, usize), b: (&PhysicsBody, usize), dt: f32) -> Vec<Contact> {
		let mut contacts = Vec::new();
		intersect(a, b, dt, &mut contacts, &mut ContactScratch::default());
		contacts
	}

	/// Returns the contact between two bodies that touch at one place, or none when they are apart.
	fn touch(a: (&PhysicsBody, usize), b: (&PhysicsBody, usize), dt: f32) -> Option<Contact> {
		let mut contacts = touches(a, b, dt);
		assert!(contacts.len() <= 1, "the bodies touch at {} places", contacts.len());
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
			rotates: false,
			gravity: true,
			handle: crate::core::standalone::factory::<()>().create(()),
			rest: Rest::default(),
			driven: None,
		}
	}

	#[test]
	fn swept_bounds_reach_where_a_fast_body_ends_the_step() {
		let mut body = body();
		body.position = Point::new(-5.0, -5.0, -5.0);
		body.linear_velocity = Vector::new(10.0, 10.0, 10.0);

		let swept = body.swept_bounds(1.0);

		// The body has a radius of one and ends the step centered five units past the origin.
		assert!(swept.min().x() <= -6.0 && swept.max().x() >= 6.0);
		assert!(swept.min().y() <= -6.0 && swept.max().y() >= 6.0);
		assert!(swept.min().z() <= -6.0 && swept.max().z() >= 6.0);

		// A sphere with a radius of one, and a box half a unit thick where it is thinnest, that move less than half of
		// that in the step are only tested where they are, so their swept bounds are their bounds.
		body.linear_velocity = Vector::new(0.3, 0.0, 0.0);
		let mut slow_box = self::body();
		slow_box.collision_shape = Shapes::cube(Vector::new(0.5, 1.0, 1.5));
		slow_box.linear_velocity = Vector::new(0.2, 0.0, 0.0);
		for slow in [body, slow_box] {
			let swept = slow.swept_bounds(1.0);
			assert_eq!((swept.min(), swept.max()), (slow.bounds().min(), slow.bounds().max()));
		}
	}

	#[test]
	fn slow_spheres_touch_only_where_they_are_now() {
		let mut first = body();
		first.linear_velocity = Vector::new(0.3, 0.0, 0.0);
		let mut apart = body();
		apart.position = Point::new(2.2, 0.0, 0.0);
		let mut overlapping = body();
		overlapping.position = Point::new(1.5, 0.0, 0.0);

		// The first sphere reaches the second during the step, but it is tested where it starts.
		assert!(touch((&first, 0), (&apart, 1), 1.0).is_none());
		let contact = touch((&first, 0), (&overlapping, 1), 1.0).expect("overlapping spheres are in contact");
		assert_eq!(contact.toi, 0.0);
		assert!((contact.depth - 0.5).abs() <= 1e-6);
	}

	#[test]
	fn a_fast_sphere_touches_where_its_path_meets_another() {
		let mut first = body();
		first.linear_velocity = Vector::new(4.0, 0.0, 0.0);
		let mut apart = body();
		apart.position = Point::new(4.0, 0.0, 0.0);

		// The spheres have a radius of one, so they touch after the first has moved two units.
		let contact = touch((&first, 0), (&apart, 1), 1.0).expect("the path reaches the other sphere");
		assert!((contact.toi - 0.5).abs() <= 1e-6);
		// The contact points are the facing points of the spheres where they are now.
		assert!((contact.a.point - Point::new(1.0, 0.0, 0.0)).length() <= 1e-5);
		assert!((contact.b.point - Point::new(3.0, 0.0, 0.0)).length() <= 1e-5);
	}

	#[test]
	fn swept_bounds_of_a_fast_box_hold_it_all_along_its_path_as_it_turns() {
		let fast_box = || {
			let mut body = body();
			body.collision_shape = Shapes::cube(Vector::new(0.5, 1.0, 1.5));
			body.rotates = true;
			body.position = Point::new(2.0, 0.0, 0.0);
			body.linear_velocity = Vector::new(10.0, -4.0, 0.0);
			body.angular_velocity = Vector::new(0.0, 0.0, 3.0);
			body
		};
		let swept = fast_box().swept_bounds(1.0);

		for tenth in 0..=10 {
			let mut on_the_way = fast_box();
			(on_the_way.position, on_the_way.orientation, _) = fast_box().moved(tenth as f32 * 0.1);
			let bounds = on_the_way.bounds();

			for axis in 0..3 {
				assert!(
					swept.min().to_array()[axis] <= bounds.min().to_array()[axis],
					"after {tenth} tenths"
				);
				assert!(
					swept.max().to_array()[axis] >= bounds.max().to_array()[axis],
					"after {tenth} tenths"
				);
			}
		}
	}

	/// Returns a wall that nothing moves, a tenth of a unit thick, whose side that faces down the x-axis is at
	/// `face`.
	fn thin_wall(face: f32) -> PhysicsBody {
		let mut wall = body();
		wall.body_type = BodyTypes::Static;
		wall.collision_shape = Shapes::cube(Vector::new(0.05, 4.0, 4.0));
		wall.position = Point::new(face + 0.05, 0.0, 0.0);
		wall.angular_velocity = Vector::zero();
		wall.inv_mass = 0.0;
		wall
	}

	#[test]
	fn fast_bodies_touch_a_thin_wall_where_their_paths_meet_it() {
		let mut sphere = body();
		sphere.collision_shape = Shapes::sphere(0.5);
		let mut cube = body();
		cube.collision_shape = Shapes::cube(Vector::new(0.5, 0.5, 0.5));
		let mut capsule = body();
		capsule.collision_shape = Shapes::capsule(0.5, 2.0, Point::origin());
		let mut hull = body();
		hull.collision_shape = diamond();
		// Each body reaches this far toward the wall.
		let reaches = [0.5, 0.5, 0.5, 1.0 - diamond_tip_rounding()];
		let wall = thin_wall(5.0);

		for (mut fast, reach) in [sphere, cube, capsule, hull].into_iter().zip(reaches) {
			// The step would carry the body ten units, to the far side of the wall.
			fast.linear_velocity = Vector::new(20.0, 0.0, 0.0);
			let shape = fast.collision_shape.clone();

			let contact = touch((&fast, 0), (&wall, 1), 0.5).expect("the path reaches the wall");

			assert!((contact.toi - (5.0 - reach) / 20.0).abs() <= 1e-4, "{shape:?}: {contact:?}");
			assert!(
				(contact.normal.into_vector() - Vector::new(1.0, 0.0, 0.0)).length() <= 1e-4,
				"{shape:?}: {contact:?}"
			);
			// The contact points are where the facing points of the bodies are now.
			assert!((contact.a.point.x() - reach).abs() <= 2e-3, "{shape:?}: {contact:?}");
			assert!((contact.b.point.x() - 5.0).abs() <= 2e-3, "{shape:?}: {contact:?}");
			// The bodies are a hair short of touching at most.
			assert!(contact.depth.abs() <= 2e-3, "{shape:?}: {contact:?}");

			// The same contact is seen from the wall's side.
			let backward = touch((&wall, 0), (&fast, 1), 0.5).expect("the path reaches the wall");
			assert!((backward.toi - contact.toi).abs() <= 1e-4, "{shape:?}: {backward:?}");
			assert!((backward.a.point.x() - 5.0).abs() <= 2e-3, "{shape:?}: {backward:?}");
			assert!((backward.b.point.x() - reach).abs() <= 2e-3, "{shape:?}: {backward:?}");
		}
	}

	#[test]
	fn fast_bodies_that_do_not_reach_each_other_in_the_step_do_not_touch() {
		let fast_box = |velocity: Vector| {
			let mut cube = body();
			cube.collision_shape = Shapes::cube(Vector::new(0.5, 0.5, 0.5));
			cube.linear_velocity = velocity;
			cube
		};
		let wall = thin_wall(5.0);

		// The wall is 4.5 units from the box: further than the box gets, behind it, and beside its path.
		assert!(touches((&fast_box(Vector::new(20.0, 0.0, 0.0)), 0), (&wall, 1), 0.2).is_empty());
		assert!(touches((&fast_box(Vector::new(-20.0, 0.0, 0.0)), 0), (&wall, 1), 0.5).is_empty());
		assert!(touches((&fast_box(Vector::new(0.0, 20.0, 0.0)), 0), (&wall, 1), 0.5).is_empty());
		// A box that passes the edge of the wall, which reaches four units up, misses it.
		let mut above = fast_box(Vector::new(20.0, 0.0, 0.0));
		above.position = Point::new(0.0, 4.6, 0.0);
		assert!(touches((&above, 0), (&wall, 1), 0.5).is_empty());
	}

	#[test]
	fn a_fast_box_that_contacts_turn_meets_a_wall_at_the_corners_of_its_side() {
		let mut cube = body();
		cube.collision_shape = Shapes::cube(Vector::new(0.5, 0.5, 0.5));
		cube.rotates = true;
		cube.angular_velocity = Vector::zero();
		cube.linear_velocity = Vector::new(20.0, 0.0, 0.0);

		let contacts = touches((&cube, 0), (&thin_wall(5.0), 1), 0.5);

		// Held at one point of its side, the box would turn about it as it is stopped.
		assert_eq!(contacts.len(), 4);
		let mut corners: Vec<_> = contacts.iter().map(|contact| contact.corner).collect();
		corners.sort_unstable();
		assert_eq!(corners, [0, 1, 2, 3]);
		for contact in &contacts {
			assert!((contact.toi - 0.225).abs() <= 1e-4, "{contact:?}");
			let on_box = contact.a.point.to_array();
			assert!((on_box[0] - 0.5).abs() <= 2e-3, "{contact:?}");
			assert!(
				(on_box[1].abs() - 0.5).abs() <= 1e-3 && (on_box[2].abs() - 0.5).abs() <= 1e-3,
				"{contact:?}"
			);
		}
	}

	#[test]
	fn a_fast_spinning_bar_meets_a_wall_when_its_end_swings_into_it() {
		// A bar along the x-axis that spins about the z-axis, so that its end at x = 1 swings up.
		let mut bar = body();
		bar.collision_shape = Shapes::cube(Vector::new(1.0, 0.05, 0.05));
		bar.rotates = true;
		bar.angular_velocity = Vector::new(0.0, 0.0, 20.0);
		// A wall whose underside is half a unit above the bar's middle.
		let mut wall = thin_wall(0.0);
		wall.collision_shape = Shapes::cube(Vector::new(4.0, 0.5, 4.0));
		wall.position = Point::new(0.0, 1.0, 0.0);

		let contacts = touches((&bar, 0), (&wall, 1), 0.1);

		// The upper corner of the bar's end is 1 along the bar and 0.05 across it, so once the bar has turned by an
		// angle it is at a height of sin(angle) + 0.05 cos(angle), which is 0.5 at an angle of 0.47292.
		let meets = 0.47292 / 20.0;
		assert!(!contacts.is_empty());
		for contact in &contacts {
			assert!(contact.toi <= meets + 1e-5 && contact.toi >= meets - 2e-4, "{contact:?}");
			assert!(
				(contact.normal.into_vector() - Vector::new(0.0, 1.0, 0.0)).length() <= 1e-3,
				"{contact:?}"
			);
			// The point on the bar is on the upper edge of its end, where that edge is now.
			let on_bar = contact.a.point.to_array();
			assert!(
				(on_bar[0] - 1.0).abs() <= 2e-3 && (on_bar[1] - 0.05).abs() <= 2e-3,
				"{contact:?}"
			);
			assert!(on_bar[2].abs() <= 0.05 + 1e-3, "{contact:?}");
		}

		// A bar that spins a hundredth as fast moves less than it is thick in the step, so it is tested where it is.
		bar.angular_velocity = Vector::new(0.0, 0.0, 0.2);
		assert!(!bar.outruns_its_shape(0.1));
		assert!(touches((&bar, 0), (&wall, 1), 0.1).is_empty());
	}

	#[test]
	fn a_capsule_stands_upright_on_its_body_whatever_the_orientation() {
		let mut character = body();
		// A character 1.8 tall whose origin is at its feet.
		character.collision_shape = Shapes::capsule(0.3, 1.8, Point::new(0.0, 0.9, 0.0));
		character.position = Point::new(2.0, 1.0, 0.0);
		// Lying on its side, as an animation might leave a character's transform.
		let quarter_turn = Vector::<math::WorldSpace>::new(0.0, 0.0, std::f32::consts::FRAC_PI_2);
		character.orientation = Orientation::try_from_rotation_vector(quarter_turn).unwrap();

		assert!((character.bounds().min() - Point::new(1.7, 1.0, -0.3)).length() <= 1e-5);
		assert!((character.bounds().max() - Point::new(2.3, 2.8, 0.3)).length() <= 1e-5);

		// A box whose top is 0.05 above the capsule's feet touches it from below, under its lower cap.
		let mut floor = body();
		floor.collision_shape = Shapes::cube(Vector::new(4.0, 0.5, 4.0));
		floor.position = Point::new(0.0, 0.55, 0.0);
		let contact = touch((&character, 0), (&floor, 1), 1.0 / 60.0).expect("the capsule stands in the box");
		assert!((contact.a.point - Point::new(2.0, 1.0, 0.0)).length() <= 1e-5);
		assert!((contact.b.point - Point::new(2.0, 1.05, 0.0)).length() <= 1e-5);
		assert!((contact.depth - 0.05).abs() <= 1e-5);
	}

	#[test]
	fn contacts_between_two_shapes_are_the_same_for_both_body_orders() {
		let mut capsule = body();
		capsule.collision_shape = Shapes::capsule(0.3, 1.8, Point::new(0.0, 0.9, 0.0));
		let mut sphere = body();
		sphere.position = Point::new(1.0, 1.0, 0.0);
		let mut cube = body();
		cube.collision_shape = Shapes::cube(Vector::new(0.5, 0.5, 0.5));
		cube.position = Point::new(-0.7, 1.0, 0.0);

		for other in [&sphere, &cube] {
			let forward = touch((&capsule, 0), (other, 1), 1.0 / 60.0).expect("the shapes overlap");
			let backward = touch((other, 0), (&capsule, 1), 1.0 / 60.0).expect("the shapes overlap");

			assert_eq!(forward.normal, -backward.normal);
			assert_eq!(forward.depth, backward.depth);
			assert_eq!((forward.a.point, forward.b.point), (backward.b.point, backward.a.point));
			// The capsule reaches 0.3 to each side. The sphere reaches back to 0 and the cube forward to -0.2.
			assert!(forward.depth > 0.0 && forward.depth <= 0.3 + 1e-6);
		}
	}

	#[test]
	fn a_spinning_body_with_unequal_moments_keeps_its_angular_momentum() {
		let mut body = body();
		// A box of 1 by 2 by 3 units has unit-mass moments of 13/12, 10/12, and 5/12.
		body.collision_shape = Shapes::cube(Vector::new(0.5, 1.0, 1.5));
		body.angular_velocity = Vector::new(1.0, 1.0, 0.0);

		body.update(MediaTime::from_seconds_f32(0.01));

		// With no torque, the spin about the third axis changes at (13/12 - 10/12) / (5/12) = 0.6 per second.
		assert!((body.angular_velocity.z() - 0.006).abs() <= 1e-5);
	}

	/// Returns a hull with a corner one unit from its middle along each axis, both ways.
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
		Shapes::convex_hull(crate::simulation::physics::build_convex_hull(&tips).expect("the tips enclose a volume"))
	}

	/// Returns how far the corners and edges of [`diamond`] are rounded when it collides.
	fn diamond_margin() -> f32 {
		let Shapes::ConvexHull(hull) = diamond() else {
			unreachable!("the diamond is a hull");
		};
		hull.margin()
	}

	/// Returns how far short of where its corner is a tip of [`diamond`] ends once it is rounded. The four sides at
	/// a tip each move in by the margin, which moves where they meet in by the square root of three times as much,
	/// and the rounding reaches the margin back out from there.
	fn diamond_tip_rounding() -> f32 {
		diamond_margin() * (3f32.sqrt() - 1.0)
	}

	#[test]
	fn a_hull_touches_a_sphere_a_box_and_a_capsule_with_its_tip() {
		let mut hull = body();
		hull.collision_shape = diamond();
		// The hull's tip at x = 1 is rounded, so it ends a little short of there. Each shape's near side is 0.25
		// inside x = 1, and lower than the tip, so the tip touches a flat or upright part of each.
		let tip = 1.0 - diamond_tip_rounding();
		let mut sphere = body();
		sphere.position = Point::new(1.75, 0.0, 0.0);
		let mut cube = body();
		cube.collision_shape = Shapes::cube(Vector::new(0.5, 0.5, 0.5));
		cube.position = Point::new(1.25, -0.25, 0.25);
		let mut capsule = body();
		capsule.collision_shape = Shapes::capsule(0.3, 1.8, Point::new(0.0, 0.9, 0.0));
		capsule.position = Point::new(1.05, -1.0, 0.0);

		for (other, on_other) in [
			(&sphere, Point::new(0.75, 0.0, 0.0)),
			(&cube, Point::new(0.75, 0.0, 0.0)),
			(&capsule, Point::new(0.75, 0.0, 0.0)),
		] {
			let contact = touch((&hull, 0), (other, 1), 1.0 / 60.0).expect("the tip is inside the shape");

			assert!(
				(contact.normal.into_vector() - Vector::new(1.0, 0.0, 0.0)).length() <= 1e-5,
				"{contact:?}"
			);
			assert!((contact.depth - (tip - 0.75)).abs() <= 1e-5, "{contact:?}");
			assert!((contact.a.point - Point::new(tip, 0.0, 0.0)).length() <= 1e-5, "{contact:?}");
			assert!((contact.b.point - on_other).length() <= 1e-5, "{contact:?}");
			assert_eq!(contact.toi, 0.0);

			// The other way around, the same contact is seen from the other side.
			let backward = touch((other, 0), (&hull, 1), 1.0 / 60.0).expect("the tip is inside the shape");
			assert!((backward.normal.into_vector() + contact.normal.into_vector()).length() <= 1e-5);
			assert!((backward.depth - contact.depth).abs() <= 1e-5);
			assert!((backward.a.point - contact.b.point).length() <= 1e-5);
			assert!((backward.b.point - contact.a.point).length() <= 1e-5);
		}

		// Moved 0.3 further off, none of them reaches the tip.
		for other in [&mut sphere, &mut cube, &mut capsule] {
			other.position += Vector::new(0.3, 0.0, 0.0);
			assert!(touch((&hull, 0), (other, 1), 1.0 / 60.0).is_none());
			assert!(touch((other, 0), (&hull, 1), 1.0 / 60.0).is_none());
		}
	}

	#[test]
	fn hulls_touch_along_their_shallowest_overlap() {
		let mut first = body();
		first.collision_shape = diamond();
		let mut second = body();
		second.collision_shape = diamond();
		second.position = Point::new(1.5, 0.0, 0.0);

		let contact = touch((&first, 0), (&second, 1), 1.0 / 60.0).expect("the tips overlap");

		// The tips are 0.5 into each other, but each has slanted sides that are nearer: sliding apart along one takes
		// 0.5 over the square root of three. Four sides are as near, and the contact is on one of them.
		let slant = 1.0 / 3f32.sqrt();
		assert!((contact.depth - 0.5 * slant).abs() <= 1e-5, "{contact:?}");
		let normal = contact.normal.into_vector().to_array();
		assert!(
			(normal[0] - slant).abs() <= 1e-5 && (normal[1].abs() - slant).abs() <= 1e-5,
			"{contact:?}"
		);
		assert!((contact.a.point - contact.b.point - contact.normal.into_vector() * contact.depth).length() <= 1e-5);

		second.position = Point::new(2.1, 0.0, 0.0);
		assert!(touch((&first, 0), (&second, 1), 1.0 / 60.0).is_none());
	}

	#[test]
	fn a_hull_collides_as_it_was_built_whatever_the_orientation() {
		let mut hull = body();
		hull.collision_shape = diamond();
		hull.position = Point::new(2.0, 1.0, 0.0);
		let mut floor = body();
		floor.collision_shape = Shapes::cube(Vector::new(4.0, 0.5, 4.0));
		floor.position = Point::new(0.0, -0.4, 0.0);
		let upright = touch((&hull, 0), (&floor, 1), 1.0 / 60.0).expect("the hull's lower tip is in the floor");

		// Turned an eighth of a turn about z, which would lift the tip out of the floor if the hull followed.
		let eighth_turn = Vector::<math::WorldSpace>::new(0.0, 0.0, std::f32::consts::FRAC_PI_4);
		hull.orientation = Orientation::try_from_rotation_vector(eighth_turn).unwrap();
		let turned = touch((&hull, 0), (&floor, 1), 1.0 / 60.0).expect("the hull's lower tip is in the floor");

		// The tip is rounded, so it is a little less deep in the floor than the hull's corner is.
		assert!((upright.depth - (0.1 - diamond_tip_rounding())).abs() <= 1e-5);
		assert_eq!(
			(turned.depth, turned.a.point, turned.b.point),
			(upright.depth, upright.a.point, upright.b.point)
		);
		assert_eq!(hull.bounds().min(), Point::new(1.0, 0.0, -1.0));
		assert_eq!(hull.bounds().max(), Point::new(3.0, 2.0, 1.0));
		assert_eq!(hull.swept_bounds(1.0).min(), hull.bounds().min());
	}
	/// Returns a turn of `angle` radians about the z-axis.
	/// Returns a static body shaped like a step: a slab whose top is at y = 1 from x = -1 to 1, and a block whose
	/// top is at y = 2 from x = 1 to 3. One hull around both would slope from the slab's far edge up to the block.
	fn step_set() -> PhysicsBody {
		use crate::simulation::physics::{build_hull_set, convex_hull::box_hull};
		let mut step = body();
		step.body_type = BodyTypes::Static;
		step.inv_mass = 0.0;
		step.collision_shape = Shapes::hull_set(
			build_hull_set([box_hull([1.0, 0.5, 1.0], [0.0, 0.5, 0.0]), box_hull([1.0, 1.0, 1.0], [2.0, 1.0, 0.0])])
				.expect("two pieces make a set"),
		);
		step
	}

	/// Returns a sphere of radius 0.5 at `position`.
	fn ball_at(position: [f32; 3]) -> PhysicsBody {
		let mut ball = body();
		ball.collision_shape = Shapes::sphere(0.5);
		ball.position = Point::from_array(position);
		ball.angular_velocity = Vector::zero();
		ball
	}

	#[test]
	fn a_hull_set_collides_as_its_pieces_and_not_as_one_hull_around_them() {
		let step = step_set();

		// Over the slab, short of the block: one hull around both would reach y = 1.5 here.
		assert!(touch((&ball_at([0.0, 1.9, 0.0]), 0), (&step, 1), 0.0).is_none());
		assert!(!bodies_overlap(&ball_at([0.0, 1.9, 0.0]), &step));

		let resting = touch((&ball_at([0.0, 1.4, 0.0]), 0), (&step, 1), 0.0).expect("the ball is in the slab's top");
		assert!((resting.depth - 0.1).abs() < 1e-3, "depth {}", resting.depth);
		// The normal points from the ball to the step.
		assert!(resting.normal.y() < -0.999);
		assert!(bodies_overlap(&ball_at([0.0, 1.4, 0.0]), &step));
	}

	#[test]
	fn a_body_in_the_corner_of_a_hull_set_touches_both_pieces() {
		let step = step_set();

		// The same contacts whichever body comes first, apart from which way the normals point.
		for flipped in [false, true] {
			let ball = ball_at([0.55, 1.45, 0.0]);
			let contacts = if flipped {
				touches((&step, 1), (&ball, 0), 0.0)
			} else {
				touches((&ball, 0), (&step, 1), 0.0)
			};

			assert_eq!(contacts.len(), 2);
			assert_eq!([contacts[0].corner, contacts[1].corner], [0, 1]);
			let toward_step = if flipped { -1.0 } else { 1.0 };
			assert!(contacts.iter().any(|contact| contact.normal.y() * toward_step < -0.999), "the slab holds it up");
			assert!(contacts.iter().any(|contact| contact.normal.x() * toward_step > 0.999), "the block holds it back");
			for contact in &contacts {
				assert!((contact.depth - 0.05).abs() < 1e-3, "depth {}", contact.depth);
			}
		}
	}

	#[test]
	fn a_body_across_many_pieces_keeps_four_contacts_spread_over_them() {
		use crate::simulation::physics::{build_hull_set, convex_hull::box_hull};
		// Three tiles side by side along x, tops at y = 0.
		let mut tiles = body();
		tiles.body_type = BodyTypes::Static;
		tiles.inv_mass = 0.0;
		tiles.collision_shape = Shapes::hull_set(
			build_hull_set([-2.0, 0.0, 2.0].map(|x| box_hull([1.0, 0.5, 1.0], [x, -0.5, 0.0]))).expect("tiles make a set"),
		);
		// A plank that rotates lies across all three, so each tile holds it at a patch of its own.
		let mut plank = body();
		plank.rotates = true;
		plank.angular_velocity = Vector::zero();
		plank.collision_shape = Shapes::cube(Vector::new(2.9, 0.5, 0.9));
		plank.position = Point::new(0.0, 0.45, 0.0);

		let contacts = touches((&plank, 0), (&tiles, 1), 0.0);

		assert_eq!(contacts.len(), 4);
		let mut corners: Vec<u8> = contacts.iter().map(|contact| contact.corner).collect();
		corners.sort_unstable();
		assert_eq!(corners, [0, 1, 2, 3]);
		// The kept contacts reach the outer tiles: they don't all sit on one.
		let reach = |pick: fn(f32, f32) -> f32, start: f32| contacts.iter().map(|contact| contact.a.point.x()).fold(start, pick);
		assert!(reach(f32::min, f32::INFINITY) < -1.5 && reach(f32::max, f32::NEG_INFINITY) > 1.5);
	}

	#[test]
	fn a_ray_meets_the_nearest_piece_of_a_hull_set() {
		let step = step_set();
		let down = |x: f32| Ray::new(Point::new(x, 10.0, 0.0), -UnitVector::y_axis());

		assert_hit(step.ray_cast(&down(0.0), f32::INFINITY, 0.0), 9.0, [0.0, 1.0, 0.0]);
		assert_hit(step.ray_cast(&down(2.0), f32::INFINITY, 0.0), 8.0, [0.0, 1.0, 0.0]);
		assert!(step.ray_cast(&down(5.0), f32::INFINITY, 0.0).is_none());
	}

	fn about_z(angle: f32) -> Orientation {
		Orientation::try_from_rotation_vector(Vector::<math::WorldSpace>::new(0.0, 0.0, angle)).unwrap()
	}

	/// Returns a static floor whose top is at height zero.
	fn floor() -> PhysicsBody {
		let mut floor = body();
		floor.body_type = BodyTypes::Static;
		floor.inv_mass = 0.0;
		floor.collision_shape = Shapes::cube(Vector::new(4.0, 0.5, 4.0));
		floor.position = Point::new(0.0, -0.5, 0.0);
		floor
	}

	#[test]
	fn only_a_body_that_rotates_is_turned_by_contacts() {
		let mut sphere = body();
		assert_eq!(sphere.inverse_moments(), [0.0; 3]);
		sphere.rotates = true;
		assert_eq!(sphere.inverse_moments(), [2.5; 3]);

		// A box of 1 by 2 by 3 units and half a unit of mass has moments of 13/24, 10/24, and 5/24.
		let mut cube = body();
		cube.collision_shape = Shapes::cube(Vector::new(0.5, 1.0, 1.5));
		cube.inv_mass = 2.0;
		assert_eq!(cube.inverse_moments(), [0.0; 3]);
		cube.rotates = true;
		let moments = cube.inverse_moments();
		assert!(
			(moments[0] - 24.0 / 13.0).abs() <= 1e-5 && (moments[1] - 2.4).abs() <= 1e-5 && (moments[2] - 4.8).abs() <= 1e-5
		);
	}

	#[test]
	fn the_bounds_of_a_body_that_rotates_follow_its_orientation() {
		let mut cube = body();
		cube.collision_shape = Shapes::cube(Vector::new(1.0, 0.5, 0.25));
		cube.position = Point::new(3.0, 0.0, 0.0);
		cube.orientation = about_z(std::f32::consts::FRAC_PI_2);

		// As it was made, whatever its orientation.
		assert!((cube.bounds().max() - Point::new(4.0, 0.5, 0.25)).length() <= 1e-6);

		// Turned a quarter turn, its long side stands up.
		cube.rotates = true;
		assert!((cube.bounds().min() - Point::new(2.5, -1.0, -0.25)).length() <= 1e-5);
		assert!((cube.bounds().max() - Point::new(3.5, 1.0, 0.25)).length() <= 1e-5);

		// A capsule that lies down reaches along x, around its middle, which turned with it.
		let mut capsule = body();
		capsule.collision_shape = Shapes::capsule(0.3, 1.8, Point::new(0.0, 0.9, 0.0));
		capsule.orientation = about_z(-std::f32::consts::FRAC_PI_2);
		capsule.rotates = true;
		assert!((capsule.bounds().min() - Point::new(0.0, -0.3, -0.3)).length() <= 1e-5);
		assert!((capsule.bounds().max() - Point::new(1.8, 0.3, 0.3)).length() <= 1e-5);
	}

	#[test]
	fn a_box_that_rotates_touches_with_the_edge_that_it_turned_up() {
		// A cube turned an eighth of a turn about z has an edge on top, the square root of two above its middle.
		let mut cube = body();
		cube.collision_shape = Shapes::cube(Vector::new(1.0, 1.0, 1.0));
		cube.orientation = about_z(std::f32::consts::FRAC_PI_4);
		let mut sphere = body();
		sphere.collision_shape = Shapes::sphere(0.5);
		sphere.position = Point::new(0.0, std::f32::consts::SQRT_2 + 0.4, 0.25);

		// As it was made, its flat top is 0.4 below the sphere.
		assert!(touch((&cube, 0), (&sphere, 1), 1.0 / 60.0).is_none());

		cube.rotates = true;
		let contact = touch((&cube, 0), (&sphere, 1), 1.0 / 60.0).expect("the edge is inside the sphere");
		assert!(
			(contact.normal.into_vector() - Vector::new(0.0, 1.0, 0.0)).length() <= 1e-5,
			"{contact:?}"
		);
		assert!((contact.depth - 0.1).abs() <= 1e-5, "{contact:?}");
		assert!(
			(contact.a.point - Point::new(0.0, std::f32::consts::SQRT_2, 0.25)).length() <= 1e-5,
			"{contact:?}"
		);

		let backward = touch((&sphere, 0), (&cube, 1), 1.0 / 60.0).expect("the edge is inside the sphere");
		assert!((backward.normal.into_vector() + contact.normal.into_vector()).length() <= 1e-5);
		assert!((backward.depth - contact.depth).abs() <= 1e-5);
	}

	#[test]
	fn a_body_that_rotates_lies_on_the_floor_held_at_the_ends_of_what_touches_it() {
		let margin = diamond_margin();
		let shaped = |shape: Shapes, turn: f32, position: [f32; 3]| {
			let mut body = body();
			(body.collision_shape, body.orientation, body.position) = (shape, about_z(turn), Point::from_array(position));
			body.rotates = true;
			body
		};
		let cube = || Shapes::cube(Vector::new(0.5, 0.5, 0.5));
		let cube_hull = crate::simulation::physics::convex_hull::box_hull([0.5; 3], [0.0; 3]);
		let cube_margin = cube_hull.margin();
		let (quarter_turn, eighth_turn) = (std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_4);
		let lowest_edge = std::f32::consts::FRAC_1_SQRT_2;
		// Where the rounded edge of the diamond, two of whose tips are level and lowest when it is turned an eighth of
		// a turn, ends: where the rounding of those tips begins.
		let edge_end = (1.0 - margin * 3f32.sqrt()) * lowest_edge;
		// Each body, how deep it is in the floor, and where on the floor it is held. A box lying on a side is held at
		// its corners and one standing on an edge at the ends of the edge, and so is a capsule lying down and a hull
		// standing on an edge. The two sides that meet at a hull's edge each move in by the margin, which moves the
		// edge in by the square root of one and a half times as much, and the rounding reaches the margin back out
		// from there. A hull lying on a side is held where its rounded edges begin, as deep as its side is.
		let cases = [
			(
				"box on a side",
				shaped(cube(), 0.0, [1.0, 0.495, -2.0]),
				0.005,
				vec![[0.5, -2.5], [1.5, -2.5], [1.5, -1.5], [0.5, -1.5]],
			),
			(
				"box on an edge",
				shaped(cube(), eighth_turn, [0.0, lowest_edge - 0.01, 0.0]),
				0.01,
				vec![[0.0, -0.5], [0.0, 0.5]],
			),
			(
				"capsule",
				shaped(Shapes::capsule(0.3, 1.8, Point::origin()), quarter_turn, [0.0, 0.29, 1.0]),
				0.01,
				vec![[-0.6, 1.0], [0.6, 1.0]],
			),
			(
				"hull on an edge",
				shaped(diamond(), eighth_turn, [0.0, lowest_edge - 0.01, 0.0]),
				0.01 - margin * (1.5f32.sqrt() - 1.0),
				vec![[-edge_end, 0.0], [edge_end, 0.0]],
			),
			(
				"hull on a side",
				shaped(Shapes::convex_hull(cube_hull), 0.0, [0.0, 0.49, 0.0]),
				0.01,
				[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
					.map(|corner| corner.map(|side| side * (0.5 - cube_margin)))
					.to_vec(),
			),
		];

		for (case, lying, depth, held) in cases {
			let contacts = touches((&lying, 0), (&floor(), 1), 1.0 / 60.0);

			assert_eq!(contacts.len(), held.len(), "{case}: {contacts:?}");
			for [x, z] in held {
				assert!(
					contacts
						.iter()
						.any(|contact| (contact.b.point - Point::new(x, 0.0, z)).length() <= 1e-4
							&& (contact.depth - depth).abs() <= 1e-4
							&& (contact.normal.into_vector() - Vector::new(0.0, -1.0, 0.0)).length() <= 1e-5),
					"{case}: no contact is at ({x}, {z}): {contacts:?}"
				);
			}
			// Each contact of a pair has a number of its own.
			let mut numbers: Vec<u8> = contacts.iter().map(|contact| contact.corner).collect();
			numbers.sort_unstable();
			numbers.dedup();
			assert_eq!(numbers.len(), contacts.len(), "{case}");
			// Its bounds hold it however it is turned.
			assert!(lying.bounds().min().y() <= -depth + 1e-5, "{case}");
		}

		// A box that does not rotate cannot rock, so one contact holds it, and a capsule on such a body stands up,
		// with its lower cap deep in the floor.
		let mut cube = shaped(cube(), 0.0, [1.0, 0.495, -2.0]);
		cube.rotates = false;
		assert_eq!(touches((&cube, 0), (&floor(), 1), 1.0 / 60.0).len(), 1);
		let mut capsule = shaped(Shapes::capsule(0.3, 1.8, Point::origin()), quarter_turn, [0.0, 0.29, 1.0]);
		capsule.rotates = false;
		let contact = touch((&capsule, 0), (&floor(), 1), 1.0 / 60.0).expect("the capsule stands in the floor");
		assert!((contact.depth - 0.61).abs() <= 1e-5, "{contact:?}");
	}

	/// Asserts that `hit` is at `distance` with `normal`.
	fn assert_hit(hit: Option<(f32, UnitVector)>, distance: f32, normal: [f32; 3]) {
		let (found, found_normal) = hit.expect("the ray meets the body");
		assert!((found - distance).abs() <= 1e-4, "{found} instead of {distance}");
		let normal = Vector::new(normal[0], normal[1], normal[2])
			.normalized()
			.expect("a normal has a direction");
		assert!(
			(found_normal.into_vector() - normal.into_vector()).length() <= 1e-4,
			"{found_normal:?} instead of {normal:?}"
		);
	}

	#[test]
	fn a_ray_meets_a_body_where_its_shape_is_placed_and_turned() {
		let down = |x: f32, z: f32| Ray::new(Point::new(x, 10.0, z), -UnitVector::y_axis());

		// A cube turned an eighth of a turn about z, 2 up, has a slanted side where x + y is the square root of two
		// above its middle.
		let mut cube = body();
		cube.collision_shape = Shapes::cube(Vector::new(1.0, 1.0, 1.0));
		cube.position = Point::new(0.0, 2.0, 0.0);
		cube.orientation = about_z(std::f32::consts::FRAC_PI_4);
		cube.rotates = true;
		let side = 2.0 + std::f32::consts::SQRT_2 - 0.3;
		assert_hit(
			cube.ray_cast(&down(0.3, 0.0), f32::INFINITY, 0.0),
			10.0 - side,
			[1.0, 1.0, 0.0],
		);
		// A body that does not rotate keeps its cube along the axes.
		cube.rotates = false;
		assert_hit(cube.ray_cast(&down(0.3, 0.0), f32::INFINITY, 0.0), 7.0, [0.0, 1.0, 0.0]);

		// A character's capsule stands on its feet whatever the orientation of its body.
		let mut character = body();
		character.collision_shape = Shapes::capsule(0.3, 1.8, Point::new(0.0, 0.9, 0.0));
		character.position = Point::new(0.0, 1.0, 0.0);
		character.orientation = about_z(std::f32::consts::FRAC_PI_2);
		let from_the_side = Ray::new(Point::new(5.0, 2.0, 0.0), -UnitVector::x_axis());
		assert_hit(character.ray_cast(&from_the_side, f32::INFINITY, 0.0), 4.7, [1.0, 0.0, 0.0]);
		assert_hit(character.ray_cast(&down(0.0, 0.0), f32::INFINITY, 0.0), 7.2, [0.0, 1.0, 0.0]);

		// A hull's flat sides are where the hull's are, and its tips are rounded short of its corners.
		let mut hull = body();
		hull.collision_shape = diamond();
		assert_hit(hull.ray_cast(&down(0.2, 0.2), f32::INFINITY, 0.0), 9.4, [1.0, 1.0, 1.0]);
		assert_hit(
			hull.ray_cast(&down(0.0, 0.0), f32::INFINITY, 0.0),
			9.0 + diamond_tip_rounding(),
			[0.0, 1.0, 0.0],
		);
	}

	#[test]
	fn a_cone_overlaps_shapes_within_its_angle_and_range_and_rotates_with_its_body() {
		let mut cone = body();
		cone.body_type = BodyTypes::Sensor;
		cone.rotates = true;
		// 45-degree half-angle cone extending 10 m along +Z from y = 1.6.
		cone.collision_shape = Shapes::cone(10.0, 10.0, Point::new(0.0, 1.6, 0.0));

		let mut target = body();
		target.body_type = BodyTypes::Kinematic;
		target.rotates = false;
		target.collision_shape = Shapes::capsule(0.3, 1.8, Point::new(0.0, 0.9, 0.0));

		// Directly ahead within range.
		target.position = Point::new(0.0, 0.0, 5.0);
		assert!(bodies_overlap(&cone, &target));

		// Inside 45-degree cone near the edge (at z = 6, radius is 6).
		target.position = Point::new(5.5, 0.0, 6.0);
		assert!(bodies_overlap(&cone, &target));

		// Outside 45-degree angle (at z = 3, radius is 3; capsule radius is 0.3).
		target.position = Point::new(4.0, 0.0, 3.0);
		assert!(!bodies_overlap(&cone, &target));

		// Past the cone's base (height = 10, capsule radius = 0.3).
		target.position = Point::new(0.0, 0.0, 11.0);
		assert!(!bodies_overlap(&cone, &target));

		// Behind the apex.
		target.position = Point::new(0.0, 0.0, -2.0);
		assert!(!bodies_overlap(&cone, &target));

		// Rotate cone +90 degrees around Y so +Z points along +X.
		cone.orientation = Orientation::try_from_axis_angle(
			UnitVector::<math::WorldSpace>::y_axis(),
			math::Radians::new(std::f32::consts::FRAC_PI_2),
		)
		.expect("valid axis-angle");
		target.position = Point::new(5.0, 0.0, 0.0);
		assert!(bodies_overlap(&cone, &target));
		target.position = Point::new(0.0, 0.0, 5.0);
		assert!(!bodies_overlap(&cone, &target));
	}
}
