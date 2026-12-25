//! Debug drawing of what a physics step simulated, for the `physics.debug` runtime settings.

/// Configuration prefix registered by [`crate::simulation::physics::Physics::with_configuration`].
pub(crate) const PHYSICS_DEBUG_CONFIGURATION: &str = "physics.debug";

/// Runtime toggles selecting which physics simulation elements emit debug wireframes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PhysicsDebugSettings {
	/// Master toggle (`physics.debug`): enables colliders, contacts, constraints, and ray queries together.
	pub(crate) all: bool,
	/// Draw body collider wireframes (`physics.debug.colliders`).
	pub(crate) colliders: bool,
	/// Draw active contact points and normals (`physics.debug.contacts`).
	pub(crate) contacts: bool,
	/// Draw constraint anchors and axes (`physics.debug.joints`).
	pub(crate) joints: bool,
	/// Draw answered ray queries and swept-ball casts (`physics.debug.rays`).
	pub(crate) rays: bool,
}

impl PhysicsDebugSettings {
	/// Declarative runtime settings exposed under [`PHYSICS_DEBUG_CONFIGURATION`].
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		Setting {
			name: "",
			accepts: Accepts::Bool,
			apply: |mut s, v| {
				s.all = v.bool();
				Ok(s)
			},
			value: |s| Read::Bool(s.all),
		},
		Setting {
			name: ".colliders",
			accepts: Accepts::Bool,
			apply: |mut s, v| {
				s.colliders = v.bool();
				Ok(s)
			},
			value: |s| Read::Bool(s.colliders),
		},
		Setting {
			name: ".contacts",
			accepts: Accepts::Bool,
			apply: |mut s, v| {
				s.contacts = v.bool();
				Ok(s)
			},
			value: |s| Read::Bool(s.contacts),
		},
		Setting {
			name: ".joints",
			accepts: Accepts::Bool,
			apply: |mut s, v| {
				s.joints = v.bool();
				Ok(s)
			},
			value: |s| Read::Bool(s.joints),
		},
		Setting {
			name: ".rays",
			accepts: Accepts::Bool,
			apply: |mut s, v| {
				s.rays = v.bool();
				Ok(s)
			},
			value: |s| Read::Bool(s.rays),
		},
	];

	/// Reads initial flags from the `physics` parameter subtree.
	pub(crate) fn from_parameters(parameters: &impl Parameters) -> Self {
		let flag = |name| parameters.get_parameter(name).is_some_and(|p| p.as_bool_simple());
		Self {
			all: flag("debug"),
			colliders: flag("debug.colliders"),
			contacts: flag("debug.contacts"),
			joints: flag("debug.joints"),
			rays: flag("debug.rays"),
		}
	}

	pub(crate) const fn show_colliders(self) -> bool {
		self.all || self.colliders
	}

	pub(crate) const fn show_contacts(self) -> bool {
		self.all || self.contacts
	}

	pub(crate) const fn show_joints(self) -> bool {
		self.all || self.joints
	}

	pub(crate) const fn show_rays(self) -> bool {
		self.all || self.rays
	}

	pub(crate) const fn any(self) -> bool {
		self.all || self.colliders || self.contacts || self.joints || self.rays
	}
}

/// The `Drawing` struct shows a world's colliders, contacts, constraints, and ray queries, so a wrong shape, misplaced
/// joint, or missed ray can be seen instead of guessed from how bodies move.
///
/// Call [`Self::update`] after each step, and [`Self::clear`] when debug drawing is turned off.
pub(crate) struct Drawing {
	debug: DebugDrawing,
	/// What is drawn for each body, by its slot and generation, so a body that replaces another is drawn anew.
	colliders: HashMap<StableVecHandle, DrawnCollider>,
	contacts: Vec<Handle>,
	joints: Vec<Handle>,
	rays: Vec<Handle>,
	/// Working storage for the meshes of one collider, or of every contact, constraint, or ray query.
	meshes: Vec<DebugMesh>,
	/// Working storage for [`hull_edges`].
	edges: Vec<HullEdge>,
}

/// The `DrawnCollider` struct keeps where a collider was drawn, so that it's only drawn again once it moves.
#[derive(Default)]
struct DrawnCollider {
	place: Option<(Point, Orientation)>,
	handles: Vec<Handle>,
}

impl Drawing {
	/// Creates a drawing whose debug meshes appear in `scope`.
	pub(crate) fn new(scope: &MessageScope) -> Self {
		Self {
			debug: DebugDrawing::new(scope),
			colliders: HashMap::default(),
			contacts: Vec::new(),
			joints: Vec::new(),
			rays: Vec::new(),
			meshes: Vec::new(),
			edges: Vec::new(),
		}
	}

	/// Shows `world` as its last step left it according to `settings`, removing meshes for disabled categories.
	///
	/// When `stepped` is `false` (world time paused) and no new ray queries arrived on this tick, previously drawn
	/// rays remain visible so the paused frame stays inspectable.
	pub(crate) fn update(&mut self, world: &World, settings: PhysicsDebugSettings, stepped: bool) {
		let Self {
			debug,
			colliders,
			contacts,
			joints,
			rays,
			meshes,
			edges,
		} = self;

		if settings.show_colliders() {
			let bodies = world.bodies();
			colliders.retain(|slot, collider| {
				let exists = bodies.contains_handle(*slot);
				if !exists {
					debug.show(&mut collider.handles, std::iter::empty());
				}
				exists
			});
			for (slot, body) in bodies.handled_iter() {
				// The shape of a body that doesn't rotate collides upright, whatever the body's orientation.
				let orientation = if body.turns_shape() {
					body.orientation
				} else {
					Orientation::identity()
				};
				let place = (body.position, orientation);
				let drawn = colliders.entry(slot).or_default();
				if drawn.place.replace(place) == Some(place) {
					continue;
				}
				let color = body_color(body.body_type);
				for part in body.collision_shape.parts() {
					draw_shape(part, place, color, edges, meshes);
				}
				debug.show(&mut drawn.handles, meshes.drain(..));
			}
		} else if !colliders.is_empty() {
			for (_, mut collider) in colliders.drain() {
				debug.show(&mut collider.handles, std::iter::empty());
			}
		}

		if settings.show_contacts() {
			for contact in world.contacts() {
				let point = contact.a.point;
				meshes.push(ball(point, CONTACT_RADIUS, CONTACT_COLOR));
				meshes.push(line(point, point + contact.normal * NORMAL_LENGTH, CONTACT_COLOR));
			}
			debug.show(contacts, meshes.drain(..));
		} else if !contacts.is_empty() {
			debug.show(contacts, std::iter::empty());
		}

		if settings.show_joints() {
			for (constraint, bodies) in world.joined_bodies() {
				draw_constraint(constraint, bodies, meshes);
			}
			debug.show(joints, meshes.drain(..));
		} else if !joints.is_empty() {
			debug.show(joints, std::iter::empty());
		}

		if settings.show_rays() {
			let answered = world.answered_ray_queries();
			if stepped || !answered.is_empty() {
				for &(query, hit) in answered {
					draw_ray_query(query, hit, meshes);
				}
				debug.show(rays, meshes.drain(..));
			}
		} else if !rays.is_empty() {
			debug.show(rays, std::iter::empty());
		}
	}

	/// Deletes every active physics debug mesh so turning drawing off leaves nothing behind.
	pub(crate) fn clear(&mut self) {
		for (_, mut collider) in self.colliders.drain() {
			self.debug.show(&mut collider.handles, std::iter::empty());
		}
		if !self.contacts.is_empty() {
			self.debug.show(&mut self.contacts, std::iter::empty());
		}
		if !self.joints.is_empty() {
			self.debug.show(&mut self.joints, std::iter::empty());
		}
		if !self.rays.is_empty() {
			self.debug.show(&mut self.rays, std::iter::empty());
		}
	}
}

/// Adds the meshes that show `shape`, which isn't a hull set, at `place`.
fn draw_shape(
	shape: &Shapes,
	place: (Point, Orientation),
	color: RGBA,
	edges: &mut Vec<HullEdge>,
	meshes: &mut Vec<DebugMesh>,
) {
	let (position, orientation) = place;
	// Rotating a local offset into the world frame crosses a spatial math boundary.
	let to_world = |local: Point<LocalSpace>| {
		position + orientation.rotate_vector(Vector::from_maths((local - Point::origin()).into_maths()))
	};
	match shape {
		Shapes::Sphere { radius } => meshes.push(ball(position, *radius, color)),
		Shapes::Cube { size } => meshes.push(mesh(
			DebugShape::Box {
				center: position,
				half_extents: Vector::from_maths(size.into_maths()),
				orientation,
			},
			color,
		)),
		Shapes::Capsule { radius, height, center } => {
			let reach = Vector::new(0.0, capsule_reach(*radius, *height), 0.0);
			meshes.push(mesh(
				DebugShape::Capsule {
					start: to_world(*center - reach),
					end: to_world(*center + reach),
					radius: *radius,
				},
				color,
			));
		}
		Shapes::Cone { radius, height, apex } => {
			let base = *apex + Vector::new(0.0, 0.0, *height);
			let [.., normal] = orientation.axes();
			meshes.push(mesh(
				DebugShape::Circle {
					center: to_world(base),
					radius: *radius,
					normal,
				},
				color,
			));
			for (x, y) in [(*radius, 0.0), (0.0, *radius), (-*radius, 0.0), (0.0, -*radius)] {
				meshes.push(line(to_world(*apex), to_world(base + Vector::new(x, y, 0.0)), color));
			}
		}
		Shapes::ConvexHull(hull) => {
			let vertices = hull.vertices();
			meshes.extend(
				hull_edges(hull, edges)
					.map(|corners| corners.map(|corner| to_world(vertices[corner as usize])))
					.map(|[start, end]| line(start, end, color)),
			);
		}
		// Shapes::parts gives the pieces of a set, which are hulls.
		Shapes::HullSet(_) => {}
	}
}

/// The `HullEdge` type is the lower and the higher corner of an edge of a hull's triangle, with that triangle.
type HullEdge = ([u32; 2], u32);

/// Returns the corners of the edges where two sides of `hull` meet, without the edges that split a flat side into
/// triangles. `edges` is working storage.
fn hull_edges<'a>(hull: &'a ConvexHull, edges: &'a mut Vec<HullEdge>) -> impl Iterator<Item = [u32; 2]> + 'a {
	let triangles = hull.triangles();
	edges.clear();
	for (index, &[a, b, c]) in triangles.iter().enumerate() {
		edges.extend([[a, b], [b, c], [c, a]].map(|[from, to]| ([from.min(to), from.max(to)], index as u32)));
	}
	// The surface is closed, so every edge belongs to two triangles, which sorting puts next to each other.
	edges.sort_unstable();
	let normal = move |triangle: u32| {
		let [a, b, c] = triangles[triangle as usize].map(|corner| hull.vertices()[corner as usize]);
		(b - a).cross(c - a)
	};
	edges
		.as_chunks::<2>()
		.0
		.iter()
		.filter_map(move |[(corners, first), (_, second)]| {
			let (first, second) = (normal(*first), normal(*second));
			let flat = first.dot(second) >= FLAT * (first.length_squared() * second.length_squared()).sqrt();
			(!flat).then_some(*corners)
		})
}

/// Adds the meshes that show where `constraint` holds its two `bodies`.
fn draw_constraint(constraint: &Constraint, bodies: [&PhysicsBody; 2], meshes: &mut Vec<DebugMesh>) {
	let local = constraint.anchors();
	let anchors = [bodies[0].to_world(local[0]), bodies[1].to_world(local[1])];
	meshes.extend(anchors.map(|anchor| ball(anchor, ANCHOR_RADIUS, JOINT_COLOR)));
	let axis = match constraint.kind() {
		Kind::Distance { .. } => {
			meshes.push(line(anchors[0], anchors[1], JOINT_COLOR));
			return;
		}
		Kind::Hinge { axis, .. } | Kind::ConstantVelocity { axis, .. } => Some(axis),
		// Only the limits of a ball count from its axis.
		Kind::Ball { axis, lean, twist } => (lean.is_some() || twist.is_some()).then_some(axis),
	};
	for (body, anchor) in bodies.into_iter().zip(anchors) {
		meshes.push(line(body.world_space_center_of_mass(), anchor, JOINT_COLOR));
	}
	if let Some(axis) = axis {
		// The axis is a direction of the first body.
		let half = axis * (AXIS_LENGTH * 0.5);
		meshes.push(line(
			bodies[0].to_world(local[0] - half),
			bodies[0].to_world(local[0] + half),
			JOINT_COLOR,
		));
	}
}

/// Adds the meshes that show one answered ray or swept-ball query.
fn draw_ray_query(query: RayQuery, hit: Option<RayHit>, meshes: &mut Vec<DebugMesh>) {
	let ray = query.ray();
	let origin = ray.origin();
	let max_distance = query.max_distance();
	let radius = query.radius();
	if !math::is_finite(origin)
		|| max_distance.is_nan()
		|| max_distance < 0.0
		|| !radius.is_finite()
		|| radius < 0.0
	{
		return;
	}
	match hit {
		Some(hit) => {
			let end = hit.point();
			if !math::is_finite(end) {
				return;
			}
			if radius > 0.0 {
				meshes.push(mesh(
					DebugShape::Capsule {
						start: origin,
						end,
						radius,
					},
					RAY_HIT_COLOR,
				));
			} else if origin != end {
				meshes.push(line(origin, end, RAY_HIT_COLOR));
			}
			meshes.push(ball(end, RAY_HIT_RADIUS, RAY_HIT_MARKER_COLOR));
			meshes.push(line(end, end + hit.normal() * NORMAL_LENGTH, RAY_HIT_MARKER_COLOR));
		}
		None => {
			let length = max_distance.min(INFINITE_RAY_LENGTH);
			let end = ray.point_at(length);
			if !math::is_finite(end) {
				return;
			}
			if radius > 0.0 {
				meshes.push(mesh(
					DebugShape::Capsule {
						start: origin,
						end,
						radius,
					},
					RAY_MISS_COLOR,
				));
			} else if origin != end {
				meshes.push(line(origin, end, RAY_MISS_COLOR));
			}
		}
	}
}

/// Returns a debug mesh of `shape` that shows through the scene, because colliders and joints sit inside the meshes
/// they move.
fn mesh(shape: DebugShape, color: RGBA) -> DebugMesh {
	DebugMesh::new(shape, color).depth_mode(DebugDepthMode::Ignore)
}

fn ball(center: Point, radius: f32, color: RGBA) -> DebugMesh {
	mesh(DebugShape::Sphere { center, radius }, color)
}

fn line(start: Point, end: Point, color: RGBA) -> DebugMesh {
	mesh(DebugShape::Segment { start, end }, color)
}

/// Returns the color that the colliders of `body_type` are drawn in.
fn body_color(body_type: BodyTypes) -> RGBA {
	match body_type {
		BodyTypes::Static => RGBA::new(0.35, 0.45, 0.6, 1.0),
		BodyTypes::Kinematic => RGBA::new(0.1, 0.8, 1.0, 1.0),
		BodyTypes::Dynamic => RGBA::new(1.0, 0.85, 0.1, 1.0),
		BodyTypes::Sensor => RGBA::new(0.1, 1.0, 0.1, 1.0),
	}
}

const CONTACT_COLOR: RGBA = RGBA::new(1.0, 0.1, 0.05, 1.0);
const JOINT_COLOR: RGBA = RGBA::new(1.0, 0.1, 0.9, 1.0);
const RAY_HIT_COLOR: RGBA = RGBA::new(1.0, 0.55, 0.1, 1.0);
const RAY_HIT_MARKER_COLOR: RGBA = RGBA::new(1.0, 0.3, 0.05, 1.0);
const RAY_MISS_COLOR: RGBA = RGBA::new(0.65, 0.7, 0.85, 0.7);

/// Sizes in meters, which docs/reference/physics.mdx specifies.
const CONTACT_RADIUS: f32 = 0.02;
const RAY_HIT_RADIUS: f32 = 0.025;
const NORMAL_LENGTH: f32 = 0.2;
const ANCHOR_RADIUS: f32 = 0.03;
const AXIS_LENGTH: f32 = 0.3;
/// Cap applied when drawing missed rays whose `max_distance` is infinite.
const INFINITE_RAY_LENGTH: f32 = 100.0;

/// The cosine of the angle between two triangles of a hull, about 0.8 degrees, under which they are one flat side.
const FLAT: f32 = 0.9999;

#[cfg(test)]
mod tests {
	use std::collections::BTreeMap;

	use math::Scale;
	use resource_management::parameters::Parameter;

	use super::*;
	use crate::{
		core::{
			execution::alley::Alley,
			factory::{CreateMessage, Creator as _},
			messaging::{
				channel::Channel as _,
				listener::{DefaultListener, Listener as _},
				message::DeleteMessage,
				message_bus::{MessageBus, MessageBusConfig},
			},
		},
		simulation::{
			physics::{Body, Physics, build_convex_hull, build_hull_set},
			space::{Transform, TransformationUpdate},
			time::{MediaTime, Time},
		},
	};

	/// A physics world with debug drawing on, and what an application that shows debug meshes would have on screen.
	struct DrawnWorld {
		bus: MessageBus,
		world: MessageScope,
		physics: Physics,
		alley: Alley,
		created: DefaultListener<CreateMessage<DebugMesh>>,
		deleted: DefaultListener<DeleteMessage>,
		shown: BTreeMap<u32, DebugShape>,
	}

	impl DrawnWorld {
		fn new(debug: &str) -> Self {
			let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
			let world = bus.new_scope("world");
			let parameters = [Parameter::new("debug", debug)];
			let physics = Physics::new(&world, &parameters[..]);
			bus.begin_tick();
			Self {
				created: world.factory().listener(),
				deleted: world.channel().listener(),
				shown: Default::default(),
				alley: Alley::with_parallelism(1),
				bus,
				world,
				physics,
			}
		}

		fn place(&self, handle: Handle, transform: Transform) {
			self.world
				.channel::<TransformationUpdate>()
				.send(TransformationUpdate::new(handle, transform));
		}

		fn body(&self, body: Body, transform: Transform) -> Handle {
			let handle = self.world.create(body).handle();
			self.place(handle, transform);
			handle
		}

		fn delete(&self, handle: Handle) {
			self.world.channel::<DeleteMessage>().send(DeleteMessage::new(handle));
		}

		/// Steps the world and returns how many debug meshes the step published.
		fn step(&mut self) -> usize {
			let step = MediaTime::from_seconds_f32(1.0 / 60.0);
			self.physics.flush_deletions();
			self.physics.step(Time::new(step, step), &mut self.alley);
			let mut published = 0;
			while let Some(message) = self.created.read() {
				self.shown.insert(message.handle().id(), message.data().shape());
				published += 1;
			}
			while let Some(message) = self.deleted.read() {
				self.shown.remove(&message.handle().id());
			}
			self.bus.begin_tick();
			published
		}

		/// Returns the centers of the balls of `radius` on screen.
		fn balls(&self, radius: f32) -> Vec<Point> {
			let ball = |shape: &DebugShape| match shape {
				DebugShape::Sphere { center, radius: drawn } if *drawn == radius => Some(*center),
				_ => None,
			};
			self.shown.values().filter_map(ball).collect()
		}

		/// Returns the ends of the lines on screen.
		fn lines(&self) -> Vec<[Point; 2]> {
			let line = |shape: &DebugShape| match shape {
				DebugShape::Segment { start, end } => Some([*start, *end]),
				_ => None,
			};
			self.shown.values().filter_map(line).collect()
		}
	}

	fn near(a: Point, b: Point) -> bool {
		(a - b).length() < 1e-3
	}

	/// A quarter turn about the z-axis, which takes +y to -x.
	fn quarter_turn_at(position: Point) -> Transform {
		let turn =
			Orientation::try_from_rotation_vector(Vector::<math::WorldSpace>::new(0.0, 0.0, std::f32::consts::FRAC_PI_2))
				.expect("a turn");
		Transform::new(position, Scale::new(1.0, 1.0, 1.0), turn)
	}

	#[test]
	fn debug_drawing_shows_each_shape_where_it_collides() {
		let capsule = || Shapes::capsule(0.25, 2.0, Point::new(0.0, 1.0, 0.0));
		let at = Point::new(5.0, 0.0, 0.0);
		let drawn = |body: Body| {
			let mut drawn = DrawnWorld::new("true");
			drawn.body(body, quarter_turn_at(at));
			drawn.step();
			drawn
		};
		let shape = |body: Body| *drawn(body).shown.values().next().expect("a shape");

		// A capsule stands on its body's origin, so a quarter turn lays it along -x.
		let DebugShape::Capsule { start, end, radius } = shape(Body::new(BodyTypes::Static, capsule())) else {
			panic!("a capsule is drawn as one");
		};
		assert_eq!(radius, 0.25);
		assert!(near(start, Point::new(4.75, 0.0, 0.0)) && near(end, Point::new(3.25, 0.0, 0.0)));
		// A character's capsule collides upright however the character is turned.
		let DebugShape::Capsule { start, end, .. } = shape(Body::new(BodyTypes::Kinematic, capsule()).with_rotation(false))
		else {
			panic!("a capsule is drawn as one");
		};
		assert!(near(start, Point::new(5.0, 0.25, 0.0)) && near(end, Point::new(5.0, 1.75, 0.0)));

		assert_eq!(
			shape(Body::new(BodyTypes::Sensor, Shapes::sphere(0.5))),
			DebugShape::Sphere { center: at, radius: 0.5 }
		);
		let DebugShape::Box {
			center, half_extents, ..
		} = shape(Body::new(BodyTypes::Static, Shapes::cube(Vector::new(1.0, 2.0, 3.0))))
		else {
			panic!("a box is drawn as one");
		};
		assert_eq!((center, half_extents), (at, Vector::new(1.0, 2.0, 3.0)));

		// A cone keeps pointing along +z in a turn about z: a base circle, and lines from its tip.
		let cone = drawn(Body::new(BodyTypes::Sensor, Shapes::cone(1.0, 4.0, Point::origin())));
		assert!(cone.shown.values().any(|shape| matches!(shape,
			DebugShape::Circle { center, radius, .. } if near(*center, Point::new(5.0, 0.0, 4.0)) && *radius == 1.0)));
		assert_eq!(cone.lines().len(), 4);
		assert!(cone.lines().iter().all(|[tip, _]| near(*tip, at)));

		// A cube's hull has twelve edges. The lines that split its sides into triangles aren't drawn.
		let corners: Vec<_> = (0..8)
			.map(|corner| Point::new((corner & 1) as f32, (corner >> 1 & 1) as f32, (corner >> 2) as f32))
			.collect();
		let hull = || build_convex_hull(&corners).expect("a cube has volume");
		let cube = drawn(Body::new(BodyTypes::Static, Shapes::convex_hull(hull()))).lines();
		assert_eq!(cube.len(), 12);
		assert!(cube.iter().all(|[start, end]| ((*end - *start).length() - 1.0).abs() < 1e-3));
		let set = build_hull_set([hull(), hull()]).expect("two pieces");
		assert_eq!(drawn(Body::new(BodyTypes::Static, Shapes::hull_set(set))).lines().len(), 24);
	}

	#[test]
	fn debug_drawing_follows_bodies_as_they_move_change_and_leave() {
		let mut drawn = DrawnWorld::new("true");
		let wall = drawn.body(Body::new(BodyTypes::Static, Shapes::sphere(1.0)), Transform::identity());
		assert_eq!(drawn.step(), 1);
		assert_eq!(drawn.step(), 0, "a collider that stays put isn't published again");

		drawn.place(wall, Transform::from_position(Point::new(2.0, 0.0, 0.0)));
		drawn.step();
		assert_eq!(drawn.balls(1.0), [Point::new(2.0, 0.0, 0.0)]);

		// A replacing body in the same place shows its own shape instead of the old one.
		drawn
			.world
			.factory::<Body>()
			.derive(wall, Body::new(BodyTypes::Static, Shapes::sphere(3.0)));
		drawn.place(wall, Transform::from_position(Point::new(2.0, 0.0, 0.0)));
		drawn.step();
		assert_eq!((drawn.balls(1.0).len(), drawn.balls(3.0).len()), (0, 1));

		drawn.delete(wall);
		drawn.step();
		assert!(drawn.shown.is_empty());

		let mut hidden = DrawnWorld::new("false");
		hidden.body(Body::new(BodyTypes::Static, Shapes::sphere(1.0)), Transform::identity());
		assert_eq!(hidden.step(), 0);
	}

	#[test]
	fn debug_drawing_shows_contacts_while_bodies_touch_awake() {
		let mut drawn = DrawnWorld::new("true");
		// The floor's top is at height zero.
		drawn.body(
			Body::new(BodyTypes::Static, Shapes::cube(Vector::new(5.0, 1.0, 5.0))),
			Transform::from_position(Point::new(0.0, -1.0, 0.0)),
		);
		let resting = Transform::from_position(Point::new(1.0, 0.5, 0.0));
		let sphere = drawn.body(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)), resting);
		drawn.step();
		let [contact] = drawn.balls(0.02)[..] else {
			panic!("a sphere touches a floor at one point");
		};
		assert!(
			(contact - Point::new(1.0, 0.0, 0.0)).length() < 0.02,
			"contact at {contact:?}"
		);
		let [[start, end]] = drawn.lines()[..] else {
			panic!("a contact has one normal");
		};
		assert!(near(start, contact) && ((end - start).length() - 0.2).abs() < 1e-3);
		assert!((end - start).y().abs() > 0.199, "the floor's normal is vertical");

		// Asleep, the sphere has no contacts, and they return when it's pushed.
		for _ in 0..120 {
			drawn.step();
		}
		assert!(drawn.balls(0.02).is_empty(), "a sleeping body has no contacts");
		assert!(drawn.physics.apply_impulse(sphere, Vector::new(0.1, 0.0, 0.0)));
		drawn.step();
		assert_eq!(drawn.balls(0.02).len(), 1);

		drawn.place(sphere, Transform::from_position(Point::new(1.0, 5.0, 0.0)));
		drawn.step();
		assert!(drawn.balls(0.02).is_empty() && drawn.lines().is_empty());
	}

	#[test]
	fn debug_drawing_shows_joints_at_their_anchors() {
		let mut drawn = DrawnWorld::new("true");
		let post = |x: f32| {
			(
				Body::new(BodyTypes::Static, Shapes::sphere(0.1)),
				Transform::from_position(Point::new(x, 0.0, 0.0)),
			)
		};
		let first = drawn.body(post(0.0).0, quarter_turn_at(Point::origin()));
		let second = drawn.body(post(2.0).0, post(2.0).1);
		// The first body's quarter turn takes its anchor at -y to +x, and the hinge's axis along y to -x.
		let hinge = Constraint::hinge(first, second, math::UnitVector::y_axis(), None)
			.with_anchors(Point::new(0.0, -1.0, 0.0), Point::new(-1.0, 0.0, 0.0));
		let joint = drawn.world.create(hinge).handle();
		drawn.step();
		let middle = Point::new(1.0, 0.0, 0.0);
		let anchors = drawn.balls(0.03);
		assert!(anchors.len() == 2 && anchors.iter().all(|anchor| near(*anchor, middle)));
		let shows = |drawn: &DrawnWorld, from: f32, to: f32| {
			let ends = [from, to].map(|x| Point::new(x, 0.0, 0.0));
			drawn
				.lines()
				.iter()
				.any(|line| near(line[0], ends[0]) && near(line[1], ends[1]))
		};
		assert_eq!(drawn.lines().len(), 3);
		assert!(
			shows(&drawn, 0.0, 1.0) && shows(&drawn, 2.0, 1.0),
			"each body reaches to its anchor"
		);
		assert!(shows(&drawn, 1.15, 0.85), "the axis turns with the first body");

		// A rod is a line between its anchors, and has none while they are in the same place.
		drawn
			.world
			.factory::<Constraint>()
			.derive(joint, Constraint::distance(first, second, 2.0));
		drawn.step();
		assert!(drawn.lines().len() == 1 && shows(&drawn, 0.0, 2.0));
		drawn.place(second, quarter_turn_at(Point::origin()));
		drawn.step();
		assert_eq!((drawn.lines().len(), drawn.balls(0.03).len()), (0, 2));

		drawn.delete(second);
		drawn.step();
		assert!(drawn.balls(0.03).is_empty(), "a joint needs both bodies");
	}

	#[test]
	fn debug_drawing_toggles_live_via_runtime_configuration_and_clears_disabled_categories() {
		use crate::configuration::{Configuration, ConfigurationUpdateState, ConfigurationValue};

		let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
		let world = bus.new_scope("world");
		let configuration = Configuration::new();
		let port = configuration.register(Physics::DEBUG_CONFIGURATION);
		let physics = Physics::new(&world, &[][..] as &[Parameter]).with_configuration(port);

		// All four settings are declared immediately with default `false` so the editor palette lists them.
		let params: Vec<(String, ConfigurationValue)> = configuration
			.parameters()
			.into_iter()
			.map(|p| (p.name, p.value))
			.collect();
		assert_eq!(
			params,
			vec![
				("physics.debug".into(), ConfigurationValue::Bool(false)),
				("physics.debug.colliders".into(), ConfigurationValue::Bool(false)),
				("physics.debug.contacts".into(), ConfigurationValue::Bool(false)),
				("physics.debug.joints".into(), ConfigurationValue::Bool(false)),
				("physics.debug.rays".into(), ConfigurationValue::Bool(false)),
			]
		);

		let mut drawn = DrawnWorld {
			created: world.factory().listener(),
			deleted: world.channel().listener(),
			bus,
			world,
			physics,
			alley: Alley::with_parallelism(1),
			shown: BTreeMap::new(),
		};

		let floor = drawn.body(
			Body::new(BodyTypes::Static, Shapes::cube(Vector::new(10.0, 0.5, 10.0))),
			Transform::from_position(Point::new(0.0, -0.5, 0.0)),
		);
		let ball = drawn.body(
			Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)),
			Transform::from_position(Point::new(0.0, 0.45, 0.0)),
		);
		drawn
			.world
			.create(Constraint::distance(floor, ball, 1.0).with_anchors(Point::origin(), Point::origin()));

		// Off by default: stepping emits zero debug meshes.
		drawn.step();
		assert!(drawn.shown.is_empty());

		// Enable only contacts: contact ball + normal draw, no colliders or joints.
		let id = configuration.update("physics.debug.contacts", ConfigurationValue::Bool(true));
		drawn.step();
		assert!(matches!(
			configuration.event(id).unwrap().state(),
			ConfigurationUpdateState::Set {
				value: ConfigurationValue::Bool(true)
			}
		));
		assert!(!drawn.balls(0.02).is_empty(), "contacts draw when contacts toggle is on");
		assert!(drawn.balls(0.5).is_empty(), "colliders stay hidden");
		assert!(drawn.balls(0.03).is_empty(), "joints stay hidden");

		// Master toggle enables colliders and joints as well.
		configuration.update("physics.debug.contacts", ConfigurationValue::Bool(false));
		configuration.update("physics.debug", ConfigurationValue::Bool(true));
		drawn.step();
		assert_eq!(drawn.balls(0.5).len(), 1, "sphere collider draws");
		assert_eq!(drawn.balls(0.03).len(), 2, "joint anchors draw");

		// Turning master toggle back off removes every physics debug mesh cleanly.
		configuration.update("physics.debug", ConfigurationValue::Bool(false));
		drawn.step();
		assert!(drawn.shown.is_empty(), "all physics debug meshes clear when disabled");

		// Re-enabling draws static and stationary colliders again even though they didn't move.
		configuration.update("physics.debug.colliders", ConfigurationValue::Bool(true));
		drawn.step();
		assert_eq!(drawn.balls(0.5).len(), 1, "colliders re-appear cleanly on re-enable");
	}

	#[test]
	fn debug_drawing_shows_hit_miss_and_swept_ray_queries_and_preserves_them_while_paused() {
		use crate::configuration::{Configuration, ConfigurationValue};
		use crate::simulation::physics::RayQuery;

		let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
		let world = bus.new_scope("world");
		let configuration = Configuration::new();
		let port = configuration.register(Physics::DEBUG_CONFIGURATION);
		let physics = Physics::new(&world, &[][..] as &[Parameter]).with_configuration(port);
		let mut drawn = DrawnWorld {
			created: world.factory().listener(),
			deleted: world.channel().listener(),
			bus,
			world,
			physics,
			alley: Alley::with_parallelism(1),
			shown: BTreeMap::new(),
		};

		drawn.body(
			Body::new(BodyTypes::Static, Shapes::cube(Vector::new(10.0, 0.5, 10.0))),
			Transform::from_position(Point::new(0.0, -0.5, 0.0)),
		);
		configuration.update("physics.debug.rays", ConfigurationValue::Bool(true));
		drawn.step();
		assert!(drawn.shown.is_empty(), "no rays queried on this step");

		// Submit a hitting point ray, an infinite missed ray, a swept-ball ray, and an invalid NaN ray.
		drawn.world.create(
			RayQuery::segment(Point::new(0.0, 4.0, 0.0), Point::new(0.0, -4.0, 0.0)).expect("segment"),
		);
		drawn.world.create(RayQuery::new(
			math::Ray::new(Point::new(0.0, 2.0, 0.0), math::UnitVector::y_axis()),
			f32::INFINITY,
		));
		drawn.world.create(
			RayQuery::segment(Point::new(2.0, 4.0, 0.0), Point::new(2.0, -4.0, 0.0))
				.expect("segment")
				.with_radius(0.25),
		);
		drawn.world.create(RayQuery::new(
			math::Ray::new(Point::new(f32::NAN, 0.0, 0.0), math::UnitVector::y_axis()),
			5.0,
		));
		drawn.step();

		// 2 hits (point ray + swept sphere) => 2 hit marker balls at radius 0.025.
		assert_eq!(drawn.balls(RAY_HIT_RADIUS).len(), 2);
		// Swept sphere produces 1 capsule of radius 0.25 ending at y = 0.25.
		let capsules: Vec<_> = drawn
			.shown
			.values()
			.filter(|shape| matches!(shape, DebugShape::Capsule { radius, .. } if (*radius - 0.25).abs() < 1e-4))
			.collect();
		assert_eq!(capsules.len(), 1);
		// Segments: hit ray (1) + 2 normals (2) + infinite miss capped to 100 m (1) = 4.
		assert_eq!(drawn.lines().len(), 4);

		// A paused tick (delta == ZERO) with no new ray queries preserves the frozen frame's rays.
		drawn.bus.begin_tick();
		drawn
			.physics
			.step(Time::new(MediaTime::ZERO, MediaTime::ZERO), &mut drawn.alley);
		while let Some(message) = drawn.created.read() {
			drawn.shown.insert(message.handle().id(), message.data().shape());
		}
		while let Some(message) = drawn.deleted.read() {
			drawn.shown.remove(&message.handle().id());
		}
		assert_eq!(drawn.balls(RAY_HIT_RADIUS).len(), 2, "rays remain inspectable while paused");

		// Next simulated step with no new rays clears them; disabling clears immediately.
		drawn.step();
		assert!(drawn.shown.is_empty());
	}
}

use math::{Orientation, Point, Vector};
use resource_management::parameters::Parameters;
use utils::{RGBA, StableVecHandle, hash::HashMap};

use crate::{
	configuration::{Accepts, Read, Setting},
	core::{handle::Handle, messaging::message_bus::MessageScope},
	rendering::debug::{DebugDepthMode, DebugDrawing, DebugMesh, DebugShape},
	simulation::physics::{
		BodyTypes, Constraint, ConvexHull, LocalSpace, PhysicsBody, RayHit, RayQuery, Shapes, collider::capsule_reach,
		constraint::Kind, dynabit::World,
	},
};
