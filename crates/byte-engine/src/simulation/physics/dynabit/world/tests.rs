use std::f32::consts::FRAC_PI_2;

use math::{Orientation, Point, Radians, UnitVector, WorldSpace};

use super::*;
use crate::{
	core::{factory::Factory, messaging::channel::DefaultChannel, standalone},
	simulation::physics::{LocalSpace, Resistance, collider::Shapes, dynabit::kinematic::SKIN},
};

const FRAME_DT: f32 = 1.0 / 60.0;
const CHARACTER_RADIUS: f32 = 0.3;
const CROWD_SIDE: usize = 16;
const BEFORE_WALL: f32 = 1.75 - 0.35 - SKIN;

fn pt<S>(x: f32, y: f32, z: f32) -> Point<S> { Point::new(x, y, z) }
fn v<S>(x: f32, y: f32, z: f32) -> Vector<S> { Vector::new(x, y, z) }
fn lv(x: f32, y: f32, z: f32) -> Vector<LocalSpace> { Vector::new(x, y, z) }
fn rot(xyz: [f32; 3]) -> Orientation { Orientation::try_from_rotation_vector(Vector::<WorldSpace>::from_array(xyz)).unwrap() }
fn test_handle() -> Handle { standalone::factory::<()>().create(()) }
fn box_hull(half: [f32; 3], mid: [f32; 3]) -> Shapes { Shapes::convex_hull(crate::simulation::physics::convex_hull::box_hull(half, mid)) }
fn bar_end(side: f32) -> Point<LocalSpace> { Point::new(0.5 * side, 0.0, 0.0) }
fn turn_about_z(body: &PhysicsBody) -> f32 { body.orientation.to_rotation_vector::<WorldSpace>().z() }
fn hanging() -> Orientation { rot([0.0, 0.0, -FRAC_PI_2]) }

fn assert_near(actual: f32, expected: f32, eps: f32) {
	assert!((actual - expected).abs() <= eps, "{actual} not within {eps} of {expected}");
}

fn assert_vec_near(actual: Vector, expected: Vector, eps: f32) {
	assert!((actual - expected).length() <= eps, "{actual:?} not within {eps} of {expected:?}");
}

fn assert_point_near(actual: Point, expected: Point, eps: f32) {
	assert!((actual - expected).length() <= eps, "{actual:?} not within {eps} of {expected:?}");
}

fn uprightness(body: &PhysicsBody) -> f32 {
	[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
		.map(|axis| body.orientation.rotate_vector(Vector::<WorldSpace>::from_array(axis)).y().abs())
		.into_iter()
		.fold(0.0, f32::max)
}

fn twist(bar: &PhysicsBody, turned: Orientation) -> f32 {
	let length = turned.rotate_vector(Vector::<WorldSpace>::new(1.0, 0.0, 0.0));
	let [x, y, z, w] = bar.orientation.compose(turned.inverse()).to_array();
	2.0 * (v(x, y, z).dot(length) * w.signum()).atan2(w.abs())
}

fn lean(bar: &PhysicsBody, turned: Orientation) -> f32 {
	let along = |o: Orientation| o.rotate_vector(Vector::<WorldSpace>::new(1.0, 0.0, 0.0));
	along(bar.orientation).dot(along(turned)).clamp(-1.0, 1.0).acos()
}

fn make_body(body_type: BodyTypes, collision_shape: Shapes) -> PhysicsBody {
	let dynamic = matches!(body_type, BodyTypes::Dynamic);
	PhysicsBody {
		body_type,
		collision_shape,
		position: Point::origin(),
		orientation: Orientation::identity(),
		scale: Scale::identity(),
		linear_velocity: Vector::zero(),
		angular_velocity: Vector::zero(),
		inv_mass: if dynamic { 1.0 } else { 0.0 },
		center_of_mass: Point::origin(),
		elasticity: 0.0,
		friction: 0.0,
		rolling_friction: 0.0,
		rotates: dynamic,
		gravity: true,
		handle: test_handle(),
		rest: Rest::default(),
		driven: None,
	}
}

impl PhysicsBody {
	fn at(mut self, position: Point) -> Self { self.position = position; self }
	fn vel(mut self, velocity: Vector) -> Self { self.linear_velocity = velocity; self }
	fn ang_vel(mut self, velocity: Vector) -> Self { self.angular_velocity = velocity; self }
	fn shape(mut self, shape: Shapes) -> Self { self.collision_shape = shape; self }
	fn friction(mut self, friction: f32) -> Self { self.friction = friction; self }
	fn rolling_friction(mut self, rolling_friction: f32) -> Self { self.rolling_friction = rolling_friction; self }
	fn rotates(mut self, rotates: bool) -> Self { self.rotates = rotates; self }
	fn inv_mass(mut self, inv_mass: f32) -> Self { self.inv_mass = inv_mass; self }
	fn ori(mut self, orientation: Orientation) -> Self { self.orientation = orientation; self }
	fn as_static(mut self) -> Self { self.body_type = BodyTypes::Static; self.inv_mass = 0.0; self }
}

fn ground() -> PhysicsBody { make_body(BodyTypes::Static, Shapes::cube(v(4.0, 1.0, 4.0))) }
fn sphere(pos: Point, vel: Vector, radius: f32) -> PhysicsBody { make_body(BodyTypes::Dynamic, Shapes::Sphere { radius }).at(pos).vel(vel) }
fn dyn_box(pos: Point, vel: Vector) -> PhysicsBody { make_body(BodyTypes::Dynamic, Shapes::cube(v(0.5, 0.5, 0.5))).at(pos).vel(vel).friction(0.5).rotates(false) }
fn rot_box(pos: Point) -> PhysicsBody { dyn_box(pos, Vector::zero()).rotates(true) }
fn fixed_pt(pos: Point) -> PhysicsBody { ground().shape(Shapes::Sphere { radius: 0.05 }).at(pos) }
fn bob(pos: Point) -> PhysicsBody { sphere(pos, Vector::zero(), 0.1) }
fn bar(pos: Point) -> PhysicsBody { rot_box(pos).shape(Shapes::cube(v(0.35, 0.05, 0.05))) }
fn part(pos: Point, half: [f32; 3], mass: f32) -> PhysicsBody { rot_box(pos).shape(Shapes::cube(Vector::from_array(half))).inv_mass(1.0 / mass) }

fn char_body(pos: Point, vel: Vector) -> PhysicsBody {
	let mid = pt(0.0, 0.9, 0.0);
	let mut body = make_body(BodyTypes::Dynamic, Shapes::capsule(CHARACTER_RADIUS, 1.8, mid)).at(pos).vel(vel).rotates(false);
	body.center_of_mass = mid;
	body
}

fn character(gravity: bool) -> Body {
	Body::new(BodyTypes::Kinematic, Shapes::capsule(0.35, 1.8, pt(0.0, 0.9, 0.0)))
		.with_rotation(false)
		.with_gravity(gravity)
}

fn overlap(world: &World) -> f32 {
	let mut contacts = Vec::new();
	intersect(
		(world.bodies.all().get_slot(0).expect("first body"), 0),
		(world.bodies.all().get_slot(1).expect("second body"), 1),
		0.0,
		&mut contacts,
		&mut ContactScratch::default(),
	);
	contacts.iter().map(|c| c.depth).fold(0.0, f32::max)
}

fn crowded_bodies() -> Vec<PhysicsBody> {
	const { assert!(CROWD_SIDE * CROWD_SIDE >= 2 * SHARED_BATCH_CONTACTS) };
	const SPACING: f32 = 0.8;
	let reach = (CROWD_SIDE - 1) as f32 * SPACING * 0.5;
	let mut bodies = vec![ground().shape(Shapes::cube(v(reach + 2.0, 1.0, reach + 2.0)))];
	for i in 0..CROWD_SIDE * CROWD_SIDE {
		let pos = pt((i % CROWD_SIDE) as f32 * SPACING - reach, 1.4, (i / CROWD_SIDE) as f32 * SPACING - reach);
		let mut body = sphere(pos, v(0.0, -1.0, 0.0), 0.5);
		if i % 3 == 0 {
			body = body.shape(Shapes::cube(v(0.5, 0.5, 0.5)));
		}
		bodies.push(body);
	}
	bodies
}

struct Scene {
	world: World,
	bodies: Factory<Body>,
	constraints: Factory<Constraint>,
	deletes: DefaultChannel<DeleteMessage>,
	queries: Factory<RayQuery>,
	responses: DefaultListener<crate::core::factory::CreateMessage<RayQueryResponse>>,
	authoring: DefaultChannel<TransformationUpdate>,
	authored: DefaultListener<TransformationUpdate>,
	published: DefaultChannel<TransformationUpdate>,
	reader: DefaultListener<TransformationUpdate>,
	alley: Alley,
	ground: Handle,
}

impl Scene {
	fn new(lanes: usize) -> Self {
		let (bodies, constraints, queries, responses) = (
			standalone::factory::<Body>(),
			standalone::factory::<Constraint>(),
			standalone::factory::<RayQuery>(),
			standalone::factory::<RayQueryResponse>(),
		);
		let (deletes, authoring, published) = (standalone::channel(), standalone::channel(), standalone::channel());
		let response_rx = responses.listener();
		let mut world = World::new(
			bodies.listener(),
			constraints.listener(),
			deletes.listener(),
			queries.listener(),
			responses,
			standalone::channel(),
		);
		world.set_step_lanes(StepLanes::new([(0, lanes)]));
		Self {
			world,
			authored: authoring.listener(),
			reader: published.listener(),
			responses: response_rx,
			bodies,
			constraints,
			deletes,
			queries,
			authoring,
			published,
			alley: Alley::with_parallelism(lanes),
			ground: test_handle(),
		}
	}

	fn on_ground(lanes: usize) -> Self {
		let mut scene = Self::new(lanes);
		scene.ground = scene.spawn(Body::new(BodyTypes::Static, Shapes::cube(v(30.0, 1.0, 30.0))), pt(0.0, -1.0, 0.0));
		scene
	}

	fn with_bodies(bodies: Vec<PhysicsBody>) -> Self {
		let mut scene = Self::new(1);
		*scene.world.bodies.get_mut() = bodies.into_iter().collect();
		scene
	}

	fn add(&mut self, body: PhysicsBody) -> Handle {
		let handle = body.handle;
		let index = self.world.bodies.get_mut().push(body);
		self.world.handles_to_bodies.insert(handle, index);
		handle
	}

	fn rod(&self, first: Handle, second: Handle, length: f32) -> Handle {
		self.join(Constraint::distance(first, second, length))
	}

	fn join(&self, constraint: Constraint) -> Handle { self.constraints.create(constraint) }

	fn spawn(&self, body: Body, pos: Point) -> Handle {
		let handle = test_handle();
		self.bodies.derive(handle, body);
		self.place(handle, pos);
		handle
	}

	fn spawn_box(&self, pos: Point) -> Handle {
		self.spawn(Body::new(BodyTypes::Dynamic, Shapes::cube(v(0.5, 0.5, 0.5))), pos)
	}

	fn spawn_wall(&self, axis: usize) -> Handle {
		let (mut half, mut mid) = ([2.0; 3], [0.0; 3]);
		half[axis] = 0.25;
		mid[axis] = 2.0;
		self.spawn(Body::new(BodyTypes::Static, Shapes::cube(Vector::from_array(half))), Point::from_array(mid))
	}

	fn place(&self, handle: Handle, pos: Point) {
		self.authoring.send(TransformationUpdate::new(handle, Transform::from_position(pos)));
	}

	fn delete(&mut self, handle: Handle) {
		self.deletes.send(DeleteMessage::new(handle));
		self.world.process_pending_deletions();
	}

	fn run_dt(&mut self, dt: MediaTime, steps: usize) -> Vec<Handle> {
		let mut moved = Vec::new();
		for _ in 0..steps {
			self.world.update(Time::new(dt, dt), &mut self.authored, &self.published, &mut self.alley);
			moved.clear();
			while let Some(u) = self.reader.read() {
				moved.push(u.handle());
			}
		}
		moved
	}

	fn run(&mut self, steps: usize) -> Vec<Handle> { self.run_dt(MediaTime::from_seconds_f32(FRAME_DT), steps) }

	fn run_to_rest(&mut self, seconds: usize) {
		assert!((0..seconds * 60).any(|_| self.run(1).is_empty()), "still simulated after {seconds}s");
	}

	fn body(&self, handle: Handle) -> &PhysicsBody { &self.world.bodies.all()[self.world.handles_to_bodies[&handle]] }
	fn slot(&self, slot: usize) -> &PhysicsBody { self.world.bodies.all().get_slot(slot).unwrap() }
	fn height(&self, handle: Handle) -> f32 { self.body(handle).position.y() }
}

fn stepped(bodies: Vec<PhysicsBody>, seconds: f32) -> Scene {
	let mut scene = Scene::with_bodies(bodies);
	scene.run((seconds * 60.0).round() as usize);
	scene
}

fn make_jointed_bar(
	turned: Orientation,
	linear: Vector,
	angular: Vector,
	joint: impl FnOnce(Handle, Handle, UnitVector<LocalSpace>) -> Constraint,
) -> (Scene, Handle, Point) {
	let mut scene = Scene::new(1);
	let pivot = pt(0.0, 5.0, 0.0);
	let post = scene.add(fixed_pt(pivot));
	let length = turned.rotate_vector(Vector::<WorldSpace>::new(1.0, 0.0, 0.0));
	let bar = scene.add(bar(pivot + length * 0.5).ori(turned).vel(linear).ang_vel(angular));
	let axis = Vector::<LocalSpace>::from_array(length.to_array()).normalized().unwrap();
	scene.join(joint(post, bar, axis).with_anchors(Point::origin(), bar_end(-1.0)));
	(scene, bar, pivot)
}

#[test]
fn ray_queries_are_answered_in_order_with_the_first_body_along_each() {
	let mut scene = Scene::new(1);
	let g = scene.add(ground());
	let hovering = scene.add(ground().shape(Shapes::cube(v(0.5, 0.5, 0.5))).at(pt(2.0, 3.0, 0.0)));
	let down_from = |x: f32, to: f32| RayQuery::segment(pt(x, 10.0, 0.0), pt(x, to, 0.0)).unwrap();
	let asked = [
		scene.queries.create(down_from(2.0, -10.0)),
		scene.queries.create(down_from(-2.0, -10.0)),
		scene.queries.create(down_from(-2.0, 2.0)),
	];
	scene.run(1);

	let answers = scene.responses.to_vec();
	assert_eq!(answers.iter().map(|a| a.data().query()).collect::<Vec<_>>(), asked);
	assert!(answers.iter().all(|a| !asked.contains(&a.handle())));
	let hits: Vec<_> = answers.iter().map(|a| a.data().hit()).collect();
	let on_box = hits[0].expect("hits box");
	assert_eq!(on_box.body(), hovering);
	assert_near(on_box.distance(), 6.5, 1e-4);
	assert_point_near(on_box.point(), pt(2.0, 3.5, 0.0), 1e-4);
	assert_vec_near(on_box.normal().into_vector(), v(0.0, 1.0, 0.0), 1e-4);
	let on_ground = hits[1].expect("hits ground");
	assert_eq!(on_ground.body(), g);
	assert_near(on_ground.distance(), 9.0, 1e-4);
	assert_eq!(hits[2], None);

	// Every query is answered once.
	scene.run(1);
	assert!(scene.responses.read().is_none());
}

#[test]
fn character_capsules_come_to_rest_upright_against_what_stops_them() {
	let wall = ground().shape(Shapes::cube(v(0.5, 2.0, 2.0))).at(pt(3.0, 3.0, 0.0));
	let standing = char_body(pt(3.0, 1.0, 0.0), Vector::zero()).as_static();
	let walking = |x: f32, speed: f32| char_body(pt(x, 1.0, 0.0), v(speed, 0.0, 0.0));
	let dropped = char_body(pt(0.0, 1.5, 0.0), Vector::zero()).friction(0.5);
	let ball = sphere(pt(0.0, 1.5, 0.0), v(2.0, 0.0, 0.0), 0.5);
	let cases = [
		("dropped on ground", vec![ground().friction(0.5), dropped], 1, [0.0, 1.0]),
		("walking into wall", vec![ground(), wall, walking(0.0, 3.0)], 2, [2.5 - CHARACTER_RADIUS, 1.0]),
		("walking into each other", vec![ground(), walking(-1.0, 1.0), walking(1.0, -1.0)], 2, [CHARACTER_RADIUS, 1.0]),
		("standing in ball's way", vec![ground(), standing, ball], 2, [3.0 - CHARACTER_RADIUS - 0.5, 1.5]),
	];
	for (case, bodies, slot, [x, y]) in cases {
		let scene = stepped(bodies, 3.0);
		let body = scene.slot(slot);
		assert!((body.position.x() - x).abs() <= 0.02 && (body.position.y() - y).abs() <= 0.01, "{case}: {:?}", body.position);
		assert!(body.linear_velocity.length() <= 0.01, "{case}: {:?}", body.linear_velocity);
		for b in scene.world.bodies.all().iter().filter(|b| matches!(b.collision_shape, Shapes::Capsule { .. })) {
			assert_eq!(b.orientation, Orientation::identity(), "{case}");
		}
	}
}

#[test]
fn creation_with_an_existing_handle_replaces_the_registered_body() {
	let mut scene = Scene::new(1);
	let handle = test_handle();
	let vel = v(4.0, 5.0, 6.0);
	scene.world.create_body(handle, Body::new(BodyTypes::Dynamic, Shapes::sphere(1.0)));
	scene.world.create_body(handle, Body::new(BodyTypes::Dynamic, Shapes::sphere(2.0)).with_velocity(vel));

	assert_eq!(scene.world.bodies.all().len(), 1);
	let body = scene.body(handle);
	assert_eq!(body.position, Point::origin());
	assert_eq!(body.linear_velocity, vel);
	assert!(matches!(body.collision_shape, Shapes::Sphere { radius } if radius == 2.0));
}

#[test]
fn published_transform_preserves_scale() {
	let mut scene = Scene::new(1);
	let mut body = sphere(Point::origin(), Vector::zero(), 1.0);
	body.scale = Scale::new(2.0, 3.0, 4.0);
	let (expected, handle) = (body.scale, body.handle);
	scene.add(body);

	let dt = MediaTime::from_seconds_f32(FRAME_DT);
	scene.world.update(Time::new(dt, dt), &mut scene.authored, &scene.published, &mut scene.alley);
	let update = scene.reader.read().expect("transform update");
	assert_eq!((update.handle(), update.transform().scale()), (handle, expected));
}

#[test]
fn a_sphere_sunk_into_the_ground_comes_to_rest_on_it_for_both_body_orders() {
	let ball = || sphere(pt(0.0, 1.4, 0.0), Vector::zero(), 0.5);
	let (ground_first, sphere_first) = (stepped(vec![ground(), ball()], 2.0), stepped(vec![ball(), ground()], 2.0));

	assert!(overlap(&ground_first.world) <= 0.01 && overlap(&sphere_first.world) <= 0.01);
	assert_near(ground_first.slot(1).position.y(), 1.5, 0.01);
	assert_near(sphere_first.slot(0).position.y(), 1.5, 0.01);
}

#[test]
fn bodies_outside_contacts_reach_the_end_of_the_step() {
	let mut scene = Scene::with_bodies(vec![
		ground(),
		sphere(pt(0.0, 1.4, 0.0), Vector::zero(), 0.5),
		sphere(pt(20.0, 0.0, 0.0), v(0.0, 0.0, 2.0), 0.5),
	]);
	scene.world.gravity = Vector::zero();
	scene.run_dt(MediaTime::from_seconds_f32(0.5), 1);
	assert_point_near(scene.slot(2).position, pt(20.0, 0.0, 1.0), 1e-4);
}

#[test]
fn a_step_publishes_the_same_transforms_on_any_number_of_lanes() {
	let mut alley = Alley::with_parallelism(4);
	let mut on = |lanes: usize| {
		let mut scene = Scene::with_bodies(crowded_bodies());
		scene.world.set_step_lanes(StepLanes::new([(0, lanes)]));
		let delta = MediaTime::from_seconds_f32(FRAME_DT);
		let (mut elapsed, mut positions) = (MediaTime::ZERO, Vec::new());
		for _ in 0..30 {
			elapsed += delta;
			scene.world.update(Time::new(elapsed, delta), &mut scene.authored, &scene.published, &mut alley);
			let first = positions.len();
			while let Some(u) = scene.reader.read() {
				positions.push((u.transform().get_position(), u.transform().get_orientation()));
			}
			positions[first..].sort_unstable_by_key(|(p, _)| p.to_array().map(f32::to_bits));
		}
		positions
	};
	let on_one = on(1);
	assert_eq!(on_one.len(), 30 * CROWD_SIDE * CROWD_SIDE);
	for lanes in [2, 3, 4] {
		assert_eq!(on(lanes), on_one, "on {lanes} lanes");
	}
}

#[test]
fn fast_spheres_that_would_pass_through_each_other_meet_and_stop() {
	let mut scene = Scene::with_bodies(vec![
		sphere(pt(-2.0, 0.0, 0.0), v(4.0, 0.0, 0.0), 0.5),
		sphere(pt(2.0, 0.0, 0.0), v(-4.0, 0.0, 0.0), 0.5),
	]);
	scene.world.gravity = Vector::zero();
	let one_second = MediaTime::from_seconds_f32(1.0);

	scene.run_dt(one_second, 1);
	assert_point_near(scene.slot(0).position, pt(-0.5, 0.0, 0.0), 1e-3);
	assert_point_near(scene.slot(1).position, pt(0.5, 0.0, 0.0), 1e-3);

	scene.run_dt(one_second, 1);
	assert!(scene.slot(0).linear_velocity.length() <= 1e-3 && scene.slot(1).linear_velocity.length() <= 1e-3);
}

#[test]
fn fast_bodies_stop_at_a_thin_wall_that_they_would_pass_through() {
	let wall = || ground().shape(Shapes::cube(v(0.05, 4.0, 4.0))).at(pt(0.05, 0.0, 0.0));
	let (start, vel) = (pt(-3.0, 0.0, 0.0), v(100.0, 0.0, 0.0));
	let bodies = [
		("sphere", sphere(start, vel, 0.5)),
		("box", dyn_box(start, vel)),
		("rotating box", dyn_box(start, vel).rotates(true)),
		("capsule", char_body(start, vel)),
	];
	for (name, body) in bodies {
		let reach = match body.collision_shape { Shapes::Capsule { radius, .. } => radius, _ => 0.5 };
		let mut scene = Scene::with_bodies(vec![wall(), body]);
		scene.world.gravity = Vector::zero();
		scene.run(10);
		let body = scene.slot(1);
		assert!((body.position.x() + reach).abs() <= 0.01, "{name}: {:?}", body.position);
		assert!(body.linear_velocity.length() <= 0.01, "{name}: {:?}", body.linear_velocity);
	}
}

#[test]
fn a_body_that_takes_over_a_slot_does_not_inherit_its_contacts() {
	let mut scene = Scene::new(1);
	let box_shape = || Shapes::cube(v(0.5, 0.5, 0.5));
	let dynamic = |shape| Body::new(BodyTypes::Dynamic, shape).with_rotation(false);
	let place = |scene: &mut Scene, handle: Handle, body: Body, y: f32| {
		scene.world.create_body(handle, body);
		let slot = scene.world.handles_to_bodies[&handle];
		scene.world.bodies.get_mut()[slot].position = pt(0.0, y, 0.0);
		slot
	};

	let (bottom, top) = (test_handle(), test_handle());
	place(&mut scene, test_handle(), Body::new(BodyTypes::Static, Shapes::cube(v(4.0, 1.0, 4.0))), 0.0);
	let bottom_slot = place(&mut scene, bottom, dynamic(box_shape()), 1.5);
	place(&mut scene, top, dynamic(box_shape()).with_mass(50.0), 2.5);
	scene.run(30);

	let rest = scene.world.bodies.all()[bottom_slot].position.y() + 0.997;
	let top_slot = place(&mut scene, top, dynamic(box_shape()), rest);
	scene.run(1);
	assert!(scene.world.bodies.all()[bottom_slot].linear_velocity.length() <= 0.05);
	assert!(scene.world.bodies.all()[top_slot].linear_velocity.length() <= 0.05);
}

#[test]
fn overlapping_bodies_that_are_parting_are_left_to_part() {
	let mut scene = Scene::with_bodies(vec![
		sphere(Point::origin(), v(-1.0, 0.0, 0.0), 1.0),
		sphere(pt(1.5, 0.0, 0.0), v(1.0, 0.0, 0.0), 1.0),
	]);
	scene.world.gravity = Vector::zero();
	scene.run(1);
	assert!(scene.slot(1).linear_velocity.x() - scene.slot(0).linear_velocity.x() >= 2.0);
}

#[test]
fn sliding_boxes_stop_where_friction_brings_them_to_rest() {
	for rotates in [false, true] {
		let g = ground().shape(Shapes::cube(v(20.0, 1.0, 20.0))).friction(0.5);
		let sliding = dyn_box(pt(0.0, 1.5, 0.0), v(5.0, 0.0, 0.0)).rotates(rotates);
		let scene = stepped(vec![g, sliding], 3.0);
		let body = scene.slot(1);
		assert!(body.linear_velocity.length() <= 0.01 && body.angular_velocity.length() <= 0.01);
		assert_near(body.position.x(), 3.125, 0.15);
		assert!(uprightness(body) >= 0.9999);
	}
}

#[test]
fn stacks_of_boxes_and_hulls_stay_stacked() {
	for (hull, rotates, layers) in [(false, false, 6), (true, false, 4), (false, true, 4)] {
		let stack = (0..layers).map(|layer| {
			let b = dyn_box(pt(0.0, 1.5 + layer as f32, 0.0), Vector::zero()).rotates(rotates);
			if hull { b.shape(box_hull([0.5; 3], [0.0; 3])) } else { b }
		});
		let scene = stepped(std::iter::once(ground().friction(0.5)).chain(stack).collect(), 5.0);
		for layer in 0..layers {
			let b = scene.slot(layer + 1);
			assert!((b.position.y() - (1.5 + layer as f32)).abs() <= 0.05, "layer {layer} y={}", b.position.y());
			assert!(b.position.x().abs() <= 0.05 && b.position.z().abs() <= 0.05);
			assert!(uprightness(b) >= 0.999 && b.linear_velocity.length() <= 0.1);
		}
	}
}

#[test]
fn a_falling_hull_lands_on_every_other_shape() {
	let hull = box_hull([0.5, 0.25, 0.5], [0.0, 0.25, 0.0]);
	let bases = [
		ground(),
		sphere(Point::origin(), Vector::zero(), 1.0).as_static(),
		ground().shape(Shapes::capsule(0.5, 2.0, Point::origin())),
		ground().shape(box_hull([4.0, 1.0, 4.0], [0.0; 3])),
	];
	for base in bases {
		let falling = dyn_box(pt(0.0, 1.5, 0.0), Vector::zero()).shape(hull.clone());
		let scene = stepped(vec![base, falling], 3.0);
		let b = scene.slot(1);
		assert_near(b.position.y(), 1.0, 0.05);
		assert!(b.linear_velocity.length() <= 0.05);
	}
}

#[test]
fn a_rotating_box_or_hull_dropped_on_an_edge_comes_to_rest_on_a_side() {
	for (hull, tilt) in [(false, [0.0, 0.0, 0.6]), (true, [0.3, 0.0, 0.5])] {
		let mut tilted = rot_box(pt(0.0, 2.0, 0.0)).ori(rot(tilt));
		if hull {
			tilted = tilted.shape(box_hull([0.5; 3], [0.0; 3]));
		}
		let scene = stepped(vec![ground().friction(0.5), tilted], 3.0);
		let b = scene.slot(1);
		assert!(uprightness(b) >= 0.9999, "hull {hull} uprightness={}", uprightness(b));
		assert_near(b.position.y(), 1.5, 0.01);
		assert!(b.linear_velocity.length() <= 0.02 && b.angular_velocity.length() <= 0.02);
	}
}

#[test]
fn a_character_that_does_not_rotate_stays_upright_when_it_is_hit() {
	let struck = |rotates: bool| {
		let ch = char_body(pt(0.0, 1.0, 0.0), Vector::zero()).rotates(rotates);
		let ball = sphere(pt(-1.5, 2.6, 0.0), v(6.0, 0.0, 0.0), 0.3).inv_mass(0.2);
		let scene = stepped(vec![ground(), ch, ball], 0.5);
		let ch = scene.slot(1);
		(ch.orientation.rotate_vector(Vector::<WorldSpace>::new(0.0, 1.0, 0.0)).y(), ch.angular_velocity.length())
	};
	assert_eq!(struck(false), (1.0, 0.0));
	assert!(struck(true).0 < 0.9);
}

#[test]
fn a_sphere_rolls_down_a_floor_that_is_turned() {
	let slope = ground().rotates(true).friction(0.5).ori(rot([0.0, 0.0, 0.2]));
	let scene = stepped(vec![slope, sphere(pt(0.0, 2.0, 0.0), Vector::zero(), 0.5).friction(0.5)], 1.0);
	let s = scene.slot(1);
	assert!(s.position.x() < -0.3 && s.linear_velocity.x() < -0.5);
	assert!(s.position.y() < 1.5 && s.position.y() > 0.5);
}

#[test]
fn rolling_friction_brings_a_rolling_ball_to_rest_and_a_ball_without_it_rolls_on() {
	let rolled = |rolling_friction: f32| {
		let ball = sphere(pt(-3.0, 1.5, 0.0), v(1.0, 0.0, 0.0), 0.5).ang_vel(v(0.0, 0.0, -2.0));
		let ball = ball.friction(1.0).rolling_friction(rolling_friction);
		let scene = stepped(vec![ground().friction(1.0), ball], 3.0);
		(scene.slot(1).position.x() + 3.0, scene.slot(1).linear_velocity.x())
	};
	let (free, speed) = rolled(0.0);
	assert!(free > 2.9 && speed > 0.95, "{free} {speed}");
	// It slows a ball that rolls without slipping by `coefficient * gravity / (1 + 2 / 5)`.
	let (held, speed) = rolled(0.05);
	assert_near(held, 0.5 / (0.05 * 16.0 / 1.4), 0.1);
	assert_near(speed, 0.0, 0.01);
}

#[test]
fn rolling_friction_holds_round_bodies_on_slopes_up_to_its_strength() {
	let slid = |shape: Shapes, turned: Orientation, rolling_friction: f32| {
		let slope = ground().rotates(true).friction(1.0).ori(rot([0.0, 0.0, 0.1]));
		let start = pt(0.0, 1.0 / 0.1f32.cos() + 0.2 / 0.1f32.cos(), 0.0);
		let round = sphere(start, Vector::zero(), 0.2).shape(shape).ori(turned);
		let scene = stepped(vec![slope, round.friction(1.0).rolling_friction(rolling_friction)], 3.0);
		(scene.slot(1).position - start).length()
	};
	let capsule = || Shapes::capsule(0.2, 1.4, Point::origin());
	// Lying straight across the slope, and at an angle to it.
	let lying = [rot([FRAC_PI_2, 0.0, 0.0]), rot([0.0, 0.6, 0.0]).compose(rot([FRAC_PI_2, 0.0, 0.0]))];
	for (shape, turned) in [(Shapes::sphere(0.2), Orientation::identity()), (capsule(), lying[0]), (capsule(), lying[1])] {
		let (held, let_go) = (slid(shape.clone(), turned, 0.2), slid(shape, turned, 0.02));
		assert!(held < 0.05, "slid {held}");
		assert!(let_go > 1.0, "slid only {let_go}");
	}
}

#[test]
fn a_constraint_holds_its_bodies_from_when_both_exist_until_it_is_deleted() {
	let mut scene = Scene::new(1);
	let (p, b) = (fixed_pt(Point::origin()), bob(pt(0.0, -1.0, 0.0)));
	let rod = scene.rod(p.handle, b.handle, 1.0);
	scene.run(1);
	let (p, b) = (scene.add(p), scene.add(b));

	scene.run(60);
	assert_point_near(scene.body(b).position, pt(0.0, -1.0, 0.0), 0.01);
	assert!(scene.body(b).linear_velocity.length() <= 0.01);
	assert_eq!(scene.body(p).position, Point::origin());

	scene.delete(rod);
	scene.run(30);
	assert!(scene.height(b) < -2.5);
}

#[test]
fn a_pendulum_swings_at_the_length_of_its_constraint() {
	let mut scene = Scene::new(1);
	let (p, b) = (scene.add(fixed_pt(Point::origin())), scene.add(bob(pt(2.0, 0.0, 0.0))));
	scene.rod(p, b, 2.0);

	let (mut off, mut lowest, mut fastest) = (0.0f32, 0.0f32, 0.0f32);
	for _ in 0..120 {
		scene.run(1);
		let body = scene.body(b);
		off = off.max(((body.position - Point::origin()).length() - 2.0).abs());
		lowest = lowest.min(body.position.y());
		fastest = fastest.max(body.linear_velocity.length());
	}
	assert!(off <= 0.08, "off={off}");
	assert_near(lowest, -2.0, 0.08);
	assert_near(fastest, 8.0, 0.4);
}

#[test]
fn a_constraint_between_two_free_bodies_shares_their_momentum_along_it() {
	let mut scene = Scene::new(1);
	scene.world.gravity = Vector::zero();
	let light = scene.add(bob(Point::origin()).vel(v(-3.0, 1.0, 0.0)));
	let heavy = scene.add(bob(pt(1.0, 0.0, 0.0)).inv_mass(0.5).vel(v(0.0, 1.0, 0.0)));
	scene.rod(light, heavy, 1.0);
	scene.run(60);

	let (light, heavy) = (scene.body(light), scene.body(heavy));
	for b in [light, heavy] {
		assert_vec_near(b.linear_velocity, v(-1.0, 1.0, 0.0), 1e-3);
	}
	assert_near((heavy.position - light.position).length(), 1.0, 1e-3);
}

#[test]
fn a_box_hung_by_a_corner_turns_about_it() {
	let mut scene = Scene::new(1);
	let (above, corner) = (pt(0.5, 1.5, 0.5), Point::new(0.5, 0.5, 0.5));
	let (p, hung) = (scene.add(fixed_pt(above)), scene.add(rot_box(Point::origin())));
	scene.join(Constraint::distance(p, hung, 1.0).with_anchors(Point::origin(), corner));

	let (mut off, mut least_upright) = (0.0f32, 1.0f32);
	for _ in 0..120 {
		scene.run(1);
		let b = scene.body(hung);
		off = off.max(((b.to_world(corner) - above).length() - 1.0).abs());
		least_upright = least_upright.min(uprightness(b));
	}
	assert!(off <= 0.06 && least_upright < 0.9, "off={off} least_upright={least_upright}");
}

#[test]
fn a_chain_carries_a_body_much_heavier_than_its_links() {
	const LINKS: usize = 12;
	let mut scene = Scene::new(1);
	let mut bodies = vec![scene.add(fixed_pt(Point::origin()))];
	for link in 1..=LINKS {
		let b = bob(pt(0.0, link as f32 * -0.25, 0.0));
		bodies.push(scene.add(if link == LINKS { b.inv_mass(0.1) } else { b }));
		scene.rod(bodies[link - 1], bodies[link], 0.25);
	}
	let mut off = 0.0f32;
	for _ in 0..180 {
		scene.run(1);
		let stretch: f32 = bodies
			.windows(2)
			.map(|w| ((scene.body(w[1]).position - scene.body(w[0]).position).length() - 0.25).abs())
			.sum();
		off = off.max(stretch);
	}
	assert!(off <= 0.09, "stretch={off}");
}

#[test]
fn a_constraint_does_not_push_its_body_into_what_the_body_rests_on() {
	let mut scene = Scene::new(1);
	scene.add(ground());
	let p = scene.add(fixed_pt(pt(0.0, 1.6, 0.0)));
	let b = scene.add(bob(pt(0.0, 1.095, 0.0)));
	scene.rod(p, b, 1.0);

	let mut deepest = 0.0f32;
	for _ in 0..60 {
		scene.run(1);
		deepest = deepest.max(1.1 - scene.height(b));
	}
	assert!(deepest <= 0.01, "deepest={deepest}");
}

#[test]
fn a_constraint_holds_its_bodies_the_same_on_any_number_of_lanes() {
	let swung = |lanes: usize| {
		let mut scene = Scene::new(lanes);
		for b in crowded_bodies() { scene.add(b); }
		let p = scene.add(fixed_pt(pt(0.0, 6.0, 0.0)));
		let b = scene.add(bob(pt(2.0, 6.0, 0.0)));
		scene.rod(p, b, 2.0);
		scene.run(30);
		scene.body(b).position
	};
	let on_one = swung(1);
	let rod = on_one - pt(0.0, 6.0, 0.0);
	assert!((rod.length() - 2.0).abs() <= 0.08 && rod.y() < -1.0);
	assert_eq!(swung(4), on_one);
}

#[test]
fn deleting_a_constraint_lets_only_its_own_bodies_go() {
	let mut scene = Scene::new(1);
	let hung: [(Handle, Handle); 3] = std::array::from_fn(|i| {
		let x = i as f32 * 2.0;
		let (p, b) = (scene.add(fixed_pt(pt(x, 0.0, 0.0))), scene.add(bob(pt(x, -1.0, 0.0))));
		(scene.rod(p, b, 1.0), b)
	});
	let hangs = |s: &Scene, b: Handle| (s.height(b) + 1.0).abs() <= 0.01;
	scene.run(1);

	scene.delete(hung[0].0);
	scene.run(30);
	assert!(!hangs(&scene, hung[0].1) && hangs(&scene, hung[1].1) && hangs(&scene, hung[2].1));

	scene.delete(hung[2].0);
	scene.run(30);
	assert!(hangs(&scene, hung[1].1) && !hangs(&scene, hung[2].1));
}

#[test]
fn a_constraint_created_again_with_its_handle_replaces_the_one_before() {
	let mut scene = Scene::new(1);
	let (p, b) = (scene.add(fixed_pt(Point::origin())), scene.add(bob(pt(0.0, -1.0, 0.0))));
	let rod = scene.rod(p, b, 1.0);
	scene.run(10);

	scene.constraints.derive(rod, Constraint::distance(p, b, 1.5));
	scene.run(180);
	assert_near(scene.height(b), -1.5, 0.01);
	assert!(scene.body(b).linear_velocity.length() <= 0.05);
}

#[test]
fn a_hinge_lets_its_body_turn_about_its_pin_only() {
	let mut scene = Scene::new(1);
	let pivot = pt(0.0, 5.0, 0.0);
	let post = scene.add(fixed_pt(pivot));
	let b = scene.add(bar(pivot + v(0.5, 0.0, 0.0)).vel(v(0.0, 0.0, 3.0)).ang_vel(v(2.0, 2.0, 0.0)));
	scene.join(Constraint::hinge(post, b, UnitVector::z_axis(), None).with_anchors(Point::origin(), bar_end(-1.0)));

	let mut lowest = f32::MAX;
	for step in 0..180 {
		scene.run(1);
		let body = scene.body(b);
		assert!((body.to_world(bar_end(-1.0)) - pivot).length() <= 0.05, "step {step}");
		assert!(body.orientation.rotate_vector(Vector::<WorldSpace>::new(0.0, 0.0, 1.0)).z() >= 0.999, "step {step}");
		lowest = lowest.min(body.position.y());
	}
	assert!(lowest <= pivot.y() - 0.45);
}

#[test]
fn jointed_bodies_overlap_freely_and_collide_again_once_let_go() {
	let mut scene = Scene::new(1);
	scene.world.gravity = Vector::zero();
	let pivot = pt(0.0, 5.0, 0.0);
	// Two bars that overlap in a cross at the pivot.
	let first = scene.add(bar(pivot));
	let second = scene.add(bar(pivot).ori(hanging()));
	let joint = scene.join(Constraint::ball(first, second, UnitVector::x_axis(), None, None));
	scene.run(30);
	assert_point_near(scene.body(first).position, pivot, 1e-4);
	assert_point_near(scene.body(second).position, pivot, 1e-4);

	scene.delete(joint);
	scene.run(30);
	assert!((scene.body(second).position - scene.body(first).position).length() > 0.05);
}

#[test]
fn a_joint_keeps_a_fast_turning_bar_attached_without_speeding_it_up() {
	let spin = 12.0;
	let joints: [fn(Handle, Handle, UnitVector<LocalSpace>) -> Constraint; 3] = [
		|post, bar, _| Constraint::hinge(post, bar, UnitVector::z_axis(), None),
		|post, bar, axis| Constraint::constant_velocity(post, bar, axis, None),
		|post, bar, axis| Constraint::ball(post, bar, axis, None, None),
	];
	for joint in joints {
		let (mut scene, bar, pivot) =
			make_jointed_bar(Orientation::identity(), v(0.0, spin * 0.5, 0.0), v(0.0, 0.0, spin), joint);
		scene.world.gravity = Vector::zero();
		for _ in 0..120 {
			scene.run(1);
			let body = scene.body(bar);
			let apart = (body.to_world(bar_end(-1.0)) - pivot).length();
			assert!(apart <= 0.003, "apart={apart}");
		}
		let turning = scene.body(bar).angular_velocity.length();
		assert!(turning <= spin, "turning={turning}");
	}
}

#[test]
fn a_hinge_stops_at_either_end_of_its_limit() {
	for (toward, stop) in [(1.0, -0.5), (-1.0, 0.5)] {
		let mut scene = Scene::new(1);
		let pivot = pt(0.0, 5.0, 0.0);
		let (post, b) = (scene.add(fixed_pt(pivot)), scene.add(bar(pivot + v(0.5, 0.0, 0.0))));
		let axis = lv(0.0, 0.0, toward).normalized().unwrap();
		let limit = Radians::new(-0.5)..=Radians::new(0.5);
		scene.join(Constraint::hinge(post, b, axis, Some(limit)).with_anchors(Point::origin(), bar_end(-1.0)));
		scene.run(240);

		let body = scene.body(b);
		assert_near(turn_about_z(body) * toward, stop, 0.03);
		assert!(body.angular_velocity.length() <= 0.05);
		assert!((body.to_world(bar_end(-1.0)) - pivot).length() <= 0.03);
	}
}

#[test]
fn a_hinge_with_elasticity_bounces_off_either_end_of_its_limit_until_it_is_slow() {
	const SPIN: f32 = 4.0;
	for (toward, elasticity) in [(1.0, 0.5), (-1.0, 0.5), (1.0, 1.0)] {
		let mut scene = Scene::new(1);
		scene.world.gravity = Vector::zero();
		let post = scene.add(fixed_pt(Point::origin()));
		let spin = v(0.0, 0.0, SPIN * toward);
		let b = scene.add(bar(pt(0.5, 0.0, 0.0)).vel(v(0.0, SPIN * 0.5 * toward, 0.0)).ang_vel(spin));
		let hinge = Constraint::hinge(post, b, UnitVector::z_axis(), Some(Radians::new(-0.5)..=Radians::new(0.5)));
		scene.join(hinge.with_anchors(Point::origin(), bar_end(-1.0)).with_elasticity(elasticity));

		let (mut before, mut bounces) = (SPIN * toward, 0);
		for _ in 0..600 {
			scene.run(1);
			let (spin, turned) = (scene.body(b).angular_velocity.z(), turn_about_z(scene.body(b)));
			assert!(turned.abs() <= 0.502, "turned={turned}");
			// A body that has stopped can have a little speed left, which is no bounce.
			if spin.abs() < 0.02 {
				continue;
			}
			if spin * before < 0.0 {
				// It turns back in the step that would take it past the limit, so it ends that step no further from it than
				// the way of a step there and one back, with its share of the speed.
				assert!(turned.abs() > 0.5 - 2.0 * SPIN * FRAME_DT && turned * before > 0.0, "turned={turned}");
				assert_near(-spin / before, elasticity, 0.05);
				bounces += 1;
			} else {
				// Nothing brakes it between the limits, so it keeps what the bounce gave it.
				assert!(spin.abs() < 0.5 || spin / before > 0.97, "slowed from {before} to {spin}");
			}
			before = spin;
		}
		// Halving the speed leaves 2, 1, and about 0.5 radians a second, which is too slow to bounce again.
		if elasticity == 1.0 {
			assert!(bounces > 10, "bounces={bounces}");
		} else {
			assert!((2..=4).contains(&bounces), "bounces={bounces}");
			assert!(scene.body(b).angular_velocity.length() < 0.02);
			assert_near(turn_about_z(scene.body(b)).abs(), 0.5, 0.01);
		}
	}
}

#[test]
fn friction_brings_a_joint_to_rest_as_fast_as_its_torque_can() {
	const SPIN: f32 = 4.0;
	const BRAKE: f32 = 2.0;
	let joints: [fn(Handle, Handle) -> Constraint; 2] = [
		|post, bar| Constraint::hinge(post, bar, UnitVector::z_axis(), None),
		|post, bar| Constraint::ball(post, bar, UnitVector::x_axis(), None, None),
	];
	for joint in joints {
		let mut scene = Scene::new(1);
		scene.world.gravity = Vector::zero();
		let post = scene.add(fixed_pt(Point::origin()));
		let b = scene.add(bar(pt(0.5, 0.0, 0.0)).vel(v(0.0, SPIN * 0.5, 0.0)).ang_vel(v(0.0, 0.0, SPIN)));
		// The bar weighs 1 kg, so about the pin its inertia is its own and that of its middle half a meter away.
		let inertia = (0.7 * 0.7 + 0.1 * 0.1) / 12.0 + 0.5 * 0.5;
		let friction = BRAKE * inertia;
		scene.join(joint(post, b).with_anchors(Point::origin(), bar_end(-1.0)).with_friction(friction));

		scene.run(60);
		assert_near(scene.body(b).angular_velocity.z(), SPIN - BRAKE, 0.2);
		scene.run(90);
		assert!(scene.body(b).angular_velocity.length() < 0.02, "{:?}", scene.body(b).angular_velocity);
	}
}

#[test]
fn friction_holds_a_hinge_against_what_turns_it_less_hard() {
	// Gravity turns the level bar with its weight, 1 kg, half a meter from the pin.
	let load = Scene::new(1).world.gravity.length() * 0.5;
	for (friction, holds) in [(load * 1.2, true), (load * 0.8, false)] {
		let mut scene = Scene::new(1);
		let pivot = pt(0.0, 5.0, 0.0);
		let (post, b) = (scene.add(fixed_pt(pivot)), scene.add(bar(pivot + v(0.5, 0.0, 0.0))));
		let hinge = Constraint::hinge(post, b, UnitVector::z_axis(), None);
		scene.join(hinge.with_anchors(Point::origin(), bar_end(-1.0)).with_friction(friction));
		scene.run(120);
		assert_eq!(turn_about_z(scene.body(b)).abs() < 0.05, holds, "turned={}", turn_about_z(scene.body(b)));
	}
}

#[test]
fn a_hinge_keeps_its_bodies_turned_as_they_were_when_it_first_held_them() {
	let mut scene = Scene::new(1);
	let pivot = pt(0.0, 5.0, 0.0);
	let post = scene.add(fixed_pt(pivot));
	let turned = rot([0.0, 0.8, 0.0]);
	let b = scene.add(bar(pivot + turned.rotate_vector(v(0.5, 0.0, 0.0))).ori(turned));
	let locked = Radians::new(0.0)..=Radians::new(0.0);
	scene.join(Constraint::hinge(post, b, UnitVector::z_axis(), Some(locked)).with_anchors(Point::origin(), bar_end(-1.0)));
	scene.run(240);

	let body = scene.body(b);
	assert!(body.orientation.dot(turned).abs() >= 0.9998);
	assert!((body.to_world(bar_end(-1.0)) - pivot).length() <= 0.03);
}

#[test]
fn a_limb_of_hinged_bars_bends_no_further_than_the_limits_of_its_hinges() {
	let mut scene = Scene::new(1);
	let pivot = pt(0.0, 5.0, 0.0);
	let mut bars = Vec::new();
	let (mut prev, mut end) = (scene.add(fixed_pt(pivot)), Point::origin());
	for i in 0..3 {
		let h = scene.add(bar(pivot + v(0.5 + i as f32, 0.0, 0.0)));
		let limit = Radians::new(-0.3)..=Radians::new(0.3);
		scene.join(Constraint::hinge(prev, h, UnitVector::z_axis(), Some(limit)).with_anchors(end, bar_end(-1.0)));
		bars.push(h);
		(prev, end) = (h, bar_end(1.0));
	}
	scene.run(300);

	let (mut prev_angle, mut joint) = (0.0, pivot);
	for h in bars {
		let body = scene.body(h);
		assert_near(turn_about_z(body) - prev_angle, -0.3, 0.04);
		assert!((body.to_world(bar_end(-1.0)) - joint).length() <= 0.03);
		assert!(body.linear_velocity.length() <= 0.05);
		(prev_angle, joint) = (turn_about_z(body), body.to_world(bar_end(1.0)));
	}
}

#[test]
fn a_limb_of_hinged_bars_that_falls_on_the_ground_comes_to_rest_in_one_piece() {
	let mut scene = Scene::new(1);
	scene.add(ground().friction(0.5));
	let (lean, foot) = (rot([0.0, 0.0, 0.9]), pt(-1.0, 1.6, 0.0));
	let mut bars: Vec<Handle> = Vec::new();
	for i in 0..3 {
		let h = scene.add(bar(foot + lean.rotate_vector(v(0.5 + i as f32, 0.0, 0.0))).ori(lean));
		if let Some(&prev) = bars.last() {
			let limit = Radians::new(-0.5)..=Radians::new(0.5);
			scene.join(Constraint::hinge(prev, h, UnitVector::z_axis(), Some(limit)).with_anchors(bar_end(1.0), bar_end(-1.0)));
		}
		bars.push(h);
	}
	scene.run(360);

	for pair in bars.windows(2) {
		let (a, b) = (scene.body(pair[0]), scene.body(pair[1]));
		assert!((b.to_world(bar_end(-1.0)) - a.to_world(bar_end(1.0))).length() <= 0.03);
		assert!((turn_about_z(b) - turn_about_z(a)).abs() <= 0.53);
	}
	for h in bars {
		assert_near(scene.height(h), 1.05, 0.02);
		assert!(scene.body(h).linear_velocity.length() <= 0.05);
	}
}

#[test]
fn ball_and_constant_velocity_joints_let_their_body_lean_any_way_and_only_a_ball_joint_lets_it_twist() {
	let (hang, knock, spin) = (hanging(), v(1.5, 0.0, 1.5), v(0.0, 6.0, 0.0));
	for ball in [false, true] {
		let joint = |p, b, a| if ball { Constraint::ball(p, b, a, None, None) } else { Constraint::constant_velocity(p, b, a, None) };
		let (mut scene, b, pivot) = make_jointed_bar(hang, knock, spin, joint);

		let mut furthest = [0.0f32; 2];
		for step in 0..180 {
			scene.run(1);
			let body = scene.body(b);
			assert!((body.to_world(bar_end(-1.0)) - pivot).length() <= 0.05, "step {step}");
			assert!(ball || twist(body, hang).abs() <= 0.03, "step {step}");
			furthest = [furthest[0].max(body.position.x().abs()), furthest[1].max(body.position.z().abs())];
		}
		assert!(furthest[0] >= 0.15 && furthest[1] >= 0.15);
		let body = scene.body(b);
		let length = body.orientation.rotate_vector(Vector::<WorldSpace>::new(1.0, 0.0, 0.0));
		assert!(!ball || body.angular_velocity.dot(length).abs() >= 5.0);
	}
}

#[test]
fn a_joint_leans_a_bar_down_until_its_limit_or_its_resistance_holds_it() {
	let limited = |p, b, a| Constraint::constant_velocity(p, b, a, Some(Radians::new(0.5)));
	let resisted = |stiffness| move |p, b, a| Constraint::ball(p, b, a, None, None).with_resistance(Resistance::Linear { stiffness });
	let cases: [(&dyn Fn(Handle, Handle, UnitVector<LocalSpace>) -> Constraint, f32, f32); 3] = [
		(&limited, 0.5, 0.03),
		(&resisted(10.0), 1.21, 0.05),
		(&resisted(40.0), 0.39, 0.05),
	];
	for (joint, stop, tol) in cases {
		let level = Orientation::identity();
		let (mut scene, b, pivot) = make_jointed_bar(level, Vector::zero(), Vector::zero(), joint);
		scene.run(240);
		let body = scene.body(b);
		assert_near(lean(body, level), stop, tol);
		assert!(body.position.y() < pivot.y() && body.position.z().abs() <= 0.01);
		assert!(body.angular_velocity.length() <= 0.05);
		assert!((body.to_world(bar_end(-1.0)) - pivot).length() <= 0.03);
	}
}

#[test]
fn a_constant_velocity_joint_stops_its_body_as_far_to_every_side() {
	let level = Orientation::identity();
	let (mut scene, b, _) = make_jointed_bar(level, v(0.0, 0.0, 3.0), Vector::zero(), |p, b, a| {
		Constraint::constant_velocity(p, b, a, Some(Radians::new(0.5)))
	});
	let (mut furthest, mut aside) = (0.0f32, 0.0f32);
	for _ in 0..300 {
		scene.run(1);
		let body = scene.body(b);
		let angle = lean(body, level);
		assert!(angle <= 0.55, "lean={angle}");
		furthest = furthest.max(angle);
		aside = aside.max(body.position.z().abs());
	}
	assert!(furthest >= 0.47 && aside >= 0.15);
}

#[test]
fn a_ball_joint_stops_its_body_at_its_limits() {
	for (spin, stop) in [(6.0, 0.6), (-6.0, -0.4)] {
		let level = Orientation::identity();
		let joint = |p, b, a| Constraint::ball(p, b, a, Some(Radians::new(0.5)), Some(Radians::new(-0.4)..=Radians::new(0.6)));
		let (mut scene, b, pivot) = make_jointed_bar(level, Vector::zero(), v(spin, 0.0, 0.0), joint);

		let mut furthest = 0.0f32;
		for _ in 0..240 {
			scene.run(1);
			let t = twist(scene.body(b), level);
			if t.abs() > furthest.abs() { furthest = t; }
		}
		assert_near(furthest, stop, 0.03);
		assert_near(lean(scene.body(b), level), 0.5, 0.03);
		assert!((scene.body(b).to_world(bar_end(-1.0)) - pivot).length() <= 0.03);
	}
}

#[test]
fn a_ragdoll_that_falls_over_comes_to_rest_on_the_ground_in_one_piece() {
	let mut scene = Scene::new(1);
	scene.add(ground().friction(0.5));
	let place = |x: f32, y: f32| pt(x, 1.02 + y, 0.0);
	let axis = |a: Vector<LocalSpace>| a.normalized().unwrap();
	let (x, y) = (lv(1.0, 0.0, 0.0), lv(0.0, 1.0, 0.0));

	let torso = scene.add(part(place(0.0, 1.3), [0.2, 0.3, 0.1], 10.0).vel(v(0.5, 0.0, 1.5)));
	let mut parts = vec![torso];
	let mut joints = Vec::new();
	let mut join = |scene: &mut Scene, at: Point, joint: Constraint| {
		let [a, b] = joint.bodies();
		let anchor = |h| Point::<LocalSpace>::origin() + Vector::from_array((at - scene.body(h).position).to_array());
		scene.join(joint.with_anchors(anchor(a), anchor(b)));
		joints.push((a, b, at));
	};

	let head = scene.add(part(place(0.0, 1.8), [0.1, 0.1, 0.1], 4.0));
	parts.push(head);
	join(&mut scene, place(0.0, 1.65), Constraint::ball(torso, head, axis(y), Some(Radians::new(0.4)), Some(Radians::new(-0.5)..=Radians::new(0.5))));

	for side in [-1.0, 1.0] {
		let upper = scene.add(part(place(side * 0.5, 1.5), [0.15, 0.05, 0.05], 2.0));
		let fore = scene.add(part(place(side * 0.9, 1.5), [0.15, 0.05, 0.05], 2.0));
		let thigh = scene.add(part(place(side * 0.1, 0.7), [0.05, 0.2, 0.05], 2.0));
		let shin = scene.add(part(place(side * 0.1, 0.2), [0.05, 0.2, 0.05], 2.0));
		parts.extend([upper, fore, thigh, shin]);

		let bend = || Some(Radians::new(0.0)..=Radians::new(1.4));
		join(&mut scene, place(side * 0.275, 1.5), Constraint::ball(torso, upper, axis(x * side), Some(Radians::new(1.2)), Some(Radians::new(-0.6)..=Radians::new(0.6))));
		join(&mut scene, place(side * 0.7, 1.5), Constraint::hinge(upper, fore, axis(y), bend()));
		join(&mut scene, place(side * 0.1, 0.95), Constraint::constant_velocity(torso, thigh, axis(-y), Some(Radians::new(1.0))));
		join(&mut scene, place(side * 0.1, 0.45), Constraint::hinge(thigh, shin, axis(x), bend()));
	}

	let reaches: Vec<[Vector; 2]> = joints.iter().map(|&(a, b, at)| [a, b].map(|h| at - scene.body(h).position)).collect();
	let furthest_apart = |scene: &Scene| {
		joints.iter().zip(&reaches).map(|(&(a, b, _), r)| {
			let [pa, pb] = [(a, r[0]), (b, r[1])].map(|(h, reach)| {
				let body = scene.body(h);
				body.position + body.orientation.rotate_vector(reach)
			});
			(pb - pa).length()
		}).fold(0.0, f32::max)
	};

	let mut furthest_ever = 0.0f32;
	for _ in 0..480 {
		scene.run(1);
		furthest_ever = furthest_ever.max(furthest_apart(&scene));
	}
	assert!(furthest_ever <= 0.1 && furthest_apart(&scene) <= 0.03);
	for h in parts {
		let b = scene.body(h);
		assert!((1.03..=1.25).contains(&b.position.y()) && b.linear_velocity.length() <= 0.05);
	}
}

#[test]
fn a_joint_with_resistance_lets_its_body_turn_back() {
	let swing = |stiffness: f32| {
		let hang = hanging();
		let joint = |p, b, a| Constraint::ball(p, b, a, None, None).with_resistance(Resistance::Linear { stiffness });
		let (mut scene, b, _) = make_jointed_bar(hang, v(2.0, 0.0, 0.0), Vector::zero(), joint);
		let mut furthest = 0.0f32;
		for _ in 0..600 {
			scene.run(1);
			furthest = furthest.max(lean(scene.body(b), hang));
		}
		(furthest, lean(scene.body(b), hang))
	};
	let (free, _) = swing(0.0);
	let (furthest, last) = swing(5.0);
	assert!(furthest <= free - 0.1 && last <= 0.05);
}

#[test]
fn a_body_that_has_come_to_rest_sleeps_where_it_lies() {
	let mut scene = Scene::on_ground(1);
	let dropped = scene.spawn_box(pt(0.0, 3.0, 0.0));
	assert_eq!(scene.run(30), [dropped]);
	scene.run_to_rest(4);

	let at_rest = scene.body(dropped).position;
	assert_near(at_rest.y(), 0.5, 0.01);
	assert_eq!(scene.body(dropped).linear_velocity.length(), 0.0);
	assert!(scene.run(600).is_empty());
	assert_eq!(scene.body(dropped).position, at_rest);
}

#[test]
fn a_body_that_keeps_moving_stays_awake_however_slow_it_is_where_it_turns() {
	let mut scene = Scene::on_ground(1);
	let ball = scene.spawn(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)).with_velocity(v(0.3, 0.0, 0.0)), pt(-10.0, 0.5, 0.0));
	let post = scene.spawn(Body::new(BodyTypes::Static, Shapes::sphere(0.05)), pt(0.0, 6.0, 0.0));
	let b = scene.spawn(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.1)), pt(1.0, 6.0, 0.0));
	scene.rod(post, b, 1.0);

	for second in 1..=20 {
		assert_eq!(scene.run(60), [ball, b], "after {second}s");
	}
	assert!(scene.body(ball).position.x() >= -8.0);
}

#[test]
fn a_body_that_lands_on_a_sleeping_body_pushes_it_no_further_than_one_that_is_awake() {
	let lowest = |sleeps: bool| {
		let mut scene = Scene::on_ground(1);
		scene.world.set_sleeping(sleeps);
		let lower = scene.spawn_box(pt(0.0, 0.5, 0.0));
		scene.run(240);
		assert_eq!(scene.run(1).is_empty(), sleeps);

		let upper = scene.spawn_box(pt(0.0, 3.0, 0.0));
		let mut min_y = f32::MAX;
		for _ in 0..120 {
			scene.run(1);
			min_y = min_y.min(scene.height(lower));
		}
		assert_near(scene.height(upper), 1.5, 0.02);
		min_y
	};
	let (awake, asleep) = (lowest(false), lowest(true));
	assert!(awake >= 0.48 && asleep >= awake - 0.002, "awake={awake} asleep={asleep}");
}

#[test]
fn a_body_that_comes_into_a_sleeping_body_moves_it() {
	let comers = [
		(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)).with_velocity(v(10.0, 0.0, 0.0)), pt(-4.0, 0.5, 0.0), 1.0),
		(Body::new(BodyTypes::Static, Shapes::cube(v(0.5, 2.0, 2.0))), pt(-0.9, 2.0, 0.0), 0.09),
	];
	for (body, at, moved) in comers {
		let mut scene = Scene::on_ground(1);
		let lying = scene.spawn_box(pt(0.0, 0.5, 0.0));
		scene.run_to_rest(4);
		scene.spawn(body, at);
		scene.run(120);
		assert!(scene.body(lying).position.x() >= moved);
	}
}

#[test]
fn sleeping_bodies_fall_when_what_they_lie_on_is_pushed_moved_or_deleted() {
	let cases: [(&str, fn(&mut Scene, Handle)); 3] = [
		("pushed", |s, h| assert!(s.world.apply_impulse(h, v(30.0, 0.0, 0.0)))),
		("moved", |s, h| s.place(h, pt(4.0, 3.0, 0.0))),
		("deleted", |s, h| s.delete(h)),
	];
	for (case, disturb) in cases {
		let mut scene = Scene::on_ground(1);
		let [lower, upper] = [0.5, 1.5].map(|y| scene.spawn_box(pt(0.0, y, 0.0)));
		scene.run_to_rest(6);
		disturb(&mut scene, lower);
		scene.run(120);

		assert!(scene.height(upper) <= 1.0, "{case}: y={}", scene.height(upper));
		if case == "moved" {
			assert_near(scene.body(lower).position.y(), 0.5, 0.02);
			assert_near(scene.body(lower).position.x(), 4.0, 0.02);
			assert_near(scene.height(upper), 0.5, 0.02);
		}
	}
}

#[test]
fn a_transform_that_moves_nothing_wakes_nothing() {
	let mut scene = Scene::on_ground(1);
	let lying = scene.spawn_box(pt(0.0, 0.5, 0.0));
	scene.run_to_rest(4);

	let (body, g) = (scene.body(lying), scene.ground);
	let at_rest = Transform::new(body.position, body.scale, body.orientation);
	for _ in 0..10 {
		scene.authoring.send(TransformationUpdate::new(lying, at_rest.clone()));
		scene.place(g, pt(0.0, -1.0, 0.0));
		assert!(scene.run(1).is_empty());
	}
}

#[test]
fn constraints_wake_the_sleeping_bodies_that_they_take_hold_of_or_let_go() {
	let mut scene = Scene::on_ground(1);
	let post = scene.spawn(Body::new(BodyTypes::Static, Shapes::sphere(0.05)), pt(0.0, 6.0, 0.0));
	let b = scene.spawn(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.1)), pt(0.0, 5.0, 0.0));
	let rod = scene.rod(post, b, 1.0);
	let lying = scene.spawn_box(pt(3.0, 0.5, 0.0));
	scene.run_to_rest(4);
	assert_near(scene.height(b), 5.0, 0.01);

	let lift = scene.rod(post, lying, 5.0);
	scene.run(120);
	assert!(scene.height(lying) >= 0.7);

	scene.delete(lift);
	scene.delete(rod);
	scene.run(180);
	assert!(scene.height(b) <= 0.2 && scene.height(lying) <= 0.6);
}

#[test]
fn a_body_does_not_sleep_while_a_body_that_touches_it_moves() {
	let mut scene = Scene::on_ground(1);
	let plank = scene.spawn(Body::new(BodyTypes::Dynamic, Shapes::cube(v(6.0, 0.25, 1.0))).with_mass(50.0), pt(0.0, 0.25, 0.0));
	let ball = scene.spawn(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.25)).with_velocity(v(2.0, 0.0, 0.0)), pt(-5.5, 0.75, 0.0));

	for _ in 0..4 {
		let moved = scene.run(60);
		assert!(moved.contains(&plank) && moved.contains(&ball));
	}
	assert!(scene.body(plank).position.x().abs() <= 0.5);

	scene.run(300);
	assert!(scene.body(ball).position.x() >= 7.0);
	assert_eq!(scene.run(1), [ball]);
}

#[test]
fn bodies_that_a_moving_body_has_left_sleep_while_it_moves_on_the_others() {
	let mut scene = Scene::on_ground(1);
	let row: Vec<Handle> = (0..12).map(|i| scene.spawn_box(pt(i as f32 - 5.5, 0.5, 0.0))).collect();
	scene.run_to_rest(4);
	let ball = scene.spawn(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.25)).with_velocity(v(2.0, 0.0, 0.0)), pt(-5.5, 1.25, 0.0));

	let moved = scene.run(180);
	assert!(moved.contains(&ball));
	assert!((-2.5..=2.5).contains(&scene.body(ball).position.x()));
	assert!(row[..3].iter().all(|h| !moved.contains(h)));
}

#[test]
fn a_world_that_keeps_its_bodies_awake_simulates_them_all() {
	let mut scene = Scene::on_ground(1);
	let lying = scene.spawn_box(pt(0.0, 0.5, 0.0));
	scene.run_to_rest(4);

	scene.world.set_sleeping(false);
	for _ in 0..3 {
		assert_eq!(scene.run(60), [lying]);
	}
	assert_near(scene.height(lying), 0.5, 0.01);

	scene.world.set_sleeping(true);
	scene.run_to_rest(2);
}

#[test]
fn sleeping_bodies_wake_the_same_on_any_number_of_lanes() {
	let woken_pile = |lanes: usize| {
		let mut scene = Scene::on_ground(lanes);
		let mut boxes = Vec::new();
		for i in 0..CROWD_SIDE * CROWD_SIDE {
			let pos = pt((i % CROWD_SIDE) as f32 * 1.02 - 8.0, 0.5, (i / CROWD_SIDE) as f32 * 1.02 - 8.0);
			boxes.push(scene.spawn_box(pos));
			if i % 5 == 0 {
				boxes.push(scene.spawn_box(pos + v(0.0, 1.0, 0.0)));
			}
		}
		scene.run_to_rest(10);
		let ball = Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)).with_mass(20.0).with_velocity(v(15.0, 0.0, 4.0));
		boxes.push(scene.spawn(ball, pt(-12.0, 0.5, -3.0)));
		scene.run(90);
		boxes.iter().map(|h| scene.body(*h).position).collect::<Vec<_>>()
	};
	let on_one = woken_pile(1);
	assert!(on_one.iter().filter(|p| p.y() > 0.6 || p.y() < 0.4).count() >= 10);
	for lanes in [2, 4] {
		assert_eq!(woken_pile(lanes), on_one, "on {lanes} lanes");
	}
}

#[test]
fn boxes_stacked_on_a_slope_that_friction_holds_them_on_stay_where_they_are() {
	let tilt = rot([0.0, 0.0, -0.125]);
	let g = ground().friction(0.5).ori(tilt).rotates(true);
	let up = tilt.rotate_vector(Vector::<WorldSpace>::new(0.0, 1.0, 0.0));
	let boxes = (0..2).map(|layer| rot_box(Point::origin() + up * (1.5 + layer as f32)).ori(tilt));
	let mut scene = Scene::with_bodies(std::iter::once(g).chain(boxes).collect());
	scene.world.set_sleeping(false);
	scene.run(120);
	let settled: Vec<Point> = scene.world.bodies.all().iter().map(|b| b.position).collect();
	scene.run(600);

	for (b, s) in scene.world.bodies.all().iter().zip(settled).skip(1) {
		assert!((b.position - s).length() <= 0.01);
	}
}

#[test]
fn a_kinematic_body_stops_one_skin_short_of_a_wall_in_its_way_and_publishes_where_it_stopped() {
	let mut scene = Scene::new(1);
	scene.spawn_wall(0);
	let walker = scene.spawn(character(false), Point::origin());
	scene.run(1);

	scene.place(walker, pt(5.0, 0.0, 0.0));
	assert_eq!(scene.run(1), [walker]);
	let stopped = scene.body(walker).position;
	assert_near(stopped.x(), BEFORE_WALL, 0.002);
	assert_eq!((stopped.y(), stopped.z()), (0.0, 0.0));

	scene.place(walker, pt(5.0, 0.0, 0.0));
	assert_eq!(scene.run(1), [walker]);
	assert_eq!(scene.body(walker).position, stopped);
}

#[test]
fn a_kinematic_body_slides_along_a_wall_it_meets_at_an_angle() {
	let mut scene = Scene::new(1);
	scene.spawn_wall(0);
	let walker = scene.spawn(character(false), Point::origin());
	scene.run(1);

	scene.place(walker, pt(3.0, 0.0, 3.0));
	scene.run(1);
	let slid = scene.body(walker).position;
	assert_near(slid.x(), BEFORE_WALL, 0.01);
	assert_near(slid.z(), 3.0, 0.001);
}

#[test]
fn a_kinematic_body_sent_into_an_inside_corner_passes_through_neither_wall() {
	let mut scene = Scene::new(1);
	scene.spawn_wall(0);
	scene.spawn_wall(2);
	let walker = scene.spawn(character(false), Point::origin());
	scene.run(1);

	for target in [pt(3.0, 0.0, 3.0), pt(3.0, 0.0, 2.0), pt(2.0, 0.0, 3.0)] {
		scene.place(walker, target);
		scene.run(1);
		let at = scene.body(walker).position;
		assert!(at.x() + 0.35 <= 1.75 && at.z() + 0.35 <= 1.75, "at {at:?}");
	}
}

#[test]
fn a_body_that_a_kinematic_body_pushes_keeps_moving_once_the_push_ends() {
	const WALK: f32 = 2.0;
	let mut scene = Scene::new(1);
	scene.world.gravity = Vector::zero();
	// A door 1 m wide on a pin at the origin, and a character that walks into its middle and stops.
	let post = scene.add(fixed_pt(Point::origin()));
	let door = scene.add(part(pt(0.5, 0.0, 0.0), [0.45, 1.0, 0.04], 20.0));
	scene.join(Constraint::hinge(post, door, UnitVector::y_axis(), None).with_anchors(Point::origin(), bar_end(-1.0)));
	let walker = scene.spawn(character(false), pt(0.6, -0.9, 1.0));
	scene.run(1);
	for step in 1..=30 {
		scene.place(walker, pt(0.6, -0.9, 1.0 - WALK * FRAME_DT * step as f32));
		scene.run(1);
	}
	let turn = |scene: &Scene| scene.body(door).orientation.to_rotation_vector::<WorldSpace>().y();

	let let_go = turn(&scene);
	scene.run(30);
	let (halfway, speed) = (turn(&scene), scene.body(door).angular_velocity.length());
	scene.run(30);
	// The push turned the door about as fast as the character walked past its pin, and only the
	// little speed that a joint loses as it turns is gone since.
	assert!((WALK..WALK * 2.5).contains(&speed), "speed={speed}");
	assert!(halfway - let_go > 0.4, "from {let_go} to {halfway}");
	assert!(scene.body(door).angular_velocity.length() > speed * 0.9, "slowed from {speed}");
	// The character stopped, so it has no speed left to push with.
	assert_eq!(scene.body(walker).linear_velocity, Vector::zero());
}

#[test]
fn a_kinematic_body_with_gravity_falls_to_the_ground_and_one_without_stays() {
	let mut scene = Scene::on_ground(1);
	let falling = scene.spawn(character(true), pt(0.0, 2.0, 0.0));
	let floating = scene.spawn(character(false), pt(3.0, 2.0, 0.0));
	scene.run(120);

	assert_near(scene.height(falling), SKIN, 0.002);
	assert_eq!(scene.height(floating), 2.0);
	assert!(scene.run(10).is_empty());
}

#[test]
fn a_kinematic_body_with_gravity_walks_off_a_ledge_and_falls() {
	let mut scene = Scene::on_ground(1);
	scene.spawn(Body::new(BodyTypes::Static, Shapes::cube(v(1.0, 0.5, 1.0))), pt(0.0, 0.5, 0.0));
	let walker = scene.spawn(character(true), pt(0.0, 1.0, 0.0));
	scene.place(walker, pt(0.0, 0.9, 0.0));
	scene.run(10);
	assert_near(scene.height(walker), 1.0 + SKIN, 0.002);

	scene.place(walker, pt(3.0, scene.height(walker), 0.0));
	scene.run(120);
	assert_near(scene.height(walker), SKIN, 0.002);
	assert_eq!(scene.body(walker).position.x(), 3.0);
}

#[test]
fn a_kinematic_body_is_placed_where_its_first_transform_says_and_moves_out_of_what_it_is_in() {
	let mut scene = Scene::new(1);
	scene.spawn(Body::new(BodyTypes::Static, Shapes::cube(v(0.5, 0.5, 0.5))), pt(0.0, 1.0, 0.0));
	let walker = scene.spawn(character(false), pt(0.2, 0.0, 0.0));
	scene.run(1);
	assert_eq!(scene.body(walker).position, pt(0.2, 0.0, 0.0));
	assert!(overlap(&scene.world) > 0.0);

	scene.place(walker, pt(0.3, 0.0, 0.0));
	scene.run(1);
	assert_eq!(overlap(&scene.world), 0.0);
}

#[test]
fn zero_and_negative_dt_skip_simulation_without_nan_or_panic() {
	let mut scene = Scene::on_ground(1);
	let ball = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)).with_velocity(v(3.0, -2.0, 0.0)),
		pt(0.0, 0.4, 0.0),
	);
	let walker = scene.spawn(character(true), pt(2.0, 2.0, 0.0));
	// Adopt bodies and initial placements on a zero-dt update without advancing motion.
	scene.run_dt(MediaTime::ZERO, 1);
	let initial_ball = scene.body(ball).position;
	let initial_walker = scene.body(walker).position;

	scene.place(walker, pt(5.0, 2.0, 0.0));
	for dt in [MediaTime::ZERO, MediaTime::from_seconds_f32(-FRAME_DT)] {
		let moved = scene.run_dt(dt, 1);
		assert!(moved.is_empty(), "dt={dt:?} should not step dynamic or kinematic bodies");
		assert_eq!(scene.body(ball).position, initial_ball);
		assert_eq!(scene.body(walker).position, initial_walker);
		assert!(math::is_finite(scene.body(ball).position));
		assert!(scene.body(ball).linear_velocity.length().is_finite());
	}
	// Ray queries are still answered on zero-dt updates.
	let query = scene
		.queries
		.create(RayQuery::segment(pt(0.0, 5.0, 0.0), pt(0.0, -5.0, 0.0)).unwrap());
	scene.run_dt(MediaTime::ZERO, 1);
	let answer = scene.responses.read().expect("ray query answered on zero dt");
	assert_eq!(answer.data().query(), query);
	assert!(answer.data().hit().is_some());
}

#[test]
fn invalid_friction_elasticity_mass_and_shapes_never_poison_the_world() {
	let mut scene = Scene::on_ground(1);
	let bad_material = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::cube(v(0.5, 0.5, 0.5)))
			.with_friction(-2.0)
			.with_elasticity(f32::NAN)
			.with_velocity(v(4.0, -2.0, 0.0)),
		pt(0.0, 0.45, 0.0),
	);
	let nan_friction = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5))
			.with_friction(f32::NAN)
			.with_rolling_friction(f32::NAN)
			.with_elasticity(-3.0),
		pt(2.0, 0.45, 0.0),
	);
	let zero_capsule = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::capsule(0.0, 0.0, Point::origin())),
		pt(-2.0, 1.0, 0.0),
	);
	let zero_mass = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)).with_mass(0.0),
		pt(4.0, 2.0, 0.0),
	);
	let nan_mass = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)).with_mass(f32::NAN),
		pt(6.0, 2.0, 0.0),
	);
	let nan_vel_body = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::sphere(f32::NAN))
			.with_velocity(v(f32::NAN, f32::INFINITY, 0.0)),
		pt(-4.0, 2.0, 0.0),
	);
	// Direct PhysicsBody with negative friction and spinning zero-extent shape to test solver/integrator guards too.
	let direct_zero_spin = scene.add(
		make_body(BodyTypes::Dynamic, Shapes::capsule(0.0, 0.0, Point::origin()))
			.at(pt(-6.0, 1.0, 0.0))
			.ang_vel(v(1.0, 2.0, 3.0))
			.friction(-1.0),
	);

	// Non-finite authored transform and impulse must be rejected cleanly.
	scene.place(bad_material, pt(f32::NAN, 0.0, 0.0));
	assert!(!scene.world.apply_impulse(bad_material, v(f32::NAN, 0.0, 0.0)));

	scene.run(30);

	for handle in [
		bad_material,
		nan_friction,
		zero_capsule,
		zero_mass,
		nan_mass,
		nan_vel_body,
		direct_zero_spin,
	] {
		let body = scene.body(handle);
		assert!(math::is_finite(body.position), "position={:?}", body.position);
		assert!(body.linear_velocity.length().is_finite(), "vel={:?}", body.linear_velocity);
		assert!(body.angular_velocity.length().is_finite(), "ang={:?}", body.angular_velocity);
	}
	// Invalid-mass dynamic bodies behave as static (zero inverse mass) and stay put.
	assert_eq!(scene.body(zero_mass).inv_mass, 0.0);
	assert_eq!(scene.body(nan_mass).inv_mass, 0.0);
	assert_eq!(scene.body(zero_mass).position, pt(4.0, 2.0, 0.0));
}

#[test]
fn huge_finite_mass_falls_under_gravity_without_overflowing() {
	let mut scene = Scene::new(1);
	let heavy = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)).with_mass(3.0e37),
		pt(0.0, 10.0, 0.0),
	);
	scene.run(60);

	let body = scene.body(heavy);
	assert!(math::is_finite(body.position), "position={:?}", body.position);
	assert!(body.linear_velocity.length().is_finite(), "vel={:?}", body.linear_velocity);
	assert!(body.position.y() < 5.0 && body.linear_velocity.y() < -10.0);
}

#[test]
fn invalid_ray_queries_return_no_hit_from_the_world() {
	let mut scene = Scene::on_ground(1);
	scene.run(1);

	let down = math::Ray::new(pt(0.0, 5.0, 0.0), -UnitVector::y_axis());
	let nan_origin = math::Ray::new(pt(f32::NAN, 5.0, 0.0), -UnitVector::y_axis());
	let queries = [
		scene.queries.create(RayQuery::new(nan_origin, 20.0)),
		scene.queries.create(RayQuery::new(down, f32::NAN)),
		scene.queries.create(RayQuery::new(down, -5.0)),
		scene.queries.create(RayQuery::new(down, 20.0).with_radius(f32::NAN)),
		scene.queries.create(RayQuery::new(down, 20.0).with_radius(-1.0)),
		scene.queries.create(RayQuery::new(down, 20.0).with_radius(f32::INFINITY)),
	];
	scene.run(1);

	let answers = scene.responses.to_vec();
	assert_eq!(answers.len(), queries.len());
	assert!(answers.iter().all(|answer| answer.data().hit().is_none()));
}

#[test]
fn kinematic_body_rejects_non_finite_targets_and_stops_at_wall_on_huge_targets() {
	let mut scene = Scene::new(1);
	scene.spawn_wall(0);
	let walker = scene.spawn(character(false), Point::origin());
	scene.run(1);

	// Non-finite target must not move or bypass the wall.
	scene.place(walker, pt(f32::NAN, 0.0, 0.0));
	scene.run(1);
	assert_eq!(scene.body(walker).position, Point::origin());

	// Huge finite target (1e20) must stop cleanly before the wall instead of producing NaN or teleporting past it.
	scene.place(walker, pt(1.0e20, 0.0, 0.0));
	scene.run(1);
	let stopped = scene.body(walker).position;
	assert!(math::is_finite(stopped), "stopped={stopped:?}");
	assert_near(stopped.x(), BEFORE_WALL, 0.01);
}

#[test]
fn invalid_constraints_never_poison_bodies_with_nan() {
	let mut scene = Scene::new(1);
	let first = scene.spawn(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)), pt(0.0, 5.0, 0.0));
	let second = scene.spawn(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)), pt(2.0, 5.0, 0.0));

	scene.join(Constraint::distance(first, second, f32::NAN));
	scene.join(Constraint::distance(first, second, -5.0));
	scene.join(Constraint::distance(first, second, f32::INFINITY));
	scene.join(
		Constraint::distance(first, second, 1.0)
			.with_anchors(Point::new(f32::NAN, 0.0, 0.0), Point::origin()),
	);
	scene.join(Constraint::hinge(
		first,
		second,
		UnitVector::z_axis(),
		Some(Radians::new(1.0)..=Radians::new(-1.0)),
	));
	scene.join(
		Constraint::ball(
			first,
			second,
			UnitVector::x_axis(),
			Some(Radians::new(f32::NAN)),
			Some(Radians::new(f32::NAN)..=Radians::new(1.0)),
		)
		.with_resistance(Resistance::Linear { stiffness: f32::NAN }),
	);
	scene.run(30);

	for handle in [first, second] {
		let body = scene.body(handle);
		assert!(math::is_finite(body.position), "pos={:?}", body.position);
		assert!(body.linear_velocity.length().is_finite(), "vel={:?}", body.linear_velocity);
		assert!(body.angular_velocity.length().is_finite(), "ang={:?}", body.angular_velocity);
	}
}
