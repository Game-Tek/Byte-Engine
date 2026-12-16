use std::f32::consts::FRAC_PI_2;

use math::Orientation;

use super::*;
use crate::{
	core::{factory::Factory, messaging::channel::DefaultChannel},
	simulation::physics::{LocalSpace, Resistance, collider::Shapes, dynabit::kinematic::SKIN},
};

fn test_handle() -> Handle {
	let factory = crate::core::standalone::factory::<()>();
	factory.create(())
}

fn make_world() -> World {
	let body_factory = crate::core::standalone::factory::<Body>();
	let delete_channel = crate::core::standalone::channel();
	World::new(
		body_factory.listener(),
		crate::core::standalone::factory::<Constraint>().listener(),
		delete_channel.listener(),
		crate::core::standalone::factory::<RayQuery>().listener(),
		crate::core::standalone::factory(),
		crate::core::standalone::channel(),
	)
}

fn make_ground_body() -> PhysicsBody {
	PhysicsBody {
		body_type: BodyTypes::Static,
		collision_shape: Shapes::Cube {
			size: Vector::new(4.0, 1.0, 4.0),
		},
		position: math::Point::origin(),
		orientation: Orientation::identity(),
		scale: Scale::identity(),
		linear_velocity: Vector::zero(),
		angular_velocity: Vector::zero(),
		inv_mass: 0.0,
		center_of_mass: math::Point::origin(),
		elasticity: 0.0,
		friction: 0.0,
		rotates: false,
		gravity: true,
		handle: test_handle(),
		rest: Rest::default(),
		driven: None,
	}
}

fn make_dynamic_sphere_body(position: math::Point, linear_velocity: Vector, radius: f32) -> PhysicsBody {
	PhysicsBody {
		body_type: BodyTypes::Dynamic,
		collision_shape: Shapes::Sphere { radius },
		position,
		orientation: Orientation::identity(),
		scale: Scale::identity(),
		linear_velocity,
		angular_velocity: Vector::zero(),
		inv_mass: 1.0,
		center_of_mass: math::Point::origin(),
		elasticity: 0.0,
		friction: 0.0,
		rotates: true,
		gravity: true,
		handle: test_handle(),
		rest: Rest::default(),
		driven: None,
	}
}

/// Advances `world` by `dt` `times` times on one lane, publishing to `transforms`.
fn step(world: &mut World, dt: MediaTime, times: usize, transforms: &DefaultChannel<TransformationUpdate>) {
	let mut alley = Alley::with_parallelism(1);
	// Nothing authors transforms for the bodies of a test.
	let mut authored = crate::core::standalone::channel().listener();
	for _ in 0..times {
		world.update(Time::new(dt, dt), &mut authored, transforms, &mut alley);
	}
}

/// Steps a world of `bodies` for `seconds` at sixty steps a second and returns it.
fn stepped(bodies: Vec<PhysicsBody>, seconds: f32) -> World {
	let mut world = make_world();
	*world.bodies.get_mut() = bodies.into_iter().collect();
	let steps = (seconds * 60.0).round() as usize;
	step(
		&mut world,
		MediaTime::from_seconds_f32(1.0 / 60.0),
		steps,
		&crate::core::standalone::channel(),
	);
	world
}

/// Returns how far the first two bodies of `world` overlap, or zero when they do not touch.
fn overlap(world: &World) -> f32 {
	let mut contacts = Vec::new();
	intersect(
		(world.bodies.all().get_slot(0).expect("first test body"), 0),
		(world.bodies.all().get_slot(1).expect("second test body"), 1),
		0.0,
		&mut contacts,
		&mut ContactScratch::default(),
	);
	contacts.iter().map(|contact| contact.depth).fold(0.0, f32::max)
}

#[test]
fn ray_queries_are_answered_in_order_with_the_first_body_along_each() {
	let (queries, responses) = (
		crate::core::standalone::factory::<RayQuery>(),
		crate::core::standalone::factory::<RayQueryResponse>(),
	);
	let mut listener = responses.listener();
	let mut world = World::new(
		crate::core::standalone::factory::<Body>().listener(),
		crate::core::standalone::factory::<Constraint>().listener(),
		crate::core::standalone::channel().listener(),
		queries.listener(),
		responses,
		crate::core::standalone::channel(),
	);
	// The ground's top is at height one. A static one-meter box hovers over it with its top at 3.5.
	let ground = make_ground_body();
	let mut hovering = make_ground_body();
	hovering.collision_shape = Shapes::cube(Vector::new(0.5, 0.5, 0.5));
	hovering.position = math::Point::new(2.0, 3.0, 0.0);
	let (ground_handle, hovering_handle) = (ground.handle, hovering.handle);
	*world.bodies.get_mut() = [ground, hovering].into_iter().collect();

	let down_from = |x: f32, to: f32| {
		RayQuery::segment(math::Point::new(x, 10.0, 0.0), math::Point::new(x, to, 0.0)).expect("the segment has a length")
	};
	let asked = [
		queries.create(down_from(2.0, -10.0)),
		queries.create(down_from(-2.0, -10.0)),
		queries.create(down_from(-2.0, 2.0)),
	];
	// Nothing moves in the step, which leaves the queries for after it.
	step(
		&mut world,
		MediaTime::from_seconds_f32(1.0 / 60.0),
		1,
		&crate::core::standalone::channel(),
	);

	let answers = listener.to_vec();
	assert_eq!(answers.iter().map(|answer| answer.data().query()).collect::<Vec<_>>(), asked);
	assert!(answers.iter().all(|answer| !asked.contains(&answer.handle())));
	let hits = answers.iter().map(|answer| answer.data().hit()).collect::<Vec<_>>();
	let on_box = hits[0].expect("the ray down onto the box meets it");
	assert_eq!(on_box.body(), hovering_handle);
	assert!((on_box.distance() - 6.5).abs() <= 1e-4, "{on_box:?}");
	assert!(
		(on_box.point() - math::Point::new(2.0, 3.5, 0.0)).length() <= 1e-4,
		"{on_box:?}"
	);
	assert!(
		(on_box.normal().into_vector() - Vector::new(0.0, 1.0, 0.0)).length() <= 1e-4,
		"{on_box:?}"
	);
	let on_ground = hits[1].expect("the ray beside the box meets the ground");
	assert_eq!(on_ground.body(), ground_handle);
	assert!((on_ground.distance() - 9.0).abs() <= 1e-4, "{on_ground:?}");
	assert_eq!(hits[2], None, "the segment ends above the ground");

	// Every query is answered once.
	step(
		&mut world,
		MediaTime::from_seconds_f32(1.0 / 60.0),
		1,
		&crate::core::standalone::channel(),
	);
	assert!(listener.read().is_none());
}

/// Returns a dynamic one-meter box with friction.
fn make_dynamic_box_body(position: math::Point, linear_velocity: Vector) -> PhysicsBody {
	let mut body = make_dynamic_sphere_body(position, linear_velocity, 0.5);
	body.collision_shape = Shapes::Cube {
		size: Vector::new(0.5, 0.5, 0.5),
	};
	body.friction = 0.5;
	body.rotates = false;
	body
}

/// The radius of the capsule [`make_dynamic_character_body`] returns.
const CHARACTER_RADIUS: f32 = 0.3;

/// Returns a dynamic capsule 1.8 meters tall, as a character would use, with its origin at its feet.
fn make_dynamic_character_body(position: math::Point, linear_velocity: Vector) -> PhysicsBody {
	let middle = math::Point::new(0.0, 0.9, 0.0);
	let mut body = make_dynamic_sphere_body(position, linear_velocity, CHARACTER_RADIUS);
	body.collision_shape = Shapes::capsule(CHARACTER_RADIUS, 1.8, middle);
	body.center_of_mass = middle;
	body.rotates = false;
	body
}

#[test]
fn character_capsules_come_to_rest_upright_against_what_stops_them() {
	// The ground's top is one unit up. A wall stands on it with its near face two and a half units ahead of a
	// character, and a capsule that nothing moves stands three units ahead of a ball.
	let mut wall = make_ground_body();
	wall.collision_shape = Shapes::Cube {
		size: Vector::new(0.5, 2.0, 2.0),
	};
	wall.position = math::Point::new(3.0, 3.0, 0.0);
	let mut standing = make_dynamic_character_body(math::Point::new(3.0, 1.0, 0.0), Vector::zero());
	standing.body_type = BodyTypes::Static;
	standing.inv_mass = 0.0;
	let walking = |x: f32, speed: f32| make_dynamic_character_body(math::Point::new(x, 1.0, 0.0), Vector::new(speed, 0.0, 0.0));
	let mut dropped = make_dynamic_character_body(math::Point::new(0.0, 1.5, 0.0), Vector::zero());
	let mut rough_ground = make_ground_body();
	(dropped.friction, rough_ground.friction) = (0.5, 0.5);
	let ball = make_dynamic_sphere_body(math::Point::new(0.0, 1.5, 0.0), Vector::new(2.0, 0.0, 0.0), 0.5);
	// Each case, with its bodies, the slot of the body that stops, and where along x and y it rests. Nothing but the
	// dropped character and its ground has friction, so only what each case names stops a body. Equal masses
	// without elasticity cancel each other's approach, and the ball's center is as high as the capsule's side.
	let cases = [
		("dropped on the ground", vec![rough_ground, dropped], 1, [0.0, 1.0]),
		(
			"walking into a wall",
			vec![make_ground_body(), wall, walking(0.0, 3.0)],
			2,
			[2.5 - CHARACTER_RADIUS, 1.0],
		),
		(
			"walking into each other",
			vec![make_ground_body(), walking(-1.0, 1.0), walking(1.0, -1.0)],
			2,
			[CHARACTER_RADIUS, 1.0],
		),
		(
			"standing in a ball's way",
			vec![make_ground_body(), standing, ball],
			2,
			[3.0 - CHARACTER_RADIUS - 0.5, 1.5],
		),
	];

	for (case, bodies, slot, [x, y]) in cases {
		let world = stepped(bodies, 3.0);
		let body = world.bodies.all().get_slot(slot).unwrap();
		assert!(
			(body.position.x() - x).abs() <= 0.02 && (body.position.y() - y).abs() <= 0.01,
			"{case}: it rests at {:?}",
			body.position
		);
		assert!(
			body.linear_velocity.length() <= 0.01,
			"{case}: it moves at {:?}",
			body.linear_velocity
		);
		// Contacts do not turn a capsule, so a character cannot fall over.
		for body in world.bodies.all().iter() {
			if matches!(body.collision_shape, Shapes::Capsule { .. }) {
				assert_eq!(body.orientation, Orientation::identity(), "{case}");
			}
		}
	}
}

#[test]
fn creation_with_an_existing_handle_replaces_the_registered_body() {
	let mut world = make_world();
	let handle = test_handle();
	let first = Body::new(BodyTypes::Dynamic, Shapes::sphere(1.0));
	let replacement_velocity = Vector::new(4.0, 5.0, 6.0);
	let replacement = Body::new(BodyTypes::Dynamic, Shapes::sphere(2.0)).with_velocity(replacement_velocity);

	world.create_body(handle, first);
	world.create_body(handle, replacement);

	assert_eq!(world.bodies.all().len(), 1);
	let index = world.handles_to_bodies[&handle];
	assert_eq!(world.bodies.all()[index].position, math::Point::origin());
	assert_eq!(world.bodies.all()[index].linear_velocity, replacement_velocity);
	assert!(matches!(
		&world.bodies.all()[index].collision_shape,
		Shapes::Sphere { radius } if *radius == 2.0
	));
}

#[test]
fn published_transform_preserves_scale() {
	let mut world = make_world();
	let mut body = make_dynamic_sphere_body(math::Point::origin(), Vector::zero(), 1.0);
	body.scale = Scale::new(2.0, 3.0, 4.0);
	let expected_scale = body.scale;
	let handle = body.handle;
	world.bodies.get_mut().push(body);
	let transforms = crate::core::standalone::channel();
	let mut transforms_rx = transforms.listener();

	step(&mut world, MediaTime::ZERO, 1, &transforms);

	let update = transforms_rx.read().expect("dynamic body transform update");
	assert_eq!(update.handle(), handle);
	assert_eq!(update.transform().scale(), expected_scale);
}

#[test]
fn a_sphere_sunk_into_the_ground_comes_to_rest_on_it_for_both_body_orders() {
	// The ground's top is one unit up, so the sphere starts a tenth of a unit inside it.
	let sphere = || make_dynamic_sphere_body(math::Point::new(0.0, 1.4, 0.0), Vector::zero(), 0.5);
	let ground_first = stepped(vec![make_ground_body(), sphere()], 2.0);
	let sphere_first = stepped(vec![sphere(), make_ground_body()], 2.0);

	// A resting body keeps a few millimeters of overlap, which holds it in contact from step to step.
	assert!(overlap(&ground_first) <= 0.01);
	assert!(overlap(&sphere_first) <= 0.01);
	assert!((ground_first.bodies.all().get_slot(1).unwrap().position.y() - 1.5).abs() <= 0.01);
	assert!((sphere_first.bodies.all().get_slot(0).unwrap().position.y() - 1.5).abs() <= 0.01);
}

#[test]
fn bodies_outside_contacts_reach_the_end_of_the_step() {
	let mut world = make_world();
	world.gravity = Vector::zero();
	let velocity = Vector::new(0.0, 0.0, 2.0);
	*world.bodies.get_mut() = [
		make_ground_body(),
		make_dynamic_sphere_body(math::Point::new(0.0, 1.4, 0.0), Vector::zero(), 0.5),
		make_dynamic_sphere_body(math::Point::new(20.0, 0.0, 0.0), velocity, 0.5),
	]
	.into_iter()
	.collect();
	step(
		&mut world,
		MediaTime::from_seconds_f32(0.5),
		1,
		&crate::core::standalone::channel(),
	);

	let free_body = world.bodies.all().get_slot(2).expect("free test body");
	assert!((free_body.position - math::Point::new(20.0, 0.0, 1.0)).length() <= 1e-4);
}

/// The bodies along each side of the grid [`crowded_bodies`] returns.
const CROWD_SIDE: usize = 16;

/// Returns a ground body under a grid of spheres and boxes that overlap it and each other, so one step has
/// enough contacts with the ground alone for lanes to share a batch.
fn crowded_bodies() -> Vec<PhysicsBody> {
	const { assert!(CROWD_SIDE * CROWD_SIDE >= 2 * SHARED_BATCH_CONTACTS) };
	const SPACING: f32 = 0.8;
	let reach = (CROWD_SIDE - 1) as f32 * SPACING * 0.5;
	let mut ground = make_ground_body();
	ground.collision_shape = Shapes::Cube {
		size: Vector::new(reach + 2.0, 1.0, reach + 2.0),
	};
	let mut bodies = vec![ground];
	for index in 0..CROWD_SIDE * CROWD_SIDE {
		let (column, row) = ((index % CROWD_SIDE) as f32, (index / CROWD_SIDE) as f32);
		let position = math::Point::new(column * SPACING - reach, 1.4, row * SPACING - reach);
		let mut body = make_dynamic_sphere_body(position, Vector::new(0.0, -1.0, 0.0), 0.5);
		if index % 3 == 0 {
			body.collision_shape = Shapes::Cube {
				size: Vector::new(0.5, 0.5, 0.5),
			};
		}
		bodies.push(body);
	}
	bodies
}

/// Steps a world of [`crowded_bodies`] and returns every transform it published, step after step. The transforms
/// of one step are sorted, because lanes publish their shares of a step in the order they finish.
fn published_positions(
	mut step: impl FnMut(&mut World, Time, &mut DefaultListener<TransformationUpdate>, &DefaultChannel<TransformationUpdate>),
) -> Vec<(math::Point, Orientation)> {
	let mut world = make_world();
	*world.bodies.get_mut() = crowded_bodies().into_iter().collect();
	let authored = crate::core::standalone::channel();
	let mut authored_rx = authored.listener();
	let published = crate::core::standalone::channel();
	let mut published_rx = published.listener();
	let delta = MediaTime::from_seconds_f32(1.0 / 60.0);
	let mut elapsed = MediaTime::ZERO;
	let mut positions = Vec::new();

	for _ in 0..30 {
		elapsed += delta;
		step(&mut world, Time::new(elapsed, delta), &mut authored_rx, &published);
		let first = positions.len();
		while let Some(update) = published_rx.read() {
			positions.push((update.transform().get_position(), update.transform().get_orientation()));
		}
		// No two bodies of the crowd are at the same place.
		let place = |(position, _): &(math::Point, Orientation)| position.to_array().map(f32::to_bits);
		positions[first..].sort_unstable_by_key(place);
	}
	positions
}

#[test]
fn a_step_publishes_the_same_transforms_on_any_number_of_lanes() {
	let mut alley = Alley::with_parallelism(4);
	// Every step runs on the lanes it is given here, whatever the machine running the test would choose.
	let mut on = |lanes: usize| {
		published_positions(|world, time, authored, published| {
			world.set_step_lanes(StepLanes::new([(0, lanes)]));
			world.update(time, authored, published, &mut alley);
		})
	};
	let on_one = on(1);

	assert_eq!(on_one.len(), 30 * CROWD_SIDE * CROWD_SIDE);
	for lanes in [2, 3, 4] {
		assert_eq!(on(lanes), on_one, "on {lanes} lanes");
	}
}

#[test]
fn fast_spheres_that_would_pass_through_each_other_meet_and_stop() {
	let mut world = make_world();
	world.gravity = Vector::zero();
	*world.bodies.get_mut() = [
		make_dynamic_sphere_body(math::Point::new(-2.0, 0.0, 0.0), Vector::new(4.0, 0.0, 0.0), 0.5),
		make_dynamic_sphere_body(math::Point::new(2.0, 0.0, 0.0), Vector::new(-4.0, 0.0, 0.0), 0.5),
	]
	.into_iter()
	.collect();
	let transforms = crate::core::standalone::channel();
	let one_second = MediaTime::from_seconds_f32(1.0);

	// The spheres would close their three-meter gap in under half the step and end it past each other. Their
	// contact slows them so that they end it touching.
	step(&mut world, one_second, 1, &transforms);
	let (first, second) = (
		world.bodies.all().get_slot(0).unwrap(),
		world.bodies.all().get_slot(1).unwrap(),
	);
	assert!((first.position - math::Point::new(-0.5, 0.0, 0.0)).length() <= 1e-3);
	assert!((second.position - math::Point::new(0.5, 0.0, 0.0)).length() <= 1e-3);

	// Once they touch, equal masses without elasticity cancel each other's approach.
	step(&mut world, one_second, 1, &transforms);
	let (first, second) = (
		world.bodies.all().get_slot(0).unwrap(),
		world.bodies.all().get_slot(1).unwrap(),
	);
	assert!(first.linear_velocity.length() <= 1e-3);
	assert!(second.linear_velocity.length() <= 1e-3);
}

#[test]
fn fast_bodies_stop_at_a_thin_wall_that_they_would_pass_through() {
	// A wall a tenth of a meter thick, with the side the bodies come at where x is zero.
	let wall = || {
		let mut wall = make_ground_body();
		wall.collision_shape = Shapes::Cube {
			size: Vector::new(0.05, 4.0, 4.0),
		};
		wall.position = math::Point::new(0.05, 0.0, 0.0);
		wall
	};
	// Each step carries a body 1.67 meters, which is more than the body and the wall are thick together.
	let (start, velocity) = (math::Point::new(-3.0, 0.0, 0.0), Vector::new(100.0, 0.0, 0.0));
	let mut turning_box = make_dynamic_box_body(start, velocity);
	turning_box.rotates = true;
	let bodies = [
		("sphere", make_dynamic_sphere_body(start, velocity, 0.5)),
		("box", make_dynamic_box_body(start, velocity)),
		("box that contacts turn", turning_box),
		("capsule", make_dynamic_character_body(start, velocity)),
	];

	for (name, body) in bodies {
		// Every one of the bodies reaches half a meter, or the capsule's radius, toward the wall.
		let reach = match body.collision_shape {
			Shapes::Capsule { radius, .. } => radius,
			_ => 0.5,
		};
		let mut world = make_world();
		world.gravity = Vector::zero();
		*world.bodies.get_mut() = [wall(), body].into_iter().collect();
		step(
			&mut world,
			MediaTime::from_seconds_f32(1.0 / 60.0),
			10,
			&crate::core::standalone::channel(),
		);

		let body = world.bodies.all().get_slot(1).expect("the fast body");
		assert!((body.position.x() + reach).abs() <= 0.01, "{name} is at {:?}", body.position);
		assert!(
			body.linear_velocity.length() <= 0.01,
			"{name} moves at {:?}",
			body.linear_velocity
		);
	}
}

#[test]
fn a_body_that_takes_over_a_slot_does_not_inherit_its_contacts() {
	let mut world = make_world();
	let transforms = crate::core::standalone::channel();
	let sixtieth = MediaTime::from_seconds_f32(1.0 / 60.0);
	// Boxes that do not rotate, so that the light one stands still under fifty times its weight within the
	// thirty steps it gets.
	let one_meter_box = || Shapes::cube(Vector::new(0.5, 0.5, 0.5));
	let dynamic = |shape| Body::new(BodyTypes::Dynamic, shape).with_rotation(false);
	let place = |world: &mut World, handle: Handle, body: Body, height: f32| {
		world.create_body(handle, body);
		let slot = world.handles_to_bodies[&handle];
		world.bodies.get_mut()[slot].position = math::Point::new(0.0, height, 0.0);
		slot
	};

	// A light box rests on the ground under a heavy one, until the contact between them carries the heavy one.
	let (bottom, top) = (test_handle(), test_handle());
	let ground = Body::new(BodyTypes::Static, Shapes::cube(Vector::new(4.0, 1.0, 4.0)));
	place(&mut world, test_handle(), ground, 0.0);
	let bottom_slot = place(&mut world, bottom, dynamic(one_meter_box()), 1.5);
	place(&mut world, top, dynamic(one_meter_box()).with_mass(50.0), 2.5);
	step(&mut world, sixtieth, 30, &transforms);

	// A light box takes the heavy one's place, and its slot, resting on the box below as the heavy one did.
	let rest = world.bodies.all()[bottom_slot].position.y() + 0.997;
	let top_slot = place(&mut world, top, dynamic(one_meter_box()), rest);
	step(&mut world, sixtieth, 1, &transforms);

	// Started from the heavy box's contact, the two light boxes would be thrown apart.
	assert!(world.bodies.all()[bottom_slot].linear_velocity.length() <= 0.05);
	assert!(world.bodies.all()[top_slot].linear_velocity.length() <= 0.05);
}

#[test]
fn overlapping_bodies_that_are_parting_are_left_to_part() {
	let mut world = make_world();
	world.gravity = Vector::zero();
	*world.bodies.get_mut() = [
		make_dynamic_sphere_body(math::Point::origin(), Vector::new(-1.0, 0.0, 0.0), 1.0),
		make_dynamic_sphere_body(math::Point::new(1.5, 0.0, 0.0), Vector::new(1.0, 0.0, 0.0), 1.0),
	]
	.into_iter()
	.collect();

	step(
		&mut world,
		MediaTime::from_seconds_f32(1.0 / 60.0),
		1,
		&crate::core::standalone::channel(),
	);

	// The contact pushes the spheres apart a little faster and never pulls them back together.
	let (first, second) = (
		world.bodies.all().get_slot(0).unwrap(),
		world.bodies.all().get_slot(1).unwrap(),
	);
	assert!(second.linear_velocity.x() - first.linear_velocity.x() >= 2.0);
}

#[test]
fn sliding_boxes_stop_where_friction_brings_them_to_rest() {
	for rotates in [false, true] {
		let mut ground = make_ground_body();
		ground.collision_shape = Shapes::Cube {
			size: Vector::new(20.0, 1.0, 20.0),
		};
		ground.friction = 0.5;
		let mut sliding = make_dynamic_box_body(math::Point::new(0.0, 1.5, 0.0), Vector::new(5.0, 0.0, 0.0));
		sliding.rotates = rotates;
		let world = stepped(vec![ground, sliding], 3.0);

		// Friction of a quarter of the box's weight under gravity of 16 slows it by 4 units per second squared,
		// which stops it from 5 units per second after 3.125 units. A box that rotates does not tumble.
		let body = world.bodies.all().get_slot(1).unwrap();
		assert!(body.linear_velocity.length() <= 0.01 && body.angular_velocity.length() <= 0.01);
		assert!(
			(body.position.x() - 3.125).abs() <= 0.15,
			"the box stopped at {}",
			body.position.x()
		);
		assert!(uprightness(body) >= 0.9999);
	}
}
/// Returns a hull collider with the corners of a box of these half sizes around `middle`.
fn box_hull(half_sizes: [f32; 3], middle: [f32; 3]) -> Shapes {
	Shapes::convex_hull(crate::simulation::physics::convex_hull::box_hull(half_sizes, middle))
}

#[test]
fn stacks_of_boxes_and_hulls_stay_stacked() {
	// Boxes that do not rotate, hulls, and boxes that rotate, with how many layers each stack has.
	let shapes = [(false, false, 6), (true, false, 4), (false, true, 4)];
	for (hull, rotates, layers) in shapes {
		let mut ground = make_ground_body();
		ground.friction = 0.5;
		let stack = (0..layers).map(|layer| {
			let mut body = make_dynamic_box_body(math::Point::new(0.0, 1.5 + layer as f32, 0.0), Vector::zero());
			if hull {
				body.collision_shape = box_hull([0.5; 3], [0.0; 3]);
			}
			body.rotates = rotates;
			body
		});
		let world = stepped(std::iter::once(ground).chain(stack).collect(), 5.0);

		for layer in 0..layers {
			let body = world.bodies.all().get_slot(layer + 1).unwrap();
			let name = format!("layer {layer} of hulls {hull}, rotating {rotates}");
			assert!(
				(body.position.y() - (1.5 + layer as f32)).abs() <= 0.05,
				"{name} rests at {}",
				body.position.y()
			);
			assert!(body.position.x().abs() <= 0.05 && body.position.z().abs() <= 0.05, "{name}");
			assert!(uprightness(body) >= 0.999, "{name}");
			assert!(body.linear_velocity.length() <= 0.1, "{name} moves");
		}
	}
}

#[test]
fn a_falling_hull_lands_on_every_other_shape() {
	// A wedge-like hull whose lowest side is flat, dropped from a little above each kind of static body.
	let hull = box_hull([0.5, 0.25, 0.5], [0.0, 0.25, 0.0]);
	let mut sphere = make_dynamic_sphere_body(math::Point::origin(), Vector::zero(), 1.0);
	sphere.body_type = BodyTypes::Static;
	sphere.inv_mass = 0.0;
	let mut capsule = make_ground_body();
	capsule.collision_shape = Shapes::capsule(0.5, 2.0, math::Point::origin());
	let mut static_hull = make_ground_body();
	static_hull.collision_shape = box_hull([4.0, 1.0, 4.0], [0.0; 3]);

	for (ground, top) in [(make_ground_body(), 1.0), (sphere, 1.0), (capsule, 1.0), (static_hull, 1.0)] {
		let mut falling = make_dynamic_box_body(math::Point::new(0.0, top + 0.5, 0.0), Vector::zero());
		falling.collision_shape = hull.clone();
		let shape = format!("{:?}", ground.collision_shape).chars().take(12).collect::<String>();
		let world = stepped(vec![ground, falling], 3.0);

		// The hull's origin is at its flat underside, which comes to rest on top of the static body.
		let body = world.bodies.all().get_slot(1).unwrap();
		assert!(
			(body.position.y() - top).abs() <= 0.05,
			"on {shape} the hull rests at {}",
			body.position.y()
		);
		assert!(body.linear_velocity.length() <= 0.05, "on {shape} the hull still moves");
	}
}
/// Returns a dynamic box of one meter that rotates.
fn make_rotating_box_body(position: math::Point) -> PhysicsBody {
	let mut body = make_dynamic_box_body(position, Vector::zero());
	body.rotates = true;
	body
}

/// Returns how nearly one of a body's own axes points straight up or down: one when one does.
fn uprightness(body: &PhysicsBody) -> f32 {
	[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
		.map(|axis| {
			body.orientation
				.rotate_vector(Vector::<math::WorldSpace>::from_array(axis))
				.y()
				.abs()
		})
		.into_iter()
		.fold(0.0, f32::max)
}

#[test]
fn a_rotating_box_or_hull_dropped_on_an_edge_comes_to_rest_on_a_side() {
	for (hull, tilt) in [(false, Vector::new(0.0, 0.0, 0.6)), (true, Vector::new(0.3, 0.0, 0.5))] {
		let mut ground = make_ground_body();
		ground.friction = 0.5;
		let mut tilted = make_rotating_box_body(math::Point::new(0.0, 2.0, 0.0));
		if hull {
			tilted.collision_shape = box_hull([0.5; 3], [0.0; 3]);
		}
		tilted.orientation = Orientation::try_from_rotation_vector::<math::WorldSpace>(tilt).unwrap();
		let world = stepped(vec![ground, tilted], 3.0);

		let body = world.bodies.all().get_slot(1).unwrap();
		assert!(
			uprightness(body) >= 0.9999,
			"hull {hull} lies {} from level",
			uprightness(body)
		);
		assert!(
			(body.position.y() - 1.5).abs() <= 0.01,
			"hull {hull} rests at {}",
			body.position.y()
		);
		assert!(body.linear_velocity.length() <= 0.02 && body.angular_velocity.length() <= 0.02);
	}
}

#[test]
fn a_character_that_does_not_rotate_stays_upright_when_it_is_hit() {
	// A heavy ball hits each capsule at head height. Only the one that rotates is knocked over.
	let struck = |rotates: bool| {
		let mut character = make_dynamic_character_body(math::Point::new(0.0, 1.0, 0.0), Vector::zero());
		character.rotates = rotates;
		let mut ball = make_dynamic_sphere_body(math::Point::new(-1.5, 2.6, 0.0), Vector::new(6.0, 0.0, 0.0), 0.3);
		ball.inv_mass = 0.2;
		let world = stepped(vec![make_ground_body(), character, ball], 0.5);
		let character = world.bodies.all().get_slot(1).unwrap();
		// How nearly the capsule's own length still points straight up: one when it does.
		let standing = character
			.orientation
			.rotate_vector(Vector::<math::WorldSpace>::new(0.0, 1.0, 0.0))
			.y();
		(standing, character.angular_velocity.length())
	};

	assert_eq!(struck(false), (1.0, 0.0));
	let (standing, _) = struck(true);
	assert!(standing < 0.9, "the capsule that rotates still stands, at {standing}");
}

#[test]
fn a_sphere_rolls_down_a_floor_that_is_turned() {
	// The ground is static, and turned so that its top slopes down toward -x.
	let mut ground = make_ground_body();
	ground.rotates = true;
	ground.friction = 0.5;
	ground.orientation = Orientation::try_from_rotation_vector(Vector::<math::WorldSpace>::new(0.0, 0.0, 0.2)).unwrap();
	let mut sphere = make_dynamic_sphere_body(math::Point::new(0.0, 2.0, 0.0), Vector::zero(), 0.5);
	sphere.friction = 0.5;
	let world = stepped(vec![ground, sphere], 1.0);

	let sphere = world.bodies.all().get_slot(1).unwrap();
	assert!(
		sphere.position.x() < -0.3 && sphere.linear_velocity.x() < -0.5,
		"the sphere is at {:?}",
		sphere.position
	);
	// It is still on the slope, which at its place is lower than where the level top would be.
	assert!(
		sphere.position.y() < 1.5 && sphere.position.y() > 0.5,
		"the sphere is at {:?}",
		sphere.position
	);
}

/// Returns a small body at `position` that nothing moves, for constraints to hang other bodies from.
fn make_fixed_point(position: math::Point) -> PhysicsBody {
	let mut body = make_ground_body();
	body.collision_shape = Shapes::Sphere { radius: 0.05 };
	body.position = position;
	body
}

/// Returns a dynamic ball at `position` that is small enough to touch nothing in these tests.
fn make_bob(position: math::Point) -> PhysicsBody {
	make_dynamic_sphere_body(position, Vector::zero(), 0.1)
}

#[test]
fn a_constraint_holds_its_bodies_from_when_both_exist_until_it_is_deleted() {
	let mut scene = Scene::new(1);
	let (point, bob) = (
		make_fixed_point(math::Point::origin()),
		make_bob(math::Point::new(0.0, -1.0, 0.0)),
	);
	// The constraint is created before its bodies, and does nothing until they are there.
	let rod = scene.rod(point.handle, bob.handle, 1.0);
	scene.run(1);
	let (point, bob) = (scene.add(point), scene.add(bob));

	scene.run(60);
	let hanging = scene.body(bob);
	assert!((hanging.position - math::Point::new(0.0, -1.0, 0.0)).length() <= 0.01);
	assert!(hanging.linear_velocity.length() <= 0.01);
	assert_eq!(scene.body(point).position, math::Point::origin());

	scene.delete(rod);
	scene.run(30);
	// Half a second of free fall.
	assert!(scene.body(bob).position.y() < -2.5);
}

#[test]
fn a_pendulum_swings_at_the_length_of_its_constraint() {
	let mut scene = Scene::new(1);
	let point = scene.add(make_fixed_point(math::Point::origin()));
	let bob = scene.add(make_bob(math::Point::new(2.0, 0.0, 0.0)));
	scene.rod(point, bob, 2.0);

	let (mut furthest_off, mut lowest, mut fastest) = (0.0f32, 0.0f32, 0.0f32);
	for _ in 0..120 {
		scene.run(1);
		let bob = scene.body(bob);
		furthest_off = furthest_off.max(((bob.position - math::Point::origin()).length() - 2.0).abs());
		lowest = lowest.min(bob.position.y());
		fastest = fastest.max(bob.linear_velocity.length());
	}

	// A rod that swings this fast is left a few centimeters off its length by every step, and takes up a share.
	assert!(furthest_off <= 0.08, "the bob was {furthest_off} off the length");
	// It falls two meters to the lowest point of its swing, which it passes at the speed that fall gives it.
	assert!((lowest + 2.0).abs() <= 0.08, "the bob got down to {lowest}");
	assert!((fastest - 8.0).abs() <= 0.4, "the bob got as fast as {fastest}");
}

#[test]
fn a_constraint_between_two_free_bodies_shares_their_momentum_along_it() {
	let mut scene = Scene::new(1);
	scene.world.gravity = Vector::zero();
	// The light body leaves the heavy one, which is twice its mass, and the rod between them pulls it along.
	let mut light = make_bob(math::Point::origin());
	light.linear_velocity = Vector::new(-3.0, 1.0, 0.0);
	let mut heavy = make_bob(math::Point::new(1.0, 0.0, 0.0));
	heavy.inv_mass = 0.5;
	heavy.linear_velocity = Vector::new(0.0, 1.0, 0.0);
	let (light, heavy) = (scene.add(light), scene.add(heavy));
	scene.rod(light, heavy, 1.0);

	scene.run(60);

	let (light, heavy) = (scene.body(light), scene.body(heavy));
	for body in [light, heavy] {
		assert!((body.linear_velocity - Vector::new(-1.0, 1.0, 0.0)).length() <= 1e-3);
	}
	assert!(((heavy.position - light.position).length() - 1.0).abs() <= 1e-3);
}

#[test]
fn a_box_hung_by_a_corner_turns_about_it() {
	let mut scene = Scene::new(1);
	let (above, corner) = (math::Point::new(0.5, 1.5, 0.5), math::Point::new(0.5, 0.5, 0.5));
	// The rod goes straight up from the corner, so the box's weight, which is off to the side of it, turns the box.
	let point = scene.add(make_fixed_point(above));
	let hung = scene.add(make_rotating_box_body(math::Point::origin()));
	scene
		.constraints
		.create(Constraint::distance(point, hung, 1.0).with_anchors(math::Point::origin(), corner));

	let (mut furthest_off, mut least_upright) = (0.0f32, 1.0f32);
	for _ in 0..120 {
		scene.run(1);
		let hung = scene.body(hung);
		furthest_off = furthest_off.max(((hung.to_world(corner) - above).length() - 1.0).abs());
		least_upright = least_upright.min(uprightness(hung));
	}

	assert!(furthest_off <= 0.06, "the corner was {furthest_off} off the length");
	assert!(least_upright < 0.9, "the box stayed {least_upright} upright");
}

#[test]
fn a_chain_carries_a_body_much_heavier_than_its_links() {
	const LINKS: usize = 12;
	let mut scene = Scene::new(1);
	let mut bodies = vec![scene.add(make_fixed_point(math::Point::origin()))];
	for link in 1..=LINKS {
		let mut bob = make_bob(math::Point::new(0.0, link as f32 * -0.25, 0.0));
		if link == LINKS {
			bob.inv_mass = 0.1;
		}
		bodies.push(scene.add(bob));
		scene.rod(bodies[link - 1], bodies[link], 0.25);
	}

	// Each link is pulled by all of the weight under it, which it only feels once the links under it have. So the
	// links stretch by tens of centimeters together unless they are solved several times over, each step
	// starting from the impulses of the one before.
	let mut furthest_off = 0.0f32;
	for _ in 0..180 {
		scene.run(1);
		let lengths = bodies
			.windows(2)
			.map(|link| (scene.body(link[1]).position - scene.body(link[0]).position).length());
		furthest_off = furthest_off.max(lengths.map(|length| (length - 0.25).abs()).sum());
	}

	assert!(
		furthest_off <= 0.09,
		"the links were {furthest_off} off their lengths together"
	);
}

#[test]
fn a_constraint_does_not_push_its_body_into_what_the_body_rests_on() {
	let mut scene = Scene::new(1);
	// The ground's top is one unit up. The ball rests on it, with the few millimeters of overlap a resting body
	// keeps, half a meter under a point that a rod twice as long holds it from. So the rod pushes it straight at
	// the ground.
	scene.add(make_ground_body());
	let point = scene.add(make_fixed_point(math::Point::new(0.0, 1.6, 0.0)));
	let ball = scene.add(make_bob(math::Point::new(0.0, 1.095, 0.0)));
	scene.rod(point, ball, 1.0);

	let mut deepest = 0.0f32;
	for _ in 0..60 {
		scene.run(1);
		deepest = deepest.max(1.1 - scene.body(ball).position.y());
	}

	assert!(deepest <= 0.01, "the ball sank {deepest} into the ground");
}

#[test]
fn a_constraint_holds_its_bodies_the_same_on_any_number_of_lanes() {
	// A pendulum swings over a crowd that has enough contacts for lanes to share batches of them.
	let swung = |lanes: usize| {
		let mut scene = Scene::new(lanes);
		for body in crowded_bodies() {
			scene.add(body);
		}
		let point = scene.add(make_fixed_point(math::Point::new(0.0, 6.0, 0.0)));
		let bob = scene.add(make_bob(math::Point::new(2.0, 6.0, 0.0)));
		scene.rod(point, bob, 2.0);
		scene.run(30);
		scene.body(bob).position
	};
	let on_one = swung(1);

	let rod = on_one - math::Point::new(0.0, 6.0, 0.0);
	assert!(
		(rod.length() - 2.0).abs() <= 0.08 && rod.y() < -1.0,
		"the bob is at {on_one:?}"
	);
	assert_eq!(swung(4), on_one);
}

#[test]
fn deleting_a_constraint_lets_only_its_own_bodies_go() {
	let mut scene = Scene::new(1);
	// Three bobs, each a meter under a point of its own.
	let hung: [(Handle, Handle); 3] = std::array::from_fn(|place| {
		let x = place as f32 * 2.0;
		let point = scene.add(make_fixed_point(math::Point::new(x, 0.0, 0.0)));
		let bob = scene.add(make_bob(math::Point::new(x, -1.0, 0.0)));
		(scene.rod(point, bob, 1.0), bob)
	});
	let hangs = |scene: &Scene, bob: Handle| (scene.body(bob).position.y() + 1.0).abs() <= 0.01;
	// The world takes up what was created when it steps.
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
	let point = scene.add(make_fixed_point(math::Point::origin()));
	let bob = scene.add(make_bob(math::Point::new(0.0, -1.0, 0.0)));
	let rod = scene.rod(point, bob, 1.0);
	scene.run(10);

	scene.constraints.derive(rod, Constraint::distance(point, bob, 1.5));
	scene.run(180);

	// The bob is let down to the new length, a share of the way with every step, and hangs there.
	assert!((scene.body(bob).position.y() + 1.5).abs() <= 0.01);
	assert!(scene.body(bob).linear_velocity.length() <= 0.05);
}

/// Returns a dynamic bar that contacts and constraints turn, 0.7 meters long along its own x axis, with its middle
/// at `position`.
fn make_bar(position: math::Point) -> PhysicsBody {
	let mut body = make_rotating_box_body(position);
	body.collision_shape = Shapes::Cube {
		size: Vector::new(0.35, 0.05, 0.05),
	};
	body
}

/// The point of a bar, half a meter from its middle, that the hinges of these tests go through.
fn bar_end(side: f32) -> math::Point<LocalSpace> {
	math::Point::new(0.5 * side, 0.0, 0.0)
}

/// Returns how far, in radians, `body` is turned about the z axis from how it was made. Only for a body that
/// is turned about that axis alone.
fn turn_about_z(body: &PhysicsBody) -> f32 {
	body.orientation.to_rotation_vector::<math::WorldSpace>().z()
}

#[test]
fn a_hinge_lets_its_body_turn_about_its_pin_only() {
	let mut scene = Scene::new(1);
	let pivot = math::Point::new(0.0, 5.0, 0.0);
	let post = scene.add(make_fixed_point(pivot));
	let mut bar = make_bar(pivot + Vector::new(0.5, 0.0, 0.0));
	// A knock that sends a free bar off to the side, spinning about its length and tumbling.
	bar.linear_velocity = Vector::new(0.0, 0.0, 3.0);
	bar.angular_velocity = Vector::new(2.0, 2.0, 0.0);
	let bar = scene.add(bar);
	scene.join(
		Constraint::hinge(post, bar, math::UnitVector::z_axis(), None).with_anchors(math::Point::origin(), bar_end(-1.0)),
	);

	let mut lowest = f32::MAX;
	for step in 0..180 {
		scene.run(1);
		let bar = scene.body(bar);
		let off = (bar.to_world(bar_end(-1.0)) - pivot).length();
		// A bar that swings this fast leaves the hinge behind by what a step's share of the way back does not
		// take up.
		assert!(off <= 0.05, "the bar's end is {off} from the hinge in step {step}");
		let pin = bar.orientation.rotate_vector(Vector::<math::WorldSpace>::new(0.0, 0.0, 1.0));
		assert!(pin.z() >= 0.999, "the bar's pin leans {} in step {step}", pin.z());
		lowest = lowest.min(bar.position.y());
	}
	// Gravity swings the bar down about the pin, as nothing stops it.
	assert!(lowest <= pivot.y() - 0.45, "the bar only came down to {lowest}");
}

#[test]
fn a_hinge_stops_at_either_end_of_its_limit() {
	// Gravity turns a bar that sticks out to the side of its hinge down. That is back about a pin that points
	// one way, and on about a pin that points the other way.
	for (toward, stop) in [(1.0, -0.5), (-1.0, 0.5)] {
		let mut scene = Scene::new(1);
		let pivot = math::Point::new(0.0, 5.0, 0.0);
		let post = scene.add(make_fixed_point(pivot));
		let bar = scene.add(make_bar(pivot + Vector::new(0.5, 0.0, 0.0)));
		let axis = Vector::<LocalSpace>::new(0.0, 0.0, toward).normalized().unwrap();
		let limit = math::Radians::new(-0.5)..=math::Radians::new(0.5);
		scene.join(Constraint::hinge(post, bar, axis, Some(limit)).with_anchors(math::Point::origin(), bar_end(-1.0)));

		scene.run(240);

		let bar = scene.body(bar);
		let angle = turn_about_z(bar) * toward;
		assert!((angle - stop).abs() <= 0.03, "the bar rests at {angle}, not {stop}");
		assert!(bar.angular_velocity.length() <= 0.05);
		assert!((bar.to_world(bar_end(-1.0)) - pivot).length() <= 0.03);
	}
}

#[test]
fn a_hinge_keeps_its_bodies_turned_as_they_were_when_it_first_held_them() {
	let mut scene = Scene::new(1);
	let pivot = math::Point::new(0.0, 5.0, 0.0);
	let post = scene.add(make_fixed_point(pivot));
	// The bar starts turned about another direction than the pin's, and the hinge may not turn at all.
	let turned = Orientation::try_from_rotation_vector(Vector::<math::WorldSpace>::new(0.0, 0.8, 0.0)).unwrap();
	let mut bar = make_bar(pivot + turned.rotate_vector(Vector::new(0.5, 0.0, 0.0)));
	bar.orientation = turned;
	let bar = scene.add(bar);
	let locked = math::Radians::new(0.0)..=math::Radians::new(0.0);
	scene.join(
		Constraint::hinge(post, bar, math::UnitVector::z_axis(), Some(locked))
			.with_anchors(math::Point::origin(), bar_end(-1.0)),
	);

	scene.run(240);

	let bar = scene.body(bar);
	// Two orientations are a turn of twice the angle whose cosine this is apart.
	let alike = bar.orientation.dot(turned).abs();
	assert!(alike >= 0.9998, "the bar turned to {alike} of how it started");
	assert!((bar.to_world(bar_end(-1.0)) - pivot).length() <= 0.03);
}

#[test]
fn a_limb_of_hinged_bars_bends_no_further_than_the_limits_of_its_hinges() {
	let mut scene = Scene::new(1);
	let pivot = math::Point::new(0.0, 5.0, 0.0);
	let post = scene.add(make_fixed_point(pivot));
	// Three bars in a row that stick out to the side, each hinged to the one before it.
	let limit = || math::Radians::new(-0.3)..=math::Radians::new(0.3);
	let mut bars = Vec::new();
	let (mut before, mut end) = (post, math::Point::origin());
	for bar in 0..3 {
		let handle = scene.add(make_bar(pivot + Vector::new(0.5 + bar as f32, 0.0, 0.0)));
		scene.join(
			Constraint::hinge(before, handle, math::UnitVector::z_axis(), Some(limit())).with_anchors(end, bar_end(-1.0)),
		);
		bars.push(handle);
		(before, end) = (handle, bar_end(1.0));
	}

	scene.run(300);

	// Gravity bends every hinge down as far as it goes, so each bar hangs that much lower than the one before.
	let (mut before, mut joint) = (0.0, pivot);
	for (bar, &handle) in bars.iter().enumerate() {
		let body = scene.body(handle);
		let bend = turn_about_z(body) - before;
		assert!((bend + 0.3).abs() <= 0.04, "hinge {bar} is bent {bend}");
		let off = (body.to_world(bar_end(-1.0)) - joint).length();
		assert!(off <= 0.03, "hinge {bar} is {off} apart");
		assert!(
			body.linear_velocity.length() <= 0.05,
			"bar {bar} moves at {}",
			body.linear_velocity.length()
		);
		(before, joint) = (turn_about_z(body), body.to_world(bar_end(1.0)));
	}
}

#[test]
fn a_limb_of_hinged_bars_that_falls_on_the_ground_comes_to_rest_in_one_piece() {
	let mut scene = Scene::new(1);
	let mut ground = make_ground_body();
	ground.friction = 0.5;
	scene.add(ground);
	// Three bars in a row, each hinged to the one before it, that fall leaning, so that one end lands first and
	// the ground folds the limb against its hinges.
	let lean = Orientation::try_from_rotation_vector(Vector::<math::WorldSpace>::new(0.0, 0.0, 0.9)).unwrap();
	let foot = math::Point::new(-1.0, 1.6, 0.0);
	let limit = || math::Radians::new(-0.5)..=math::Radians::new(0.5);
	let mut bars: Vec<Handle> = Vec::new();
	for bar in 0..3 {
		let mut body = make_bar(foot + lean.rotate_vector(Vector::new(0.5 + bar as f32, 0.0, 0.0)));
		body.orientation = lean;
		let handle = scene.add(body);
		if let Some(&before) = bars.last() {
			scene.join(
				Constraint::hinge(before, handle, math::UnitVector::z_axis(), Some(limit()))
					.with_anchors(bar_end(1.0), bar_end(-1.0)),
			);
		}
		bars.push(handle);
	}

	scene.run(360);

	for (bar, pair) in bars.windows(2).enumerate() {
		let (before, after) = (scene.body(pair[0]), scene.body(pair[1]));
		let off = (after.to_world(bar_end(-1.0)) - before.to_world(bar_end(1.0))).length();
		assert!(off <= 0.03, "hinge {bar} is {off} apart");
		let bend = turn_about_z(after) - turn_about_z(before);
		assert!(bend.abs() <= 0.53, "hinge {bar} is bent {bend}");
	}
	for (bar, &handle) in bars.iter().enumerate() {
		let body = scene.body(handle);
		// The ground's top is a meter up, and a bar that lies on it has its middle 5 cm above that.
		assert!(
			(body.position.y() - 1.05).abs() <= 0.02,
			"bar {bar} rests at {}",
			body.position.y()
		);
		assert!(
			body.linear_velocity.length() <= 0.05,
			"bar {bar} moves at {}",
			body.linear_velocity.length()
		);
	}
}

/// Returns a world with a bar that a joint holds by one end to a point that nothing moves, with the bar's handle
/// and that point. The bar starts turned by `turned`, and with the `linear` and `angular` velocities. `joint`
/// returns the joint between the point and the bar, in that sequence, about an axis along the bar's length.
fn make_jointed_bar(
	turned: Orientation,
	linear: Vector,
	angular: Vector,
	joint: impl FnOnce(Handle, Handle, math::UnitVector<LocalSpace>) -> Constraint,
) -> (Scene, Handle, math::Point) {
	let mut scene = Scene::new(1);
	let pivot = math::Point::new(0.0, 5.0, 0.0);
	let post = scene.add(make_fixed_point(pivot));
	let length = turned.rotate_vector(Vector::<math::WorldSpace>::new(1.0, 0.0, 0.0));
	let mut bar = make_bar(pivot + length * 0.5);
	(bar.orientation, bar.linear_velocity, bar.angular_velocity) = (turned, linear, angular);
	let bar = scene.add(bar);
	// The point is not turned, so its directions are the world's.
	let axis = Vector::<LocalSpace>::from_array(length.to_array()).normalized().unwrap();
	scene.join(joint(post, bar, axis).with_anchors(math::Point::origin(), bar_end(-1.0)));
	(scene, bar, pivot)
}

/// Returns how far, in radians, a bar has turned about its length since it was turned by `turned`.
fn twist(bar: &PhysicsBody, turned: Orientation) -> f32 {
	// The turn since then is one about the bar's length then, followed by one that leans it over. A unit
	// quaternion holds the first of them as its part along that length and its scalar part.
	let length = turned.rotate_vector(Vector::<math::WorldSpace>::new(1.0, 0.0, 0.0));
	let [x, y, z, w] = bar.orientation.compose(turned.inverse()).to_array();
	2.0 * (Vector::new(x, y, z).dot(length) * w.signum()).atan2(w.abs())
}

/// Returns how a bar is turned that hangs down from the end that these tests hold it by.
fn hanging() -> Orientation {
	Orientation::try_from_rotation_vector(Vector::<math::WorldSpace>::new(0.0, 0.0, -FRAC_PI_2)).unwrap()
}

/// Returns how far, in radians, the length of a bar leans away from where it pointed when the bar was turned
/// by `turned`.
fn lean(bar: &PhysicsBody, turned: Orientation) -> f32 {
	let length = |turned: Orientation| turned.rotate_vector(Vector::<math::WorldSpace>::new(1.0, 0.0, 0.0));
	length(bar.orientation).dot(length(turned)).clamp(-1.0, 1.0).acos()
}

#[test]
fn ball_and_constant_velocity_joints_let_their_body_lean_any_way_and_only_a_ball_joint_lets_it_twist() {
	// A bar that hangs down, and a knock that swings it out and spins it about its length.
	let hanging = hanging();
	let (knock, spin) = (Vector::new(1.5, 0.0, 1.5), Vector::new(0.0, 6.0, 0.0));
	for ball in [false, true] {
		let joint = |post, bar, axis| {
			if ball {
				Constraint::ball(post, bar, axis, None, None)
			} else {
				Constraint::constant_velocity(post, bar, axis, None)
			}
		};
		let (mut scene, bar, pivot) = make_jointed_bar(hanging, knock, spin, joint);

		let mut furthest = [0.0f32; 2];
		for step in 0..180 {
			scene.run(1);
			let bar = scene.body(bar);
			let off = (bar.to_world(bar_end(-1.0)) - pivot).length();
			assert!(off <= 0.05, "the bar's end is {off} from the joint in step {step}");
			let twist = twist(bar, hanging);
			assert!(ball || twist.abs() <= 0.03, "the bar is twisted {twist} in step {step}");
			furthest = [
				furthest[0].max(bar.position.x().abs()),
				furthest[1].max(bar.position.z().abs()),
			];
		}
		// The knock swings the bar out both ways, as nothing stops either, and a ball joint lets it go on spinning.
		assert!(
			furthest[0] >= 0.15 && furthest[1] >= 0.15,
			"the bar only swung {furthest:?} out"
		);
		let bar = scene.body(bar);
		let length = bar.orientation.rotate_vector(Vector::<math::WorldSpace>::new(1.0, 0.0, 0.0));
		let spin = bar.angular_velocity.dot(length).abs();
		assert!(!ball || spin >= 5.0, "the bar only spins at {spin}");
	}
}

#[test]
fn a_joint_leans_a_bar_down_until_its_limit_or_its_resistance_holds_it() {
	// Gravity of 16 leans a bar of a kilogram that sticks out to the side down, with 8 newton meters at first, as
	// far as a joint's limit lets it. A resistance that grows with the angle has taken up what the bar gains by
	// leaning where five times the angle squared, for a resistance of ten newton meters a radian, is 8 times the
	// sine of the angle. The bar stays there, as the resistance is more than gravity's pull by then. A stiffer
	// joint stops sooner.
	let limited = |post, bar, axis| Constraint::constant_velocity(post, bar, axis, Some(math::Radians::new(0.5)));
	let resisted = |stiffness: f32| {
		move |post, bar, axis| Constraint::ball(post, bar, axis, None, None).with_resistance(Resistance::Linear { stiffness })
	};
	// The limit stops the bar more exactly than a resistance balances it, so it is held to a closer tolerance.
	let joints: [(&dyn Fn(Handle, Handle, math::UnitVector<LocalSpace>) -> Constraint, f32, f32); 3] = [
		(&limited, 0.5, 0.03),
		(&resisted(10.0), 1.21, 0.05),
		(&resisted(40.0), 0.39, 0.05),
	];
	for (joint, stop, tolerance) in joints {
		let level = Orientation::identity();
		let (mut scene, bar, pivot) = make_jointed_bar(level, Vector::zero(), Vector::zero(), joint);

		scene.run(240);

		let bar = scene.body(bar);
		assert!(
			(lean(bar, level) - stop).abs() <= tolerance,
			"the bar rests leaning {}, not {stop}",
			lean(bar, level)
		);
		assert!(bar.position.y() < pivot.y() && bar.position.z().abs() <= 0.01);
		assert!(bar.angular_velocity.length() <= 0.05);
		assert!((bar.to_world(bar_end(-1.0)) - pivot).length() <= 0.03);
	}
}

#[test]
fn a_constant_velocity_joint_stops_its_body_as_far_to_every_side() {
	// A knock that swings a bar that sticks out to the side further aside while gravity swings it down, so that
	// it comes to the limit somewhere between the two and is carried on around it.
	let level = Orientation::identity();
	let joint = |post, bar, axis| Constraint::constant_velocity(post, bar, axis, Some(math::Radians::new(0.5)));
	let (mut scene, bar, _) = make_jointed_bar(level, Vector::new(0.0, 0.0, 3.0), Vector::zero(), joint);

	let (mut furthest, mut furthest_aside) = (0.0f32, 0.0f32);
	for step in 0..300 {
		scene.run(1);
		let bar = scene.body(bar);
		// A bar that is carried around the limit this fast is past it by what a step's share of the way back
		// does not take up.
		assert!(lean(bar, level) <= 0.55, "the bar leans {} in step {step}", lean(bar, level));
		furthest = furthest.max(lean(bar, level));
		furthest_aside = furthest_aside.max(bar.position.z().abs());
	}
	assert!(furthest >= 0.47, "the bar only leaned {furthest}");
	// Half a meter out along a bar that leans as far as it may straight to the side is 24 cm aside.
	assert!(furthest_aside >= 0.15, "the bar only went {furthest_aside} aside");
}

#[test]
fn a_ball_joint_stops_its_body_at_its_limits() {
	// A bar that sticks out to the side and spins about its length, one way and the other. Gravity leans it
	// down as far as the joint lets it, and the spin turns it as far as the joint lets it that way.
	for (spin, stop) in [(6.0, 0.6), (-6.0, -0.4)] {
		let level = Orientation::identity();
		let joint = |post, bar, axis| {
			let twist = math::Radians::new(-0.4)..=math::Radians::new(0.6);
			Constraint::ball(post, bar, axis, Some(math::Radians::new(0.5)), Some(twist))
		};
		let (mut scene, bar, pivot) = make_jointed_bar(level, Vector::zero(), Vector::new(spin, 0.0, 0.0), joint);

		// Nothing holds the bar at the end of the limit that the spin takes it to, so that is only as far as it
		// gets.
		let mut furthest = 0.0f32;
		for _ in 0..240 {
			scene.run(1);
			let twist = twist(scene.body(bar), level);
			furthest = if twist.abs() > furthest.abs() { twist } else { furthest };
		}
		assert!(
			(furthest - stop).abs() <= 0.03,
			"the bar turned as far as {furthest}, not {stop}"
		);

		let bar = scene.body(bar);
		assert!(
			(lean(bar, level) - 0.5).abs() <= 0.03,
			"the bar rests leaning {}",
			lean(bar, level)
		);
		assert!((bar.to_world(bar_end(-1.0)) - pivot).length() <= 0.03);
	}
}

/// Returns a dynamic box of `mass` kilograms that contacts and constraints turn, with its middle at `position`
/// and sides twice as long as `half`.
fn make_part(position: math::Point, half: [f32; 3], mass: f32) -> PhysicsBody {
	let mut body = make_rotating_box_body(position);
	body.collision_shape = Shapes::Cube {
		size: Vector::from_array(half),
	};
	body.inv_mass = 1.0 / mass;
	body
}

#[test]
fn a_ragdoll_that_falls_over_comes_to_rest_on_the_ground_in_one_piece() {
	let mut scene = Scene::new(1);
	let mut ground = make_ground_body();
	ground.friction = 0.5;
	scene.add(ground);

	// A figure that stands on the ground with its arms out to the sides, 1.9 meters tall. Its parts leave gaps
	// at the joints, wide enough that two jointed parts do not touch however far the joint lets them turn.
	let feet = 1.02;
	let place = |x: f32, y: f32| math::Point::new(x, feet + y, 0.0);
	let radians = math::Radians::new;
	let (x, y) = (
		Vector::<LocalSpace>::new(1.0, 0.0, 0.0),
		Vector::<LocalSpace>::new(0.0, 1.0, 0.0),
	);
	let axis = |along: Vector<LocalSpace>| along.normalized().unwrap();

	let mut torso = make_part(place(0.0, 1.3), [0.2, 0.3, 0.1], 10.0);
	// A push that topples the figure forward and to the side.
	torso.linear_velocity = Vector::new(0.5, 0.0, 1.5);
	let torso = scene.add(torso);
	let mut parts = vec![torso];
	// Each joint, as the two parts it joins and where it is.
	let mut joints: Vec<(Handle, Handle, math::Point)> = Vec::new();
	let mut join = |scene: &mut Scene, at: math::Point, joint: Constraint| {
		let [first, second] = joint.bodies();
		let anchor =
			|handle| math::Point::<LocalSpace>::origin() + Vector::from_array((at - scene.body(handle).position).to_array());
		scene.join(joint.with_anchors(anchor(first), anchor(second)));
		joints.push((first, second, at));
	};

	let head = scene.add(make_part(place(0.0, 1.8), [0.1, 0.1, 0.1], 4.0));
	parts.push(head);
	let neck = Constraint::ball(torso, head, axis(y), Some(radians(0.4)), Some(radians(-0.5)..=radians(0.5)));
	join(&mut scene, place(0.0, 1.65), neck);

	for side in [-1.0, 1.0] {
		let upper_arm = scene.add(make_part(place(side * 0.5, 1.5), [0.15, 0.05, 0.05], 2.0));
		let forearm = scene.add(make_part(place(side * 0.9, 1.5), [0.15, 0.05, 0.05], 2.0));
		let thigh = scene.add(make_part(place(side * 0.1, 0.7), [0.05, 0.2, 0.05], 2.0));
		let shin = scene.add(make_part(place(side * 0.1, 0.2), [0.05, 0.2, 0.05], 2.0));
		parts.extend([upper_arm, forearm, thigh, shin]);

		let bend = || Some(radians(0.0)..=radians(1.4));
		let shoulder = Constraint::ball(
			torso,
			upper_arm,
			axis(x * side),
			Some(radians(1.2)),
			Some(radians(-0.6)..=radians(0.6)),
		);
		join(&mut scene, place(side * 0.275, 1.5), shoulder);
		join(
			&mut scene,
			place(side * 0.7, 1.5),
			Constraint::hinge(upper_arm, forearm, axis(y), bend()),
		);
		let hip = Constraint::constant_velocity(torso, thigh, axis(-y), Some(radians(1.0)));
		join(&mut scene, place(side * 0.1, 0.95), hip);
		join(
			&mut scene,
			place(side * 0.1, 0.45),
			Constraint::hinge(thigh, shin, axis(x), bend()),
		);
	}

	// Where each joint is from the middle of each of its two parts, which have not turned yet.
	let reaches: Vec<[Vector; 2]> = (joints.iter())
		.map(|&(first, second, at)| [first, second].map(|handle| at - scene.body(handle).position))
		.collect();
	// Returns how far apart the two parts of the joint that is furthest apart have it.
	let furthest_apart = |scene: &Scene| {
		let apart = joints.iter().zip(&reaches).map(|(&(first, second, _), reaches)| {
			let [first, second] = [(first, reaches[0]), (second, reaches[1])].map(|(handle, reach)| {
				let body = scene.body(handle);
				body.position + body.orientation.rotate_vector(reach)
			});
			(second - first).length()
		});
		apart.fold(0.0, f32::max)
	};

	let mut furthest_ever = 0.0f32;
	for _ in 0..480 {
		scene.run(1);
		furthest_ever = furthest_ever.max(furthest_apart(&scene));
	}

	// The knees give the most, when the legs take the weight of the figure, which is eleven times theirs.
	assert!(furthest_ever <= 0.1, "a joint came {furthest_ever} apart");
	assert!(
		furthest_apart(&scene) <= 0.03,
		"a joint rests {} apart",
		furthest_apart(&scene)
	);
	for (part, &handle) in parts.iter().enumerate() {
		let body = scene.body(handle);
		// The ground's top is a meter up, and the thinnest part lies with its middle 5 cm above that.
		let height = body.position.y();
		assert!((1.03..=1.25).contains(&height), "part {part} rests at {height}");
		let speed = body.linear_velocity.length();
		assert!(speed <= 0.05, "part {part} moves at {speed}");
	}
}

#[test]
fn a_joint_with_resistance_lets_its_body_turn_back() {
	// A bar that hangs down and is knocked into a swing, with and without a joint that resists.
	let furthest_and_last = |resistance: f32| {
		let hanging = hanging();
		let joint = |post, bar, axis| {
			Constraint::ball(post, bar, axis, None, None).with_resistance(Resistance::Linear { stiffness: resistance })
		};
		let (mut scene, bar, _) = make_jointed_bar(hanging, Vector::new(2.0, 0.0, 0.0), Vector::zero(), joint);
		let mut furthest = 0.0f32;
		for _ in 0..600 {
			scene.run(1);
			furthest = furthest.max(lean(scene.body(bar), hanging));
		}
		(furthest, lean(scene.body(bar), hanging))
	};

	let (free, _) = furthest_and_last(0.0);
	let (furthest, last) = furthest_and_last(5.0);

	// The resistance stops the bar short of where it swings to freely, and does not hold it there: gravity
	// brings the bar back, to swing less far every time.
	assert!(furthest <= free - 0.1, "the bar swung out {furthest}, and {free} freely");
	assert!(last <= 0.05, "the bar ends leaning {last}");
}

/// The `Scene` struct holds a world that its test fills and disturbs as an application would, through the world's
/// factories and channels, and tells what the world's steps publish.
struct Scene {
	world: World,
	bodies: Factory<Body>,
	constraints: Factory<Constraint>,
	deletes: DefaultChannel<DeleteMessage>,
	authoring: DefaultChannel<TransformationUpdate>,
	authored: DefaultListener<TransformationUpdate>,
	published: DefaultChannel<TransformationUpdate>,
	reader: DefaultListener<TransformationUpdate>,
	alley: Alley,
	/// The ground, whose top is at height zero, in a scene [`Self::on_ground`].
	ground: Handle,
}

impl Scene {
	/// Returns a world without bodies, whose steps run on `lanes` lanes, whatever the machine running the test
	/// would choose.
	fn new(lanes: usize) -> Self {
		let bodies = crate::core::standalone::factory::<Body>();
		let constraints = crate::core::standalone::factory::<Constraint>();
		let deletes = crate::core::standalone::channel();
		let authoring = crate::core::standalone::channel();
		let published = crate::core::standalone::channel();
		let mut world = World::new(
			bodies.listener(),
			constraints.listener(),
			deletes.listener(),
			crate::core::standalone::factory::<RayQuery>().listener(),
			crate::core::standalone::factory(),
			crate::core::standalone::channel(),
		);
		world.set_step_lanes(StepLanes::new([(0, lanes)]));
		Self {
			world,
			authored: authoring.listener(),
			reader: published.listener(),
			bodies,
			constraints,
			deletes,
			authoring,
			published,
			alley: Alley::with_parallelism(lanes),
			ground: test_handle(),
		}
	}

	/// Returns a world with level ground, whose steps run on `lanes` lanes.
	fn on_ground(lanes: usize) -> Self {
		let mut scene = Self::new(lanes);
		let ground = Body::new(BodyTypes::Static, Shapes::cube(Vector::new(30.0, 1.0, 30.0)));
		scene.ground = scene.spawn(ground, math::Point::new(0.0, -1.0, 0.0));
		scene
	}

	/// Adds `body` to the world as it is, and returns the handle that constraints name it by.
	fn add(&mut self, body: PhysicsBody) -> Handle {
		let handle = body.handle;
		let index = self.world.bodies.get_mut().push(body);
		self.world.handles_to_bodies.insert(handle, index);
		handle
	}

	/// Creates a rod of `length` meters between the origins of two bodies, and returns its handle. The world
	/// takes it up in its next step.
	fn rod(&self, first: Handle, second: Handle, length: f32) -> Handle {
		self.join(Constraint::distance(first, second, length))
	}

	/// Creates `constraint` and returns its handle. The world takes it up in its next step.
	fn join(&self, constraint: Constraint) -> Handle {
		self.constraints.create(constraint)
	}

	/// Creates `body` at `position` and returns its handle. The world takes it up in its next step.
	fn spawn(&self, body: Body, position: math::Point) -> Handle {
		let handle = test_handle();
		self.bodies.derive(handle, body);
		self.place(handle, position);
		handle
	}

	/// Creates a one-meter box of one kilogram with its middle at `position`.
	fn spawn_box(&self, position: math::Point) -> Handle {
		self.spawn(
			Body::new(BodyTypes::Dynamic, Shapes::cube(Vector::new(0.5, 0.5, 0.5))),
			position,
		)
	}

	/// Moves the body that was created with `handle` to `position`, as its author.
	fn place(&self, handle: Handle, position: math::Point) {
		self.authoring
			.send(TransformationUpdate::new(handle, Transform::from_position(position)));
	}

	/// Deletes what was created with `handle`.
	fn delete(&mut self, handle: Handle) {
		self.deletes.send(DeleteMessage::new(handle));
		self.world.process_pending_deletions();
	}

	/// Advances the world by `steps` sixtieths of a second. Returns the handles of the bodies that the last of
	/// those steps published, which are the bodies that it moved.
	fn run(&mut self, steps: usize) -> Vec<Handle> {
		let dt = MediaTime::from_seconds_f32(1.0 / 60.0);
		let mut moved = Vec::new();
		for _ in 0..steps {
			self.world
				.update(Time::new(dt, dt), &mut self.authored, &self.published, &mut self.alley);
			moved.clear();
			while let Some(update) = self.reader.read() {
				moved.push(update.handle());
			}
		}
		moved
	}

	/// Advances the world until a step moves no body, which is when every body that can come to rest sleeps.
	/// Fails the test when that takes longer than `seconds`.
	fn run_to_rest(&mut self, seconds: usize) {
		let rested = (0..seconds * 60).any(|_| self.run(1).is_empty());
		assert!(rested, "the bodies are still simulated after {seconds} seconds");
	}

	/// Returns the body that was created with `handle`.
	fn body(&self, handle: Handle) -> &PhysicsBody {
		&self.world.bodies.all()[self.world.handles_to_bodies[&handle]]
	}

	/// Returns how high the origin of the body that was created with `handle` is.
	fn height(&self, handle: Handle) -> f32 {
		self.body(handle).position.y()
	}
}

#[test]
fn a_body_that_has_come_to_rest_sleeps_where_it_lies() {
	let mut scene = Scene::on_ground(1);
	let dropped = scene.spawn_box(math::Point::new(0.0, 3.0, 0.0));

	// While it falls and settles, every step moves the box.
	assert_eq!(scene.run(30), [dropped]);
	scene.run_to_rest(4);

	let at_rest = scene.body(dropped).position;
	assert!((at_rest.y() - 0.5).abs() <= 0.01, "the box rests at {}", at_rest.y());
	assert_eq!(scene.body(dropped).linear_velocity.length(), 0.0);
	// Nothing moves it from then on, and gravity does not pull it into the ground.
	assert!(scene.run(600).is_empty());
	assert_eq!(scene.body(dropped).position, at_rest);
}

#[test]
fn a_body_that_keeps_moving_stays_awake_however_slow_it_is_where_it_turns() {
	let mut scene = Scene::on_ground(1);
	// A ball that rolls slowly, which nothing stops on level ground.
	let ball = Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)).with_velocity(Vector::new(0.3, 0.0, 0.0));
	let ball = scene.spawn(ball, math::Point::new(-10.0, 0.5, 0.0));
	let post = scene.spawn(
		Body::new(BodyTypes::Static, Shapes::sphere(0.05)),
		math::Point::new(0.0, 6.0, 0.0),
	);
	let bob = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::sphere(0.1)),
		math::Point::new(1.0, 6.0, 0.0),
	);
	scene.constraints.create(Constraint::distance(post, bob, 1.0));

	// The bob stands still for a moment at each end of every swing.
	for second in 1..=20 {
		assert_eq!(scene.run(60), [ball, bob], "after {second} seconds");
	}
	assert!(scene.body(ball).position.x() >= -8.0);
}

#[test]
fn a_body_that_lands_on_a_sleeping_body_pushes_it_no_further_than_one_that_is_awake() {
	// Returns how low a box on the ground is pushed by a box that lands on it at eight meters a second.
	let lowest = |sleeps: bool| {
		let mut scene = Scene::on_ground(1);
		scene.world.set_sleeping(sleeps);
		let lower = scene.spawn_box(math::Point::new(0.0, 0.5, 0.0));
		scene.run(240);
		assert_eq!(scene.run(1).is_empty(), sleeps);

		let upper = scene.spawn_box(math::Point::new(0.0, 3.0, 0.0));
		let mut lowest = f32::MAX;
		for _ in 0..120 {
			scene.run(1);
			lowest = lowest.min(scene.height(lower));
		}
		assert!(
			(scene.height(upper) - 1.5).abs() <= 0.02,
			"the upper box is at {}",
			scene.height(upper)
		);
		lowest
	};

	// The sleeping box wakes in the step that the other one reaches it in, with the ground under it, so it
	// gives way as little as a box that never slept. Left without the ground for that step, it would sink
	// several centimeters.
	let (awake, asleep) = (lowest(false), lowest(true));
	assert!(awake >= 0.5 - 0.02, "the box that was awake was pushed down to {awake}");
	assert!(
		asleep >= awake - 0.002,
		"the sleeping box was pushed down to {asleep}, the other to {awake}"
	);
}

#[test]
fn a_body_that_comes_into_a_sleeping_body_moves_it() {
	// A ball that hits the box, whose momentum the box takes up as it would awake, and a wall without mass that is
	// put where it reaches a little into the box from the side. Each moves the box at least this far.
	let ball = Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5)).with_velocity(Vector::new(10.0, 0.0, 0.0));
	let wall = Body::new(BodyTypes::Static, Shapes::cube(Vector::new(0.5, 2.0, 2.0)));
	let comers = [
		("ball", ball, math::Point::new(-4.0, 0.5, 0.0), 1.0),
		("wall", wall, math::Point::new(-0.9, 2.0, 0.0), 0.09),
	];
	for (name, body, at, moved) in comers {
		let mut scene = Scene::on_ground(1);
		let lying = scene.spawn_box(math::Point::new(0.0, 0.5, 0.0));
		scene.run_to_rest(4);

		scene.spawn(body, at);
		scene.run(120);

		let x = scene.body(lying).position.x();
		assert!(x >= moved, "the {name} left the box at {x}");
	}
}

#[test]
fn sleeping_bodies_fall_when_what_they_lie_on_is_pushed_moved_or_deleted() {
	// How each case disturbs the lower of two boxes that sleep stacked on the ground.
	let disturbances: [(&str, fn(&mut Scene, Handle)); 3] = [
		("pushed", |scene, lower| {
			assert!(scene.world.apply_impulse(lower, Vector::new(30.0, 0.0, 0.0)));
		}),
		("moved", |scene, lower| scene.place(lower, math::Point::new(4.0, 3.0, 0.0))),
		("deleted", |scene, lower| scene.delete(lower)),
	];
	for (case, disturb) in disturbances {
		let mut scene = Scene::on_ground(1);
		let [lower, upper] = [0.5, 1.5].map(|height| scene.spawn_box(math::Point::new(0.0, height, 0.0)));
		scene.run_to_rest(6);

		disturb(&mut scene, lower);
		scene.run(120);

		// The upper box falls to the ground, and a lower box that its author put elsewhere lands where it was put.
		assert!(
			scene.height(upper) <= 1.0,
			"{case}: the upper box is at {}",
			scene.height(upper)
		);
		if case == "moved" {
			let lower = scene.body(lower).position;
			assert!(
				(lower.y() - 0.5).abs() <= 0.02 && (lower.x() - 4.0).abs() <= 0.02,
				"{lower:?}"
			);
			assert!(
				(scene.height(upper) - 0.5).abs() <= 0.02,
				"the upper box is at {}",
				scene.height(upper)
			);
		}
	}
}

#[test]
fn a_transform_that_moves_nothing_wakes_nothing() {
	let mut scene = Scene::on_ground(1);
	let lying = scene.spawn_box(math::Point::new(0.0, 0.5, 0.0));
	scene.run_to_rest(4);

	// An author that repeats where a body is, as one that writes every transform every tick does.
	let (body, ground) = (scene.body(lying), scene.ground);
	let at_rest = Transform::new(body.position, body.scale, body.orientation);
	for _ in 0..10 {
		scene.authoring.send(TransformationUpdate::new(lying, at_rest.clone()));
		scene.place(ground, math::Point::new(0.0, -1.0, 0.0));
		assert!(scene.run(1).is_empty());
	}
}

#[test]
fn constraints_wake_the_sleeping_bodies_that_they_take_hold_of_or_let_go() {
	let mut scene = Scene::on_ground(1);
	let post = scene.spawn(
		Body::new(BodyTypes::Static, Shapes::sphere(0.05)),
		math::Point::new(0.0, 6.0, 0.0),
	);
	let bob = scene.spawn(
		Body::new(BodyTypes::Dynamic, Shapes::sphere(0.1)),
		math::Point::new(0.0, 5.0, 0.0),
	);
	let rod = scene.constraints.create(Constraint::distance(post, bob, 1.0));
	let lying = scene.spawn_box(math::Point::new(3.0, 0.5, 0.0));
	// The bob hangs straight down from the start, so it and the box both come to rest.
	scene.run_to_rest(4);
	assert!((scene.height(bob) - 5.0).abs() <= 0.01);

	// A rod that is shorter than the box is far lifts the box off the ground.
	let lift = scene.constraints.create(Constraint::distance(post, lying, 5.0));
	scene.run(120);
	assert!(scene.height(lying) >= 0.7, "the box is at {}", scene.height(lying));

	// Without their rods, both fall.
	scene.delete(lift);
	scene.delete(rod);
	scene.run(180);
	assert!(scene.height(bob) <= 0.2 && scene.height(lying) <= 0.6);
}

#[test]
fn a_body_does_not_sleep_while_a_body_that_touches_it_moves() {
	let mut scene = Scene::on_ground(1);
	// A long plank that lies on the ground, with a ball that rolls along the top of it.
	let plank = Body::new(BodyTypes::Dynamic, Shapes::cube(Vector::new(6.0, 0.25, 1.0))).with_mass(50.0);
	let plank = scene.spawn(plank, math::Point::new(0.0, 0.25, 0.0));
	let ball = Body::new(BodyTypes::Dynamic, Shapes::sphere(0.25)).with_velocity(Vector::new(2.0, 0.0, 0.0));
	let ball = scene.spawn(ball, math::Point::new(-5.5, 0.75, 0.0));

	// The plank hardly moves under the ball, but it is simulated for as long as the ball is on it.
	for _ in 0..4 {
		let moved = scene.run(60);
		assert!(moved.contains(&plank) && moved.contains(&ball));
	}
	assert!((scene.body(plank).position.x()).abs() <= 0.5);

	// Once the ball has rolled off its end, the plank sleeps, though the ball rolls on.
	scene.run(300);
	assert!(scene.body(ball).position.x() >= 7.0);
	assert_eq!(scene.run(1), [ball]);
}

#[test]
fn bodies_that_a_moving_body_has_left_sleep_while_it_moves_on_the_others() {
	let mut scene = Scene::on_ground(1);
	// A row of boxes that touch side by side, with a ball that rolls along their tops.
	let row: Vec<Handle> = (0..12)
		.map(|column| scene.spawn_box(math::Point::new(column as f32 - 5.5, 0.5, 0.0)))
		.collect();
	scene.run_to_rest(4);
	let ball = Body::new(BodyTypes::Dynamic, Shapes::sphere(0.25)).with_velocity(Vector::new(2.0, 0.0, 0.0));
	let ball = scene.spawn(ball, math::Point::new(-5.5, 1.25, 0.0));

	// Once friction makes the ball roll, it is slower than it starts. After three seconds it is over the middle
	// of the row, and the first boxes, which it left more than a second ago, sleep.
	let moved = scene.run(180);
	assert!(
		moved.contains(&ball),
		"the ball is at rest at {}",
		scene.body(ball).position.x()
	);
	assert!(
		(-2.5..=2.5).contains(&scene.body(ball).position.x()),
		"the ball is at {}",
		scene.body(ball).position.x()
	);
	assert!(
		row[..3].iter().all(|lying| !moved.contains(lying)),
		"the boxes the ball left are simulated"
	);
}

#[test]
fn a_world_that_keeps_its_bodies_awake_simulates_them_all() {
	let mut scene = Scene::on_ground(1);
	let lying = scene.spawn_box(math::Point::new(0.0, 0.5, 0.0));
	scene.run_to_rest(4);

	scene.world.set_sleeping(false);
	for _ in 0..3 {
		assert_eq!(scene.run(60), [lying]);
	}
	assert!((scene.height(lying) - 0.5).abs() <= 0.01);

	scene.world.set_sleeping(true);
	scene.run_to_rest(2);
}

/// Returns where every body of a pile is once the pile has gone to sleep and a ball has been shot into it, in
/// a world whose steps run on `lanes` lanes.
fn woken_pile(lanes: usize) -> Vec<math::Point> {
	let mut scene = Scene::on_ground(lanes);
	// Enough boxes side by side for the lanes to share their contacts with the ground, with a second layer on
	// some of them.
	let mut boxes = Vec::new();
	for index in 0..CROWD_SIDE * CROWD_SIDE {
		let (column, row) = ((index % CROWD_SIDE) as f32, (index / CROWD_SIDE) as f32);
		let position = math::Point::new(column * 1.02 - 8.0, 0.5, row * 1.02 - 8.0);
		boxes.push(scene.spawn_box(position));
		if index % 5 == 0 {
			boxes.push(scene.spawn_box(position + Vector::new(0.0, 1.0, 0.0)));
		}
	}
	scene.run_to_rest(10);

	let ball = Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5))
		.with_mass(20.0)
		.with_velocity(Vector::new(15.0, 0.0, 4.0));
	boxes.push(scene.spawn(ball, math::Point::new(-12.0, 0.5, -3.0)));
	scene.run(90);
	boxes.iter().map(|handle| scene.body(*handle).position).collect()
}

#[test]
fn sleeping_bodies_wake_the_same_on_any_number_of_lanes() {
	let on_one = woken_pile(1);
	// The ball went through the pile, and what it hit moved.
	assert!(
		on_one
			.iter()
			.filter(|position| position.y() > 0.6 || position.y() < 0.4)
			.count() >= 10
	);

	for lanes in [2, 4] {
		assert_eq!(woken_pile(lanes), on_one, "on {lanes} lanes");
	}
}

#[test]
fn boxes_stacked_on_a_slope_that_friction_holds_them_on_stay_where_they_are() {
	// Ground that is tilted by half of what the boxes slide on it and on each other from.
	let tilt = Orientation::try_from_rotation_vector(Vector::<math::WorldSpace>::new(0.0, 0.0, -0.125)).unwrap();
	let mut ground = make_ground_body();
	ground.friction = 0.5;
	ground.orientation = tilt;
	ground.rotates = true;
	let up = tilt.rotate_vector(Vector::<math::WorldSpace>::new(0.0, 1.0, 0.0));
	let boxes = (0..2).map(|layer| {
		let mut body = make_rotating_box_body(math::Point::origin() + up * (1.5 + layer as f32));
		body.orientation = tilt;
		body
	});
	let mut world = make_world();
	// Boxes that sleep would stay where they are whatever friction did.
	world.set_sleeping(false);
	*world.bodies.get_mut() = std::iter::once(ground).chain(boxes).collect();
	let dt = MediaTime::from_seconds_f32(1.0 / 60.0);
	step(&mut world, dt, 120, &crate::core::standalone::channel());
	let settled: Vec<math::Point> = world.bodies.all().iter().map(|body| body.position).collect();
	step(&mut world, dt, 600, &crate::core::standalone::channel());

	// The upper box is only held by friction that the lower one passes on to the ground. Friction that started
	// every step from nothing let both slide more than ten centimeters in these ten seconds.
	for (layer, (body, settled)) in world.bodies.all().iter().zip(settled).enumerate().skip(1) {
		let slid = (body.position - settled).length();
		assert!(slid <= 0.01, "box {layer} slid {slid} in ten seconds");
	}
}

/// Returns a kinematic capsule shaped like a character, upright, with its feet at its origin.
fn character(gravity: bool) -> Body {
	Body::new(
		BodyTypes::Kinematic,
		Shapes::capsule(0.35, 1.8, math::Point::new(0.0, 0.9, 0.0)),
	)
	.with_rotation(false)
	.with_gravity(gravity)
}

/// Creates a static wall four meters tall and wide, half a meter thick, whose side that faces down `axis` is
/// 1.75 meters from the origin along it.
fn spawn_wall(scene: &Scene, axis: usize) -> Handle {
	let mut half_sizes = [2.0, 2.0, 2.0];
	half_sizes[axis] = 0.25;
	let mut middle = [0.0; 3];
	middle[axis] = 2.0;
	scene.spawn(
		Body::new(
			BodyTypes::Static,
			Shapes::cube(Vector::new(half_sizes[0], half_sizes[1], half_sizes[2])),
		),
		math::Point::new(middle[0], middle[1], middle[2]),
	)
}

/// Where a character's origin stops in front of a wall that [`spawn_wall`] made, along that wall's axis: the wall's
/// side, less the capsule's radius and the skin.
const BEFORE_WALL: f32 = 1.75 - 0.35 - SKIN;

#[test]
fn a_kinematic_body_stops_one_skin_short_of_a_wall_in_its_way_and_publishes_where_it_stopped() {
	let mut scene = Scene::new(1);
	spawn_wall(&scene, 0);
	let walker = scene.spawn(character(false), math::Point::origin());
	scene.run(1);

	scene.place(walker, math::Point::new(5.0, 0.0, 0.0));
	assert_eq!(scene.run(1), [walker]);
	let stopped = scene.body(walker).position;
	assert!(
		(stopped.x() - BEFORE_WALL).abs() <= 0.002,
		"the body stopped at {}",
		stopped.x()
	);
	assert_eq!((stopped.y(), stopped.z()), (0.0, 0.0));

	// Sent into the wall again, it stays where it is, and the step still says where that is.
	scene.place(walker, math::Point::new(5.0, 0.0, 0.0));
	assert_eq!(scene.run(1), [walker]);
	assert_eq!(scene.body(walker).position, stopped);
}

#[test]
fn a_kinematic_body_slides_along_a_wall_it_meets_at_an_angle() {
	let mut scene = Scene::new(1);
	spawn_wall(&scene, 0);
	let walker = scene.spawn(character(false), math::Point::origin());
	scene.run(1);

	scene.place(walker, math::Point::new(3.0, 0.0, 3.0));
	scene.run(1);
	// The wall takes away the part of the move into it, and the body keeps all of the part along it.
	let slid = scene.body(walker).position;
	assert!((slid.x() - BEFORE_WALL).abs() <= 0.01, "the body stopped at x {}", slid.x());
	assert!((slid.z() - 3.0).abs() <= 0.001, "the body slid to z {}", slid.z());
}

#[test]
fn a_kinematic_body_sent_into_an_inside_corner_passes_through_neither_wall() {
	let mut scene = Scene::new(1);
	spawn_wall(&scene, 0);
	spawn_wall(&scene, 2);
	let walker = scene.spawn(character(false), math::Point::origin());
	scene.run(1);

	for target in [
		math::Point::new(3.0, 0.0, 3.0),
		math::Point::new(3.0, 0.0, 2.0),
		math::Point::new(2.0, 0.0, 3.0),
	] {
		scene.place(walker, target);
		scene.run(1);
		let at = scene.body(walker).position;
		// The capsule's side reaches no further than either wall's.
		let reaches = |along: f32| along + 0.35 <= 1.75;
		assert!(reaches(at.x()) && reaches(at.z()), "the body is at {at:?}");
	}
}

#[test]
fn a_kinematic_body_with_gravity_falls_to_the_ground_and_one_without_stays() {
	let mut scene = Scene::on_ground(1);
	let falling = scene.spawn(character(true), math::Point::new(0.0, 2.0, 0.0));
	let floating = scene.spawn(character(false), math::Point::new(3.0, 2.0, 0.0));

	scene.run(120);
	assert!(
		(scene.height(falling) - SKIN).abs() <= 0.002,
		"the body fell to {}",
		scene.height(falling)
	);
	assert_eq!(scene.height(floating), 2.0);
	// On the ground, it stays put without a target, and no step has to move it.
	assert!(scene.run(10).is_empty());
}

#[test]
fn a_kinematic_body_with_gravity_walks_off_a_ledge_and_falls() {
	let mut scene = Scene::on_ground(1);
	// A one-meter platform; the body starts standing in its top, and is pushed out onto it.
	scene.spawn(
		Body::new(BodyTypes::Static, Shapes::cube(Vector::new(1.0, 0.5, 1.0))),
		math::Point::new(0.0, 0.5, 0.0),
	);
	let walker = scene.spawn(character(true), math::Point::new(0.0, 1.0, 0.0));
	scene.place(walker, math::Point::new(0.0, 0.9, 0.0));
	scene.run(10);
	assert!(
		(scene.height(walker) - (1.0 + SKIN)).abs() <= 0.002,
		"the body stands at {}",
		scene.height(walker)
	);

	scene.place(walker, math::Point::new(3.0, scene.height(walker), 0.0));
	scene.run(120);
	assert!(
		(scene.height(walker) - SKIN).abs() <= 0.002,
		"the body fell to {}",
		scene.height(walker)
	);
	assert_eq!(scene.body(walker).position.x(), 3.0);
}

#[test]
fn a_kinematic_body_is_placed_where_its_first_transform_says_and_moves_out_of_what_it_is_in() {
	let mut scene = Scene::new(1);
	scene.spawn(
		Body::new(BodyTypes::Static, Shapes::cube(Vector::new(0.5, 0.5, 0.5))),
		math::Point::new(0.0, 1.0, 0.0),
	);
	let walker = scene.spawn(character(false), math::Point::new(0.2, 0.0, 0.0));
	scene.run(1);
	assert_eq!(scene.body(walker).position, math::Point::new(0.2, 0.0, 0.0));
	assert!(overlap(&scene.world) > 0.0);

	scene.place(walker, math::Point::new(0.3, 0.0, 0.0));
	scene.run(1);
	assert_eq!(
		overlap(&scene.world),
		0.0,
		"the body is still in the box at {:?}",
		scene.body(walker).position
	);
}
