//! The physics system an application steps on its world scope.

use std::ops::{Deref, DerefMut};

use resource_management::parameters::Parameters;

#[cfg(feature = "headed")]
use crate::{
	configuration::ConfigurationPort,
	simulation::physics::drawing::{Drawing, PHYSICS_DEBUG_CONFIGURATION, PhysicsDebugSettings},
};
use crate::{
	core::{
		execution::alley::Alley,
		messaging::channel::DefaultChannel,
		messaging::listener::{DefaultListener, Listener},
		messaging::message::DeleteMessage,
		messaging::message_bus::MessageScope,
	},
	simulation::physics::dynabit,
	simulation::space::transform::TransformationUpdate,
	simulation::time::Time,
};

/// The `Physics` struct simulates the bodies of a world scope and publishes where they move on its transform route.
///
/// Create it with [`Self::new`] before the bodies it must simulate, then call [`Self::step`] once per
/// simulation step, after everything that posts transforms for that step, and [`Self::flush_deletions`] where
/// deleted bodies should leave the simulation, such as the start of the next step. It dereferences to the
/// [`dynabit::World`] it steps for settings such as [`dynabit::World::set_sleeping`].
///
/// # Configuration
/// Read from the parameters the caller routes to it, usually `app.parameters().scope("physics")`:
/// - `step-lanes`: Replaces how many lanes a step runs on, as `bodies:lanes` pairs such as `512:2,4000:4`: steps
///   of at least 512 bodies run on two lanes and steps of at least 4,000 on four. Smaller steps, and steps given
///   one lane, run on the calling thread, so `0:1` keeps every step there. The default suits the machine: it never
///   uses more lanes than the processor's fastest cores have hardware threads; see
///   [`StepLanes::for_machine`](crate::simulation::physics::StepLanes::for_machine). Set it per machine, such as with the
///   `BE_PHYSICS__STEP_LANES` environment variable, when measurements there show better counts.
/// - `debug`, `debug.colliders`, `debug.contacts`, `debug.joints`, `debug.rays`: When `true`, draws colliders,
///   contacts, constraints, and ray queries in the world as debug meshes, which the application shows by registering
///   `GraphicsApplication::setup_debug_mesh_render_pass` first. Connect [`Self::with_configuration`] with
///   `app.configure(Physics::DEBUG_CONFIGURATION)` to toggle them live from the editor palette (`Cmd+.` / `Cmd+K`),
///   console, or HTTP inspector. See [Debug drawing](/docs/reference/physics#debug-drawing) for what each shape and
///   color means.
pub struct Physics {
	world: dynabit::World,
	transforms: DefaultChannel<TransformationUpdate>,
	/// Reads the transforms authored for a step, and afterwards the ones the step published, so the step's
	/// own results never come back as authored transforms.
	authored: DefaultListener<TransformationUpdate>,
	/// Reads which entities an outside driver places, for [`dynabit::World::set_driven`].
	driven: DefaultListener<crate::core::factory::CreateMessage<crate::simulation::space::Driven>>,
	/// World scope kept to construct [`Drawing`] lazily when runtime debug settings turn on.
	#[cfg(feature = "headed")]
	scope: MessageScope,
	/// Active physics debug drawing toggles, updated from startup parameters and [`Self::configuration`].
	#[cfg(feature = "headed")]
	debug_settings: PhysicsDebugSettings,
	/// Runtime configuration port for `physics.debug*`, when attached via [`Self::with_configuration`].
	#[cfg(feature = "headed")]
	configuration: Option<ConfigurationPort>,
	/// Shows what each step simulated while [`Self::debug_settings`] enables any category.
	#[cfg(feature = "headed")]
	drawing: Option<Drawing>,
}

impl Physics {
	/// Configuration prefix to pass to `GraphicsApplication::configure` for [`Self::with_configuration`].
	#[cfg(feature = "headed")]
	pub const DEBUG_CONFIGURATION: &'static str = PHYSICS_DEBUG_CONFIGURATION;

	/// Creates a simulation of the bodies, constraints, and ray queries published in `scope` from now on, set up
	/// from `parameters`, the physics subtree of the application's.
	pub fn new(scope: &MessageScope, parameters: impl Parameters) -> Self {
		let transforms = scope.channel::<TransformationUpdate>();
		let authored = transforms.listener();
		let mut world = dynabit::World::new(
			scope.factory().listener(),
			scope.factory().listener(),
			scope.channel::<DeleteMessage>().listener(),
			scope.factory().listener(),
			scope.factory(),
			scope.channel(),
		);
		// A typo in a setting meant for this machine stops startup instead of silently leaving the defaults in place.
		if let Some(step_lanes) = parameters.get_parameter("step-lanes") {
			world.set_step_lanes(step_lanes.parse().unwrap_or_else(|error| panic!("{error}")));
		}
		#[cfg(feature = "headed")]
		let debug_settings = PhysicsDebugSettings::from_parameters(&parameters);
		#[cfg(feature = "headed")]
		world.set_record_ray_queries(debug_settings.show_rays());
		Self {
			world,
			transforms,
			authored,
			driven: scope.factory().listener(),
			#[cfg(feature = "headed")]
			scope: scope.clone(),
			#[cfg(feature = "headed")]
			debug_settings,
			#[cfg(feature = "headed")]
			configuration: None,
			#[cfg(feature = "headed")]
			drawing: debug_settings.any().then(|| Drawing::new(scope)),
		}
	}

	/// Connects a runtime [`ConfigurationPort`] (typically `app.configure(Physics::DEBUG_CONFIGURATION)`) so
	/// `physics.debug`, `physics.debug.colliders`, `physics.debug.contacts`, `physics.debug.joints`, and
	/// `physics.debug.rays` appear in the editor palette, console, and HTTP inspector and take effect live on the next
	/// step.
	#[cfg(feature = "headed")]
	pub fn with_configuration(mut self, port: ConfigurationPort) -> Self {
		port.declare(
			PhysicsDebugSettings::SETTINGS
				.iter()
				.map(|setting| setting.parameter(self.debug_settings)),
		);
		self.configuration = Some(port);
		self.drain_configuration();
		self
	}

	/// Drains queued runtime configuration updates for `physics.debug*` into [`Self::debug_settings`].
	#[cfg(feature = "headed")]
	fn drain_configuration(&mut self) {
		if let Some(port) = &self.configuration {
			port.drain(&mut self.debug_settings, PhysicsDebugSettings::SETTINGS);
		}
		self.world.set_record_ray_queries(self.debug_settings.show_rays());
	}

	/// Advances the simulation by `time`, running the step as one execution of `alley`.
	///
	/// The step runs on as many of `alley`'s lanes as its size pays for; see [`dynabit::World::update`]. No other
	/// dispatch of `alley` may be running, so call it outside lane executions such as
	/// `GraphicsApplication::run_lanes`.
	pub fn step(&mut self, time: Time, alley: &mut Alley) {
		#[cfg(feature = "headed")]
		self.drain_configuration();
		while let Some(driven) = self.driven.read() {
			self.world.set_driven(driven.handle(), driven.data().driver().is_some());
		}
		self.world.update(time, &mut self.authored, &self.transforms, alley);
		// Physics results return on the shared transform route; drop them so the next step collects only
		// authored transforms.
		while self.authored.read().is_some() {}
		#[cfg(feature = "headed")]
		{
			if self.debug_settings.any() {
				let drawing = self.drawing.get_or_insert_with(|| Drawing::new(&self.scope));
				drawing.update(&self.world, self.debug_settings, time.delta() > crate::simulation::time::MediaTime::ZERO);
			} else if let Some(mut drawing) = self.drawing.take() {
				drawing.clear();
			}
		}
	}

	/// Removes the bodies and constraints of every deletion published since the last call.
	///
	/// Call it where other systems have finished reading the deleted bodies, such as the start of a step.
	pub fn flush_deletions(&mut self) {
		self.world.process_pending_deletions();
	}
}

impl Deref for Physics {
	type Target = dynabit::World;

	fn deref(&self) -> &Self::Target {
		&self.world
	}
}

impl DerefMut for Physics {
	fn deref_mut(&mut self) -> &mut Self::Target {
		&mut self.world
	}
}

#[cfg(test)]
mod tests {
	use math::{Point, Vector};

	use super::*;
	use crate::{
		core::{
			factory::Creator as _,
			handle::Handle,
			messaging::channel::Channel as _,
			messaging::message_bus::{MessageBus, MessageBusConfig},
		},
		simulation::physics::{Body, BodyTypes, OverlapEvent, RayQuery, RayQueryResponse, Shapes},
		simulation::space::Transform,
		simulation::time::MediaTime,
	};

	#[test]
	fn a_ray_query_made_in_one_tick_is_answered_to_its_client_in_the_next() {
		// A ticking bus, run the way the application runs it: a tick begins, application code runs, then physics
		// steps.
		let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
		let world = bus.new_scope("world");
		let mut physics = Physics::new(&world, &[][..] as &[resource_management::parameters::Parameter]);
		let mut responses = world.factory::<RayQueryResponse>().listener();
		let mut alley = Alley::with_parallelism(1);
		let step = MediaTime::from_seconds_f32(1.0 / 60.0);

		bus.begin_tick();
		// The ground's top is at height one.
		let ground: Handle = world
			.create(Body::new(BodyTypes::Static, Shapes::cube(Vector::new(4.0, 1.0, 4.0))))
			.handle();
		world
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(ground, Transform::identity()));
		let query: Handle = world
			.create(RayQuery::segment(Point::new(0.0, 10.0, 0.0), Point::new(0.0, -10.0, 0.0)).expect("a segment"))
			.handle();
		physics.step(Time::new(step, step), &mut alley);
		physics.flush_deletions();

		bus.begin_tick();
		let response = responses.read().expect("the response arrives in the next tick");
		assert_eq!(response.data().query(), query);
		assert_eq!(response.data().hit().map(|hit| hit.body()), Some(ground));
		assert!(responses.read().is_none());
	}

	#[test]
	fn a_query_with_a_radius_sweeps_a_ball_and_passes_over_the_body_it_ignores() {
		let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
		let world = bus.new_scope("world");
		let mut physics = Physics::new(&world, &[][..] as &[resource_management::parameters::Parameter]);
		let mut responses = world.factory::<RayQueryResponse>().listener();
		let mut alley = Alley::with_parallelism(1);
		let step = MediaTime::from_seconds_f32(1.0 / 60.0);

		bus.begin_tick();
		// A wall whose near face is at x = 4, spanning y and z from -1 to 1, and a character's ball in front of it.
		let wall: Handle = world
			.create(Body::new(BodyTypes::Static, Shapes::cube(Vector::new(1.0, 1.0, 1.0))))
			.handle();
		let character: Handle = world.create(Body::new(BodyTypes::Static, Shapes::sphere(0.3))).handle();
		let transforms = world.channel::<TransformationUpdate>();
		transforms.send(TransformationUpdate::new(
			wall,
			Transform::from_position(Point::new(5.0, 0.0, 0.0)),
		));
		transforms.send(TransformationUpdate::new(character, Transform::identity()));
		let along = |y: f32| RayQuery::segment(Point::new(1.0, y, 0.0), Point::new(10.0, y, 0.0)).expect("a segment");
		// A ball stops its radius short of the wall's face.
		let ball = world.create(along(0.0).with_radius(0.25)).handle();
		// A ball passing just above the wall's top edge still grazes it, where a point would pass.
		let graze = world.create(along(1.2).with_radius(0.25)).handle();
		let point = world.create(along(1.2)).handle();
		// A query from inside the character meets it, unless it ignores it.
		let from_inside = RayQuery::segment(Point::new(0.0, 0.0, 0.0), Point::new(10.0, 0.0, 0.0)).expect("a segment");
		let met = world.create(from_inside).handle();
		let ignored = world.create(from_inside.ignoring(character)).handle();
		physics.step(Time::new(step, step), &mut alley);
		physics.flush_deletions();

		bus.begin_tick();
		let mut answers = std::collections::HashMap::new();
		while let Some(response) = responses.read() {
			answers.insert(response.data().query(), response.data().hit());
		}
		let ball = answers[&ball].expect("the ball meets the wall");
		assert_eq!(ball.body(), wall);
		// The ball's center travels from x = 1 to x = 4 - 0.25.
		assert!((ball.distance() - 2.75).abs() < 1e-3, "distance {}", ball.distance());
		assert_eq!(answers[&graze].map(|hit| hit.body()), Some(wall));
		assert_eq!(answers[&point], None);
		let met = answers[&met].expect("the query meets the character it starts in");
		assert_eq!((met.body(), met.distance()), (character, 0.0));
		assert_eq!(answers[&ignored].map(|hit| hit.body()), Some(wall));
	}

	#[test]
	fn a_cone_sensor_posts_enter_and_exit_events_without_blocking_rays_or_kinematic_motion() {
		let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
		let world = bus.new_scope("world");
		let mut physics = Physics::new(&world, &[][..] as &[resource_management::parameters::Parameter]);
		let mut overlaps = world.channel::<OverlapEvent>().listener();
		let mut responses = world.factory::<RayQueryResponse>().listener();
		let transforms = world.channel::<TransformationUpdate>();
		let mut alley = Alley::with_parallelism(1);
		let step = MediaTime::from_seconds_f32(1.0 / 60.0);

		// World with zero Dynamic bodies (only Sensor + Kinematic + Static, matching third_person).
		bus.begin_tick();
		let sensor = world
			.create(Body::new(
				BodyTypes::Sensor,
				Shapes::cone(4.0, 8.0, Point::new(0.0, 1.0, 0.0)),
			))
			.handle();
		transforms.send(TransformationUpdate::new(sensor, Transform::identity()));

		let target = world
			.create(
				Body::new(BodyTypes::Kinematic, Shapes::capsule(0.3, 1.8, Point::new(0.0, 0.9, 0.0)))
					.with_rotation(false)
					.with_gravity(false),
			)
			.handle();
		// Place target behind the cone (outside).
		transforms.send(TransformationUpdate::new(
			target,
			Transform::from_position(Point::new(0.0, 0.0, -3.0)),
		));
		physics.step(Time::new(step, step), &mut alley);
		physics.flush_deletions();

		// Tick 2: no overlap yet; move target into the cone and cast a ray through the cone toward the target.
		bus.begin_tick();
		assert!(overlaps.read().is_none());
		transforms.send(TransformationUpdate::new(
			target,
			Transform::from_position(Point::new(0.0, 0.0, 4.0)),
		));
		let ray = world
			.create(RayQuery::segment(Point::new(0.0, 1.0, 0.5), Point::new(0.0, 1.0, 10.0)).expect("a segment"))
			.handle();
		physics.step(Time::new(step, step), &mut alley);
		physics.flush_deletions();

		// Tick 3: target entered the cone (not blocked by sensor), ray passed through sensor and hit target.
		bus.begin_tick();
		assert_eq!(overlaps.read(), Some(OverlapEvent::Entered { sensor, other: target }));
		assert!(overlaps.read().is_none());
		let response = responses.read().expect("ray query answered");
		assert_eq!(response.data().query(), ray);
		assert_eq!(response.data().hit().map(|hit| hit.body()), Some(target));

		// Stay inside the cone: no duplicate Entered event.
		physics.step(Time::new(step, step), &mut alley);
		physics.flush_deletions();

		bus.begin_tick();
		assert!(overlaps.read().is_none());

		// Move target out of the cone: Exited fires once.
		transforms.send(TransformationUpdate::new(
			target,
			Transform::from_position(Point::new(0.0, 0.0, 12.0)),
		));
		physics.step(Time::new(step, step), &mut alley);
		physics.flush_deletions();

		bus.begin_tick();
		assert_eq!(overlaps.read(), Some(OverlapEvent::Exited { sensor, other: target }));
		assert!(overlaps.read().is_none());

		// Re-enter and then delete the sensor: Exited fires on deletion.
		transforms.send(TransformationUpdate::new(
			target,
			Transform::from_position(Point::new(0.0, 0.0, 4.0)),
		));
		physics.step(Time::new(step, step), &mut alley);
		physics.flush_deletions();

		bus.begin_tick();
		assert_eq!(overlaps.read(), Some(OverlapEvent::Entered { sensor, other: target }));
		world.channel::<DeleteMessage>().send(DeleteMessage::new(sensor));
		physics.flush_deletions();
		physics.step(Time::new(step, step), &mut alley);

		bus.begin_tick();
		assert_eq!(overlaps.read(), Some(OverlapEvent::Exited { sensor, other: target }));
		assert!(overlaps.read().is_none());
	}

	#[test]
	fn two_sphere_sensors_emit_enter_and_exit_events_for_a_one_frame_pulse() {
		let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
		let world = bus.new_scope("world");
		let mut physics = Physics::new(&world, &[][..] as &[resource_management::parameters::Parameter]);
		let mut overlaps = world.channel::<OverlapEvent>().listener();
		let transforms = world.channel::<TransformationUpdate>();
		let mut alley = Alley::with_parallelism(1);
		let step = MediaTime::from_seconds_f32(1.0 / 60.0);

		bus.begin_tick();
		let hearing = world.create(Body::new(BodyTypes::Sensor, Shapes::sphere(5.0))).handle();
		transforms.send(TransformationUpdate::new(hearing, Transform::from_position(Point::origin())));
		let pulse = world.create(Body::new(BodyTypes::Sensor, Shapes::sphere(5.0))).handle();
		transforms.send(TransformationUpdate::new(
			pulse,
			Transform::from_position(Point::new(8.0, 0.0, 0.0)),
		));
		physics.flush_deletions();
		physics.step(Time::new(step, step), &mut alley);

		bus.begin_tick();
		let mut entered = Vec::new();
		while let Some(event) = overlaps.read() {
			entered.push(event);
		}
		assert!(entered.contains(&OverlapEvent::Entered {
			sensor: hearing,
			other: pulse,
		}));
		// Delete pulse on the next tick before physics steps (1-frame lifetime).
		world.channel::<DeleteMessage>().send(DeleteMessage::new(pulse));
		physics.flush_deletions();
		physics.step(Time::new(step, step), &mut alley);

		bus.begin_tick();
		let mut exited = Vec::new();
		while let Some(event) = overlaps.read() {
			exited.push(event);
		}
		assert!(exited.contains(&OverlapEvent::Exited {
			sensor: hearing,
			other: pulse,
		}));
	}

	#[test]
	fn a_driven_body_stays_where_it_is_placed_and_falls_again_once_released() {
		use crate::simulation::space::Driven;

		let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
		let world = bus.new_scope("world");
		let mut physics = Physics::new(&world, &[][..] as &[resource_management::parameters::Parameter]);
		let transforms = world.channel::<TransformationUpdate>();
		let mut responses = world.factory::<RayQueryResponse>().listener();
		let mut alley = Alley::with_parallelism(1);
		let step = MediaTime::from_seconds_f32(1.0 / 60.0);
		let mut tick = |physics: &mut Physics| {
			physics.step(Time::new(step, step), &mut alley);
			physics.flush_deletions();
			bus.begin_tick();
		};
		// The height of the top of whatever lies under `x`, read with a ray query answered in the next tick.
		let mut top = |physics: &mut Physics, tick: &mut dyn FnMut(&mut Physics), x: f32| {
			world
				.create(RayQuery::segment(Point::new(x, 20.0, 0.0), Point::new(x, -20.0, 0.0)).expect("a segment"))
				.handle();
			tick(physics);
			tick(physics);
			responses
				.to_vec()
				.last()
				.and_then(|response| response.data().hit())
				.map(|hit| hit.point().y())
		};

		bus.begin_tick();
		let falling = world.create(Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5))).handle();
		let walking = world
			.create(Body::new(BodyTypes::Kinematic, Shapes::sphere(0.5)).with_gravity(true))
			.handle();
		for (body, x) in [(falling, 0.0), (walking, 3.0)] {
			world.factory::<Driven>().derive(body, Driven::by(body));
			transforms.send(TransformationUpdate::new(
				body,
				Transform::from_position(Point::new(x, 5.0, 0.0)),
			));
		}
		for _ in 0..30 {
			tick(&mut physics);
		}
		assert_eq!(
			top(&mut physics, &mut tick, 0.0),
			Some(5.5),
			"gravity doesn't pull a driven dynamic body"
		);
		assert_eq!(
			top(&mut physics, &mut tick, 3.0),
			Some(5.5),
			"gravity doesn't pull a driven kinematic body"
		);

		// A later update places the kinematic body at once instead of becoming a target it sweeps toward.
		transforms.send(TransformationUpdate::new(
			walking,
			Transform::from_position(Point::new(3.0, 9.0, 0.0)),
		));
		tick(&mut physics);
		assert_eq!(top(&mut physics, &mut tick, 3.0), Some(9.5));

		world.factory::<Driven>().derive(falling, Driven::released());
		for _ in 0..30 {
			tick(&mut physics);
		}
		assert!(
			top(&mut physics, &mut tick, 0.0).is_some_and(|y| y < 5.0),
			"the released body falls"
		);
	}

	#[test]
	fn a_body_created_for_an_already_driven_entity_is_held_from_its_creation_and_after_it_is_replaced() {
		use crate::simulation::space::Driven;

		let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
		let world = bus.new_scope("world");
		let mut physics = Physics::new(&world, &[][..] as &[resource_management::parameters::Parameter]);
		let transforms = world.channel::<TransformationUpdate>();
		let mut responses = world.factory::<RayQueryResponse>().listener();
		let mut alley = Alley::with_parallelism(1);
		let step = MediaTime::from_seconds_f32(1.0 / 60.0);
		let mut tick = |physics: &mut Physics| {
			physics.step(Time::new(step, step), &mut alley);
			physics.flush_deletions();
			bus.begin_tick();
		};
		// The height of the top of whatever lies under the origin, read with a ray query answered in the next tick.
		let mut top = |physics: &mut Physics, tick: &mut dyn FnMut(&mut Physics)| {
			world
				.create(RayQuery::segment(Point::new(0.0, 20.0, 0.0), Point::new(0.0, -20.0, 0.0)).expect("a segment"))
				.handle();
			tick(physics);
			tick(physics);
			responses
				.to_vec()
				.last()
				.and_then(|response| response.data().hit())
				.map(|hit| hit.point().y())
		};

		// The entity is driven for a few steps before it has a body.
		bus.begin_tick();
		let entity = world.create(Driven::released()).handle();
		world.factory::<Driven>().derive(entity, Driven::by(entity));
		for _ in 0..3 {
			tick(&mut physics);
		}
		let sphere = || Body::new(BodyTypes::Dynamic, Shapes::sphere(0.5));
		world.factory::<Body>().derive(entity, sphere());
		transforms.send(TransformationUpdate::new(
			entity,
			Transform::from_position(Point::new(0.0, 5.0, 0.0)),
		));
		for _ in 0..30 {
			tick(&mut physics);
		}
		assert_eq!(
			top(&mut physics, &mut tick),
			Some(5.5),
			"gravity doesn't pull a body created driven"
		);

		// A body that replaces the driven one is held too.
		world.factory::<Body>().derive(entity, sphere());
		transforms.send(TransformationUpdate::new(
			entity,
			Transform::from_position(Point::new(0.0, 5.0, 0.0)),
		));
		for _ in 0..30 {
			tick(&mut physics);
		}
		assert_eq!(
			top(&mut physics, &mut tick),
			Some(5.5),
			"gravity doesn't pull a replacing body"
		);

		world.factory::<Driven>().derive(entity, Driven::released());
		for _ in 0..30 {
			tick(&mut physics);
		}
		assert!(
			top(&mut physics, &mut tick).is_some_and(|y| y < 5.0),
			"the released body falls"
		);
	}
}
