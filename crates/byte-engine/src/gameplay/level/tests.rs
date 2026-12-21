use math::{Orientation, Point, Scale};
use resource_management::asset::handler::implementations::{models::level::bake_level, models::prefab::bake_prefab};

use super::{EntityRef, LevelOrigin, Loaded, Placement, Spawner, level_entity_handle_from_root};
use crate::{
	core::{
		execution::alley::Alley,
		factory::CreateMessage,
		handle::Handle,
		messaging::channel::{Channel, DefaultChannel},
		messaging::listener::{DefaultListener, Listener},
		messaging::message::DeleteMessage,
		messaging::message_bus::MessageScope,
	},
	gameplay::{Name, Scene, SceneGraph, SceneNode},
	simulation::physics::{Body, BodyTypes, Constraint},
	simulation::space::Transform,
};

/// The `Team` struct is an application kind published as it's authored.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Team {
	number: u32,
}

/// The `FollowPayload` struct is the authored form of [`Follow`], naming its target by id.
#[derive(serde::Deserialize)]
struct FollowPayload {
	target: EntityRef,
}

/// The `Follow` struct is an application component that holds another entity's handle.
#[derive(Clone, Debug, PartialEq)]
struct Follow(Handle);

fn spawner() -> Spawner {
	let mut spawner = Spawner::with_engine_kinds();
	spawner.register::<Team>("team").unwrap();
	spawner
		.register_with("follow", |follow: FollowPayload| Ok(Follow(follow.target.handle())))
		.unwrap();
	spawner
}

/// Bakes `source` and spawns it into `world`.
fn spawn(spawner: &Spawner, world: &MessageScope, source: &str) -> Result<Handle, String> {
	let (level, payload, _) = bake_level(source.as_bytes()).expect("the test level should bake");
	spawner.spawn(
		world,
		&Loaded::level("test.level", level, payload),
		Placement::default(),
		&mut Alley::with_parallelism(4),
	)
}

/// Bakes the prefab `source` in memory.
fn prefab(source: &str) -> (super::Prefab, Vec<u8>) {
	bake_prefab(source.as_bytes()).expect("the test prefab should bake")
}

/// Reads every creation `listener` holds, as handle and value.
fn drain<T: Clone + Send + Sync + 'static>(listener: &mut DefaultListener<CreateMessage<T>>) -> Vec<(Handle, T)> {
	std::iter::from_fn(|| listener.read())
		.map(|creation| (creation.handle(), creation.data().clone()))
		.collect()
}

#[test]
fn a_level_of_many_runs_publishes_every_component_in_entity_order() {
	// More entities than one run holds, so several lanes decode the runs at once.
	const ENTITIES: u32 = 3_000;
	let source = |bad: Option<u32>| {
		let entities = (0..ENTITIES)
			.map(|entity| match bad {
				Some(bad) if bad == entity => format!(r#"{{ components: {{ name: "e{entity}", team: {{ number: "x" }} }} }}"#),
				_ => format!(r#"{{ components: {{ name: "e{entity}", team: {{ number: {entity} }} }} }}"#),
			})
			.collect::<Vec<_>>();
		format!("{{ entities: [{}] }}", entities.join(","))
	};

	let world = MessageScope::standalone("world");
	let mut names = world.factory::<Name>().listener();
	let mut teams = world.factory::<Team>().listener();
	spawn(&spawner(), &world, &source(None)).unwrap();
	let names = drain(&mut names);
	let teams = drain(&mut teams);
	assert_eq!(names.len(), ENTITIES as usize);
	for (entity, ((name_handle, name), (team_handle, team))) in names.iter().zip(&teams).enumerate() {
		assert_eq!(name.as_str(), format!("e{entity}"));
		assert_eq!(*team, Team { number: entity as u32 });
		assert_eq!(
			name_handle, team_handle,
			"entity {entity}'s components arrive under one handle"
		);
	}

	// A component that fails in a later run stops the whole spawn.
	let world = MessageScope::standalone("world");
	let mut names = world.factory::<Name>().listener();
	let error = spawn(&spawner(), &world, &source(Some(2_500))).unwrap_err();
	assert!(error.contains("team"), "{error}");
	assert!(drain(&mut names).is_empty(), "a failed spawn published names");
}

#[test]
fn every_component_of_an_entity_arrives_under_one_handle() {
	let world = MessageScope::standalone("world");
	let mut transforms = world.factory::<Transform>().listener();
	let mut teams = world.factory::<Team>().listener();
	let mut names = world.factory::<Name>().listener();

	spawn(
		&spawner(),
		&world,
		r#"{ entities: [
			{ components: { name: "red", transform: { position: [1, 2, 3] }, team: { number: 1 } } },
			{ components: { name: "blue", team: { number: 2 } } },
		] }"#,
	)
	.unwrap();

	let names = drain(&mut names);
	let teams = drain(&mut teams);
	let transforms = drain(&mut transforms);
	assert_eq!(names.len(), 2);
	assert_eq!(teams, [(names[0].0, Team { number: 1 }), (names[1].0, Team { number: 2 })]);
	assert_eq!(names[0].1.as_str(), "red");
	assert_eq!(
		transforms,
		[(names[0].0, Transform::from_position(Point::new(1.0, 2.0, 3.0)))],
		"a transform's missing fields take the identity's values"
	);
}

#[test]
fn entities_belong_to_the_level_or_their_parent() {
	let world = MessageScope::standalone("world");
	let mut scenes = world.factory::<Scene>().listener();
	let mut members = world.factory::<SceneNode>().listener();
	let mut names = world.factory::<Name>().listener();

	let root = spawn(
		&spawner(),
		&world,
		r#"{ entities: [
			{ parent: "frame", components: { name: "door" } },
			{ id: "frame", components: { name: "frame" } },
		] }"#,
	)
	.unwrap();

	assert_eq!(drain(&mut scenes), [(root, Scene)]);
	let handle_of = |names: &[(Handle, Name)], name: &str| names.iter().find(|(_, n)| n.as_str() == name).unwrap().0;
	let names = drain(&mut names);
	let (door, frame) = (handle_of(&names, "door"), handle_of(&names, "frame"));
	assert_eq!(
		drain(&mut members),
		[(frame, SceneNode::under(root)), (door, SceneNode::under(frame))],
		"parents are published before their children"
	);
}

#[test]
fn entity_references_hold_the_referenced_entity_handle() {
	let world = MessageScope::standalone("world");
	let mut follows = world.factory::<Follow>().listener();
	let mut names = world.factory::<Name>().listener();

	spawn(
		&spawner(),
		&world,
		r#"{ entities: [
			{ components: { name: "hound", follow: { target: { "$entity": "fox" } } } },
			{ id: "fox", components: { name: "fox" } },
		] }"#,
	)
	.unwrap();

	let names = drain(&mut names);
	let [(hound, _), (fox, _)] = names.as_slice() else {
		panic!("both entities should be named");
	};
	assert_eq!(drain(&mut follows), [(*hound, Follow(*fox))]);
}

#[test]
fn a_level_that_cannot_spawn_publishes_nothing_and_names_what_failed() {
	// Each case: the problem, the level, and what the error names.
	for (problem, source, names) in [
		(
			"unregistered kind",
			r#"{ entities: [{ components: { name: "a", score: 3 } }] }"#.to_string(),
			"'test.level' could not be spawned.",
		),
		(
			"payload of the wrong shape",
			r#"{ entities: [{ components: { name: "a", team: { number: "one" } } }] }"#.to_string(),
			"'test.level' could not be spawned.",
		),
		(
			"payload with an unknown field",
			r#"{ entities: [{ components: { name: "a", team: { number: 1, color: 2 } } }] }"#.to_string(),
			"'test.level' could not be spawned.",
		),
		(
			"payload the converter rejects",
			r#"{ entities: [{ components: { name: "" } }] }"#.to_string(),
			"'test.level' could not be spawned.",
		),
		(
			"component of an entity with an id",
			r#"{ entities: [{ id: "keeper", components: { team: { number: -1 } } }] }"#.to_string(),
			"`team` component of entity 'keeper'",
		),
		(
			"component far into a large level",
			many_teams(2_500, r#"{ id: "late", components: { team: { number: "last" } } }"#),
			"`team` component of entity 'late'",
		),
		(
			"unknown prefab parameter",
			r#"{ entities: [{ prefab: { resource: "soldier.prefab", parameters: { rank: 1 } } }] }"#.to_string(),
			"doesn't declare",
		),
		(
			"missing prefab",
			r#"{ entities: [{ prefab: { resource: "absent.prefab" } }] }"#.to_string(),
			"isn't loaded",
		),
		(
			"prefab that places itself",
			r#"{ entities: [{ prefab: { resource: "loop.prefab" } }] }"#.to_string(),
			"nest more than",
		),
		(
			"prefab that doesn't decode",
			r#"{ entities: [{ components: { name: "a" } }, { prefab: { resource: "broken.prefab" } }] }"#.to_string(),
			"entity 'bad' of 'broken.prefab'",
		),
	] {
		let world = MessageScope::standalone("world");
		let mut scenes = world.factory::<Scene>().listener();
		let mut names_published = world.factory::<Name>().listener();
		let mut teams = world.factory::<Team>().listener();
		let (level, payload, _) = bake_level(source.as_bytes()).unwrap();
		let loaded = [
			("soldier.prefab", SOLDIER),
			("loop.prefab", r#"{ entities: [{ prefab: { resource: "loop.prefab" } }] }"#),
			(
				"broken.prefab",
				r#"{ entities: [{ id: "bad", components: { team: { number: "x" } } }] }"#,
			),
		]
		.into_iter()
		.fold(Loaded::level("test.level", level, payload), |loaded, (id, source)| {
			let (prefab, payload) = prefab(source);
			loaded.with_prefab(id, prefab, payload)
		});

		let error = spawner()
			.spawn(&world, &loaded, Placement::default(), &mut Alley::with_parallelism(4))
			.expect_err(problem);

		assert!(error.contains(names), "{problem}: {error}");
		assert!(
			drain(&mut scenes).is_empty() && drain(&mut names_published).is_empty() && drain(&mut teams).is_empty(),
			"{problem} published something"
		);
	}
}

#[test]
fn engine_kinds_read_the_payloads_the_reference_specifies() {
	let world = MessageScope::standalone("world");
	let mut bodies = world.factory::<Body>().listener();
	let mut hinges = world.factory::<Constraint>().listener();
	let mut areas = world.factory::<crate::gameplay::pathfinding::NavigationArea>().listener();
	let mut waypoints = world.factory::<crate::gameplay::Waypoint>().listener();
	let mut segments = world.factory::<crate::gameplay::Segment>().listener();

	spawn(
		&spawner(),
		&world,
		r#"{ entities: [
			{ id: "frame", components: {
				body: { type: "static", shape: { cube: { half_extents: [0.1, 1, 0.5] } } },
				navigation_area: { obstacle: { half_extents: [0.5, 0.5] } },
			} },
			{ id: "door", components: {
				body: { type: "dynamic", shape: { capsule: { radius: 0.2, height: 2 } }, mass: 20, rotates: false },
			} },
			{ components: { hinge: { first: { "$entity": "frame" }, second: { "$entity": "door" }, axis: [0, 1, 0], limit: [-1.5, 1.5] } } },
			{ components: { name: "Door", waypoint: {}, transform: { position: [0, 2, -4] } } },
			{ components: { segment: {
				proxy: { "$resource": "docks.glb" },
				level: { "$resource": "docks.level", on_request: true },
				bounds: [[-64, 0, -32], [64, 30, 32]],
				distance: 150,
			} } },
		] }"#,
	)
	.unwrap();

	let bodies = drain(&mut bodies);
	assert_eq!(bodies.len(), 2);
	assert_eq!(bodies[0].1.body_type(), BodyTypes::Static);
	assert_eq!(bodies[1].1.body_type(), BodyTypes::Dynamic);
	assert_eq!(drain(&mut areas).len(), 1);
	assert_eq!(drain(&mut hinges).len(), 1);
	assert_eq!(drain(&mut waypoints).len(), 1);
	let bounds = [math::Point::new(-64.0, 0.0, -32.0), math::Point::new(64.0, 30.0, 32.0)];
	assert_eq!(
		drain(&mut segments)[0].1,
		crate::gameplay::Segment::new("docks.glb", "docks.level", bounds, 150.0)
	);
}

#[test]
fn segments_without_a_box_or_a_distance_fail_the_spawn() {
	for (problem, bounds, distance) in [
		("corners in the wrong order", "[[1, 0, 0], [-1, 1, 1]]", "10"),
		("a distance of zero", "[[0, 0, 0], [1, 1, 1]]", "0"),
	] {
		let world = MessageScope::standalone("world");
		let source = format!(
			r#"{{ entities: [{{ components: {{ segment: {{
				proxy: {{ "$resource": "a.glb" }}, level: {{ "$resource": "a.level" }},
				bounds: {bounds}, distance: {distance},
			}} }} }}] }}"#
		);
		assert!(spawn(&spawner(), &world, &source).is_err(), "{problem} should fail the spawn");
	}
}

#[cfg(feature = "headed")]
#[test]
fn rendering_kinds_read_the_payloads_the_reference_specifies() {
	use crate::rendering::scene::renderable::mesh::MeshSource;
	use crate::rendering::{ConeLight, DirectionalLight, PointLight, RenderableMesh, RenderableTerrain};

	let world = MessageScope::standalone("world");
	let mut meshes = world.factory::<RenderableMesh>().listener();
	let mut terrains = world.factory::<RenderableTerrain>().listener();
	let mut suns = world.factory::<DirectionalLight>().listener();
	let mut lamps = world.factory::<PointLight>().listener();
	let mut spots = world.factory::<ConeLight>().listener();

	spawn(
		&spawner(),
		&world,
		r#"{ entities: [
			{ components: { mesh: { resource: { "$resource": "props/crate.glb" } } } },
			{ components: { mesh: { box: { half_extents: [1, 0.5, 1], material: { "$resource": "floor.bema" }, meter_uvs: true } } } },
			{ components: { mesh: { sphere: { radius: 0.5 } } } },
			{ components: { mesh: { capsule: { radius: 0.3, height: 1.8 } } } },
			{ components: { directional_light: { color: { kelvin: 6500 }, intensity: { illuminance: { lux: 100000 } }, angular_radius: 0.0047 } } },
			{ components: { point_light: { color: { linear_srgb: [1, 0.8, 0.6] }, intensity: { luminous_flux: { lumens: 800 } } } } },
			{ components: { point_light: { color: { kelvin: 3000 }, intensity: { ies: { profile: "lamp.ies", dimmer: 0.5 } }, shadow_far: 12 } } },
			{ components: { cone_light: { color: { kelvin: 4000 }, intensity: { luminous_intensity: { candela: 900 } }, inner_angle: 0.3, outer_angle: 0.5, shadow_near: 0.2, shadow_far: 20, blinds: 1 } } },
			{ components: { cone_light: { color: { kelvin: 4000 }, intensity: { ies: { profile: "spot.ies", dimmer: 1 } }, inner_angle: 0.6, outer_angle: 0.8 } } },
			{ components: { terrain: { "$resource": "valley.terrain.bead" } } },
		] }"#,
	)
	.unwrap();

	let meshes = drain(&mut meshes);
	assert_eq!(meshes.len(), 4);
	assert!(matches!(meshes[0].1.source(), MeshSource::Resource(id) if &**id == "props/crate.glb"));
	let terrains = drain(&mut terrains);
	assert_eq!(terrains.len(), 1);
	assert_eq!(&**terrains[0].1.resource_id(), "valley.terrain.bead");
	assert_eq!(drain(&mut suns).len(), 1);

	let lamps = drain(&mut lamps);
	assert_eq!(lamps.len(), 2);
	let bulb = &lamps[1].1.emission;
	assert_eq!(
		bulb.ies_profile().map(|profile| (profile.resource_id(), profile.dimmer())),
		Some(("lamp.ies", 0.5))
	);
	assert_eq!((bulb.shadow_near_override(), bulb.shadow_far_override()), (None, Some(12.0)));

	let spots = drain(&mut spots);
	assert_eq!(spots.len(), 2);
	let (photometric, profiled) = (&spots[0].1, &spots[1].1);
	assert_eq!((photometric.inner_angle.value(), photometric.outer_angle.value()), (0.3, 0.5));
	assert_eq!(
		(
			photometric.emission.shadow_near_override(),
			photometric.emission.shadow_far_override()
		),
		(Some(0.2), Some(20.0))
	);
	assert_eq!((photometric.blinds(), profiled.blinds()), (1.0, 0.0));
	assert!(photometric.emission.ies_profile().is_none());
	assert_eq!(
		profiled.emission.ies_profile().map(|profile| profile.resource_id()),
		Some("spot.ies")
	);
}

#[cfg(feature = "headed")]
#[test]
fn a_resource_named_by_a_plain_string_fails_the_spawn() {
	for (kind, payload) in [
		("mesh", r#"mesh: { resource: "props/crate.glb" }"#),
		(
			"box material",
			r#"mesh: { box: { half_extents: [1, 1, 1], material: "floor.bema" } }"#,
		),
		("lightmap", r#"lightmap: "arena.lightmap.bead""#),
		("terrain", r#"terrain: "valley.terrain.bead""#),
	] {
		let world = MessageScope::standalone("world");
		let source = format!("{{ entities: [{{ components: {{ {payload} }} }}] }}");
		assert!(
			spawn(&spawner(), &world, &source).is_err(),
			"a {kind} named by a plain string should fail the spawn"
		);
	}
}

#[cfg(feature = "headed")]
#[test]
fn lights_that_cannot_take_shape_fail_the_spawn() {
	for (problem, light) in [
		(
			"inner angle not below the outer one",
			r#"cone_light: { color: { kelvin: 4000 }, intensity: { luminous_intensity: { candela: 900 } }, inner_angle: 0.5, outer_angle: 0.5 }"#,
		),
		(
			"outer angle past π",
			r#"cone_light: { color: { kelvin: 4000 }, intensity: { luminous_intensity: { candela: 900 } }, inner_angle: 0.5, outer_angle: 3.5 }"#,
		),
		(
			"IES dimmer above 1",
			r#"point_light: { color: { kelvin: 3000 }, intensity: { ies: { profile: "lamp.ies", dimmer: 1.5 } } }"#,
		),
		(
			"empty IES profile",
			r#"point_light: { color: { kelvin: 3000 }, intensity: { ies: { profile: "", dimmer: 0.5 } } }"#,
		),
		(
			"shadow range that ends before it starts",
			r#"point_light: { color: { kelvin: 3000 }, intensity: { luminous_flux: { lumens: 800 } }, shadow_near: 5, shadow_far: 2 }"#,
		),
		(
			"directional light with an IES profile",
			r#"directional_light: { color: { kelvin: 6500 }, intensity: { ies: { profile: "sun.ies", dimmer: 1 } } }"#,
		),
		(
			"angular radius past π/2",
			r#"directional_light: { color: { kelvin: 6500 }, intensity: { illuminance: { lux: 1000 } }, angular_radius: 2 }"#,
		),
		(
			"blinds above 1",
			r#"point_light: { color: { kelvin: 3000 }, intensity: { luminous_flux: { lumens: 800 } }, blinds: 1.5 }"#,
		),
	] {
		let world = MessageScope::standalone("world");
		let mut scenes = world.factory::<Scene>().listener();

		let error = spawn(
			&spawner(),
			&world,
			&format!("{{ entities: [{{ id: \"lamp\", components: {{ {light} }} }}] }}"),
		)
		.expect_err(problem);

		assert!(error.contains("component of entity 'lamp'"), "{problem}: {error}");
		assert!(drain(&mut scenes).is_empty(), "{problem} published something");
	}
}

/// Writes a level of `count` entities, each with a `team` numbered by its position, and `extra` as one more entity.
fn many_teams(count: u32, extra: &str) -> String {
	let teams = (0..count)
		.map(|number| format!("{{ components: {{ team: {{ number: {number} }} }} }}"))
		.collect::<Vec<_>>()
		.join(",\n");
	format!("{{ entities: [{teams}, {extra}] }}")
}

#[test]
fn large_levels_publish_every_component_in_entity_order() {
	let world = MessageScope::standalone("world");
	let mut teams = world.factory::<Team>().listener();

	spawn(&spawner(), &world, &many_teams(2_500, "{}")).unwrap();

	let teams = drain(&mut teams);
	assert_eq!(teams.len(), 2_500);
	assert!(
		teams
			.iter()
			.enumerate()
			.all(|(position, (_, team))| team.number == position as u32)
	);
	assert!(
		teams.windows(2).all(|pair| pair[1].0.id() == pair[0].0.id() + 1),
		"the entities of a level spawn on consecutive handles"
	);
}

/// A prefab whose `team` kind takes its number from a parameter, at an offset from its instance.
const SOLDIER: &str = r#"{
	parameters: { number: 7 },
	entities: [
		{ id: "body", components: { name: "soldier", transform: { position: [0, 1, 0] }, team: { number: { "$parameter": "number" } } } },
		{ parent: "body", components: { name: "helmet", transform: { position: [0, 2, 0] } } },
	],
}"#;

#[test]
fn a_prefab_spawns_at_its_placement_with_the_parameters_code_sets() {
	let world = MessageScope::standalone("world");
	let mut transforms = world.factory::<Transform>().listener();
	let mut teams = world.factory::<Team>().listener();
	let mut members = world.factory::<SceneNode>().listener();
	let (soldier, payload) = prefab(SOLDIER);
	let loaded = Loaded::prefab("soldier.prefab", soldier, payload);
	let spawner = spawner();

	let quarter_turn =
		Orientation::try_from_array([0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2]).unwrap();
	let placement = Transform::new(Point::new(10.0, 0.0, 0.0), Scale::new(2.0, 2.0, 2.0), quarter_turn);
	let mut alley = Alley::with_parallelism(4);
	let first = spawner.spawn(&world, &loaded, Placement::at(placement), &mut alley).unwrap();
	let second = spawner
		.spawn(
			&world,
			&loaded,
			Placement::default()
				.with_parameters(&serde_json::json!({ "number": 3 }))
				.unwrap(),
			&mut alley,
		)
		.unwrap();

	let transforms = drain(&mut transforms);
	let world_of = |root: Handle, entity: u32| {
		let handle = super::level_entity_handle_from_root(root, entity);
		transforms.iter().find(|(h, _)| *h == handle).unwrap().1.clone()
	};
	assert!(
		world_of(first, 1).get_position().distance_to(Point::new(10.0, 4.0, 0.0)) < 1e-5,
		"the placement scales and moves the entity"
	);
	assert_eq!(world_of(first, 0).get_orientation(), quarter_turn);
	assert_eq!(world_of(second, 0).get_position(), Point::new(0.0, 1.0, 0.0));
	assert_eq!(
		drain(&mut teams).into_iter().map(|(_, team)| team.number).collect::<Vec<_>>(),
		[7, 3],
		"an unset parameter takes its default"
	);
	let members = drain(&mut members);
	assert!(members.contains(&(super::level_entity_handle_from_root(first, 0), SceneNode::under(first))));
}

#[test]
fn an_instance_spawns_its_prefab_under_itself_at_its_transform() {
	let world = MessageScope::standalone("world");
	let mut transforms = world.factory::<Transform>().listener();
	let mut teams = world.factory::<Team>().listener();
	let mut members = world.factory::<SceneNode>().listener();
	let mut names = world.factory::<Name>().listener();
	let (level, payload, _) = bake_level(
		br#"{ entities: [
			{ components: { name: "post", transform: { position: [5, 0, 0] } }, prefab: { resource: "soldier.prefab", parameters: { number: 2 } } },
			{ components: { name: "gate" } },
		] }"#,
	)
	.unwrap();
	let (soldier, soldier_payload) = prefab(SOLDIER);
	let loaded = Loaded::level("test.level", level, payload).with_prefab("soldier.prefab", soldier, soldier_payload);

	let root = spawner()
		.spawn(&world, &loaded, Placement::default(), &mut Alley::with_parallelism(4))
		.unwrap();

	let names = drain(&mut names);
	let handle_of = |name: &str| names.iter().find(|(_, n)| n.as_str() == name).unwrap().0;
	let (post, body, helmet) = (handle_of("post"), handle_of("soldier"), handle_of("helmet"));
	assert_eq!(
		handle_of("gate").id(),
		post.id() + 1,
		"level entities come before the prefab's"
	);
	assert_eq!(body.id(), post.id() + 2);
	assert_eq!(
		drain(&mut members),
		[
			(post, SceneNode::under(root)),
			(handle_of("gate"), SceneNode::under(root)),
			(body, SceneNode::under(post)),
			(helmet, SceneNode::under(body)),
		]
	);
	let transforms = drain(&mut transforms);
	let position_of = |handle: Handle| transforms.iter().find(|(h, _)| *h == handle).unwrap().1.get_position();
	assert_eq!(position_of(body), Point::new(5.0, 1.0, 0.0));
	assert_eq!(position_of(helmet), Point::new(5.0, 2.0, 0.0));
	assert_eq!(drain(&mut teams), [(body, Team { number: 2 })]);
}

#[test]
fn a_nested_prefab_takes_the_parameters_its_enclosing_prefab_passes_on() {
	let world = MessageScope::standalone("world");
	let mut teams = world.factory::<Team>().listener();
	let (squad, squad_payload) = prefab(
		r#"{
			parameters: { number: 1 },
			entities: [
				{ prefab: { resource: "soldier.prefab", parameters: { number: { "$parameter": "number" } } } },
				{ prefab: { resource: "soldier.prefab" } },
			],
		}"#,
	);
	let (soldier, soldier_payload) = prefab(SOLDIER);
	let loaded = Loaded::prefab("squad.prefab", squad, squad_payload).with_prefab("soldier.prefab", soldier, soldier_payload);

	spawner()
		.spawn(
			&world,
			&loaded,
			Placement::default()
				.with_parameters(&serde_json::json!({ "number": 9 }))
				.unwrap(),
			&mut Alley::with_parallelism(4),
		)
		.unwrap();

	assert_eq!(
		drain(&mut teams).into_iter().map(|(_, team)| team.number).collect::<Vec<_>>(),
		[9, 7]
	);
}

#[test]
fn deleting_an_instance_deletes_its_prefab_and_deleting_the_root_deletes_every_entity() {
	let world = MessageScope::standalone("world");
	let mut scenes = SceneGraph::new(&world);
	let deletes: DefaultChannel<DeleteMessage> = world.channel();
	let mut deleted = deletes.listener();
	let (level, payload, _) = bake_level(
		br#"{ entities: [
			{ id: "post", prefab: { resource: "soldier.prefab" } },
			{ id: "a", components: { name: "a" } },
			{ parent: "a", components: { name: "b" } },
		] }"#,
	)
	.unwrap();
	let (soldier, soldier_payload) = prefab(SOLDIER);
	let loaded = Loaded::level("test.level", level, payload).with_prefab("soldier.prefab", soldier, soldier_payload);
	let root = spawner()
		.spawn(&world, &loaded, Placement::default(), &mut Alley::with_parallelism(4))
		.unwrap();
	let mut deleted_ids = |handle: Handle| {
		deletes.send(DeleteMessage::new(handle));
		scenes.cascade();
		let mut ids = std::iter::from_fn(|| deleted.read())
			.map(|deletion| deletion.into_handle().id())
			.collect::<Vec<_>>();
		ids.sort();
		ids
	};

	// The post is entity 0, then the level's other two, then the soldier's two.
	let post = super::level_entity_handle_from_root(root, 0).id();
	assert_eq!(deleted_ids(Handle::from_id(post)), [post, post + 3, post + 4]);
	assert_eq!(deleted_ids(root), [root.id(), post + 1, post + 2]);
}

#[test]
fn a_spawn_says_which_level_its_root_came_from() {
	let world = MessageScope::standalone("world");
	let mut origins = world.factory::<LevelOrigin>().listener();
	let (level, payload, order) =
		bake_level(br#"{ entities: [{ parent: "post" }, { id: "post", prefab: { resource: "soldier.prefab" } }] }"#).unwrap();
	let (soldier, soldier_payload) = prefab(SOLDIER);
	let loaded = Loaded::level("test.level", level, payload).with_prefab("soldier.prefab", soldier, soldier_payload);
	let root = spawner()
		.spawn(&world, &loaded, Placement::default(), &mut Alley::with_parallelism(1))
		.unwrap();

	let published = drain(&mut origins);
	let [(handle, origin)] = &published[..] else {
		panic!("one spawn has one origin: {published:?}");
	};
	assert_eq!((*handle, origin.id.as_str()), (root, "test.level"));
	let position = |offset| {
		origin
			.entity(root, Handle::from_id(root.id() + offset))
			.map(|index| order[index as usize])
	};
	// The parent spawns first, though the file holds it last. The soldier's own entities aren't the level's.
	assert_eq!([0, 1, 2, 3].map(position), [None, Some(1), Some(0), None]);
}

#[cfg(feature = "headed")]
#[test]
fn a_camera_spawns_with_the_settings_its_level_gives() {
	use crate::rendering::Camera;

	let world = MessageScope::standalone("world");
	let mut cameras = world.factory::<Camera>().listener();
	let spawn = |settings: &str| {
		let source = format!("{{ entities: [{{ components: {{ camera: {settings} }} }}] }}");
		let (level, payload, _) = bake_level(source.as_bytes()).unwrap();
		let loaded = Loaded::level("test.level", level, payload);
		Spawner::with_engine_kinds().spawn(&world, &loaded, Placement::default(), &mut Alley::with_parallelism(1))
	};
	// What the inspector shows for a camera is what a level holds, so an editor can write it back.
	let camera = Camera::new().with_f_number(1.8).with_exposure(-2.0);
	let root = spawn(&serde_json::to_string(&camera).unwrap()).unwrap();
	let root = level_entity_handle_from_root(root, 0);
	assert_eq!(drain(&mut cameras), [(root, camera)]);
	spawn("{}").unwrap();
	assert_eq!(drain(&mut cameras)[0].1, Camera::new());
	assert!(spawn("{ near: 5, far: 1 }").is_err());
}

#[test]
fn placer_names_the_instance_that_spawned_a_prefab_entity() {
	let (level, payload, _) = bake_level(
		br#"{ entities: [{ id: "flag" }, { id: "post", prefab: { resource: "soldier.prefab" } }, { id: "rock" }] }"#,
	)
	.unwrap();
	let (soldier, soldier_payload) = prefab(SOLDIER);
	let loaded = Loaded::level("test.level", level, payload).with_prefab("soldier.prefab", soldier, soldier_payload);

	// The level's own entities come first, then the soldier's two under the post.
	let placers = (0..6).map(|entity| loaded.placer(entity)).collect::<Vec<_>>();
	assert_eq!(placers, [Some(0), Some(1), Some(2), Some(1), Some(1), None]);
	// The root takes a handle of its own.
	assert_eq!(loaded.handle_count(), Some(1 + 5));
}

#[test]
fn a_sequence_entity_publishes_a_player_of_the_named_sequence_bound_to_level_entities() {
	let world = MessageScope::standalone("world");
	let mut names = world.factory::<Name>().listener();
	let mut players = world.factory::<crate::sequence::SequencePlayer>().listener();

	spawn(
		&spawner(),
		&world,
		r#"{ entities: [
			{ id: "hero", components: { name: "hero" } },
			{ id: "door", components: { name: "door" } },
			{ components: { sequence: {
				sequence: { "$resource": "intro.sequence" },
				bindings: { hero: { "$entity": "hero" }, door: { "$entity": "door" } },
				autoplay: false,
			} } },
		] }"#,
	)
	.unwrap();

	let named: Vec<_> = drain(&mut names);
	let hero = named.iter().find(|(_, name)| name.as_str() == "hero").unwrap().0;
	let door = named.iter().find(|(_, name)| name.as_str() == "door").unwrap().0;
	let players = drain(&mut players);
	assert_eq!(players.len(), 1);
	assert_eq!(
		players[0].1,
		crate::sequence::SequencePlayer::named("intro.sequence")
			.bind("door", door)
			.bind("hero", hero)
			.paused()
	);
}

/// Returns a hull set of two boxes a metre apart along x.
fn two_piece_hull() -> resource_management::resources::geometry::hull::Hull {
	let mut hull = resource_management::resources::geometry::hull::Hull::default();
	for x in [0.0, 2.0] {
		let corners: Vec<_> = (0..8u32)
			.map(|corner| {
				Point::new(
					x + (corner & 1) as f32,
					(corner >> 1 & 1) as f32,
					(corner >> 2 & 1) as f32,
				)
			})
			.collect();
		hull.push_piece(&corners).unwrap();
	}
	hull
}

#[test]
fn a_body_collides_as_the_hull_set_its_level_loaded() {
	use crate::simulation::physics::Shapes;
	let source = r#"{ entities: [
		{ components: { body: { type: "static", shape: { hull: { "$resource": "wall.glb#hulls/collision" } } } } },
		{ components: { body: { type: "sensor", shape: { hull: { "$resource": "wall.glb#hulls/collision" } } } } },
	] }"#;
	let (level, payload, _) = bake_level(source.as_bytes()).expect("the test level should bake");
	assert!(
		level.resources.iter().any(|link| link.as_str() == "wall.glb#hulls/collision"),
		"baking the level links the hull set, which starts its bake"
	);
	let loaded = Loaded::level("test.level", level, payload)
		.with_hull("wall.glb#hulls/collision", &two_piece_hull())
		.unwrap();

	let world = MessageScope::standalone("world");
	let mut bodies = world.factory::<Body>().listener();
	spawner()
		.spawn(&world, &loaded, Placement::default(), &mut Alley::with_parallelism(1))
		.unwrap();

	let bodies = drain(&mut bodies);
	assert_eq!(bodies.len(), 2);
	for (_, body) in &bodies {
		let Shapes::HullSet(set) = &body.shape else {
			panic!("a set of two pieces collides as a hull set, not {:?}", body.shape);
		};
		assert_eq!(set.pieces().len(), 2);
		assert_eq!(set.bounds().max().to_array(), [3.0, 1.0, 1.0]);
	}
	assert_eq!(bodies[1].1.body_type(), BodyTypes::Sensor);
}

#[test]
fn a_body_that_names_a_hull_set_that_did_not_load_fails_the_spawn() {
	let world = MessageScope::standalone("world");
	let mut bodies = world.factory::<Body>().listener();

	let error = spawn(
		&spawner(),
		&world,
		r#"{ entities: [
			{ components: { body: { type: "static", shape: { hull: { "$resource": "wall.glb" } } } } },
		] }"#,
	)
	.unwrap_err();

	assert!(error.contains("wall.glb") && error.contains("hull set"), "{error}");
	assert!(drain(&mut bodies).is_empty());
}
