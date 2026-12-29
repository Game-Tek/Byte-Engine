use math::{Orientation, Point, Scale};
use resource_management::asset::handler::implementations::{models::level::bake_level, models::prefab::bake_prefab};

use super::{EntityRef, LevelOrigin, Loaded, Placement, Spawner, level_entity_handle_from_root};
use crate::{
	core::{
		execution::alley::Alley,
		factory::CreateMessage,
		handle::Handle,
		messaging::{
			channel::Channel,
			listener::{DefaultListener, Listener},
			message::DeleteMessage,
			message_bus::MessageScope,
		},
	},
	gameplay::{Name, Scene, SceneGraph, SceneNode},
	simulation::{
		physics::{Body, BodyTypes, Constraint},
		space::Transform,
	},
};

#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Team { number: u32 }

#[derive(serde::Deserialize)]
struct FollowPayload { target: EntityRef }

#[derive(Clone, Debug, PartialEq)]
struct Follow(Handle);

const SOLDIER: &str = r#"{
	parameters: { number: 7 },
	entities: [
		{ id: "body", components: { name: "soldier", transform: { position: [0, 1, 0] }, team: { number: { "$parameter": "number" } } } },
		{ parent: "body", components: { name: "helmet", transform: { position: [0, 2, 0] } } },
	],
}"#;

fn world() -> MessageScope { MessageScope::standalone("world") }
fn listen<T: Clone + Send + Sync + 'static>(w: &MessageScope) -> DefaultListener<CreateMessage<T>> { w.factory::<T>().listener() }
fn handle_of(names: &[(Handle, Name)], name: &str) -> Handle { names.iter().find(|(_, n)| n.as_str() == name).unwrap().0 }

fn spawner() -> Spawner {
	let mut s = Spawner::with_engine_kinds();
	s.register::<Team>("team").unwrap();
	s.register_with("follow", |f: FollowPayload| Ok(Follow(f.target.handle()))).unwrap();
	s
}

fn with_prefabs(loaded: Loaded, prefabs: &[(&str, &str)]) -> Loaded {
	prefabs.iter().fold(loaded, |loaded, &(id, src)| {
		let (prefab, payload) = bake_prefab(src.as_bytes()).unwrap();
		loaded.with_prefab(id, prefab, payload)
	})
}

fn load_level(source: &str, prefabs: &[(&str, &str)]) -> Loaded {
	let (level, payload, _) = bake_level(source.as_bytes()).unwrap();
	with_prefabs(Loaded::level("test.level", level, payload), prefabs)
}

fn load_prefab(id: &str, source: &str, prefabs: &[(&str, &str)]) -> Loaded {
	let (prefab, payload) = bake_prefab(source.as_bytes()).unwrap();
	with_prefabs(Loaded::prefab(id, prefab, payload), prefabs)
}

fn spawn(w: &MessageScope, source: &str) -> Result<Handle, String> {
	spawn_loaded(w, &load_level(source, &[]), Placement::default())
}

fn spawn_loaded(w: &MessageScope, loaded: &Loaded, placement: Placement) -> Result<Handle, String> {
	spawner().spawn(w, loaded, placement, &mut Alley::with_parallelism(4))
}

fn drain<T: Clone + Send + Sync + 'static>(l: &mut DefaultListener<CreateMessage<T>>) -> Vec<(Handle, T)> {
	std::iter::from_fn(|| l.read()).map(|c| (c.handle(), c.data().clone())).collect()
}

fn many_teams(count: u32, extra: &str) -> String {
	let teams = (0..count).map(|n| format!("{{ components: {{ team: {{ number: {n} }} }} }}")).collect::<Vec<_>>().join(",\n");
	format!("{{ entities: [{teams}, {extra}] }}")
}

#[test]
fn a_level_of_many_runs_publishes_every_component_in_entity_order() {
	const ENTITIES: u32 = 3_000;
	let source = |bad: Option<u32>| {
		let entities: Vec<_> = (0..ENTITIES)
			.map(|i| match bad {
				Some(b) if b == i => format!(r#"{{ components: {{ name: "e{i}", team: {{ number: "x" }} }} }}"#),
				_ => format!(r#"{{ components: {{ name: "e{i}", team: {{ number: {i} }} }} }}"#),
			})
			.collect();
		format!("{{ entities: [{}] }}", entities.join(","))
	};
	let w = world();
	let (mut names, mut teams) = (listen::<Name>(&w), listen::<Team>(&w));
	spawn(&w, &source(None)).unwrap();
	let (names, teams) = (drain(&mut names), drain(&mut teams));
	assert_eq!(names.len(), ENTITIES as usize);
	for (i, ((nh, name), (th, team))) in names.iter().zip(&teams).enumerate() {
		assert_eq!((name.as_str(), team, nh), (format!("e{i}").as_str(), &Team { number: i as u32 }, th));
	}

	let w = world();
	let mut names = listen::<Name>(&w);
	let error = spawn(&w, &source(Some(2_500))).unwrap_err();
	assert!(error.contains("team") && drain(&mut names).is_empty(), "{error}");
}

#[test]
fn every_component_of_an_entity_arrives_under_one_handle() {
	let w = world();
	let (mut transforms, mut teams, mut names) = (listen::<Transform>(&w), listen::<Team>(&w), listen::<Name>(&w));
	spawn(&w, r#"{ entities: [
		{ components: { name: "red", transform: { position: [1, 2, 3] }, team: { number: 1 } } },
		{ components: { name: "blue", team: { number: 2 } } },
	] }"#).unwrap();
	let names = drain(&mut names);
	assert_eq!((names.len(), names[0].1.as_str()), (2, "red"));
	assert_eq!(drain(&mut teams), [(names[0].0, Team { number: 1 }), (names[1].0, Team { number: 2 })]);
	assert_eq!(drain(&mut transforms), [(names[0].0, Transform::from_position(Point::new(1.0, 2.0, 3.0)))]);
}

#[test]
fn entities_belong_to_the_level_or_their_parent() {
	let w = world();
	let (mut scenes, mut members, mut names) = (listen::<Scene>(&w), listen::<SceneNode>(&w), listen::<Name>(&w));
	let root = spawn(&w, r#"{ entities: [{ parent: "frame", components: { name: "door" } }, { id: "frame", components: { name: "frame" } }] }"#).unwrap();
	assert_eq!(drain(&mut scenes), [(root, Scene)]);
	let names = drain(&mut names);
	let (door, frame) = (handle_of(&names, "door"), handle_of(&names, "frame"));
	assert_eq!(drain(&mut members), [(frame, SceneNode::under(root)), (door, SceneNode::under(frame))]);
}

#[test]
fn entity_references_hold_the_referenced_entity_handle() {
	let w = world();
	let (mut follows, mut names) = (listen::<Follow>(&w), listen::<Name>(&w));
	spawn(&w, r#"{ entities: [{ components: { name: "hound", follow: { target: { "$entity": "fox" } } } }, { id: "fox", components: { name: "fox" } }] }"#).unwrap();
	let names = drain(&mut names);
	let [(hound, _), (fox, _)] = names.as_slice() else { panic!("expected 2 named entities") };
	assert_eq!(drain(&mut follows), [(*hound, Follow(*fox))]);
}

#[test]
fn a_level_that_cannot_spawn_publishes_nothing_and_names_what_failed() {
	let prefabs = [
		("soldier.prefab", SOLDIER),
		("loop.prefab", r#"{ entities: [{ prefab: { resource: "loop.prefab" } }] }"#),
		("broken.prefab", r#"{ entities: [{ id: "bad", components: { team: { number: "x" } } }] }"#),
	];
	for (problem, source, expected) in [
		("unregistered kind", r#"{ entities: [{ components: { name: "a", score: 3 } }] }"#.to_string(), "'test.level' could not be spawned."),
		("wrong shape", r#"{ entities: [{ components: { name: "a", team: { number: "one" } } }] }"#.to_string(), "'test.level' could not be spawned."),
		("unknown field", r#"{ entities: [{ components: { name: "a", team: { number: 1, color: 2 } } }] }"#.to_string(), "'test.level' could not be spawned."),
		("rejected converter", r#"{ entities: [{ components: { name: "" } }] }"#.to_string(), "'test.level' could not be spawned."),
		("named entity", r#"{ entities: [{ id: "keeper", components: { team: { number: -1 } } }] }"#.to_string(), "`team` component of entity 'keeper'"),
		("large level late", many_teams(2_500, r#"{ id: "late", components: { team: { number: "last" } } }"#), "`team` component of entity 'late'"),
		("unknown prefab param", r#"{ entities: [{ prefab: { resource: "soldier.prefab", parameters: { rank: 1 } } }] }"#.to_string(), "doesn't declare"),
		("missing prefab", r#"{ entities: [{ prefab: { resource: "absent.prefab" } }] }"#.to_string(), "isn't loaded"),
		("self-nesting prefab", r#"{ entities: [{ prefab: { resource: "loop.prefab" } }] }"#.to_string(), "nest more than"),
		("broken prefab", r#"{ entities: [{ components: { name: "a" } }, { prefab: { resource: "broken.prefab" } }] }"#.to_string(), "entity 'bad' of 'broken.prefab'"),
	] {
		let w = world();
		let (mut scenes, mut names, mut teams) = (listen::<Scene>(&w), listen::<Name>(&w), listen::<Team>(&w));
		let error = spawn_loaded(&w, &load_level(&source, &prefabs), Placement::default()).expect_err(problem);
		assert!(error.contains(expected), "{problem}: {error}");
		assert!(drain(&mut scenes).is_empty() && drain(&mut names).is_empty() && drain(&mut teams).is_empty(), "{problem}");
	}
}

#[test]
fn engine_kinds_read_the_payloads_the_reference_specifies() {
	let w = world();
	let (mut bodies, mut hinges) = (listen::<Body>(&w), listen::<Constraint>(&w));
	let (mut areas, mut waypoints, mut segments) = (
		listen::<crate::gameplay::pathfinding::NavigationArea>(&w),
		listen::<crate::gameplay::Waypoint>(&w),
		listen::<crate::gameplay::Segment>(&w),
	);
	spawn(&w, r#"{ entities: [
		{ id: "frame", components: { body: { type: "static", shape: { cube: { half_extents: [0.1, 1, 0.5] } } }, navigation_area: { obstacle: { half_extents: [0.5, 0.5] } } } },
		{ id: "door", components: { body: { type: "dynamic", shape: { capsule: { radius: 0.2, height: 2 } }, mass: 20, rotates: false } } },
		{ components: { hinge: { first: { "$entity": "frame" }, second: { "$entity": "door" }, axis: [0, 1, 0], anchors: [[0, 0, 0.5], [0, 0, -0.45]], limit: [-1.5, 1.5], elasticity: 0.4, friction: 6, resistance: { linear: { stiffness: 3 } } } } },
		{ components: { name: "Door", waypoint: {}, transform: { position: [0, 2, -4] } } },
		{ components: { segment: { proxy: { "$resource": "docks.glb" }, level: { "$resource": "docks.level", on_request: true }, bounds: [[-64, 0, -32], [64, 30, 32]], distance: 150 } } },
	] }"#).unwrap();

	let bodies = drain(&mut bodies);
	assert_eq!(bodies.iter().map(|(_, b)| b.body_type()).collect::<Vec<_>>(), [BodyTypes::Static, BodyTypes::Dynamic]);
	let hinges = drain(&mut hinges);
	assert_eq!((drain(&mut areas).len(), hinges.len(), drain(&mut waypoints).len()), (1, 1, 1));
	assert_eq!(hinges[0].1.anchors(), [Point::new(0.0, 0.0, 0.5), Point::new(0.0, 0.0, -0.45)]);
	assert_eq!(
		drain(&mut segments)[0].1,
		crate::gameplay::Segment::new("docks.glb", "docks.level", [Point::new(-64.0, 0.0, -32.0), Point::new(64.0, 30.0, 32.0)], 150.0)
	);
}

#[test]
fn segments_without_a_box_or_a_distance_fail_the_spawn() {
	for (problem, bounds, distance) in [("reversed corners", "[[1, 0, 0], [-1, 1, 1]]", "10"), ("zero distance", "[[0, 0, 0], [1, 1, 1]]", "0")] {
		let src = format!(r#"{{ entities: [{{ components: {{ segment: {{ proxy: {{ "$resource": "a.glb" }}, level: {{ "$resource": "a.level" }}, bounds: {bounds}, distance: {distance} }} }} }}] }}"#);
		assert!(spawn(&world(), &src).is_err(), "{problem}");
	}
}

#[cfg(feature = "headed")]
#[test]
fn rendering_kinds_read_the_payloads_the_reference_specifies() {
	use crate::rendering::{
		ConeLight, Decal, DirectionalLight, PointLight, RenderableMesh, RenderableTerrain,
		scene::renderable::mesh::MeshSource,
	};

	let w = world();
	let (mut meshes, mut terrains, mut suns) = (listen::<RenderableMesh>(&w), listen::<RenderableTerrain>(&w), listen::<DirectionalLight>(&w));
	let (mut lamps, mut spots, mut decals) = (listen::<PointLight>(&w), listen::<ConeLight>(&w), listen::<Decal>(&w));
	spawn(&w, r#"{ entities: [
		{ components: { mesh: { resource: { "$resource": "props/crate.glb" } } } },
		{ components: { mesh: { box: { half_extents: [1, 0.5, 1], material: { "$resource": "floor.bema" }, meter_uvs: true } } } },
		{ components: { mesh: { sphere: { radius: 0.5 } } } },
		{ components: { mesh: { capsule: { radius: 0.3, height: 1.8 } } } },
		{ components: { directional_light: { color: { kelvin: 6500 }, intensity: { illuminance: { lux: 100000 } }, angular_radius: 0.0047 } } },
		{ components: { point_light: { color: { linear_srgb: [1, 0.8, 0.6] }, intensity: { luminous_flux: { lumens: 800 } } } } },
		{ components: { point_light: { color: { kelvin: 3000 }, intensity: { ies: { profile: "lamp.ies", dimmer: 0.5 } }, shadow_far: 12 } } },
		{ components: { cone_light: { color: { kelvin: 4000 }, intensity: { luminous_intensity: { candela: 900 } }, inner_angle: 0.3, outer_angle: 0.5, shadow_near: 0.2, shadow_far: 20, blinds: 1 } } },
		{ components: { cone_light: { color: { kelvin: 4000 }, intensity: { ies: { profile: "spot.ies", dimmer: 1 } }, inner_angle: 0.6, outer_angle: 0.8 } } },
		{ components: { decal: { "$resource": "decals/hole.bema" } } },
		{ components: { terrain: { "$resource": "valley.terrain.bead" } } },
	] }"#).unwrap();

	let (meshes, terrains, lamps, spots, decals) = (drain(&mut meshes), drain(&mut terrains), drain(&mut lamps), drain(&mut spots), drain(&mut decals));
	assert_eq!((meshes.len(), terrains.len(), drain(&mut suns).len(), lamps.len(), spots.len(), decals.len()), (4, 1, 1, 2, 2, 1));
	assert!(matches!(meshes[0].1.source(), MeshSource::Resource(id) if &**id == "props/crate.glb"));
	assert_eq!(&**terrains[0].1.resource_id(), "valley.terrain.bead");
	assert_eq!(decals[0].1.material(), "decals/hole.bema");

	let bulb = &lamps[1].1.emission;
	assert_eq!(bulb.ies_profile().map(|p| (p.resource_id(), p.dimmer())), Some(("lamp.ies", 0.5)));
	assert_eq!((bulb.shadow_near_override(), bulb.shadow_far_override()), (None, Some(12.0)));

	let (photometric, profiled) = (&spots[0].1, &spots[1].1);
	assert_eq!((photometric.inner_angle.value(), photometric.outer_angle.value()), (0.3, 0.5));
	assert_eq!((photometric.emission.shadow_near_override(), photometric.emission.shadow_far_override()), (Some(0.2), Some(20.0)));
	assert_eq!((photometric.blinds(), profiled.blinds()), (1.0, 0.0));
	assert!(photometric.emission.ies_profile().is_none());
	assert_eq!(profiled.emission.ies_profile().map(|p| p.resource_id()), Some("spot.ies"));
}

#[cfg(feature = "headed")]
#[test]
fn a_resource_named_by_a_plain_string_fails_the_spawn() {
	for (kind, payload) in [
		("mesh", r#"mesh: { resource: "props/crate.glb" }"#),
		("box material", r#"mesh: { box: { half_extents: [1, 1, 1], material: "floor.bema" } }"#),
		("decal", r#"decal: "decals/hole.bema""#),
		("lightmap", r#"lightmap: "arena.lightmap.bead""#),
		("terrain", r#"terrain: "valley.terrain.bead""#),
	] {
		assert!(spawn(&world(), &format!("{{ entities: [{{ components: {{ {payload} }} }}] }}")).is_err(), "{kind}");
	}
}

#[cfg(feature = "headed")]
#[test]
fn lights_that_cannot_take_shape_fail_the_spawn() {
	for (problem, light) in [
		("inner >= outer", r#"cone_light: { color: { kelvin: 4000 }, intensity: { luminous_intensity: { candela: 900 } }, inner_angle: 0.5, outer_angle: 0.5 }"#),
		("outer > pi", r#"cone_light: { color: { kelvin: 4000 }, intensity: { luminous_intensity: { candela: 900 } }, inner_angle: 0.5, outer_angle: 3.5 }"#),
		("dimmer > 1", r#"point_light: { color: { kelvin: 3000 }, intensity: { ies: { profile: "lamp.ies", dimmer: 1.5 } } }"#),
		("empty ies", r#"point_light: { color: { kelvin: 3000 }, intensity: { ies: { profile: "", dimmer: 0.5 } } }"#),
		("shadow_near > far", r#"point_light: { color: { kelvin: 3000 }, intensity: { luminous_flux: { lumens: 800 } }, shadow_near: 5, shadow_far: 2 }"#),
		("directional ies", r#"directional_light: { color: { kelvin: 6500 }, intensity: { ies: { profile: "sun.ies", dimmer: 1 } } }"#),
		("angular_radius > pi/2", r#"directional_light: { color: { kelvin: 6500 }, intensity: { illuminance: { lux: 1000 } }, angular_radius: 2 }"#),
		("blinds > 1", r#"point_light: { color: { kelvin: 3000 }, intensity: { luminous_flux: { lumens: 800 } }, blinds: 1.5 }"#),
	] {
		let w = world();
		let mut scenes = listen::<Scene>(&w);
		let error = spawn(&w, &format!("{{ entities: [{{ id: \"lamp\", components: {{ {light} }} }}] }}")).expect_err(problem);
		assert!(error.contains("component of entity 'lamp'") && drain(&mut scenes).is_empty(), "{problem}: {error}");
	}
}

#[test]
fn large_levels_publish_every_component_in_entity_order() {
	let w = world();
	let mut teams = listen::<Team>(&w);
	spawn(&w, &many_teams(2_500, "{}")).unwrap();
	let teams = drain(&mut teams);
	assert_eq!(teams.len(), 2_500);
	assert!(teams.iter().enumerate().all(|(i, (_, t))| t.number == i as u32));
	assert!(teams.windows(2).all(|p| p[1].0.id() == p[0].0.id() + 1));
}

#[test]
fn a_prefab_spawns_at_its_placement_with_the_parameters_code_sets() {
	let w = world();
	let (mut transforms, mut teams, mut members) = (listen::<Transform>(&w), listen::<Team>(&w), listen::<SceneNode>(&w));
	let loaded = load_prefab("soldier.prefab", SOLDIER, &[]);
	let quarter = Orientation::try_from_array([0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2]).unwrap();
	let first = spawn_loaded(&w, &loaded, Placement::at(Transform::new(Point::new(10.0, 0.0, 0.0), Scale::new(2.0, 2.0, 2.0), quarter))).unwrap();
	let second = spawn_loaded(&w, &loaded, Placement::default().with_parameters(&serde_json::json!({ "number": 3 })).unwrap()).unwrap();

	let transforms = drain(&mut transforms);
	let world_of = |root, i| transforms.iter().find(|(x, _)| *x == super::level_entity_handle_from_root(root, i)).unwrap().1.clone();
	assert!(world_of(first, 1).get_position().distance_to(Point::new(10.0, 4.0, 0.0)) < 1e-5);
	assert_eq!((world_of(first, 0).get_orientation(), world_of(second, 0).get_position()), (quarter, Point::new(0.0, 1.0, 0.0)));
	assert_eq!(drain(&mut teams).into_iter().map(|(_, t)| t.number).collect::<Vec<_>>(), [7, 3]);
	assert!(drain(&mut members).contains(&(super::level_entity_handle_from_root(first, 0), SceneNode::under(first))));
}

#[test]
fn an_instance_spawns_its_prefab_under_itself_at_its_transform() {
	let w = world();
	let (mut transforms, mut teams, mut members, mut names) = (listen::<Transform>(&w), listen::<Team>(&w), listen::<SceneNode>(&w), listen::<Name>(&w));
	let loaded = load_level(
		r#"{ entities: [
			{ components: { name: "post", transform: { position: [5, 0, 0] } }, prefab: { resource: "soldier.prefab", parameters: { number: 2 } } },
			{ components: { name: "gate" } },
		] }"#,
		&[("soldier.prefab", SOLDIER)],
	);
	let root = spawn_loaded(&w, &loaded, Placement::default()).unwrap();
	let names = drain(&mut names);
	let (post, gate, body, helmet) = (handle_of(&names, "post"), handle_of(&names, "gate"), handle_of(&names, "soldier"), handle_of(&names, "helmet"));
	assert_eq!((gate.id(), body.id()), (post.id() + 1, post.id() + 2));
	assert_eq!(drain(&mut members), [(post, SceneNode::under(root)), (gate, SceneNode::under(root)), (body, SceneNode::under(post)), (helmet, SceneNode::under(body))]);
	let transforms = drain(&mut transforms);
	let pos = |h| transforms.iter().find(|(x, _)| *x == h).unwrap().1.get_position();
	assert_eq!((pos(body), pos(helmet)), (Point::new(5.0, 1.0, 0.0), Point::new(5.0, 2.0, 0.0)));
	assert_eq!(drain(&mut teams), [(body, Team { number: 2 })]);
}

#[test]
fn a_nested_prefab_takes_the_parameters_its_enclosing_prefab_passes_on() {
	let w = world();
	let mut teams = listen::<Team>(&w);
	let loaded = load_prefab(
		"squad.prefab",
		r#"{ parameters: { number: 1 }, entities: [
			{ prefab: { resource: "soldier.prefab", parameters: { number: { "$parameter": "number" } } } },
			{ prefab: { resource: "soldier.prefab" } },
		] }"#,
		&[("soldier.prefab", SOLDIER)],
	);
	spawn_loaded(&w, &loaded, Placement::default().with_parameters(&serde_json::json!({ "number": 9 })).unwrap()).unwrap();
	assert_eq!(drain(&mut teams).into_iter().map(|(_, t)| t.number).collect::<Vec<_>>(), [9, 7]);
}

#[test]
fn deleting_an_instance_deletes_its_prefab_and_deleting_the_root_deletes_every_entity() {
	let w = world();
	let mut scenes = SceneGraph::new(&w);
	let deletes = w.channel::<DeleteMessage>();
	let mut deleted = deletes.listener();
	let loaded = load_level(
		r#"{ entities: [{ id: "post", prefab: { resource: "soldier.prefab" } }, { id: "a", components: { name: "a" } }, { parent: "a", components: { name: "b" } }] }"#,
		&[("soldier.prefab", SOLDIER)],
	);
	let root = spawn_loaded(&w, &loaded, Placement::default()).unwrap();
	let mut deleted_ids = |handle| {
		deletes.send(DeleteMessage::new(handle));
		scenes.cascade();
		let mut ids: Vec<_> = std::iter::from_fn(|| deleted.read()).map(|d| d.into_handle().id()).collect();
		ids.sort();
		ids
	};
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
	let (soldier, soldier_payload) = bake_prefab(SOLDIER.as_bytes()).unwrap();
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
	let loaded = load_level(r#"{ entities: [{ id: "flag" }, { id: "post", prefab: { resource: "soldier.prefab" } }, { id: "rock" }] }"#, &[("soldier.prefab", SOLDIER)]);
	assert_eq!((0..6).map(|e| loaded.placer(e)).collect::<Vec<_>>(), [Some(0), Some(1), Some(2), Some(1), Some(1), None]);
	assert_eq!(loaded.handle_count(), Some(6));
}

#[test]
fn a_sequence_entity_publishes_a_player_of_the_named_sequence_bound_to_level_entities() {
	let w = world();
	let (mut names, mut players) = (listen::<Name>(&w), listen::<crate::sequence::SequencePlayer>(&w));
	spawn(&w, r#"{ entities: [
		{ id: "hero", components: { name: "hero" } },
		{ id: "door", components: { name: "door" } },
		{ components: { sequence: { sequence: { "$resource": "intro.sequence" }, bindings: { hero: { "$entity": "hero" }, door: { "$entity": "door" } }, autoplay: false } } },
	] }"#).unwrap();
	let (names, players) = (drain(&mut names), drain(&mut players));
	assert_eq!(players.len(), 1);
	assert_eq!(
		players[0].1,
		crate::sequence::SequencePlayer::named("intro.sequence")
			.bind("door", handle_of(&names, "door"))
			.bind("hero", handle_of(&names, "hero"))
			.paused()
	);
}

fn two_piece_hull() -> resource_management::resources::geometry::hull::Hull {
	let mut hull = resource_management::resources::geometry::hull::Hull::default();
	for x in [0.0, 2.0] {
		let corners: Vec<_> = (0..8u32).map(|c| Point::new(x + (c & 1) as f32, (c >> 1 & 1) as f32, (c >> 2 & 1) as f32)).collect();
		hull.push_piece(&corners).unwrap();
	}
	hull
}

#[test]
fn a_body_collides_as_the_hull_set_its_level_loaded() {
	use crate::simulation::physics::Shapes;

	let src = r#"{ entities: [
		{ components: { body: { type: "static", shape: { hull: { "$resource": "wall.glb#hulls/collision" } } } } },
		{ components: { body: { type: "sensor", shape: { hull: { "$resource": "wall.glb#hulls/collision" } } } } },
	] }"#;
	let (level, payload, _) = bake_level(src.as_bytes()).unwrap();
	assert!(level.resources.iter().any(|l| l.as_str() == "wall.glb#hulls/collision"));
	let loaded = Loaded::level("test.level", level, payload).with_hull("wall.glb#hulls/collision", &two_piece_hull()).unwrap();
	let w = world();
	let mut bodies = listen::<Body>(&w);
	spawner().spawn(&w, &loaded, Placement::default(), &mut Alley::with_parallelism(1)).unwrap();

	let bodies = drain(&mut bodies);
	assert_eq!(bodies.len(), 2);
	for (_, body) in &bodies {
		let Shapes::HullSet(set) = &body.shape else { panic!("expected HullSet, got {:?}", body.shape) };
		assert_eq!((set.pieces().len(), set.bounds().max().to_array()), (2, [3.0, 1.0, 1.0]));
	}
	assert_eq!(bodies[1].1.body_type(), BodyTypes::Sensor);
}

#[test]
fn a_body_that_names_a_hull_set_that_did_not_load_fails_the_spawn() {
	let w = world();
	let mut bodies = listen::<Body>(&w);
	let error = spawn(&w, r#"{ entities: [{ components: { body: { type: "static", shape: { hull: { "$resource": "wall.glb" } } } } }] }"#).unwrap_err();
	assert!(error.contains("wall.glb") && error.contains("hull set") && drain(&mut bodies).is_empty(), "{error}");
}

#[test]
fn bodies_with_invalid_velocity_capsule_center_friction_or_elasticity_fail_the_spawn() {
	for (problem, body_json) in [
		("negative friction", r#"{ type: "dynamic", shape: { sphere: { radius: 0.5 } }, friction: -0.1 }"#),
		("negative rolling friction", r#"{ type: "dynamic", shape: { sphere: { radius: 0.5 } }, rolling_friction: -0.1 }"#),
		("infinite friction", r#"{ type: "dynamic", shape: { sphere: { radius: 0.5 } }, friction: 1e40 }"#),
		("negative elasticity", r#"{ type: "dynamic", shape: { sphere: { radius: 0.5 } }, elasticity: -0.1 }"#),
		("elasticity above 1", r#"{ type: "dynamic", shape: { sphere: { radius: 0.5 } }, elasticity: 1.5 }"#),
		("infinite elasticity", r#"{ type: "dynamic", shape: { sphere: { radius: 0.5 } }, elasticity: 1e40 }"#),
		("infinite velocity", r#"{ type: "dynamic", shape: { sphere: { radius: 0.5 } }, velocity: [1e40, 0, 0] }"#),
		(
			"infinite capsule center",
			r#"{ type: "dynamic", shape: { capsule: { radius: 0.3, height: 1.8, center: [0, 1e40, 0] } } }"#,
		),
	] {
		let w = world();
		let mut bodies = listen::<Body>(&w);
		let src = format!("{{ entities: [{{ components: {{ body: {body_json} }} }}] }}");
		let error = spawn(&w, &src).expect_err(problem);
		assert!(drain(&mut bodies).is_empty(), "{problem}: {error}");
	}

	// Boundary values (friction 0, elasticity 0 and 1) are accepted.
	let w = world();
	let mut bodies = listen::<Body>(&w);
	spawn(
		&w,
		r#"{ entities: [
			{ components: { body: { type: "dynamic", shape: { sphere: { radius: 0.5 } }, friction: 0, elasticity: 0 } } },
			{ components: { body: { type: "dynamic", shape: { sphere: { radius: 0.5 } }, friction: 2.5, rolling_friction: 0.1, elasticity: 1 } } },
		] }"#,
	)
	.unwrap();
	assert_eq!(drain(&mut bodies).len(), 2);
}
