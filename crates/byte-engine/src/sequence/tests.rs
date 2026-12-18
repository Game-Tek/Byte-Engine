//! Tests of the sequence system as gameplay sees it: players created on a world scope, stepped, and observed through
//! the messages they publish, as the [sequences reference](/docs/reference/sequences) specifies.

use resource_management::asset::handler::implementations::models::prefab::bake_prefab;
use serde_json::json;

use super::{
	LoadedSequence, SequenceBuilder, SequenceControl, SequenceHeld, SequenceId, SequenceMarker, SequenceMarkerId,
	SequencePlayer, SequenceShot, SequenceStopped, SequenceSystem, StopReason, TrackKinds,
};
use crate::{
	MediaTime,
	core::{
		execution::alley::Alley,
		factory::{CreateMessage, Creator as _},
		handle::Handle,
		messaging::{
			channel::Channel as _,
			listener::{DefaultListener, Listener as _},
			message::DeleteMessage,
			message_bus::MessageScope,
			targeted_message::{MessageTargeter as _, TargetedMessagePublisher as _},
		},
	},
	gameplay::{Loaded, Name, SceneGraph, Spawner},
	simulation::{
		space::{Driven, PlaceTransformation, Transform},
		time::Time,
	},
};

/// The `Rig` struct is a world with a sequence system, stepped the way an application steps it.
struct Rig {
	world: MessageScope,
	app: MessageScope,
	system: SequenceSystem,
	spawner: Spawner,
	/// The lanes setups' prefabs decode on.
	alley: Alley,
	/// Deletes what a deleted scene held, as an application's graph does.
	graph: SceneGraph,
}

impl Rig {
	fn new() -> Self {
		let world = MessageScope::standalone("world");
		let app = MessageScope::standalone("app");
		let system = SequenceSystem::detached(&world, &app, TrackKinds::with_engine_kinds());
		let graph = SceneGraph::new(&world);
		Self {
			world,
			app,
			system,
			spawner: Spawner::with_engine_kinds(),
			alley: Alley::with_parallelism(2),
			graph,
		}
	}

	/// Registers a sequence built in code.
	fn register(&mut self, sequence: LoadedSequence) -> SequenceId {
		self.system.register(sequence)
	}

	/// Steps the system by `seconds`, then cascades the deletions it sent.
	fn step(&mut self, seconds: f64) {
		let delta = MediaTime::from_seconds_f64(seconds);
		self.system.step(Time::new(delta, delta), &self.spawner, &mut self.alley);
		self.graph.cascade();
	}

	/// Creates an entity to bind.
	fn entity(&self, name: &'static str) -> Handle {
		self.world.create(Name::new(name)).handle()
	}

	fn play(&self, player: SequencePlayer) -> Handle {
		self.world.create(player).handle()
	}

	fn control(&self, player: Handle, control: SequenceControl) {
		self.world.set(control).on(player);
	}
}

/// Holds a sequence built in code.
fn held(builder: SequenceBuilder) -> LoadedSequence {
	LoadedSequence::new(builder.build().expect("the test sequence should build")).expect("the test sequence holds")
}

/// The x of every transform `handle` was given since the last read.
fn xs(listener: &mut DefaultListener<CreateMessage<Transform>>, handle: Handle) -> Vec<f32> {
	listener
		.to_vec()
		.into_iter()
		.filter(|update| update.handle() == handle)
		.map(|update| update.data().get_position().x())
		.collect()
}

fn close(a: f32, b: f32) -> bool {
	(a - b).abs() < 1e-4
}

/// A sequence 4 seconds long whose `hero` slot moves along x at one unit per second, so the hero's x is its time.
fn clock_sequence() -> SequenceBuilder {
	SequenceBuilder::new(4.0).slot("hero").track(
		"transform",
		Some("hero"),
		json!({ "position": { "linear": [[0, [0, 0, 0]], [4, [4, 0, 0]]] } }),
	)
}

#[test]
fn a_player_advances_by_its_rate_and_holds_still_while_paused() {
	let mut rig = Rig::new();
	let mut transforms = rig.world.factory::<Transform>().listener();
	let id = rig.register(held(clock_sequence()));
	let hero = rig.entity("hero");
	let player = rig.play(SequencePlayer::new(id).bind("hero", hero));

	rig.step(0.5);
	let started = xs(&mut transforms, hero);
	assert!(close(started[0], 0.0), "the start evaluates time 0, got {started:?}");
	assert!(
		close(*started.last().unwrap(), 0.5),
		"the start step advances, got {started:?}"
	);

	rig.control(player, SequenceControl::Rate(2.0));
	rig.step(0.5);
	assert!(close(*xs(&mut transforms, hero).last().unwrap(), 1.5));

	rig.control(player, SequenceControl::Pause);
	rig.step(0.5);
	assert!(xs(&mut transforms, hero).is_empty(), "a paused player publishes nothing");

	rig.control(player, SequenceControl::Resume);
	rig.step(0.25);
	assert!(
		close(*xs(&mut transforms, hero).last().unwrap(), 2.0),
		"resuming restores the rate of 2"
	);

	rig.control(player, SequenceControl::Rate(-1.0));
	rig.step(0.5);
	assert!(
		close(*xs(&mut transforms, hero).last().unwrap(), 1.5),
		"a negative rate plays backward"
	);
}

#[test]
fn a_player_created_paused_waits_at_time_zero_for_resume() {
	let mut rig = Rig::new();
	let mut transforms = rig.world.factory::<Transform>().listener();
	let id = rig.register(held(clock_sequence()));
	let hero = rig.entity("hero");
	let player = rig.play(SequencePlayer::new(id).bind("hero", hero).paused());

	rig.step(1.0);
	rig.step(1.0);
	assert_eq!(xs(&mut transforms, hero), [0.0], "only the start publishes");

	rig.control(player, SequenceControl::Resume);
	rig.step(1.0);
	assert!(close(*xs(&mut transforms, hero).last().unwrap(), 1.0));
}

#[test]
fn a_hold_stops_the_clock_until_released_and_is_posted_once() {
	let mut rig = Rig::new();
	let mut transforms = rig.world.factory::<Transform>().listener();
	let mut held_messages = rig.world.channel::<SequenceHeld>().listener();
	let id = rig.register(held(clock_sequence().hold("choice", 1.0)));
	let hero = rig.entity("hero");
	let player = rig.play(SequencePlayer::new(id).bind("hero", hero));

	rig.step(0.75);
	rig.step(0.75);
	rig.step(0.75);
	assert!(
		close(*xs(&mut transforms, hero).last().unwrap(), 1.0),
		"the clock clamps at the hold"
	);
	let posted = held_messages.to_vec();
	assert_eq!(posted.len(), 1, "a hold is posted once while waiting");
	assert_eq!((posted[0].player, &*posted[0].hold), (player, "choice"));

	rig.control(player, SequenceControl::Release("choice".into()));
	rig.step(0.5);
	assert!(
		close(*xs(&mut transforms, hero).last().unwrap(), 1.5),
		"a released hold lets the clock pass"
	);
	assert!(held_messages.to_vec().is_empty());
}

#[test]
fn markers_fire_once_when_crossed_and_not_when_a_seek_jumps_over_them() {
	let mut rig = Rig::new();
	let mut markers = rig.world.channel::<SequenceMarker>().listener();
	let id = rig.register(held(clock_sequence().marker("a", 0.5, false).marker("b", 3.0, false)));
	let hero = rig.entity("hero");
	let player = rig.play(SequencePlayer::new(id).bind("hero", hero));

	rig.step(0.25);
	assert!(markers.to_vec().is_empty());
	rig.step(0.25);
	let fired = markers.to_vec();
	assert_eq!(fired.len(), 1, "a marker on a step's end fires in that step");
	assert_eq!(fired[0].marker, SequenceMarkerId::named("a"));
	rig.step(0.25);
	assert!(markers.to_vec().is_empty(), "a marker fires once");

	rig.control(player, SequenceControl::Seek(MediaTime::from_seconds_f64(3.5)));
	rig.step(0.0);
	assert!(markers.to_vec().is_empty(), "a seek fires none of the markers it jumps over");

	rig.control(player, SequenceControl::Rate(-1.0));
	rig.step(1.0);
	let fired = markers.to_vec();
	assert_eq!(
		fired.iter().map(|marker| marker.marker).collect::<Vec<_>>(),
		[SequenceMarkerId::named("b")],
		"playing backward crosses markers too"
	);
}

#[test]
fn a_seek_places_what_it_moves_instead_of_blending() {
	let mut rig = Rig::new();
	let mut transforms = rig.world.factory::<Transform>().listener();
	let mut placements = rig.world.channel::<PlaceTransformation>().listener();
	let id = rig.register(held(clock_sequence()));
	let hero = rig.entity("hero");
	let player = rig.play(SequencePlayer::new(id).bind("hero", hero));
	rig.step(0.0);
	placements.to_vec();

	rig.step(0.5);
	assert!(placements.to_vec().is_empty(), "an advance blends");

	rig.control(player, SequenceControl::Seek(MediaTime::from_seconds_f64(3.0)));
	rig.step(0.0);
	assert!(close(*xs(&mut transforms, hero).last().unwrap(), 3.0));
	assert_eq!(
		placements
			.to_vec()
			.iter()
			.map(|placement| placement.handle())
			.collect::<Vec<_>>(),
		[hero]
	);
}

#[test]
fn skip_fires_only_the_required_markers_ahead_and_stops_as_skipped_at_the_end() {
	let mut rig = Rig::new();
	let mut transforms = rig.world.factory::<Transform>().listener();
	let mut markers = rig.world.channel::<SequenceMarker>().listener();
	let mut stopped = rig.world.channel::<SequenceStopped>().listener();
	let id = rig.register(held(
		clock_sequence()
			.marker("passed", 0.5, true)
			.marker("optional", 2.0, false)
			.marker("door.open", 3.0, true)
			.hold("choice", 2.5),
	));
	let hero = rig.entity("hero");
	let player = rig.play(SequencePlayer::new(id).bind("hero", hero));
	rig.step(1.0);
	markers.to_vec();

	rig.control(player, SequenceControl::Skip);
	rig.step(1.0);
	assert_eq!(
		markers.to_vec().iter().map(|marker| marker.marker).collect::<Vec<_>>(),
		[SequenceMarkerId::named("door.open")],
		"skipping fires the required markers ahead, past holds"
	);
	assert!(
		close(*xs(&mut transforms, hero).last().unwrap(), 4.0),
		"a skip evaluates the end"
	);
	assert_eq!(
		stopped.to_vec(),
		[SequenceStopped {
			player,
			reason: StopReason::Skipped
		}]
	);

	rig.step(1.0);
	assert!(xs(&mut transforms, hero).is_empty(), "a stopped player publishes nothing");
}

#[test]
fn a_player_possesses_its_bound_entities_until_it_finishes() {
	let mut rig = Rig::new();
	let mut sequenced = rig.world.factory::<Driven>().listener();
	let mut stopped = rig.world.channel::<SequenceStopped>().listener();
	let id = rig.register(held(clock_sequence()));
	let hero = rig.entity("hero");
	let player = rig.play(SequencePlayer::new(id).bind("hero", hero));

	rig.step(1.0);
	let marks = sequenced.to_vec();
	assert_eq!(marks.len(), 1);
	assert_eq!((marks[0].handle(), marks[0].data().driver()), (hero, Some(player)));

	rig.step(3.0);
	assert_eq!(
		stopped.to_vec(),
		[SequenceStopped {
			player,
			reason: StopReason::Finished
		}]
	);
	let marks = sequenced.to_vec();
	assert_eq!(
		(marks[0].handle(), marks[0].data().driver()),
		(hero, None),
		"possession is released at the end"
	);
}

#[test]
fn a_player_with_an_unbound_slot_fails_without_driving_anything() {
	let mut rig = Rig::new();
	let mut stopped = rig.world.channel::<SequenceStopped>().listener();
	let mut sequenced = rig.world.factory::<Driven>().listener();
	let id = rig.register(held(clock_sequence().slot("door")));
	let hero = rig.entity("hero");
	let player = rig.play(SequencePlayer::new(id).bind("hero", hero));

	rig.step(1.0);
	assert_eq!(
		stopped.to_vec(),
		[SequenceStopped {
			player,
			reason: StopReason::Failed
		}]
	);
	assert!(sequenced.to_vec().is_empty());
}

#[test]
fn deleting_a_player_stops_it_and_deletes_the_cameras_it_spawned() {
	let mut rig = Rig::new();
	let mut cameras = rig.world.factory::<Transform>().listener();
	let mut deletions = rig.world.channel::<DeleteMessage>().listener();
	let mut stopped = rig.world.channel::<SequenceStopped>().listener();
	let id = rig.register(held(SequenceBuilder::new(4.0).camera("wide", json!({ "fov": 50 }))));
	let player = rig.play(SequencePlayer::new(id));
	rig.step(1.0);
	let camera = cameras
		.to_vec()
		.first()
		.expect("the sequence camera is spawned at start")
		.handle();

	rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(player));
	rig.step(1.0);
	assert_eq!(
		stopped.to_vec(),
		[SequenceStopped {
			player,
			reason: StopReason::Stopped
		}]
	);
	assert!(deletions.to_vec().iter().any(|deletion| *deletion.handle() == camera));
}

/// The prefab the lamp setup spawns: one entity a track can animate.
const LAMP: &str = r#"{ entities: [{ id: "lamp", components: { name: "lamp", transform: { position: [0, 3, 0] } } }] }"#;

/// A sequence of three shots: two share the `lamp` setup and the third doesn't use it.
fn shot_sequence() -> LoadedSequence {
	let (prefab, payload) = bake_prefab(LAMP.as_bytes()).expect("the lamp prefab should bake");
	held(
		SequenceBuilder::new(6.0)
			.slot("window")
			.setup("lamp", json!({ "prefab": { "$resource": "props/lamp.prefab" } }))
			.camera("wide", json!({ "fov": 50 }))
			.camera("close", json!({ "fov": 30 }))
			.shot("establish", 0.0, "wide", &["lamp"])
			.shot("close_up", 2.0, "close", &["lamp"])
			.shot("away", 4.0, "wide", &[])
			.track(
				"transform",
				Some("close"),
				json!({ "position": { "linear": [[0, [0, 0, 0]], [6, [6, 0, 0]]] } }),
			)
			.track(
				"transform",
				Some("lamp/lamp"),
				json!({ "position": { "linear": [[0, [0, 0, 0]], [6, [0, 6, 0]]] } }),
			),
	)
	.with_prefab("props/lamp.prefab", Loaded::prefab("props/lamp.prefab", prefab, payload))
}

/// The lamps spawned since the last read.
fn lamps(names: &mut DefaultListener<CreateMessage<Name>>) -> Vec<Handle> {
	names
		.to_vec()
		.iter()
		.filter(|name| name.data().as_str() == "lamp")
		.map(|name| name.handle())
		.collect()
}

/// Whether `entity` was deleted since the last read.
fn deleted(deletions: &mut DefaultListener<DeleteMessage>, entity: Handle) -> bool {
	deletions.to_vec().iter().any(|deletion| *deletion.handle() == entity)
}

#[cfg(feature = "headed")]
#[test]
fn each_shot_cuts_the_window_to_its_camera_and_places_the_camera_it_cuts_to() {
	use crate::rendering::SetWindowCamera;

	let mut rig = Rig::new();
	let mut cuts: DefaultListener<SetWindowCamera> = rig.app.channel::<SetWindowCamera>().listener();
	let mut cameras = rig.world.factory::<crate::rendering::Camera>().listener();
	let mut shots = rig.world.channel::<SequenceShot>().listener();
	let mut placements = rig.world.channel::<PlaceTransformation>().listener();
	let id = rig.register(shot_sequence());
	let window = rig.entity("window");
	rig.play(SequencePlayer::new(id).bind("window", window));

	rig.step(0.0);
	let spawned = cameras.to_vec();
	// Tells the sequence cameras apart by their lens.
	let with_fov = |fov: f32| {
		spawned
			.iter()
			.find(|camera| camera.data().vertical_fov() == math::Degrees::new(fov))
			.expect("each sequence camera is spawned at start")
			.handle()
	};
	let (wide, close) = (with_fov(50.0), with_fov(30.0));
	let cut = cuts.to_vec();
	assert_eq!(
		cut.iter().map(|cut| (cut.window(), cut.camera())).collect::<Vec<_>>(),
		[(window, wide)]
	);
	assert_eq!(&*shots.to_vec()[0].name, "establish");
	placements.to_vec();

	rig.step(1.0);
	assert!(cuts.to_vec().is_empty(), "nothing cuts inside a shot");
	assert!(placements.to_vec().is_empty(), "inside a shot the camera blends");

	rig.step(1.5);
	assert_eq!(cuts.to_vec().iter().map(SetWindowCamera::camera).collect::<Vec<_>>(), [close]);
	assert_eq!(&*shots.to_vec()[0].name, "close_up");
	assert!(
		placements.to_vec().iter().any(|placement| placement.handle() == close),
		"the camera a shot cuts to is placed, not blended"
	);
}

#[test]
fn a_setup_shared_by_consecutive_shots_stays_and_leaves_when_no_shot_uses_it() {
	let mut rig = Rig::new();
	let mut names = rig.world.factory::<Name>().listener();
	let mut deletions = rig.world.channel::<DeleteMessage>().listener();
	let id = rig.register(shot_sequence());
	let window = rig.entity("window");
	rig.play(SequencePlayer::new(id).bind("window", window));
	names.to_vec();

	rig.step(0.0);
	let lamp = lamps(&mut names);
	assert_eq!(lamp.len(), 1, "the first shot activates the setup");

	rig.step(3.0);
	assert!(
		lamps(&mut names).is_empty(),
		"the next shot shares the setup, so it isn't spawned again"
	);
	assert!(deletions.to_vec().is_empty());

	rig.step(2.0);
	assert!(
		deleted(&mut deletions, lamp[0]),
		"the setup's spawn is deleted once no shot uses it"
	);
}

#[test]
fn seeking_into_a_shot_activates_exactly_its_setups() {
	let mut rig = Rig::new();
	let mut names = rig.world.factory::<Name>().listener();
	let mut deletions = rig.world.channel::<DeleteMessage>().listener();
	let id = rig.register(shot_sequence());
	let window = rig.entity("window");
	let player = rig.play(SequencePlayer::new(id).bind("window", window));
	rig.step(0.0);
	let lamp = lamps(&mut names);

	rig.control(player, SequenceControl::Seek(MediaTime::from_seconds_f64(5.0)));
	rig.step(0.0);
	assert!(
		deleted(&mut deletions, lamp[0]),
		"seeking past the setup's shots deactivates it"
	);

	rig.control(player, SequenceControl::Seek(MediaTime::from_seconds_f64(3.0)));
	rig.step(0.0);
	assert_eq!(lamps(&mut names).len(), 1, "seeking back into a shot activates its setup");
}

#[test]
fn a_track_animates_an_entity_of_a_setup_while_the_setup_is_active() {
	let mut rig = Rig::new();
	let mut names = rig.world.factory::<Name>().listener();
	let mut transforms = rig.world.factory::<Transform>().listener();
	let id = rig.register(shot_sequence());
	let window = rig.entity("window");
	rig.play(SequencePlayer::new(id).bind("window", window));
	names.to_vec();

	rig.step(1.0);
	let lamp = names
		.to_vec()
		.into_iter()
		.find(|name| name.data().as_str() == "lamp")
		.expect("the setup spawns the lamp")
		.handle();
	let heights: Vec<f32> = transforms
		.to_vec()
		.into_iter()
		.filter(|update| update.handle() == lamp)
		.map(|update| update.data().get_position().y())
		.collect();
	assert!(
		close(*heights.last().unwrap(), 1.0),
		"the track drives the setup's lamp, got {heights:?}"
	);
}

#[cfg(feature = "headed")]
#[test]
fn a_camera_track_replaces_only_the_fields_it_animates() {
	use crate::rendering::Camera;

	let mut rig = Rig::new();
	let mut cameras = rig.world.factory::<Camera>().listener();
	let id = rig.register(held(SequenceBuilder::new(2.0).slot("lens").track(
		"camera",
		Some("lens"),
		json!({ "fov": { "linear": [[0, 40], [2, 20]] } }),
	)));
	let lens = rig.world.create(Camera::new().with_focus_distance(7.0)).handle();
	rig.play(SequencePlayer::new(id).bind("lens", lens));
	cameras.to_vec();

	rig.step(1.0);
	let camera = cameras.to_vec().pop().expect("the track publishes the camera").into_data();
	assert_eq!(
		camera.focus_distance(),
		7.0,
		"fields the track doesn't animate keep their values"
	);
	assert_eq!(
		camera,
		Camera::new().with_focus_distance(7.0).with_fov(math::Degrees::new(30.0))
	);
}

#[cfg(feature = "headed")]
#[test]
fn a_light_track_fades_intensity_in_its_unit_and_keeps_the_rest_of_the_light() {
	use crate::rendering::{LightColor, PhotometricIntensity, PointLight};

	let light = |lumens| {
		PointLight::new(LightColor::Kelvin(3200.0), PhotometricIntensity::luminous_flux(lumens))
			.expect("a valid light")
			.with_shadow_far(12.0)
	};
	let mut rig = Rig::new();
	let mut lights = rig.world.factory::<PointLight>().listener();
	let id = rig.register(held(SequenceBuilder::new(2.0).slot("key").track(
		"point_light",
		Some("key"),
		json!({ "intensity": { "linear": [[0, 800], [2, 0]] } }),
	)));
	let key = rig.world.create(light(800.0)).handle();
	rig.play(SequencePlayer::new(id).bind("key", key));
	lights.to_vec();

	rig.step(1.0);
	let faded = lights.to_vec().pop().expect("the track publishes the light").into_data();
	assert_eq!(faded, light(400.0));
}

#[cfg(feature = "headed")]
#[test]
fn a_setup_override_applies_once_when_the_setup_activates() {
	use crate::rendering::Camera;

	let mut rig = Rig::new();
	let mut cameras = rig.world.factory::<Camera>().listener();
	let id = rig.register(held(
		SequenceBuilder::new(4.0)
			.slot("window")
			.slot("lens")
			.setup(
				"dim",
				json!({ "overrides": [{ "kind": "camera", "slot": "lens", "exposure": -2 }], "slots": ["lens"] }),
			)
			.camera("wide", json!({}))
			.shot("dark", 0.0, "wide", &["dim"]),
	));
	let lens = rig.world.create(Camera::new()).handle();
	let window = rig.entity("window");
	rig.play(SequencePlayer::new(id).bind("window", window).bind("lens", lens));
	cameras.to_vec();

	rig.step(1.0);
	rig.step(1.0);
	let lenses: Vec<Camera> = cameras
		.to_vec()
		.into_iter()
		.filter(|camera| camera.handle() == lens)
		.map(CreateMessage::into_data)
		.collect();
	assert_eq!(lenses, [Camera::new().with_exposure(-2.0)], "an override publishes once");
}

#[test]
fn a_player_naming_a_registered_resource_plays_it_and_one_naming_nothing_loadable_fails() {
	let mut rig = Rig::new();
	let mut transforms = rig.world.factory::<Transform>().listener();
	let mut stopped = rig.world.channel::<SequenceStopped>().listener();
	let mut loaded = held(clock_sequence());
	loaded.id = Some("intro.sequence".into());
	rig.register(loaded);
	let hero = rig.entity("hero");
	rig.play(SequencePlayer::named("intro.sequence").bind("hero", hero));
	// A detached system has no load worker, so a sequence it doesn't hold can't load.
	let lost = rig.play(SequencePlayer::named("missing.sequence").bind("hero", hero));

	rig.step(1.0);
	assert!(close(*xs(&mut transforms, hero).last().unwrap(), 1.0));
	assert_eq!(
		stopped.to_vec(),
		[SequenceStopped {
			player: lost,
			reason: StopReason::Failed
		}]
	);
}

#[test]
fn an_entity_two_players_possess_stays_possessed_until_both_stop() {
	let mut rig = Rig::new();
	let mut sequenced = rig.world.factory::<Driven>().listener();
	let short = rig.register(held(SequenceBuilder::new(1.0).slot("hero")));
	let long = rig.register(held(SequenceBuilder::new(3.0).slot("hero")));
	let hero = rig.entity("hero");
	rig.play(SequencePlayer::new(short).bind("hero", hero));
	let second = rig.play(SequencePlayer::new(long).bind("hero", hero));
	rig.step(0.5);
	sequenced.to_vec();

	rig.step(1.0);
	let marks = sequenced.to_vec();
	assert_eq!(
		marks.last().map(|mark| mark.data().driver()),
		Some(Some(second)),
		"the longer player still drives it"
	);

	rig.step(2.0);
	assert_eq!(sequenced.to_vec().last().map(|mark| mark.data().driver()), Some(None));
}

#[cfg(feature = "headed")]
#[test]
fn a_player_that_leaves_the_window_unbound_cuts_the_systems_window() {
	use crate::rendering::SetWindowCamera;

	let mut rig = Rig::new();
	let mut cuts = rig.app.channel::<SetWindowCamera>().listener();
	let window = rig.entity("window");
	rig.system.set_window(window);
	let id = rig.register(shot_sequence());
	rig.play(SequencePlayer::new(id));

	rig.step(0.0);
	assert_eq!(
		cuts.to_vec().iter().map(SetWindowCamera::window).collect::<Vec<_>>(),
		[window]
	);
}

#[test]
fn a_task_awaits_a_played_sequence_until_it_stops() {
	use crate::gameplay::tasks::Runtime;

	let mut rig = Rig::new();
	let id = rig.register(held(clock_sequence()));
	let hero = rig.entity("hero");
	let mut runtime = Runtime::new(&rig.world, None::<StopReason>);
	let world = rig.world.clone();
	runtime.spawn(|tasks| async move {
		let (_, reason) = super::play(&world, SequencePlayer::new(id).bind("hero", hero)).await;
		tasks.with(|done| *done = Some(reason)).await;
	});

	runtime.poll();
	for _ in 0..3 {
		rig.step(1.0);
		runtime.poll();
		assert_eq!(*runtime.context(), None, "the task waits while the sequence plays");
	}
	rig.step(1.0);
	runtime.poll();
	assert_eq!(*runtime.context(), Some(StopReason::Finished));
}
