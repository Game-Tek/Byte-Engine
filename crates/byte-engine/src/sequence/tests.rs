use resource_management::asset::handler::implementations::models::prefab::bake_prefab;
use serde_json::json;

use super::{
	LoadedSequence, SequenceBuilder, SequenceControl, SequenceHeld, SequenceId, SequenceMarker, SequenceMarkerId,
	SequencePlayer, SequenceStopped, SequenceSystem, StopReason, TrackKinds,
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

const LAMP: &str = r#"{ entities: [{ id: "lamp", components: { name: "lamp", transform: { position: [0, 3, 0] } } }] }"#;

struct Rig {
	world: MessageScope,
	#[cfg(feature = "headed")]
	app: MessageScope,
	system: SequenceSystem,
	spawner: Spawner,
	alley: Alley,
	graph: SceneGraph,
}

impl Rig {
	fn new() -> Self {
		let (world, app) = (MessageScope::standalone("world"), MessageScope::standalone("app"));
		let system = SequenceSystem::detached(&world, &app, TrackKinds::with_engine_kinds());
		let graph = SceneGraph::new(&world);
		Self {
			world,
			#[cfg(feature = "headed")]
			app,
			system,
			spawner: Spawner::with_engine_kinds(),
			alley: Alley::with_parallelism(2),
			graph,
		}
	}

	fn register(&mut self, seq: LoadedSequence) -> SequenceId { self.system.register(seq) }
	fn entity(&self, name: &'static str) -> Handle { self.world.create(Name::new(name)).handle() }
	fn play(&self, player: SequencePlayer) -> Handle { self.world.create(player).handle() }
	fn control(&self, player: Handle, control: SequenceControl) { self.world.set(control).on(player); }
	fn seek(&self, player: Handle, secs: f64) { self.control(player, SequenceControl::Seek(MediaTime::from_seconds_f64(secs))); }
	fn factory<T: Clone + Send + Sync + 'static>(&self) -> DefaultListener<CreateMessage<T>> { self.world.factory::<T>().listener() }
	fn channel<T: Clone + Send + Sync + 'static>(&self) -> DefaultListener<T> { self.world.channel::<T>().listener() }

	fn step(&mut self, seconds: f64) {
		let delta = MediaTime::from_seconds_f64(seconds);
		self.system.step(Time::new(delta, delta), &self.spawner, &mut self.alley);
		self.graph.cascade();
	}

	fn start(&mut self, seq: LoadedSequence, bindings: &[(&'static str, Handle)]) -> Handle {
		let id = self.register(seq);
		self.play(bindings.iter().fold(SequencePlayer::new(id), |p, &(slot, h)| p.bind(slot, h)))
	}

	fn start_hero(&mut self, builder: SequenceBuilder) -> (Handle, Handle) {
		let hero = self.entity("hero");
		let player = self.start(held(builder), &[("hero", hero)]);
		(hero, player)
	}

	fn start_shots(&mut self) -> (Handle, Handle) {
		let window = self.entity("window");
		let player = self.start(shot_sequence(), &[("window", window)]);
		(window, player)
	}
}

fn held(builder: SequenceBuilder) -> LoadedSequence { LoadedSequence::new(builder.build().unwrap()).unwrap() }
fn assert_close(a: f32, b: f32) { assert!((a - b).abs() < 1e-4, "expected {b}, got {a}"); }
fn xs(l: &mut DefaultListener<CreateMessage<Transform>>, h: Handle) -> Vec<f32> {
	l.to_vec().into_iter().filter(|u| u.handle() == h).map(|u| u.data().get_position().x()).collect()
}
fn last_x(l: &mut DefaultListener<CreateMessage<Transform>>, h: Handle) -> f32 { *xs(l, h).last().unwrap() }
fn marker_ids(l: &mut DefaultListener<SequenceMarker>) -> Vec<SequenceMarkerId> { l.to_vec().into_iter().map(|m| m.marker).collect() }
fn lamps(names: &mut DefaultListener<CreateMessage<Name>>) -> Vec<Handle> {
	names.to_vec().iter().filter(|n| n.data().as_str() == "lamp").map(CreateMessage::handle).collect()
}
fn deleted(deletions: &mut DefaultListener<DeleteMessage>, entity: Handle) -> bool {
	deletions.to_vec().iter().any(|d| *d.handle() == entity)
}

fn clock_sequence() -> SequenceBuilder {
	SequenceBuilder::new(4.0).slot("hero").track(
		"transform",
		Some("hero"),
		json!({ "position": { "linear": [[0, [0, 0, 0]], [4, [4, 0, 0]]] } }),
	)
}

fn shot_sequence() -> LoadedSequence {
	let (prefab, payload) = bake_prefab(LAMP.as_bytes()).unwrap();
	held(
		SequenceBuilder::new(6.0)
			.slot("window")
			.setup("lamp", json!({ "prefab": { "$resource": "props/lamp.prefab" } }))
			.camera("wide", json!({ "fov": 50 }))
			.camera("close", json!({ "fov": 30 }))
			.shot("establish", 0.0, "wide", &["lamp"])
			.shot("close_up", 2.0, "close", &["lamp"])
			.shot("away", 4.0, "wide", &[])
			.track("transform", Some("close"), json!({ "position": { "linear": [[0, [0, 0, 0]], [6, [6, 0, 0]]] } }))
			.track("transform", Some("lamp/lamp"), json!({ "position": { "linear": [[0, [0, 0, 0]], [6, [0, 6, 0]]] } })),
	)
	.with_prefab("props/lamp.prefab", Loaded::prefab("props/lamp.prefab", prefab, payload))
}

#[test]
fn a_player_advances_by_its_rate_and_holds_still_while_paused() {
	let mut rig = Rig::new();
	let mut transforms = rig.factory::<Transform>();
	let (hero, player) = rig.start_hero(clock_sequence());

	rig.step(0.5);
	let started = xs(&mut transforms, hero);
	assert_close(started[0], 0.0);
	assert_close(*started.last().unwrap(), 0.5);

	rig.control(player, SequenceControl::Rate(2.0));
	rig.step(0.5);
	assert_close(last_x(&mut transforms, hero), 1.5);

	rig.control(player, SequenceControl::Pause);
	rig.step(0.5);
	assert!(xs(&mut transforms, hero).is_empty());

	rig.control(player, SequenceControl::Resume);
	rig.step(0.25);
	assert_close(last_x(&mut transforms, hero), 2.0);

	rig.control(player, SequenceControl::Rate(-1.0));
	rig.step(0.5);
	assert_close(last_x(&mut transforms, hero), 1.5);
}

#[test]
fn a_player_created_paused_waits_at_time_zero_for_resume() {
	let mut rig = Rig::new();
	let mut transforms = rig.factory::<Transform>();
	let (id, hero) = (rig.register(held(clock_sequence())), rig.entity("hero"));
	let player = rig.play(SequencePlayer::new(id).bind("hero", hero).paused());

	rig.step(1.0);
	rig.step(1.0);
	assert_eq!(xs(&mut transforms, hero), [0.0]);
	rig.control(player, SequenceControl::Resume);
	rig.step(1.0);
	assert_close(last_x(&mut transforms, hero), 1.0);
}

#[test]
fn a_hold_stops_the_clock_until_released_and_is_posted_once() {
	let mut rig = Rig::new();
	let (mut transforms, mut holds) = (rig.factory::<Transform>(), rig.channel::<SequenceHeld>());
	let (hero, player) = rig.start_hero(clock_sequence().hold("choice", 1.0));

	for _ in 0..3 { rig.step(0.75); }
	assert_close(last_x(&mut transforms, hero), 1.0);
	let posted = holds.to_vec();
	assert_eq!((posted.len(), posted[0].player, &*posted[0].hold), (1, player, "choice"));

	rig.control(player, SequenceControl::Release("choice".into()));
	rig.step(0.5);
	assert_close(last_x(&mut transforms, hero), 1.5);
	assert!(holds.to_vec().is_empty());
}

#[test]
fn markers_fire_once_when_crossed_and_not_when_a_seek_jumps_over_them() {
	let mut rig = Rig::new();
	let mut markers = rig.channel::<SequenceMarker>();
	let (_, player) = rig.start_hero(clock_sequence().marker("a", 0.5, false).marker("b", 3.0, false));

	rig.step(0.25);
	assert!(markers.to_vec().is_empty());
	rig.step(0.25);
	assert_eq!(marker_ids(&mut markers), [SequenceMarkerId::named("a")]);
	rig.step(0.25);
	assert!(markers.to_vec().is_empty());

	rig.seek(player, 3.5);
	rig.step(0.0);
	assert!(markers.to_vec().is_empty());

	rig.control(player, SequenceControl::Rate(-1.0));
	rig.step(1.0);
	assert_eq!(marker_ids(&mut markers), [SequenceMarkerId::named("b")]);
}

#[test]
fn a_seek_places_what_it_moves_instead_of_blending() {
	let mut rig = Rig::new();
	let (mut transforms, mut placements) = (rig.factory::<Transform>(), rig.channel::<PlaceTransformation>());
	let (hero, player) = rig.start_hero(clock_sequence());
	rig.step(0.0);
	placements.to_vec();

	rig.step(0.5);
	assert!(placements.to_vec().is_empty());
	rig.seek(player, 3.0);
	rig.step(0.0);
	assert_close(last_x(&mut transforms, hero), 3.0);
	assert_eq!(placements.to_vec().iter().map(PlaceTransformation::handle).collect::<Vec<_>>(), [hero]);
}

#[test]
fn skip_fires_only_the_required_markers_ahead_and_stops_as_skipped_at_the_end() {
	let mut rig = Rig::new();
	let (mut transforms, mut markers, mut stopped) = (rig.factory::<Transform>(), rig.channel::<SequenceMarker>(), rig.channel::<SequenceStopped>());
	let (hero, player) = rig.start_hero(
		clock_sequence().marker("passed", 0.5, true).marker("optional", 2.0, false).marker("door.open", 3.0, true).hold("choice", 2.5),
	);
	rig.step(1.0);
	markers.to_vec();

	rig.control(player, SequenceControl::Skip);
	rig.step(1.0);
	assert_eq!(marker_ids(&mut markers), [SequenceMarkerId::named("door.open")]);
	assert_close(last_x(&mut transforms, hero), 4.0);
	assert_eq!(stopped.to_vec(), [SequenceStopped { player, reason: StopReason::Skipped }]);
	rig.step(1.0);
	assert!(xs(&mut transforms, hero).is_empty());
}

#[test]
fn a_player_possesses_its_bound_entities_until_it_finishes() {
	let mut rig = Rig::new();
	let (mut driven, mut stopped) = (rig.factory::<Driven>(), rig.channel::<SequenceStopped>());
	let (hero, player) = rig.start_hero(clock_sequence());

	rig.step(1.0);
	let marks = driven.to_vec();
	assert_eq!((marks.len(), marks[0].handle(), marks[0].data().driver()), (1, hero, Some(player)));

	rig.step(3.0);
	assert_eq!(stopped.to_vec(), [SequenceStopped { player, reason: StopReason::Finished }]);
	let marks = driven.to_vec();
	assert_eq!((marks[0].handle(), marks[0].data().driver()), (hero, None));
}

#[test]
fn a_player_with_an_unbound_slot_fails_without_driving_anything() {
	let mut rig = Rig::new();
	let (mut stopped, mut driven) = (rig.channel::<SequenceStopped>(), rig.factory::<Driven>());
	let (_, player) = rig.start_hero(clock_sequence().slot("door"));

	rig.step(1.0);
	assert_eq!(stopped.to_vec(), [SequenceStopped { player, reason: StopReason::Failed }]);
	assert!(driven.to_vec().is_empty());
}

#[test]
fn deleting_a_player_stops_it_and_deletes_the_cameras_it_spawned() {
	let mut rig = Rig::new();
	let (mut cameras, mut deletions, mut stopped) = (rig.factory::<Transform>(), rig.channel::<DeleteMessage>(), rig.channel::<SequenceStopped>());
	let player = rig.start(held(SequenceBuilder::new(4.0).camera("wide", json!({ "fov": 50 }))), &[]);
	rig.step(1.0);
	let camera = cameras.to_vec()[0].handle();

	rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(player));
	rig.step(1.0);
	assert_eq!(stopped.to_vec(), [SequenceStopped { player, reason: StopReason::Stopped }]);
	assert!(deleted(&mut deletions, camera));
}

#[cfg(feature = "headed")]
#[test]
fn each_shot_cuts_the_window_to_its_camera_and_places_the_camera_it_cuts_to() {
	use super::SequenceShot;
	use crate::rendering::{Camera, SetWindowCamera};

	let mut rig = Rig::new();
	let mut cuts = rig.app.channel::<SetWindowCamera>().listener();
	let (mut cameras, mut shots, mut placements) = (rig.factory::<Camera>(), rig.channel::<SequenceShot>(), rig.channel::<PlaceTransformation>());
	let (window, _) = rig.start_shots();

	rig.step(0.0);
	let spawned = cameras.to_vec();
	let with_fov = |fov| spawned.iter().find(|c| c.data().vertical_fov() == math::Degrees::new(fov)).unwrap().handle();
	let (wide, close) = (with_fov(50.0), with_fov(30.0));
	assert_eq!(cuts.to_vec().iter().map(|c| (c.window(), c.camera())).collect::<Vec<_>>(), [(window, wide)]);
	assert_eq!(&*shots.to_vec()[0].name, "establish");
	placements.to_vec();

	rig.step(1.0);
	assert!(cuts.to_vec().is_empty() && placements.to_vec().is_empty());

	rig.step(1.5);
	assert_eq!(cuts.to_vec().iter().map(SetWindowCamera::camera).collect::<Vec<_>>(), [close]);
	assert_eq!(&*shots.to_vec()[0].name, "close_up");
	assert!(placements.to_vec().iter().any(|p| p.handle() == close));
}

#[test]
fn a_setup_shared_by_consecutive_shots_stays_and_leaves_when_no_shot_uses_it() {
	let mut rig = Rig::new();
	let (mut names, mut deletions) = (rig.factory::<Name>(), rig.channel::<DeleteMessage>());
	rig.start_shots();
	names.to_vec();

	rig.step(0.0);
	let lamp = lamps(&mut names);
	assert_eq!(lamp.len(), 1);
	rig.step(3.0);
	assert!(lamps(&mut names).is_empty() && deletions.to_vec().is_empty());
	rig.step(2.0);
	assert!(deleted(&mut deletions, lamp[0]));
}

#[test]
fn seeking_into_a_shot_activates_exactly_its_setups() {
	let mut rig = Rig::new();
	let (mut names, mut deletions) = (rig.factory::<Name>(), rig.channel::<DeleteMessage>());
	let (_, player) = rig.start_shots();
	rig.step(0.0);
	let lamp = lamps(&mut names);

	rig.seek(player, 5.0);
	rig.step(0.0);
	assert!(deleted(&mut deletions, lamp[0]));
	rig.seek(player, 3.0);
	rig.step(0.0);
	assert_eq!(lamps(&mut names).len(), 1);
}

#[test]
fn a_track_animates_an_entity_of_a_setup_while_the_setup_is_active() {
	let mut rig = Rig::new();
	let (mut names, mut transforms) = (rig.factory::<Name>(), rig.factory::<Transform>());
	rig.start_shots();
	names.to_vec();

	rig.step(1.0);
	let lamp = lamps(&mut names)[0];
	let y = transforms.to_vec().into_iter().filter(|u| u.handle() == lamp).map(|u| u.data().get_position().y()).last().unwrap();
	assert_close(y, 1.0);
}

#[cfg(feature = "headed")]
#[test]
fn a_camera_track_replaces_only_the_fields_it_animates() {
	use crate::rendering::Camera;

	let mut rig = Rig::new();
	let mut cameras = rig.factory::<Camera>();
	let lens = rig.world.create(Camera::new().with_focus_distance(7.0)).handle();
	rig.start(held(SequenceBuilder::new(2.0).slot("lens").track("camera", Some("lens"), json!({ "fov": { "linear": [[0, 40], [2, 20]] } }))), &[("lens", lens)]);
	cameras.to_vec();

	rig.step(1.0);
	assert_eq!(cameras.to_vec().pop().unwrap().into_data(), Camera::new().with_focus_distance(7.0).with_fov(math::Degrees::new(30.0)));
}

#[cfg(feature = "headed")]
#[test]
fn a_light_track_fades_intensity_in_its_unit_and_keeps_the_rest_of_the_light() {
	use crate::rendering::{LightColor, PhotometricIntensity, PointLight};

	let light = |lm| PointLight::new(LightColor::Kelvin(3200.0), PhotometricIntensity::luminous_flux(lm)).unwrap().with_shadow_far(12.0);
	let mut rig = Rig::new();
	let mut lights = rig.factory::<PointLight>();
	let key = rig.world.create(light(800.0)).handle();
	rig.start(held(SequenceBuilder::new(2.0).slot("key").track("point_light", Some("key"), json!({ "intensity": { "linear": [[0, 800], [2, 0]] } }))), &[("key", key)]);
	lights.to_vec();

	rig.step(1.0);
	assert_eq!(lights.to_vec().pop().unwrap().into_data(), light(400.0));
}

#[cfg(feature = "headed")]
#[test]
fn a_setup_override_applies_once_when_the_setup_activates() {
	use crate::rendering::Camera;

	let mut rig = Rig::new();
	let mut cameras = rig.factory::<Camera>();
	let (lens, window) = (rig.world.create(Camera::new()).handle(), rig.entity("window"));
	rig.start(
		held(
			SequenceBuilder::new(4.0)
				.slot("window")
				.slot("lens")
				.setup("dim", json!({ "overrides": [{ "kind": "camera", "slot": "lens", "exposure": -2 }], "slots": ["lens"] }))
				.camera("wide", json!({}))
				.shot("dark", 0.0, "wide", &["dim"]),
		),
		&[("window", window), ("lens", lens)],
	);
	cameras.to_vec();

	rig.step(1.0);
	rig.step(1.0);
	let lenses: Vec<_> = cameras.to_vec().into_iter().filter(|c| c.handle() == lens).map(CreateMessage::into_data).collect();
	assert_eq!(lenses, [Camera::new().with_exposure(-2.0)]);
}

#[test]
fn a_player_naming_a_registered_resource_plays_it_and_one_naming_nothing_loadable_fails() {
	let mut rig = Rig::new();
	let (mut transforms, mut stopped) = (rig.factory::<Transform>(), rig.channel::<SequenceStopped>());
	let mut loaded = held(clock_sequence());
	loaded.id = Some("intro.sequence".into());
	rig.register(loaded);
	let hero = rig.entity("hero");
	rig.play(SequencePlayer::named("intro.sequence").bind("hero", hero));
	let lost = rig.play(SequencePlayer::named("missing.sequence").bind("hero", hero));

	rig.step(1.0);
	assert_close(last_x(&mut transforms, hero), 1.0);
	assert_eq!(stopped.to_vec(), [SequenceStopped { player: lost, reason: StopReason::Failed }]);
}

#[test]
fn an_entity_two_players_possess_stays_possessed_until_both_stop() {
	let mut rig = Rig::new();
	let mut driven = rig.factory::<Driven>();
	let hero = rig.entity("hero");
	rig.start(held(SequenceBuilder::new(1.0).slot("hero")), &[("hero", hero)]);
	let second = rig.start(held(SequenceBuilder::new(3.0).slot("hero")), &[("hero", hero)]);
	rig.step(0.5);
	driven.to_vec();

	rig.step(1.0);
	assert_eq!(driven.to_vec().last().map(|m| m.data().driver()), Some(Some(second)));
	rig.step(2.0);
	assert_eq!(driven.to_vec().last().map(|m| m.data().driver()), Some(None));
}

#[cfg(feature = "headed")]
#[test]
fn a_player_that_leaves_the_window_unbound_cuts_the_systems_window() {
	use crate::rendering::SetWindowCamera;

	let mut rig = Rig::new();
	let mut cuts = rig.app.channel::<SetWindowCamera>().listener();
	let window = rig.entity("window");
	rig.system.set_window(window);
	rig.start(shot_sequence(), &[]);

	rig.step(0.0);
	assert_eq!(cuts.to_vec().iter().map(SetWindowCamera::window).collect::<Vec<_>>(), [window]);
}

#[test]
fn a_task_awaits_a_played_sequence_until_it_stops() {
	use crate::gameplay::tasks::Runtime;

	let mut rig = Rig::new();
	let (id, hero) = (rig.register(held(clock_sequence())), rig.entity("hero"));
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
		assert_eq!(*runtime.context(), None);
	}
	rig.step(1.0);
	runtime.poll();
	assert_eq!(*runtime.context(), Some(StopReason::Finished));
}
