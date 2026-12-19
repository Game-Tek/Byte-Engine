use resource_management::{
	asset::handler::implementations::models::level::bake_level, resource::storage_backend::MemoryStorageBackend,
};
use utils::r#async::join_all;

use super::*;
use crate::gameplay::{Name, SceneGraph};

/// The `Rig` struct is a world with a segment system, and stands in for the load worker and the renderer.
struct Rig {
	world: MessageScope,
	system: SegmentSystem,
	scenes: SceneGraph,
	spawner: Spawner,
	alley: Alley,
	loads: kanal::Receiver<LoadRequest>,
	completions: kanal::Sender<LoadCompletion>,
	meshes: DefaultListener<CreateMessage<RenderableMesh>>,
	names: DefaultListener<CreateMessage<Name>>,
	queries: DefaultListener<CreateMessage<DrawReadyQuery>>,
	deletions: DefaultListener<DeleteMessage>,
	/// The entities that exist, by what they draw or are called.
	present: Vec<(Handle, String)>,
	/// The queries nothing answered yet.
	asked: Vec<(Handle, DrawReadyQuery)>,
}

impl Rig {
	fn new() -> Self {
		let world = MessageScope::standalone("world");
		let (system, loads, completions) = SegmentSystem::with_load_queues(&world);
		Self {
			scenes: SceneGraph::new(&world),
			spawner: Spawner::with_engine_kinds(),
			alley: Alley::with_parallelism(1),
			loads: loads.to_sync(),
			completions: completions.to_sync(),
			meshes: world.factory().listener(),
			names: world.factory().listener(),
			queries: world.factory().listener(),
			deletions: world.channel::<DeleteMessage>().listener(),
			present: Vec::new(),
			asked: Vec::new(),
			system,
			world,
		}
	}

	/// Places a segment whose bounds run from -1 to 1 on each axis at `x`, wanted within 10 meters.
	fn segment_at(&self, x: f32) -> Handle {
		let bounds = [Point::new(-1.0, -1.0, -1.0), Point::new(1.0, 1.0, 1.0)];
		self.world
			.create(Segment::new("far.glb", "near.level", bounds, 10.0))
			.with(Transform::from_position(Point::new(x, 0.0, 0.0)))
			.handle()
	}

	/// Steps the system with a viewpoint at `x` and returns what exists then, sorted.
	fn step(&mut self, x: f32) -> Vec<&str> {
		self.system.step(&[Point::new(x, 0.0, 0.0)], &self.spawner, &mut self.alley);
		self.scenes.cascade();
		while let Some(created) = self.meshes.read() {
			let named = ["far.glb", "block.glb"]
				.into_iter()
				.find(|name| RenderableMesh::resource(*name).source().key() == created.data().source().key());
			self.present
				.push((created.handle(), named.unwrap_or("another mesh").to_string()));
		}
		while let Some(created) = self.names.read() {
			self.present.push((created.handle(), created.data().as_str().to_string()));
		}
		while let Some(created) = self.queries.read() {
			self.asked.push((created.handle(), *created.data()));
		}
		while let Some(deletion) = self.deletions.read() {
			self.present.retain(|(handle, _)| handle != deletion.handle());
		}
		self.present()
	}

	fn present(&self) -> Vec<&str> {
		let mut present = self.present.iter().map(|(_, name)| name.as_str()).collect::<Vec<_>>();
		present.sort();
		present
	}

	/// Answers the one load request, as the worker does, with a level baked from `source`.
	fn load(&self, source: Result<&str, &str>) {
		let (segment, id) = self.loads.try_recv().unwrap().expect("a level should be requested");
		let loaded = source.map_err(str::to_string).map(|source| {
			let (level, payload, _) = bake_level(source.as_bytes()).unwrap();
			Loaded::level(id.clone(), level, payload)
		});
		assert!(self.completions.try_send((segment, id, loaded)).unwrap());
	}

	/// Answers every query, as the renderer does once the entities draw, and returns the queries.
	fn draw(&mut self) -> Vec<DrawReadyQuery> {
		let asked = std::mem::take(&mut self.asked);
		for (handle, _) in &asked {
			self.world.create(DrawReady::new(*handle));
		}
		asked.into_iter().map(|(_, query)| query).collect()
	}

	fn requested(&self) -> bool {
		!self.loads.is_empty()
	}
}

const TOWN: Result<&str, &str> = Ok(r#"{ entities: [{ components: { name: "house" } }, { components: { name: "well" } }] }"#);

#[test]
fn the_proxy_and_the_level_replace_each_other_without_a_gap() {
	let mut rig = Rig::new();
	rig.segment_at(100.0);

	// 12 meters from the nearest face of the bounds, then 8.
	assert_eq!(rig.step(87.0), ["far.glb"]);
	assert!(!rig.requested());
	assert_eq!(rig.step(91.0), ["far.glb"]);
	rig.load(TOWN);
	assert_eq!(
		rig.step(91.0),
		["far.glb", "house", "well"],
		"both draw until the level is ready"
	);
	assert_eq!(rig.step(91.0), ["far.glb", "house", "well"]);
	rig.draw();
	assert_eq!(rig.step(91.0), ["house", "well"]);

	// 12 meters is past the distance that brought the level but within 1.25 times it, so it stays.
	assert_eq!(rig.step(87.0), ["house", "well"]);
	// 13 meters is past both.
	assert_eq!(
		rig.step(86.0),
		["far.glb", "house", "well"],
		"both draw until the proxy is ready"
	);
	rig.draw();
	assert_eq!(rig.step(86.0), ["far.glb"]);

	// Coming back loads it again.
	rig.step(91.0);
	rig.load(TOWN);
	assert_eq!(rig.step(91.0), ["far.glb", "house", "well"]);
}

#[test]
fn a_level_wanted_again_before_its_proxy_draws_stays() {
	let mut rig = Rig::new();
	rig.segment_at(0.0);
	rig.step(0.0);
	rig.load(TOWN);
	rig.step(0.0);
	rig.draw();
	rig.step(0.0);

	assert_eq!(rig.step(50.0), ["far.glb", "house", "well"]);
	assert_eq!(rig.step(0.0), ["house", "well"]);
	// The answer about the proxy that's gone changes nothing.
	rig.draw();
	assert_eq!(rig.step(0.0), ["house", "well"]);
	assert!(!rig.requested());
}

#[test]
fn a_level_no_longer_wanted_before_it_arrives_never_replaces_the_proxy() {
	let mut rig = Rig::new();
	rig.segment_at(0.0);
	rig.step(0.0);
	// It leaves while the level loads, so nothing spawns.
	rig.step(50.0);
	rig.load(TOWN);
	assert_eq!(rig.step(50.0), ["far.glb"]);

	// It leaves between the spawn and the first frame that draws the level.
	rig.step(0.0);
	rig.load(TOWN);
	rig.step(0.0);
	assert_eq!(rig.step(50.0), ["far.glb"]);
	rig.draw();
	assert_eq!(rig.step(50.0), ["far.glb"]);
}

#[test]
fn the_proxy_stays_until_the_proxies_of_the_levels_own_segments_draw() {
	let mut rig = Rig::new();
	rig.segment_at(0.0);
	rig.step(0.0);
	rig.load(Ok(r#"{ entities: [
		{ components: { name: "road" } },
		{ components: { transform: { position: [100, 0, 0] }, segment: {
			proxy: { "$resource": "block.glb" }, level: { "$resource": "block.level" },
			bounds: [[-1, -1, -1], [1, 1, 1]], distance: 10,
		} } },
	] }"#));
	assert_eq!(rig.step(0.0), ["block.glb", "far.glb", "road"]);
	let block_entity = rig.present.iter().find(|(_, name)| name == "block.glb").unwrap().0;
	let queries = rig.draw();
	let [query] = queries.as_slice() else {
		panic!("one query should cover the level and its segments' proxies: {queries:?}");
	};
	assert!((query.first().id()..query.first().id() + query.count()).contains(&block_entity.id()));
	assert_eq!(rig.step(0.0), ["block.glb", "road"]);

	// The inner segment refines on its own, and leaving the outer one deletes both.
	assert!(!rig.requested());
	rig.step(50.0);
	rig.draw();
	assert_eq!(rig.step(50.0), ["far.glb"]);
}

#[test]
fn a_failed_level_keeps_the_proxy_and_is_tried_again_once_it_was_unwanted() {
	let mut rig = Rig::new();
	rig.segment_at(0.0);
	rig.step(0.0);
	rig.load(Err("It isn't baked."));
	assert_eq!(rig.step(0.0), ["far.glb"]);
	rig.step(0.0);
	assert!(!rig.requested());
	rig.step(50.0);
	rig.step(0.0);
	rig.load(Ok(r#"{ entities: [{ components: { unknown: 1 } }] }"#));
	assert_eq!(rig.step(0.0), ["far.glb"]);
	rig.step(50.0);
	rig.step(0.0);
	rig.load(TOWN);
	assert_eq!(rig.step(0.0), ["far.glb", "house", "well"]);
}

#[test]
fn deleting_a_segment_deletes_its_proxy_and_its_level() {
	let mut rig = Rig::new();
	let delete = |rig: &Rig, segment| rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(segment));
	let segment = rig.segment_at(0.0);
	rig.step(0.0);
	rig.load(TOWN);
	assert_eq!(rig.step(0.0).len(), 3);
	delete(&rig, segment);
	assert!(rig.step(0.0).is_empty());

	// One deleted while its level loads spawns nothing.
	let segment = rig.segment_at(0.0);
	rig.step(0.0);
	delete(&rig, segment);
	rig.step(0.0);
	rig.load(TOWN);
	assert!(rig.step(0.0).is_empty());

	// One created and deleted between two steps never draws.
	let segment = rig.segment_at(0.0);
	delete(&rig, segment);
	rig.scenes.cascade();
	assert!(rig.step(0.0).is_empty());
}

#[test]
fn a_step_spawns_at_most_one_level() {
	let mut rig = Rig::new();
	let near = r#"{ entities: [{ components: { name: "hut" } }] }"#;
	rig.segment_at(0.0);
	rig.segment_at(1.0);
	rig.step(0.0);
	rig.load(Ok(near));
	rig.load(Ok(near));
	let huts = |present: Vec<&str>| present.iter().filter(|name| **name == "hut").count();
	assert_eq!(huts(rig.step(0.0)), 1);
	assert_eq!(huts(rig.step(0.0)), 2);
}

#[test]
fn the_distance_is_to_the_placed_bounds_from_the_nearest_viewpoint() {
	let bounds = [Point::new(0.0, -1.0, -1.0), Point::new(4.0, 1.0, 1.0)];
	// The box runs 8 meters along -Z from (10, 0, 0) once scaled and turned a quarter about Y.
	let transform = Transform::new(
		Point::new(10.0, 0.0, 0.0),
		math::Scale::new(2.0, 1.0, 1.0),
		Orientation::try_from_axis_angle(
			math::UnitVector::<math::WorldSpace>::y_axis(),
			math::Radians::new(std::f32::consts::FRAC_PI_2),
		)
		.unwrap(),
	);
	let volume = Volume::new(&bounds, &transform);
	let close = |point: Point, expected: f32| {
		let distance = volume.distance(point);
		assert!((distance - expected).abs() < 1e-4, "{distance} should be {expected}");
	};
	close(Point::new(10.0, 0.0, -4.0), 0.0);
	close(Point::new(10.0, 0.0, -11.0), 3.0);
	close(Point::new(10.0, 0.0, 5.0), 5.0);
	close(Point::new(14.0, 5.0, -4.0), 5.0);

	let mut rig = Rig::new();
	rig.segment_at(0.0);
	let viewpoints = [Point::new(500.0, 0.0, 0.0), Point::new(5.0, 0.0, 0.0)];
	rig.system.step(&viewpoints[..1], &rig.spawner, &mut rig.alley);
	assert!(!rig.requested());
	rig.system.step(&viewpoints, &rig.spawner, &mut rig.alley);
	assert!(rig.requested());
	rig.load(TOWN);
}

#[test]
fn the_worker_answers_each_request_once_however_long_it_waits_for_one() {
	let world = MessageScope::standalone("world");
	let resources = EntityHandle::from(ResourceManager::new(MemoryStorageBackend::new()));
	let (system, worker) = SegmentSystem::new(&world, resources);
	let (loads, completions) = (system.loads.clone_async(), system.completions.clone_async());
	let requests = async {
		for id in 1..4u32 {
			// The worker is waiting by now, since it answered everything before.
			let level = format!("missing-{id}.level");
			loads.send((Handle::new(), level.clone())).await.unwrap();
			let (_, answered, loaded) = completions.recv().await.unwrap();
			assert_eq!(answered, level);
			assert!(loaded.is_err());
			assert!(completions.is_empty());
		}
		// Without a sender left, the worker ends.
		drop((system, loads));
	};
	let both: [std::pin::Pin<Box<dyn Future<Output = ()>>>; 2] = [Box::pin(worker.run()), Box::pin(requests)];
	crate::application::graphics::defaults::build_single_threaded_async_runtime().block_on(join_all(both));
	assert!(completions.is_empty());
}
