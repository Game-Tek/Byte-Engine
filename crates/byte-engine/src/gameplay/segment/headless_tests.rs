use resource_management::asset::handler::implementations::models::level::bake_level;

use super::*;
use crate::{core::factory::Creator as _, gameplay::Name};

#[test]
fn every_level_is_spawned_without_a_viewpoint_near_it() {
	let world = MessageScope::standalone("world");
	let (mut system, loads, completions) = SegmentSystem::with_load_queues(&world);
	let mut names = world.factory::<Name>().listener();
	let (spawner, mut alley) = (Spawner::with_engine_kinds(), Alley::with_parallelism(1));
	let bounds = [Point::new(-1.0, -1.0, -1.0), Point::new(1.0, 1.0, 1.0)];
	world.create(Segment::new("far.glb", "near.level", bounds, 10.0));

	system.step(&[], &spawner, &mut alley);
	let (segment, id) = loads.to_sync().try_recv().unwrap().expect("the level should be requested");
	let (level, payload, _) = bake_level(br#"{ entities: [{ components: { name: "house" } }] }"#).unwrap();
	let loaded = Loaded::level(id.clone(), level, payload);
	assert!(completions.to_sync().try_send((segment, id, Ok(loaded))).unwrap());
	system.step(&[], &spawner, &mut alley);
	assert_eq!(names.read().unwrap().data().as_str(), "house");
}
