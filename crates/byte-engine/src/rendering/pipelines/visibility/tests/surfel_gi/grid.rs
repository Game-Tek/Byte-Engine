//! Tests of the surfel grid, economy, ray scheduling, and hit sorting.

use super::*;

#[test]
pub(super) fn surfel_grid_keeps_the_nearest_cells_of_a_surfel_that_reaches_more_than_32() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut surfels = Vec::new();
	for slot in 0..CAPACITY {
		let sign = |axis: u32| if (slot / 16) >> axis & 1 == 1 { -1.0 } else { 1.0 };
		let step = |index: u32| 2.6 + 0.05 * index as f32;
		let pos = [sign(0) * step(slot % 4), sign(1) * step(slot % 16 / 4), sign(2) * 2.8];
		let tilted = [sign(0) * 0.1, sign(1) * 0.05, sign(2)];
		let norm = tilted.map(|c| c / length(tilted));
		set.place(slot, pos, norm);
		surfels.push((slot, pos, norm));
	}
	assert!(surfels.iter().any(|(_, p, _)| distance(*p, [-2.7, -2.7, -2.8]) < 0.0001));

	passes.run_grid(&mut set);

	let mut listings = vec![0u32; CAPACITY as usize];
	for cell in 0..CELL_COUNT {
		for slot in set.listed(cell) {
			listings[slot as usize] += 1;
		}
	}
	assert!(listings.iter().all(|&c| c > 0 && c <= LISTING_LIMIT), "{listings:?}");
	assert_eq!(set.pool_count("cell_entries"), listings.iter().sum::<u32>());
	for (slot, pos, norm) in surfels {
		for pt in disc_points(pos, norm, 0.3 * surfel_radius(pos)) {
			assert!(set.listed(cell_of(pt)).contains(&slot), "slot {slot} missing at {pt:?}");
		}
	}
}

#[test]
pub(super) fn surfel_grid_lists_the_surfels_near_each_cells_center_first() {
	let passes = SurfelPasses::new();
	let cell = cell_of([0.5, 0.1, 0.5]);
	let position = |slot: u32| [0.5 + 0.004 * slot as f32, 0.1, 0.5];
	for count in [8, 70] {
		let mut set = SurfelSet::new(&passes);
		for slot in 0..count {
			set.place(slot, position(slot), UP);
		}
		passes.run_grid(&mut set);

		let listed = set.listed(cell);
		assert!(listed.len() >= count.min(32) as usize, "{listed:?}");
		let near = |slot: u32| distance(position(slot), [0.5, 0.1, 0.5]) < 0.5 * LOOKUP_SCALE * NEAR_RADIUS;
		let first_far = listed.iter().position(|&s| !near(s)).unwrap_or(listed.len());
		assert!(first_far > 0 && listed[first_far..].iter().all(|&s| !near(s)), "{listed:?}");
	}
}

#[test]
pub(super) fn surfel_grid_flags_each_surfel_in_its_own_cell_only() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let position = |slot: u32| [0.51 + 0.05 * slot as f32, 0.1, 0.5];
	for slot in 0..8 {
		set.place(slot, position(slot), UP);
	}
	passes.run_grid(&mut set);

	let mut own_cells = vec![Vec::new(); 8];
	let mut listings = [0u32; 8];
	for cell in 0..CELL_COUNT {
		for slot in set.listed(cell) {
			listings[slot as usize] += 1;
		}
		for slot in set.listed_as_own(cell) {
			own_cells[slot as usize].push(cell);
		}
	}
	for slot in 0..8 {
		assert!(listings[slot as usize] > 1, "slot {slot}");
		assert_eq!(own_cells[slot as usize], [cell_of(position(slot))], "slot {slot}");
	}
}

#[test]
pub(super) fn surfel_economy_kills_crowded_untouched_surfels_into_the_free_stack() {
	const CROWD: u32 = 100;
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let life = TTL - 40;
	let (voted, lone, killed) = (CROWD, CROWD + 1, CROWD + 2);
	for slot in 0..=voted {
		set.place(slot, [0.5, 0.05, 0.5], UP);
		set.set_state(slot, "life", life);
	}
	set.place(lone, [-1.5, 0.05, -1.5], UP);
	set.set_state(lone, "life", life);
	set.place(killed, [1.5, 0.05, -1.5], UP);
	set.set_state(killed, "touched", KILL);

	passes.run_grid(&mut set);
	assert_eq!((set.state(killed, "life"), set.pool_count("last_alive")), (0, CROWD + 2));
	assert_eq!(set.free_slots(), [killed]);

	set.set_state(voted, "touched", 100);
	passes.run_grid(&mut set);
	assert!((0..CROWD).all(|s| set.state(s, "life") == 0));
	assert_ne!(set.state(voted, "life"), 0);
	assert_eq!(set.state(lone, "life"), life + 2);
	let mut free = set.free_slots();
	free.sort_unstable();
	let mut dead: Vec<u32> = (0..CROWD).chain([killed]).collect();
	dead.sort_unstable();
	assert_eq!(free, dead);
	assert_eq!((set.pool_count("last_recycled"), set.pool_count("last_alive")), (CROWD, 2));
}

#[test]
pub(super) fn surfel_scan_grants_rays_round_robin_within_the_budget() {
	const BUDGET: u32 = 40;
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	set.parameters.write("ray_budget", Value::U32(BUDGET)).expect("budget");
	for slot in 0..3 {
		set.place(slot, [0.5 + slot as f32, 0.05, 0.5], UP);
	}
	let rays = |slot: u32, r: std::ops::Range<u32>| r.map(move |s| (slot, s));

	passes.run_grid(&mut set);
	assert_eq!(set.pool_count("priority_wanted"), 3 * YOUNG_RAYS);
	assert_eq!(set.pool_count("priority_rays") + set.pool_count("regular_rays"), BUDGET);
	assert_eq!(set.granted_rays(), rays(0, 0..32).chain(rays(1, 0..8)).collect::<Vec<_>>());
	passes.run_grid(&mut set);
	assert_eq!(set.granted_rays(), rays(1, 8..32).chain(rays(2, 0..16)).collect::<Vec<_>>());
	passes.run_grid(&mut set);
	assert_eq!(set.granted_rays(), rays(2, 16..32).chain(rays(0, 0..24)).collect::<Vec<_>>());
}

#[test]
pub(super) fn surfel_scan_grants_young_and_changing_surfels_first_and_keeps_settled_turns() {
	const BUDGET: u32 = 40;
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	set.parameters.write("ray_budget", Value::U32(BUDGET)).expect("budget");
	for slot in 0..7 {
		set.place(slot, [0.5 + slot as f32, 0.05, 0.5], UP);
		if slot >= 2 {
			set.settle(slot);
		}
	}
	set.set_estimate(2, "inconsistency", Value::F32(0.5));
	set.set_estimate(1, "rays", Value::F32(MATURE_RAYS));
	let rays = |slot: u32, r: std::ops::Range<u32>| r.map(move |s| (slot, s));

	passes.run_grid(&mut set);
	assert_eq!(
		(
			set.pool_count("priority_wanted"),
			set.pool_count("regular_wanted"),
			set.pool_count("priority_rays"),
			set.pool_count("regular_rays"),
		),
		(2 * YOUNG_RAYS + 16, 4 * SETTLED_RAYS, 30, 10)
	);
	assert_eq!(
		set.granted_rays(),
		rays(0, 0..30)
			.chain(rays(3, 0..4))
			.chain(rays(4, 0..4))
			.chain(rays(5, 0..2))
			.collect::<Vec<_>>()
	);
	passes.run_grid(&mut set);
	assert_eq!(
		set.granted_rays(),
		rays(0, 30..32)
			.chain(rays(1, 0..28))
			.chain(rays(5, 2..4))
			.chain(rays(6, 0..4))
			.chain(rays(3, 0..4))
			.collect::<Vec<_>>()
	);
}

#[test]
pub(super) fn surfel_scan_grants_hit_spawned_surfels_regular_rays() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	set.place(0, [0.5, 0.05, 0.5], UP);
	set.set_state(0, "bounce", 1);
	passes.run_grid(&mut set);
	assert_eq!(
		(set.pool_count("priority_wanted"), set.pool_count("regular_wanted")),
		(0, SETTLED_RAYS)
	);
}

#[test]
pub(super) fn ray_hit_sort_orders_hits_by_material() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let hits = [Some(3), Some(1), Some(3), None, Some(0), Some(1), Some(1023)];
	let mut counts = vec![0; 1024];
	for (ray, hit) in hits.iter().enumerate() {
		let key = hit.map_or(NO_SURFEL, |mat: u32| {
			let rank = counts[mat as usize];
			counts[mat as usize] += 1;
			(mat << HIT_RANK_BITS) | rank
		});
		set.hit_keys.write(ray, Value::U32(key)).expect("hit key");
	}
	for (mat, count) in counts.iter().enumerate() {
		set.hit_sort
			.write(Place::from("counts").at(mat), Value::U32(*count))
			.expect("count");
	}
	set.hit_sort.write("rays", Value::U32(hits.len() as u32)).expect("rays");

	dispatch(&passes.sort_scan, &mut set, WORKGROUP_SIZE);
	dispatch(&passes.sort_scatter, &mut set, hits.len() as u32);

	assert_eq!(set.hit_sort.read("hit_count").expect("hit_count"), Value::U32(6));
	let sorted: Vec<u32> = (0..6).map(|i| read_u32(&set.sorted_hits, i)).collect();
	assert_eq!(sorted, [4, 1, 5, 0, 2, 6]);
	assert!((0..1024).all(|m| set.hit_sort.read(Place::from("counts").at(m)).expect("c") == Value::U32(0)));
}

pub(super) const SETTLED_RESULTS: [([f32; 3], f32); 4] = [
	([2.0, 4.0, 6.0], 1.5),
	([0.0, 0.0, 0.0], -1.0),
	([2.0, 0.0, 2.0], 0.5),
	([0.0, 0.0, 0.0], -1.0),
];
pub(super) const SETTLED_POINTS: [[f32; 2]; 4] = [[0.5, 0.5], [0.1, 0.3], [0.7, 0.9], [0.95, 0.2]];
