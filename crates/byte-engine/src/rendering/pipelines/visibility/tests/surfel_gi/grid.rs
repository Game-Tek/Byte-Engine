//! Tests of the surfel grid, the surfel economy, ray scheduling, and hit sorting.

use super::*;

/// Verifies a full pool of surfels that each reach more cells than the grid lists one surfel in, next to a cascade
/// boundary, takes at most the limit's entries per surfel, so the lists fit the entries the pool keeps and hold exactly
/// the surfels their counts promise, and that the cells it keeps are the nearest: every surfel stays listed in the
/// cells around its center, such as the one at (-2.7, -2.7, -2.8) facing +z, whose center cell the first 32 cells in
/// grid order left out.
#[test]
pub(super) fn surfel_grid_keeps_the_nearest_cells_of_a_surfel_that_reaches_more_than_32() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	// 16 surfels near each corner of cascade zero, where each reaches 40 to 76 cells, and half of them lie close enough
	// to cascade one to be listed in it too.
	let mut surfels = Vec::new();
	for slot in 0..CAPACITY {
		let sign = |axis: u32| if (slot / 16) >> axis & 1 == 1 { -1.0 } else { 1.0 };
		let step = |index: u32| 2.6 + 0.05 * index as f32;
		let position = [sign(0) * step(slot % 4), sign(1) * step(slot % 16 / 4), sign(2) * 2.8];
		let tilted = [sign(0) * 0.1, sign(1) * 0.05, sign(2)];
		let normal = tilted.map(|coordinate| coordinate / length(tilted));
		set.place(slot, position, normal);
		surfels.push((slot, position, normal));
	}
	assert!(
		surfels
			.iter()
			.any(|(_, position, _)| distance(*position, [-2.7, -2.7, -2.8]) < 0.0001)
	);

	passes.run_grid(&mut set);

	let mut listings = vec![0u32; CAPACITY as usize];
	for cell in 0..CELL_COUNT {
		for slot in set.listed(cell) {
			listings[slot as usize] += 1;
		}
	}
	// An entry the scatter left unwritten would list slot 0 again, past its limit.
	assert!(
		listings.iter().all(|&count| count > 0 && count <= LISTING_LIMIT),
		"Every surfel should be listed in at most {LISTING_LIMIT} cells: {listings:?}"
	);
	assert_eq!(set.pool_count("cell_entries"), listings.iter().sum::<u32>());
	for (slot, position, normal) in surfels {
		for point in disc_points(position, normal, 0.3 * surfel_radius(position)) {
			let listed = set.listed(cell_of(point));
			assert!(
				listed.contains(&slot),
				"The cell of {point:?} should list surfel {slot} at {position:?}, but lists {listed:?}."
			);
		}
	}
}

/// Verifies each cell lists the surfels near its center before the others, whichever order the scatter visits them
/// in, so a pixel or a hit that reads only a crowded list's first entries reads the surfels that weigh most there.
#[test]
pub(super) fn surfel_grid_lists_the_surfels_near_each_cells_center_first() {
	let passes = SurfelPasses::new();
	// The cell from (0.4, 0, 0.4) to (0.6, 0.2, 0.6), whose center is (0.5, 0.1, 0.5), lists a surfel near its front
	// when the center lies within half the surfel's 0.3 m lookup radius.
	let cell = cell_of([0.5, 0.1, 0.5]);
	let position = |slot: u32| [0.5 + 0.004 * slot as f32, 0.1, 0.5];
	for count in [8, 70] {
		let mut set = SurfelSet::new(&passes);
		// Surfels in a row out from the center, the lowest slot nearest, so the scatter, which visits the slots in order,
		// meets the nearest first.
		for slot in 0..count {
			set.place(slot, position(slot), UP);
		}
		passes.run_grid(&mut set);

		let listed = set.listed(cell);
		assert!(listed.len() >= count.min(32) as usize, "{listed:?}");
		let near = |slot: u32| distance(position(slot), [0.5, 0.1, 0.5]) < 0.5 * LOOKUP_SCALE * NEAR_RADIUS;
		let first_far = listed.iter().position(|&slot| !near(slot)).unwrap_or(listed.len());
		assert!(
			listed[first_far..].iter().all(|&slot| !near(slot)),
			"A cell of {} surfels should list every near surfel before the others: {listed:?}",
			listed.len()
		);
		assert!(first_far > 0);
	}
}

/// Verifies the grid flags each surfel's entry in the cell that holds its center, and in no other cell that lists it,
/// so the resolve keeps a cell's own surfels alive by the flag.
#[test]
pub(super) fn surfel_grid_flags_each_surfel_in_its_own_cell_only() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	// A row of surfels a quarter cell apart, none on a cell boundary, so each lists in its neighbors' cells too.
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
		assert!(
			listings[slot as usize] > 1,
			"surfel {slot} should reach more cells than its own"
		);
		assert_eq!(
			own_cells[slot as usize],
			[cell_of(position(slot))],
			"surfel {slot}'s own cells"
		);
	}
}

/// Verifies a crowded cell charges its untouched surfels rent until they reach the end of their life, while a lone
/// surfel of the same age and a crowded surfel that pixels vote for live on, and that every dead surfel's slot,
/// including one a despawn vote killed, goes on the free stack.
#[test]
pub(super) fn surfel_economy_kills_crowded_untouched_surfels_into_the_free_stack() {
	const CROWD: u32 = 100;
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	// 40 frames from the end of their lives: a frame without votes ages a lone surfel by one, but a surfel in a cell
	// of 101 by 93.
	let life = TTL - 40;
	let voted = CROWD;
	let lone = CROWD + 1;
	let killed = CROWD + 2;
	for slot in 0..=voted {
		set.place(slot, [0.5, 0.05, 0.5], UP);
		set.set_state(slot, "life", life);
	}
	set.place(lone, [-1.5, 0.05, -1.5], UP);
	set.set_state(lone, "life", life);
	set.place(killed, [1.5, 0.05, -1.5], UP);
	set.set_state(killed, "touched", KILL);

	// The crowd pays no rent before the grid has listed it once.
	passes.run_grid(&mut set);
	assert_eq!(set.state(killed, "life"), 0);
	assert_eq!(set.free_slots(), [killed]);
	assert_eq!(set.pool_count("last_alive"), CROWD + 2);

	set.set_state(voted, "touched", 100);
	passes.run_grid(&mut set);
	for slot in 0..CROWD {
		assert_eq!(
			set.state(slot, "life"),
			0,
			"crowded surfel {slot} should have paid its life in rent"
		);
	}
	assert_ne!(set.state(voted, "life"), 0, "a vote should keep a crowded surfel alive");
	assert_eq!(set.state(lone, "life"), life + 2);
	let mut free = set.free_slots();
	free.sort_unstable();
	let mut dead: Vec<u32> = (0..CROWD).chain([killed]).collect();
	dead.sort_unstable();
	assert_eq!(free, dead);
	assert_eq!(set.pool_count("last_recycled"), CROWD);
	assert_eq!(set.pool_count("last_alive"), 2);
}

/// Verifies the budget grants a window of the wanted rays that starts where last frame's window ended, so the surfels'
/// rays take turns, and that each granted ray names its surfel and its index among the surfel's rays.
#[test]
pub(super) fn surfel_scan_grants_rays_round_robin_within_the_budget() {
	const BUDGET: u32 = 40;
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	set.parameters.write("ray_budget", Value::U32(BUDGET)).expect("ray budget");
	// Three young surfels want 32 rays each, 96 in all.
	for slot in 0..3 {
		set.place(slot, [0.5 + slot as f32, 0.05, 0.5], UP);
	}
	let rays = |slot: u32, samples: std::ops::Range<u32>| samples.map(move |sample| (slot, sample));

	passes.run_grid(&mut set);
	assert_eq!(set.pool_count("priority_wanted"), 3 * YOUNG_RAYS);
	assert_eq!(set.pool_count("priority_rays") + set.pool_count("regular_rays"), BUDGET);
	assert_eq!(set.granted_rays(), rays(0, 0..32).chain(rays(1, 0..8)).collect::<Vec<_>>());
	// Each window starts where the last one ended, and wraps around past the last wanted ray.
	passes.run_grid(&mut set);
	assert_eq!(set.granted_rays(), rays(1, 8..32).chain(rays(2, 0..16)).collect::<Vec<_>>());
	passes.run_grid(&mut set);
	assert_eq!(set.granted_rays(), rays(2, 16..32).chain(rays(0, 0..24)).collect::<Vec<_>>());
}

/// Verifies young surfels, including one lookups already trust fully, and surfels whose light keeps changing get their
/// rays first, up to three quarters of the budget while settled surfels want the rest, and that each class's window of
/// rays starts where its last one ended, so the settled surfels' rays still take their turns.
#[test]
pub(super) fn surfel_scan_grants_young_and_changing_surfels_first_and_keeps_settled_turns() {
	const BUDGET: u32 = 40;
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	set.parameters.write("ray_budget", Value::U32(BUDGET)).expect("ray budget");
	// Two young surfels want 32 rays each, and one whose light keeps changing 16, 80 in the priority class. Four
	// settled surfels want 4 each, 16 in the regular class.
	for slot in 0..7 {
		set.place(slot, [0.5 + slot as f32, 0.05, 0.5], UP);
		if slot >= 2 {
			set.settle(slot);
		}
	}
	set.set_estimate(2, "inconsistency", Value::F32(0.5));
	// Lookups trust the second young surfel fully, but it is still warming up.
	set.set_estimate(1, "rays", Value::F32(MATURE_RAYS));
	let rays = |slot: u32, samples: std::ops::Range<u32>| samples.map(move |sample| (slot, sample));

	passes.run_grid(&mut set);
	assert_eq!(set.pool_count("priority_wanted"), 2 * YOUNG_RAYS + 16);
	assert_eq!(set.pool_count("regular_wanted"), 4 * SETTLED_RAYS);
	// The settled surfels want 16 of the 40 rays, so the priority class takes its share of 30.
	assert_eq!(set.pool_count("priority_rays"), 30);
	assert_eq!(set.pool_count("regular_rays"), 10);
	let expected: Vec<_> = rays(0, 0..30)
		.chain(rays(3, 0..4))
		.chain(rays(4, 0..4))
		.chain(rays(5, 0..2))
		.collect();
	assert_eq!(set.granted_rays(), expected);
	// Each class's window starts where its last one ended; the regular one wraps around past its last wanted ray.
	passes.run_grid(&mut set);
	let expected: Vec<_> = rays(0, 30..32)
		.chain(rays(1, 0..28))
		.chain(rays(5, 2..4))
		.chain(rays(6, 0..4))
		.chain(rays(3, 0..4))
		.collect();
	assert_eq!(set.granted_rays(), expected);
}

/// Verifies a young surfel that a ray's hit spawned asks for its rays in the regular class, so it never takes rays from
/// the surfaces the camera sees.
#[test]
pub(super) fn surfel_scan_grants_hit_spawned_surfels_regular_rays() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	set.place(0, [0.5, 0.05, 0.5], UP);
	set.set_state(0, "bounce", 1);

	passes.run_grid(&mut set);
	assert_eq!(set.pool_count("priority_wanted"), 0);
	assert_eq!(set.pool_count("regular_wanted"), SETTLED_RAYS);
}

/// Verifies the hit sort lists every ray that hit in the order of the materials they hit, the rays on one material in
/// the order the trace counted them, leaves misses out, and leaves the counts at zero for the next frame's trace.
#[test]
pub(super) fn ray_hit_sort_orders_hits_by_material() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	// The material slot each ray hit, or `None` for a miss. The trace counts each hit on its material, and the count
	// before the hit is its rank.
	let hits = [Some(3), Some(1), Some(3), None, Some(0), Some(1), Some(1023)];
	let mut counts = vec![0; 1024];
	for (ray, hit) in hits.iter().enumerate() {
		let key = hit.map_or(NO_SURFEL, |material: u32| {
			let rank = counts[material as usize];
			counts[material as usize] += 1;
			(material << HIT_RANK_BITS) | rank
		});
		set.hit_keys.write(ray, Value::U32(key)).expect("hit key");
	}
	for (material, count) in counts.iter().enumerate() {
		set.hit_sort
			.write(Place::from("counts").at(material), Value::U32(*count))
			.expect("hit count");
	}
	set.hit_sort.write("rays", Value::U32(hits.len() as u32)).expect("ray count");

	dispatch(&passes.sort_scan, &mut set, WORKGROUP_SIZE);
	dispatch(&passes.sort_scatter, &mut set, hits.len() as u32);

	assert_eq!(set.hit_sort.read("hit_count").expect("hit count"), Value::U32(6));
	let sorted: Vec<u32> = (0..6).map(|index| read_u32(&set.sorted_hits, index)).collect();
	assert_eq!(sorted, [4, 1, 5, 0, 2, 6]);
	for material in 0..1024 {
		assert_eq!(
			set.hit_sort.read(Place::from("counts").at(material)).expect("hit count"),
			Value::U32(0),
			"material {material} should end the sort with a zero count"
		);
	}
}

/// A settled surfel's four rays: two hits that bring light back and two misses.
pub(super) const SETTLED_RESULTS: [([f32; 3], f32); 4] = [
	([2.0, 4.0, 6.0], 1.5),
	([0.0, 0.0, 0.0], -1.0),
	([2.0, 0.0, 2.0], 0.5),
	([0.0, 0.0, 0.0], -1.0),
];
/// The points of the equal-area square the fixture rays leave toward, one per ray, packed as the trace packs them.
pub(super) const SETTLED_POINTS: [[f32; 2]; 4] = [[0.5, 0.5], [0.1, 0.3], [0.7, 0.9], [0.95, 0.2]];
