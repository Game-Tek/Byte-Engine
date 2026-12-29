//! BESL VM tests for virtual shadow map page passes and receiver level selection.

use besl::vm::{Buffer, DescriptorBindings, ExecutableProgram, Lane, Place, Texture, Value};

use super::super::shadows::virtual_shadows::{
	VIRTUAL_SHADOW_LEVELS, VIRTUAL_SHADOW_MIN_CASTER_TEXELS, VIRTUAL_SHADOW_ORIGIN_BIAS, VIRTUAL_SHADOW_PAGES,
};
use super::{asset_program, read_u32, run_workgroup};
use crate::rendering::shaders::shader_vm_test::{asset_source, compile, empty_image};

const PAGES: u32 = VIRTUAL_SHADOW_PAGES;
const LEVEL_SLOTS: u32 = PAGES * PAGES;
const TABLE_ENTRIES: usize = VIRTUAL_SHADOW_LEVELS * LEVEL_SLOTS as usize;
const ORIGIN_BIAS: u32 = VIRTUAL_SHADOW_ORIGIN_BIAS as u32;
const HIERARCHY_ENTRIES: usize = 1365;
const LINE_WORKGROUP: u32 = 64;

const PAGE_ALLOCATED: u32 = 1 << 31;
const PAGE_REQUESTED: u32 = 1 << 30;
const PAGE_DYNAMIC_DIRTY: u32 = 1 << 29;
const PAGE_DIRTY: u32 = 1 << 28;
const PAGE_VISITED: u32 = 1 << 27;
const PAGE_STATIC_DIRTY: u32 = 1 << 26;
const OWNER_ALLOCATED: u32 = 1 << 31;
const OWNER_STATIC_BACKUP: u32 = 1 << 30;
const OWNER_VISITED: u32 = 1 << 29;

const BUFFERS: [(&str, Option<usize>); 12] = [
	("page_table", None),
	("page_static", None),
	("page_owners", None),
	("page_origins", None),
	("requests", None),
	("page_lists", None),
	("dispatches", None),
	("page_hierarchy", Some(16 * HIERARCHY_ENTRIES)),
	("page_cells", Some(4 * 272)),
	("page_frame", None),
	("caster_bounds", Some(16)),
	("caster_levels", Some(16)),
];

struct Pages {
	buffers: Vec<(&'static str, Buffer)>,
	pool: Texture,
}

impl Pages {
	fn new(programs: &[&ExecutableProgram]) -> Self {
		let buffers = BUFFERS
			.iter()
			.filter_map(|&(name, elements)| {
				let program = programs.iter().find(|p| p.buffer_layout(name).is_some())?;
				let buffer = match elements {
					Some(count) => program.array_buffer(name, count),
					None => program.buffer(name),
				};
				Some((name, buffer))
			})
			.collect();
		let mut pages = Self {
			buffers,
			pool: empty_image(256, 256),
		};
		for level in 0..16 {
			pages.set_origin(level, [ORIGIN_BIAS; 4]);
		}
		let frame = pages.get_mut("page_frame");
		for (field, val) in [
			("constants", Value::Vec4F([4.0, 1.0, 0.0, 2000.0])),
			("camera", Value::Vec4F([0.0, 0.0, 0.0, 200.0])),
			("pool_pages_per_row", Value::U32(2)),
			("pool_pages", Value::U32(4)),
			("minimum_caster_texels", Value::F32(VIRTUAL_SHADOW_MIN_CASTER_TEXELS)),
		] {
			frame.write(field, val).expect(field);
		}
		pages
	}

	fn get(&self, name: &str) -> &Buffer {
		&self.buffers.iter().find(|(b, _)| *b == name).expect(name).1
	}

	fn get_mut(&mut self, name: &str) -> &mut Buffer {
		&mut self.buffers.iter_mut().find(|(b, _)| *b == name).expect(name).1
	}

	fn set_origin(&mut self, level: usize, origin: [u32; 4]) {
		self.get_mut("page_frame")
			.write(Place::from("origin_pages").at(level), Value::Vec4U(origin))
			.expect("origin");
	}

	fn entry(&self, slot: u32) -> u32 {
		read_u32(self.get("page_table"), slot as usize)
	}

	fn set_entry(&mut self, slot: u32, value: u32) {
		self.get_mut("page_table")
			.write(slot as usize, Value::U32(value))
			.expect("entry");
	}

	fn owner(&self, physical: u32) -> u32 {
		read_u32(self.get("page_owners"), physical as usize)
	}

	fn set_owner(&mut self, physical: u32, value: u32) {
		self.get_mut("page_owners")
			.write(physical as usize, Value::U32(value))
			.expect("owner");
	}

	fn run_lines(&mut self, program: &ExecutableProgram, threads: u32, width: u32) {
		for group in 0..threads.div_ceil(width) {
			let lanes: Vec<_> = (0..width)
				.map(|lane| Lane {
					thread_idx: lane,
					thread_id: [group * width + lane, 0],
					threadgroup_position: group,
					..Lane::default()
				})
				.collect();
			run_workgroup(program, self.bind(program), &lanes);
		}
	}

	fn bind<'a>(&'a mut self, program: &'a ExecutableProgram) -> DescriptorBindings<'a> {
		let mut descriptors = program.bindings();
		for (name, buffer) in &mut self.buffers {
			if program.buffer_layout(*name).is_some() {
				descriptors.bind_buffer(*name, buffer);
			}
		}
		if let Some(slot) = program.slot("pool") {
			descriptors.bind_image(slot, &mut self.pool);
		}
		descriptors
	}
}

fn program(name: &str) -> ExecutableProgram {
	compile(&asset_program(
		&besl::Builtins::new(),
		&asset_source(&format!("visibility/{name}")),
	))
}

#[test]
fn receivers_pick_coarser_levels_as_they_recede() {
	let program = compile(&asset_program(
		&besl::Builtins::new(),
		"use ::byte_engine::rendering::visibility::layouts::virtual_shadows::*;
cases: descriptor<{ type: vec2f[], binding: 0, access: read, memory: device }>;
levels: descriptor<{ type: u32[], binding: 1, access: read_write, memory: device }>;
main: fn (input: StageInput) -> void {
	let case: vec2f = cases[input.thread_idx];
	levels[input.thread_idx] = virtual_shadow_receiver_level(vec4f(4.0, case.y, 0.0, 2000.0), case.x);
}",
	));
	let expected = [
		([0.5, 1.0], 0),
		([1.75, 1.0], 0),
		([1.8, 1.0], 1),
		([100.0, 1.0], 6),
		([100.0, 2.0], 7),
		([1.0e9, 1.0], VIRTUAL_SHADOW_LEVELS as u32 - 1),
	];
	let mut cases = program.array_buffer("cases", expected.len());
	for (i, (case, _)) in expected.iter().enumerate() {
		cases.write(i, Value::Vec2F(*case)).expect("case");
	}
	let mut levels = program.array_buffer("levels", expected.len());
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("cases", &mut cases);
	descriptors.bind_buffer("levels", &mut levels);
	let lanes: Vec<_> = (0..expected.len() as u32)
		.map(|thread_idx| Lane {
			thread_idx,
			..Lane::default()
		})
		.collect();
	run_workgroup(&program, descriptors, &lanes);
	for (i, (case, level)) in expected.iter().enumerate() {
		assert_eq!(read_u32(&levels, i), *level, "{case:?}");
	}
}

#[test]
fn scrolling_frees_only_the_pages_that_entered_the_window() {
	let free = program("virtual-shadow-free.besl");
	let mut pages = Pages::new(&[&free]);
	pages.set_origin(0, [ORIGIN_BIAS + 1, ORIGIN_BIAS, ORIGIN_BIAS, ORIGIN_BIAS]);
	for slot in 0..LEVEL_SLOTS {
		pages.set_entry(slot, PAGE_ALLOCATED | PAGE_REQUESTED | PAGE_VISITED | slot);
		pages.set_owner(slot, OWNER_ALLOCATED | OWNER_VISITED | slot);
	}

	pages.run_lines(&free, TABLE_ENTRIES as u32, LINE_WORKGROUP);

	for slot in 0..LEVEL_SLOTS {
		let (entry, owner) = if slot % PAGES == 0 {
			(0, 0)
		} else {
			(PAGE_ALLOCATED | slot, OWNER_ALLOCATED | slot)
		};
		assert_eq!((pages.entry(slot), pages.owner(slot)), (entry, owner), "slot {slot}");
	}
}

#[test]
fn allocation_takes_free_pages_then_unneeded_ones_then_fails() {
	let find_free = program("virtual-shadow-find-free.besl");
	let allocate = program("virtual-shadow-allocate.besl");
	let mut pages = Pages::new(&[&find_free, &allocate]);
	pages.set_owner(1, OWNER_ALLOCATED | OWNER_VISITED | 100);
	pages.set_entry(100, PAGE_ALLOCATED | PAGE_VISITED | 1);
	pages.set_owner(2, OWNER_ALLOCATED | 200);
	pages.set_entry(200, PAGE_ALLOCATED | 2);
	let requested = [10, 11, 12, 13];
	for (i, slot) in requested.into_iter().enumerate() {
		pages.set_entry(slot, PAGE_REQUESTED | PAGE_VISITED);
		pages
			.get_mut("requests")
			.write(Place::from("pending_slots").at(i), Value::U32(slot))
			.expect("pending_slot");
	}
	pages
		.get_mut("requests")
		.write(Place::from("level_counts").at(0), Value::U32(requested.len() as u32))
		.expect("level_count");

	pages.run_lines(&find_free, 4, LINE_WORKGROUP);
	pages.run_lines(&allocate, 4, LINE_WORKGROUP);

	let physical = |p: &Pages, slot| p.entry(slot) & 0xFFFF;
	let mut free_taken = [physical(&pages, 10), physical(&pages, 11)];
	free_taken.sort_unstable();
	assert_eq!(free_taken, [0, 3]);
	for slot in [10, 11, 12] {
		assert_eq!(pages.entry(slot) & PAGE_ALLOCATED, PAGE_ALLOCATED, "slot {slot}");
		assert_eq!(pages.owner(physical(&pages, slot)) & 0xFFFF, slot, "slot {slot}");
	}
	assert_eq!(physical(&pages, 12), 2);
	assert_eq!(pages.entry(200), 0);
	assert_eq!(pages.entry(100), PAGE_ALLOCATED | PAGE_VISITED | 1);
	assert_eq!(pages.entry(13) & PAGE_ALLOCATED, 0);
	assert_eq!(
		(read_u32(pages.get("dispatches"), 0), read_u32(pages.get("dispatches"), 3)),
		(1, 4)
	);
}

#[test]
fn allocation_cap_prioritizes_finer_levels_for_detail() {
	let find_free = program("virtual-shadow-find-free.besl");
	let allocate = program("virtual-shadow-allocate.besl");
	let mut pages = Pages::new(&[&find_free, &allocate]);
	pages
		.get_mut("page_frame")
		.write("max_allocations", Value::U32(2))
		.expect("max_allocations");
	let fine_slot = 5u32;
	let mid_slot = 2 * LEVEL_SLOTS + 7;
	let coarse_slot = 5 * LEVEL_SLOTS + 9;
	for (level, slot) in [(0usize, fine_slot), (2, mid_slot), (5, coarse_slot)] {
		pages.set_entry(slot, PAGE_REQUESTED | PAGE_VISITED);
		pages
			.get_mut("requests")
			.write(Place::from("pending_slots").at(level * LEVEL_SLOTS as usize), Value::U32(slot))
			.expect("pending_slot");
		pages
			.get_mut("requests")
			.write(Place::from("level_counts").at(level), Value::U32(1))
			.expect("level_count");
	}

	pages.run_lines(&find_free, 4, LINE_WORKGROUP);
	pages.run_lines(&allocate, 4, LINE_WORKGROUP);

	assert_ne!(pages.entry(fine_slot) & PAGE_ALLOCATED, 0, "finest (nearby) level must allocate first");
	assert_ne!(pages.entry(mid_slot) & PAGE_ALLOCATED, 0, "mid level must allocate second");
	assert_eq!(pages.entry(coarse_slot) & PAGE_ALLOCATED, 0, "coarsest level must defer past cap");
	assert_eq!(read_u32(pages.get("dispatches"), 3), 2, "clear dispatch must match capped total");
}

#[test]
fn a_shared_fallback_precedes_detail_and_uses_only_one_allocation() {
	// One receiver asks for detail first. Two more then need the same slot for coverage.
	let source = asset_source("visibility/virtual-shadow-mark.besl");
	let (helpers, _) = source.split_once("main: fn").expect("mark entry point");
	let mark = compile(&asset_program(
		&besl::Builtins::new(),
		&format!(
			"{helpers}
main: fn (input: StageInput, pages: VirtualShadowPages) -> void {{
	let origin: vec4u = pages.page_frame.origin_pages[0];
	let detail: bool = mark_page(pages, origin, 0, vec2u(1, 0), false);
	let shared: bool = mark_page(pages, origin, 1, vec2u(2, 0), false);
	let other: bool = mark_page(pages, origin, 1, vec2u(3, 0), false);
	let first: bool = mark_page(pages, origin, 1, vec2u(2, 0), true);
	let second: bool = mark_page(pages, origin, 1, vec2u(2, 0), true);
}}"
		),
	));
	let find_free = program("virtual-shadow-find-free.besl");
	let allocate = program("virtual-shadow-allocate.besl");
	for cap in [1, 2, 3] {
		let mut pages = Pages::new(&[&mark, &find_free, &allocate]);
		pages
			.get_mut("page_frame")
			.write("max_allocations", Value::U32(cap))
			.expect("cap");
		pages.run_lines(&mark, 1, 1);
		pages.run_lines(&find_free, 4, LINE_WORKGROUP);
		pages.run_lines(&allocate, 4, LINE_WORKGROUP);

		assert_ne!(pages.entry(LEVEL_SLOTS + 2) & PAGE_ALLOCATED, 0);
		assert_eq!(pages.entry(1) & PAGE_ALLOCATED != 0, cap >= 2);
		assert_eq!(pages.entry(LEVEL_SLOTS + 3) & PAGE_ALLOCATED != 0, cap == 3);
		assert_eq!(read_u32(pages.get("dispatches"), 3), cap);
	}
}

#[test]
fn the_page_hierarchy_ors_dirty_pages_up_to_its_root() {
	let hierarchy = program("virtual-shadow-hierarchy.besl");
	let mut pages = Pages::new(&[&hierarchy]);
	pages.set_origin(1, [ORIGIN_BIAS + 3, ORIGIN_BIAS, ORIGIN_BIAS + 3, ORIGIN_BIAS]);
	pages.set_entry(LEVEL_SLOTS + 7 * PAGES + 8, PAGE_ALLOCATED | PAGE_STATIC_DIRTY);
	pages.set_entry(LEVEL_SLOTS + 9 * PAGES + 10, PAGE_ALLOCATED | PAGE_DYNAMIC_DIRTY | PAGE_VISITED);
	pages.set_entry(LEVEL_SLOTS + 20 * PAGES + 20, PAGE_ALLOCATED);
	pages.set_entry(LEVEL_SLOTS + 25 * PAGES + 25, PAGE_STATIC_DIRTY | PAGE_DYNAMIC_DIRTY | PAGE_VISITED);

	for level in 0..16 {
		let lanes: Vec<_> = (0..256)
			.map(|lane| Lane {
				thread_idx: lane,
				threadgroup_position: level,
				..Lane::default()
			})
			.collect();
		run_workgroup(&hierarchy, pages.bind(&hierarchy), &lanes);
	}

	let offsets = [0, 1024, 1280, 1344, 1360, 1364];
	for (mip, offset) in offsets.into_iter().enumerate() {
		let side = 32 >> mip;
		let (sx, sy) = (5 >> mip, 7 >> mip);
		let (dx, dy) = (7 >> mip, 9 >> mip);
		for entry in 0..side * side {
			let mut expected = 0u32;
			if entry == sy * side + sx {
				expected |= 1;
			}
			if entry == dy * side + dx {
				expected |= 2;
			}
			assert_eq!(
				read_u32(pages.get("page_hierarchy"), HIERARCHY_ENTRIES + offset + entry),
				expected,
				"mip {mip} entry {entry}"
			);
		}
	}
	assert!((0..HIERARCHY_ENTRIES).all(|e| read_u32(pages.get("page_hierarchy"), e) == 0));
}

#[test]
fn prepare_dynamic_saves_static_backup_and_restores_with_depth_rebase() {
	let prepare = program("virtual-shadow-prepare-dynamic.besl");
	let mut pages = Pages::new(&[&prepare]);
	let slot = 42u32;
	// Frame 1: newly allocated page (physical 0) with pure static depth 0.6 at origin 0.0, tagged dynamic-dirty.
	pages.set_entry(slot, PAGE_ALLOCATED | PAGE_REQUESTED | PAGE_VISITED | PAGE_STATIC_DIRTY | PAGE_DYNAMIC_DIRTY);
	pages.set_owner(0, OWNER_ALLOCATED | OWNER_VISITED | slot);
	pages
		.get_mut("requests")
		.write("total", Value::U32(1))
		.expect("total");
	pages
		.get_mut("requests")
		.write(Place::from("slots").at(0), Value::U32(slot))
		.expect("slot");
	pages
		.get_mut("page_lists")
		.write("free_count", Value::U32(1))
		.expect("free_count");
	pages
		.get_mut("page_lists")
		.write("alloc_cursor", Value::U32(0))
		.expect("alloc_cursor");
	pages
		.get_mut("page_lists")
		.write(Place::from("free_pages").at(0), Value::U32(1))
		.expect("free_page");
	let depth_bits = 0.6f32.to_bits();
	pages.pool.write_u32([0, 0], depth_bits).expect("write");
	let lanes: Vec<_> = (0..256)
		.map(|lane| Lane {
			thread_idx: lane,
			threadgroup_position: 0,
			..Lane::default()
		})
		.collect();
	run_workgroup(&prepare, pages.bind(&prepare), &lanes);

	// Backup page 1 was allocated as OWNER_STATIC_BACKUP and holds the saved static depth.
	assert_eq!(read_u32(pages.get("page_static"), slot as usize), PAGE_ALLOCATED | 1);
	assert_eq!(pages.owner(1), OWNER_ALLOCATED | OWNER_STATIC_BACKUP | slot);
	assert_eq!(pages.pool.fetch_u32([128, 0]).expect("fetch"), depth_bits);

	// Frame 2: near plane moved +200 m (shift = (0 - 200) / 2000 = -0.1 -> depth becomes 0.7), active page overwritten.
	pages.pool.write_u32([0, 0], 0.9f32.to_bits()).expect("write");
	pages.set_entry(slot, PAGE_ALLOCATED | PAGE_REQUESTED | PAGE_VISITED | PAGE_DYNAMIC_DIRTY);
	pages
		.get_mut("page_frame")
		.write("constants", Value::Vec4F([4.0, 1.0, 200.0, 2000.0]))
		.expect("constants");
	pages
		.get_mut("requests")
		.write("total", Value::U32(0))
		.expect("total");
	pages
		.get_mut("requests")
		.write("dynamic_total", Value::U32(1))
		.expect("dynamic_total");
	pages
		.get_mut("requests")
		.write(Place::from("dynamic_slots").at(0), Value::U32(slot))
		.expect("dyn_slot");
	run_workgroup(&prepare, pages.bind(&prepare), &lanes);

	// Active page 0 now has rebased static depth (~0.7) and PAGE_DIRTY set for Dynamic Draw; backup 1 is untouched.
	let restored = f32::from_bits(pages.pool.fetch_u32([0, 0]).expect("fetch"));
	assert!((restored - 0.7).abs() < 1e-5, "restored={restored}");
	assert_ne!(pages.entry(slot) & PAGE_DIRTY, 0);
	assert_eq!(pages.pool.fetch_u32([128, 0]).expect("fetch"), depth_bits);
}

#[test]
fn cells_reduce_fine_and_coarse_min_max_and_clear_dirty_flags() {
	let cells = program("virtual-shadow-cells.besl");
	let mut pages = Pages::new(&[&cells]);
	let slot = 7u32;
	let physical = 0u32;
	pages.set_entry(slot, PAGE_ALLOCATED | PAGE_DIRTY | PAGE_STATIC_DIRTY | PAGE_DYNAMIC_DIRTY | physical);
	pages
		.get_mut("requests")
		.write("total", Value::U32(1))
		.expect("total");
	pages
		.get_mut("requests")
		.write(Place::from("slots").at(0), Value::U32(slot))
		.expect("slot");
	// Fill coarse block (0, 0) (texels 0..32 x 0..32) with 0.5, plus one closer texel 0.8 in fine cell (1, 2).
	let half = 0.5f32.to_bits();
	let closer = 0.8f32.to_bits();
	for y in 0..32 {
		for x in 0..32 {
			pages.pool.write_u32([x, y], half).expect("fill");
		}
	}
	pages.pool.write_u32([10, 18], closer).expect("closer");
	let lanes: Vec<_> = (0..256)
		.map(|lane| Lane {
			thread_idx: lane,
			threadgroup_position: 0,
			..Lane::default()
		})
		.collect();
	run_workgroup(&cells, pages.bind(&cells), &lanes);

	let read_cell = |index: usize| match pages.get("page_cells").read(index).expect("cell") {
		Value::Vec2F(v) => v,
		other => panic!("unexpected cell {other:?}"),
	};
	// Fine cell (0, 0): uniform 0.5.
	assert_eq!(read_cell(0), [0.5, 0.5]);
	// Fine cell (1, 2): max 0.8, min 0.5.
	assert_eq!(read_cell(2 * 16 + 1), [0.8, 0.5]);
	// Coarse cell (0, 0) at index 256: max 0.8, min 0.5 (wholly filled).
	assert_eq!(read_cell(256), [0.8, 0.5]);
	// Coarse cell (1, 0) at index 257: empty -> [0.0, 0.0].
	assert_eq!(read_cell(257), [0.0, 0.0]);
	// Dirty flags cleared, allocation preserved.
	assert_eq!(pages.entry(slot), PAGE_ALLOCATED | physical);
}

#[test]
fn coarse_cells_and_gathered_penumbra_match_page_interior_and_seam() {
	let program = compile(&asset_program(
		&besl::Builtins::new(),
		"use ::byte_engine::rendering::visibility::layouts::virtual_shadows::*;
out_vals: descriptor<{ type: vec4f[], binding: 0, access: read_write, memory: device }>;
main: fn (input: StageInput, sampling: VirtualShadowSampling) -> void {
	let lit: f32 = virtual_shadow_occluder_distance(sampling, 0, vec2f(64.0, 64.0), 0.7, vec2f(0.0, 0.0));
	let umbra: f32 = virtual_shadow_occluder_distance(sampling, 0, vec2f(64.0, 64.0), 0.3, vec2f(0.0, 0.0));
	let sharp_seam: f32 = virtual_shadow_penumbra_dithered(sampling, 0, vec2f(128.0, 64.0), 0.5, vec2f(0.0, 0.0), 2.0, 0.25);
	let soft_seam: f32 = virtual_shadow_penumbra_dithered(sampling, 0, vec2f(128.0, 64.0), 0.5, vec2f(0.0, 0.0), 5.0, 0.25);
	out_vals[0] = vec4f(lit, umbra, sharp_seam, soft_seam);
}",
	));
	let mut table = program.buffer("sampled_page_table");
	let mut origins = program.buffer("sampled_page_origins");
	let mut cells = program.array_buffer("sampled_page_cells", 4 * 272);
	let mut frame = program.buffer("sampled_frame");
	let mut out_vals = program.array_buffer("out_vals", 1);
	for level in 0..16 {
		frame
			.write(Place::from("origin_pages").at(level), Value::Vec4U([ORIGIN_BIAS; 4]))
			.expect("origin");
	}
	for (field, val) in [
		("constants", Value::Vec4F([4.0, 1.0, 0.0, 2000.0])),
		("camera", Value::Vec4F([0.0, 0.0, 0.0, 200.0])),
		("pool_pages_per_row", Value::U32(2)),
		("pool_pages", Value::U32(4)),
	] {
		frame.write(field, val).expect(field);
	}
	// Page (0, 0) -> physical 0 (occluder at depth 0.6); page (1, 0) -> physical 1 (empty -> lit).
	table.write(0usize, Value::U32(PAGE_ALLOCATED)).expect("p0");
	table.write(1usize, Value::U32(PAGE_ALLOCATED | 1)).expect("p1");
	origins.write(0usize, Value::F32(0.0)).expect("o0");
	origins.write(1usize, Value::F32(0.0)).expect("o1");
	for i in 0..272 {
		cells.write(i, Value::Vec2F([0.6, 0.6])).expect("c0");
		cells.write(272 + i, Value::Vec2F([0.0, 0.0])).expect("c1");
	}
	let mut pool = empty_image(256, 256);
	let occluder = 0.6f32.to_bits();
	for y in 48..80 {
		for x in 112..128 {
			pool.write_u32([x, y], occluder).expect("p0 texel");
		}
	}
	let mut d = program.bindings();
	d.bind_buffer("sampled_page_table", &mut table);
	d.bind_buffer("sampled_page_origins", &mut origins);
	d.bind_buffer("sampled_page_cells", &mut cells);
	d.bind_buffer("sampled_frame", &mut frame);
	d.bind_texture_with_sampler("sampled_pool", &mut pool, besl::vm::Sampler::nearest());
	d.bind_buffer("out_vals", &mut out_vals);
	run_workgroup(&program, d, &[Lane::default()]);
	let Value::Vec4F([lit, umbra, sharp_seam, soft_seam]) = out_vals.read(0).expect("out") else {
		panic!("unexpected output");
	};
	assert_eq!(lit, -1.0, "receiver above 0.6 should prove lit via coarse cells");
	assert_eq!(umbra, -2.0, "receiver below 0.6 should prove umbra via coarse cells");
	// At exact seam x = 128.0, left half is occluded (0.6 > 0.5) and right half is lit -> exact 0.5 visibility!
	assert!((sharp_seam - 0.5).abs() < 1e-4, "sharp_seam={sharp_seam}");
	assert!((soft_seam - 0.5).abs() < 1e-4, "soft_seam={soft_seam}");
}

#[test]
fn camera_lod_change_preserves_cached_pages_while_moves_and_hiding_invalidate() {
	let invalidate = program("virtual-shadow-invalidate.besl");
	let mut pages = Pages::new(&[&invalidate]);
	// Light-space identity rotation: world (x, y, z) maps directly to light (x, y, z).
	// Origin at page (-16, -16) centers world (0, 0) at virtual texel (2048, 2048) -> page (16, 16) in every level.
	let centered = ORIGIN_BIAS - 16;
	for level in 0..16 {
		pages.set_origin(level, [centered; 4]);
	}
	{
		let frame = pages.get_mut("page_frame");
		for (field, val) in [
			("light_row_x", Value::Vec4F([1.0, 0.0, 0.0, 0.0])),
			("light_row_y", Value::Vec4F([0.0, 1.0, 0.0, 0.0])),
			("light_row_z", Value::Vec4F([0.0, 0.0, 1.0, 0.0])),
			("changed_first", Value::U32(0)),
			("changed_end", Value::U32(1)),
			("instance_count", Value::U32(1)),
		] {
			frame.write(field, val).expect(field);
		}
	}

	let mut instances = invalidate.array_buffer("mesh_instances", 1);
	let mut lods = invalidate.array_buffer("primitive_lods", 3);
	let mut scene_frame = invalidate.buffer("frame");
	scene_frame
		.write("shadow_level_error", Value::F32(2.0))
		.expect("shadow_level_error");
	let write_lod = |buf: &mut Buffer, idx: usize, min: [f32; 3], ext: [f32; 3], radius: f32, error: f32, coarser: u32| {
		buf.write(
			Place::from(idx).member("bounds_min_radius"),
			Value::Vec4F([min[0], min[1], min[2], radius]),
		)
		.expect("bounds_min_radius");
		buf.write(
			Place::from(idx).member("bounds_extent_caster"),
			Value::Vec4F([ext[0], ext[1], ext[2], radius]),
		)
		.expect("bounds_extent_caster");
		buf.write(Place::from(idx).member("error"), Value::F32(error)).expect("error");
		buf.write(Place::from(idx).member("coarser"), Value::U32(coarser))
			.expect("coarser");
	};
	// Primitive A: LOD 0 (error 0 -> accurate from L0) -> LOD 1 (error 0.03 -> accurate from L4 at 2.0 texel error,
	// since L3 has tpm=128 -> 3.84 > 2.0 and L4 has tpm=64 -> 1.92 <= 2.0).
	write_lod(&mut lods, 0, [-0.5, -0.5, -0.5], [1.0, 1.0, 1.0], 0.87, 0.0, 1);
	write_lod(&mut lods, 1, [-0.48, -0.49, -0.5], [0.97, 0.98, 1.0], 0.85, 0.03, u32::MAX);
	// Primitive B: distinct coarsest LOD record.
	write_lod(&mut lods, 2, [-0.48, -0.49, -0.5], [0.97, 0.98, 1.0], 0.85, 0.03, u32::MAX);

	let write_instance = |buf: &mut Buffer, tx: f32, level_word: u32| {
		buf.write(
			Place::from(0usize).member("model"),
			Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, tx, 0.0, 0.0]),
		)
		.expect("model");
		buf.write(Place::from(0usize).member("level"), Value::U32(level_word))
			.expect("level");
		buf.write(Place::from(0usize).member("surface"), Value::Vec2U([0, 0]))
			.expect("surface");
	};
	let mut pc = invalidate.push_constant_buffer();
	pc.write("mode", Value::U32(0)).expect("mode");

	let mut run = |pages: &mut Pages, instances: &mut Buffer, lods: &mut Buffer| {
		let mut d = pages.bind(&invalidate);
		d.bind_buffer("mesh_instances", instances);
		d.bind_buffer("primitive_lods", lods);
		d.bind_buffer("frame", &mut scene_frame);
		d.bind_push_constant(&mut pc);
		run_workgroup(&invalidate, d, &[Lane::default()]);
	};

	// Page (16, 16) wraps to slot 0 in level 0 and slot `4 * LEVEL_SLOTS` in level 4.
	let center_slot_l0 = 0u32;
	let center_slot_l4 = 4 * LEVEL_SLOTS;
	let seed_cached_pages = |pages: &mut Pages| {
		pages.set_entry(center_slot_l0, PAGE_ALLOCATED | 1);
		pages.set_owner(1, OWNER_ALLOCATED | center_slot_l0);
		pages.set_entry(center_slot_l4, PAGE_ALLOCATED | 2);
		pages.set_owner(2, OWNER_ALLOCATED | center_slot_l4);
	};

	// Frame 1: caster spawns initially at coarse LOD 1 (e.g. before LOD 0 finishes streaming).
	write_instance(&mut instances, 0.0, 1);
	run(&mut pages, &mut instances, &mut lods);

	// Frame 2: LOD 0 streams in -> must free inaccurate fine L0 page while preserving already-accurate coarse L4 page.
	seed_cached_pages(&mut pages);
	write_instance(&mut instances, 0.0, 0);
	run(&mut pages, &mut instances, &mut lods);
	assert_eq!(
		pages.entry(center_slot_l0),
		0,
		"refining from coarse LOD 1 to LOD 0 must refresh inaccurate L0 page"
	);
	assert_ne!(
		pages.entry(center_slot_l4) & PAGE_ALLOCATED,
		0,
		"refining from LOD 1 to LOD 0 must preserve already-accurate L4 page"
	);

	// Frame 3: camera steps static caster from LOD 0 to LOD 1 while still overlapping L0 -> preserves BOTH pages.
	seed_cached_pages(&mut pages);
	write_instance(&mut instances, 0.0, 1);
	run(&mut pages, &mut instances, &mut lods);
	assert_ne!(
		pages.entry(center_slot_l0) & PAGE_ALLOCATED,
		0,
		"coarsening LOD on a static caster must preserve cached L0 page"
	);
	assert_ne!(
		pages.entry(center_slot_l4) & PAGE_ALLOCATED,
		0,
		"coarsening LOD on a static caster must preserve cached L4 page"
	);

	// Frame 4: camera steps back from LOD 1 to LOD 0 -> L0 still held LOD 0's shadow, so BOTH pages stay preserved.
	write_instance(&mut instances, 0.0, 0);
	run(&mut pages, &mut instances, &mut lods);
	assert_ne!(
		pages.entry(center_slot_l0) & PAGE_ALLOCATED,
		0,
		"returning to LOD 0 while L0 never scrolled out must preserve cached L0 page"
	);

	// Frame 5: caster actually moves -> must invalidate cached pages.
	write_instance(&mut instances, 0.5, 0);
	run(&mut pages, &mut instances, &mut lods);
	assert_eq!(
		pages.entry(center_slot_l0),
		0,
		"translating a static caster must invalidate cached L0 page"
	);
	assert_eq!(
		pages.entry(center_slot_l4),
		0,
		"translating a static caster must invalidate cached L4 page"
	);

	// Frame 6: caster swaps to a different primitive at the same slot -> must invalidate.
	write_instance(&mut instances, 0.0, 0);
	run(&mut pages, &mut instances, &mut lods);
	seed_cached_pages(&mut pages);
	write_instance(&mut instances, 0.0, 2);
	run(&mut pages, &mut instances, &mut lods);
	assert_eq!(
		pages.entry(center_slot_l0),
		0,
		"replacing a primitive must invalidate cached pages"
	);

	// Frame 7: caster becomes hidden -> must invalidate its old pages once, then stay quiet while hidden.
	write_instance(&mut instances, 0.0, 0);
	run(&mut pages, &mut instances, &mut lods);
	seed_cached_pages(&mut pages);
	let hidden_flag = 1u32 << 31;
	// The camera takes the billboard, but the original remains in the sun's work list.
	write_instance(&mut instances, 0.0, hidden_flag | 1);
	let material = Place::from(0usize).member("material");
	instances.write(material.clone(), Value::U32(1 << 14)).unwrap();
	run(&mut pages, &mut instances, &mut lods);
	assert_ne!(pages.entry(center_slot_l0) & PAGE_ALLOCATED, 0);
	instances.write(material.clone(), Value::U32(0)).unwrap();
	write_instance(&mut instances, 0.0, hidden_flag);
	run(&mut pages, &mut instances, &mut lods);
	assert_eq!(
		pages.entry(center_slot_l0),
		0,
		"hiding a caster must invalidate its old pages"
	);

	seed_cached_pages(&mut pages);
	write_instance(&mut instances, 0.0, hidden_flag | 1);
	run(&mut pages, &mut instances, &mut lods);
	assert_ne!(
		pages.entry(center_slot_l0) & PAGE_ALLOCATED,
		0,
		"remaining hidden across LOD changes must not invalidate pages"
	);

	// The visible billboard must not enter the page cache as a second caster.
	write_instance(&mut instances, 0.0, 2);
	instances.write(material.clone(), Value::U32(1 << 15)).unwrap();
	run(&mut pages, &mut instances, &mut lods);
	assert_ne!(pages.entry(center_slot_l0) & PAGE_ALLOCATED, 0);
	instances.write(material, Value::U32(0)).unwrap();

	// A 12.5 cm grass clump spans 32 texels at L2, 16 at L3, 8 at L4 and 4 at L5.
	// Its appearance must invalidate both fallback levels without touching the next coarser page.
	write_lod(&mut lods, 2, [-0.03125; 3], [0.0625; 3], 0.0625, 0.0, u32::MAX);
	for level in 2..=5 {
		let slot = level * LEVEL_SLOTS;
		pages.set_entry(slot, PAGE_ALLOCATED | (level - 2));
		pages.set_owner(level - 2, OWNER_ALLOCATED | slot);
	}
	write_instance(&mut instances, 0.0, 2);
	run(&mut pages, &mut instances, &mut lods);
	for level in 2..=5 {
		assert_eq!(
			pages.entry(level * LEVEL_SLOTS) & PAGE_ALLOCATED != 0,
			level == 5,
			"level {level}"
		);
	}
}
