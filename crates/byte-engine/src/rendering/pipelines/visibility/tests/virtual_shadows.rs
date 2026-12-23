//! BESL VM tests for virtual shadow map page passes and receiver level selection.

use besl::vm::{Buffer, DescriptorBindings, ExecutableProgram, Lane, Place, Texture, Value};

use super::super::shadows::virtual_shadows::{VIRTUAL_SHADOW_LEVELS, VIRTUAL_SHADOW_ORIGIN_BIAS, VIRTUAL_SHADOW_PAGES};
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
const PAGE_DIRTY: u32 = 1 << 28;
const PAGE_VISITED: u32 = 1 << 27;
const OWNER_ALLOCATED: u32 = 1 << 31;
const OWNER_VISITED: u32 = 1 << 29;

const BUFFERS: [(&str, Option<usize>); 11] = [
	("page_table", None),
	("page_owners", None),
	("page_origins", None),
	("requests", None),
	("page_lists", None),
	("dispatches", None),
	("page_hierarchy", Some(16 * HIERARCHY_ENTRIES)),
	("page_cells", Some(4 * 256)),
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
			descriptors.bind_texture(slot, &mut self.pool);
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
			.write(Place::from("slots").at(i), Value::U32(slot))
			.expect("slot");
	}
	pages
		.get_mut("requests")
		.write("count", Value::U32(requested.len() as u32))
		.expect("count");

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
fn the_page_hierarchy_ors_dirty_pages_up_to_its_root() {
	let hierarchy = program("virtual-shadow-hierarchy.besl");
	let mut pages = Pages::new(&[&hierarchy]);
	pages.set_origin(1, [ORIGIN_BIAS + 3, ORIGIN_BIAS, ORIGIN_BIAS + 3, ORIGIN_BIAS]);
	pages.set_entry(LEVEL_SLOTS + 7 * PAGES + 8, PAGE_ALLOCATED | PAGE_DIRTY);
	pages.set_entry(LEVEL_SLOTS + 20 * PAGES + 20, PAGE_ALLOCATED);
	pages.set_entry(LEVEL_SLOTS + 25 * PAGES + 25, PAGE_DIRTY);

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
		let (x, y) = (5 >> mip, 7 >> mip);
		for entry in 0..side * side {
			let expected = u32::from(entry == y * side + x);
			assert_eq!(
				read_u32(pages.get("page_hierarchy"), HIERARCHY_ENTRIES + offset + entry),
				expected,
				"mip {mip} entry {entry}"
			);
		}
	}
	assert!((0..HIERARCHY_ENTRIES).all(|e| read_u32(pages.get("page_hierarchy"), e) == 0));
}
