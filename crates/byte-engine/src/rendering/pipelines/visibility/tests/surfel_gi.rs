//! BESL VM tests for surfel GI passes on small pools (grid, economy, ray grants, validation, sort, shade, integration, resolve, filters).

use besl::vm::{
	AccelerationStructure, BottomLevelStructure, Buffer, DescriptorBindings, ExecutableProgram, Instance, Lane, Place,
	RayTracingPipeline, Texture, Value,
};
use half::f16;

use super::{
	SSGI_WALL_NORMAL, TILE_WORKGROUP_SIZE, TILE_WORKGROUP_WIDTH, asset_program, read_u32, run_workgroup,
	run_workgroup_containing, screen_view_buffer, ssgi_projection, ssgi_ray_at,
};
use crate::rendering::shaders::shader_vm_test::{
	IDENTITY_MATRIX, assert_rgba_close, asset_source, column_major, compile, empty_image, rgba, with_engine_modules,
};

const GUIDE_CELLS: usize = 64;
const DEPTH_CELLS: usize = 16;
const CAPACITY: u32 = 128;
const CELL_COUNT: u32 = 262_144;
const LISTING_LIMIT: u32 = 32;
const SCAN_GROUP_ELEMENTS: u32 = 1024;
const WORKGROUP_SIZE: u32 = 256;
const NO_SURFEL: u32 = u32::MAX;
const SLOT_MASK: u32 = (1 << 24) - 1;
const ENTRY_OWN_CELL: u32 = 1 << 31;
const TTL: u32 = 500;
const KILL: u32 = 255;
const RAY_BUDGET: u32 = 1024;
const SETTLED_RAYS: u32 = 4;
const YOUNG_RAYS: u32 = 32;
const MATURE_RAYS: f32 = 128.0;
const WARM_UP_RAYS: f32 = 512.0;
const SETTLED_RECEIVED: f32 = 1000.0;
const GRID_LANES: u32 = 4;
const MAX_HIT_SPAWNS: usize = 64;
const HIT_RANK_BITS: u32 = 20;
const NEAR_RADIUS: f32 = 0.24;
const LOOKUP_SCALE: f32 = 1.25;
const RESOLVE_EXTENT: u32 = 8;
const WALL_DEPTH: f32 = 1.0;
const WALL_NORMAL: [f32; 3] = [0.0, 0.0, -1.0];
const UP: [f32; 3] = [0.0, 1.0, 0.0];

fn reconstruct_covered_face(geometric: [f32; 3], stored: [f32; 4]) -> [f32; 4] {
	use super::super::materials::shader_generator::{
		INDIRECT_DIFFUSE_SOURCE_POSITION_SOURCE, SAMPLE_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE, SSGI_STORED_NORMAL_SOURCE,
		SSGI_SURFACE_WEIGHT_SOURCE, WEIGH_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE,
	};
	let source = format!(
		r#"
		use ::byte_engine::rendering::visibility::layouts::material_evaluation::*;
		{SSGI_STORED_NORMAL_SOURCE}
		{SSGI_SURFACE_WEIGHT_SOURCE}
		{INDIRECT_DIFFUSE_SOURCE_POSITION_SOURCE}
		{WEIGH_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE}
		{SAMPLE_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE}
		ReconstructionResult: struct {{ light: vec4f }}
		results: descriptor<{{ type: ReconstructionResult, binding: 0, access: write, memory: device }}>;
		main: fn (material_evaluation: MaterialEvaluation) -> void {{
			results.light = sample_screen_space_indirect_diffuse(
				material_evaluation, vec2u(16, 16), vec2u(32, 32), vec3f(0.0, 0.0, 1.0),
				vec3f({}, {}, {}), true
			);
		}}
		"#,
		geometric[0], geometric[1], geometric[2],
	);
	let program = compile(&besl::lex(&besl::Builtins::new(), with_engine_modules(source.leak())).expect("link"));
	let mut view = program.buffer("half_resolution_view");
	view.write("pixel_to_ray_mul", Value::Vec2F([0.01, -0.01])).expect("mul");
	view.write("pixel_to_ray_add", Value::Vec2F([-0.075, 0.075])).expect("add");
	let mut depth = Texture::from_texels(16, 16, &[[1.0, 0.0, 0.0, 1.0]; 256]);
	let mut normals = Texture::from_texels(16, 16, &[stored; 256]);
	let mut history = Texture::from_texels(16, 16, &[[0.3125, 0.15625, 0.0625, 1.0]; 256]);
	let mut result = program.buffer("results");
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("half_resolution_view", &mut view);
	descriptors.bind_texture("depth_pyramid", &mut depth);
	descriptors.bind_texture("indirect_diffuse_normals", &mut normals);
	descriptors.bind_texture("indirect_diffuse_history", &mut history);
	descriptors.bind_buffer("results", &mut result);
	crate::rendering::shaders::shader_vm_test::run_at(&program, &mut descriptors, [0, 0]);
	result.read_as::<[f32; 4]>("light").expect("light")
}

#[test]
fn surfel_reconstruction_keeps_the_light_of_a_covered_surface() {
	for (geometric, stored) in [
		(WALL_NORMAL, SSGI_WALL_NORMAL),
		(UP, SSGI_WALL_NORMAL),
		(WALL_NORMAL, [0.0, 1.0, 0.0, 0.0]),
	] {
		assert_rgba_close(
			reconstruct_covered_face(geometric, stored),
			[0.3125, 0.15625, 0.0625, 1.0],
			0.001,
		);
	}
}

struct SurfelPasses {
	count: ExecutableProgram,
	scan_groups: ExecutableProgram,
	scan_partials: ExecutableProgram,
	scan_add: ExecutableProgram,
	scatter: ExecutableProgram,
	validate: ExecutableProgram,
	sort_scan: ExecutableProgram,
	sort_scatter: ExecutableProgram,
	integrate: ExecutableProgram,
	allocate_hits: ExecutableProgram,
}

impl SurfelPasses {
	fn new() -> Self {
		Self {
			count: asset!("surfel-count.besl"),
			scan_groups: asset!("surfel-scan-groups.besl"),
			scan_partials: asset!("surfel-scan-partials.besl"),
			scan_add: asset!("surfel-scan-add.besl"),
			scatter: asset!("surfel-scatter.besl"),
			validate: asset!("surfel-validate.besl"),
			sort_scan: asset!("ray-hit-sort-scan.besl"),
			sort_scatter: asset!("ray-hit-sort-scatter.besl"),
			integrate: asset!("surfel-integrate.besl"),
			allocate_hits: asset!("surfel-allocate-hits.besl"),
		}
	}

	fn run_grid(&self, set: &mut SurfelSet) {
		let scan_threads = scan_group_count() * WORKGROUP_SIZE;
		dispatch(&self.count, set, CAPACITY * GRID_LANES);
		dispatch(&self.scan_groups, set, scan_threads);
		dispatch(&self.scan_partials, set, WORKGROUP_SIZE);
		dispatch(&self.scan_add, set, scan_threads);
		dispatch(&self.scatter, set, CAPACITY * GRID_LANES);
	}

	fn validate(&self, set: &mut SurfelSet, scene: &AccelerationStructure, frame_index: u32) {
		set.parameters
			.write("frame_index", Value::U32(frame_index))
			.expect("frame_index");
		let lanes: Vec<_> = (0..WORKGROUP_SIZE)
			.map(|lane| Lane {
				thread_idx: lane,
				thread_id: [lane, 0],
				..Lane::default()
			})
			.collect();
		let mut descriptors = self.validate.bindings();
		set.bind(&self.validate, &mut descriptors);
		descriptors.bind_acceleration_structure("scene_structure", scene);
		run_workgroup(&self.validate, descriptors, &lanes);
	}
}

fn scan_group_count() -> u32 {
	(CELL_COUNT + CAPACITY * 2 + 1).div_ceil(SCAN_GROUP_ELEMENTS)
}

fn dispatch(program: &ExecutableProgram, set: &mut SurfelSet, threads: u32) {
	for group in 0..threads.div_ceil(WORKGROUP_SIZE) {
		let lanes: Vec<_> = (0..WORKGROUP_SIZE)
			.map(|lane| Lane {
				thread_idx: lane,
				thread_id: [group * WORKGROUP_SIZE + lane, 0],
				threadgroup_position: group,
				..Lane::default()
			})
			.collect();
		let mut descriptors = program.bindings();
		set.bind(program, &mut descriptors);
		run_workgroup(program, descriptors, &lanes);
	}
}

struct SurfelSet {
	parameters: Buffer,
	records: Buffer,
	states: Buffer,
	free: Buffer,
	pool: Buffer,
	cells: Buffer,
	scan: Buffer,
	partials: Buffer,
	entries: Buffer,
	ray_wants: Buffer,
	irradiance: Buffer,
	rays: Buffer,
	ray_results: Buffer,
	hit_keys: Buffer,
	hit_sort: Buffer,
	sorted_hits: Buffer,
	guides: Buffer,
	depths: Buffer,
	clearances: Buffer,
	hit_spawns: Buffer,
	environment_radiance: Texture,
}

impl SurfelSet {
	fn new(passes: &SurfelPasses) -> Self {
		let cap = CAPACITY as usize;
		let groups = scan_group_count() as usize;
		let arr = |p: &ExecutableProgram, n: &str, len: usize| p.array_buffer(n, len);
		let mut parameters = passes.count.buffer("surfel_parameters");
		for (m, v) in [
			("grid_origin", Value::Vec3F([0.0; 3])),
			("surfel_capacity", Value::U32(CAPACITY)),
			("camera_position", Value::Vec3F([0.0; 3])),
			("ray_budget", Value::U32(RAY_BUDGET)),
			("exposure", Value::F32(1.0)),
			("previous_exposure", Value::F32(1.0)),
			("environment_intensity", Value::F32(1.0)),
		] {
			parameters.write(m, v).expect(m);
		}
		Self {
			parameters,
			records: arr(&passes.count, "surfel_records", cap),
			states: arr(&passes.count, "surfel_states", cap),
			free: arr(&passes.count, "surfel_free", cap),
			pool: passes.count.buffer("surfel_pool"),
			cells: passes.count.buffer("surfel_cells"),
			scan: arr(&passes.count, "surfel_scan", groups * SCAN_GROUP_ELEMENTS as usize),
			partials: arr(&passes.scan_groups, "surfel_scan_partials", groups),
			entries: arr(&passes.scatter, "surfel_cell_entries", cap * LISTING_LIMIT as usize),
			ray_wants: arr(&passes.count, "surfel_ray_wants", cap * 2),
			irradiance: arr(&passes.integrate, "surfel_irradiance", cap),
			rays: arr(&passes.scatter, "surfel_rays", RAY_BUDGET as usize),
			ray_results: arr(&passes.integrate, "surfel_ray_results", RAY_BUDGET as usize),
			hit_keys: arr(&passes.sort_scatter, "ray_hit_keys", RAY_BUDGET as usize),
			hit_sort: passes.sort_scan.buffer("ray_hit_sort"),
			sorted_hits: arr(&passes.sort_scatter, "ray_sorted_hits", RAY_BUDGET as usize),
			guides: arr(&passes.integrate, "surfel_guides", cap * GUIDE_CELLS),
			depths: arr(&passes.integrate, "surfel_depths", cap * DEPTH_CELLS),
			clearances: arr(&passes.integrate, "surfel_clearances", cap),
			hit_spawns: arr(&passes.allocate_hits, "surfel_hit_spawns", MAX_HIT_SPAWNS),
			environment_radiance: Texture::from_texels(1, 1, &[[0.0; 4]]),
		}
	}

	fn bind<'a>(&'a mut self, program: &ExecutableProgram, descriptors: &mut DescriptorBindings<'a>) {
		for (name, buffer) in [
			("surfel_parameters", &mut self.parameters),
			("surfel_records", &mut self.records),
			("surfel_states", &mut self.states),
			("surfel_free", &mut self.free),
			("surfel_pool", &mut self.pool),
			("surfel_cells", &mut self.cells),
			("surfel_scan", &mut self.scan),
			("surfel_scan_partials", &mut self.partials),
			("surfel_cell_entries", &mut self.entries),
			("surfel_ray_wants", &mut self.ray_wants),
			("surfel_irradiance", &mut self.irradiance),
			("surfel_rays", &mut self.rays),
			("surfel_ray_results", &mut self.ray_results),
			("ray_hit_keys", &mut self.hit_keys),
			("ray_hit_sort", &mut self.hit_sort),
			("ray_sorted_hits", &mut self.sorted_hits),
			("surfel_guides", &mut self.guides),
			("surfel_depths", &mut self.depths),
			("surfel_clearances", &mut self.clearances),
			("surfel_hit_spawns", &mut self.hit_spawns),
		] {
			if let Some(slot) = program.slot(name) {
				descriptors.bind_buffer(slot, buffer);
			}
		}
		if let Some(slot) = program.slot("surfel_environment_specular") {
			descriptors.bind_texture(slot, &mut self.environment_radiance);
		}
	}

	fn guide(&self, slot: u32) -> Vec<f32> {
		(0..GUIDE_CELLS)
			.map(|c| match self.guides.read(slot as usize * GUIDE_CELLS + c) {
				Ok(Value::F16(v)) => v.to_f32(),
				v => panic!("guide cell: {v:?}"),
			})
			.collect()
	}

	fn depth(&self, slot: u32, cell: usize) -> [f32; 4] {
		vec4(self.depths.read(slot as usize * DEPTH_CELLS + cell).expect("depth"))
	}

	fn set_depths(&mut self, slot: u32, distance: f32) {
		for cell in 0..DEPTH_CELLS {
			self.depths
				.write(slot as usize * DEPTH_CELLS + cell, Value::Vec4F(moments(distance)))
				.expect("depth");
		}
	}

	fn place(&mut self, slot: u32, position: [f32; 3], normal: [f32; 3]) {
		for (m, v) in [
			("position", Value::Vec3F(position)),
			("radius", Value::F32(surfel_radius(position))),
			("normal", Value::U32(encode_normal(normal))),
			("weight", Value::F32(1.0)),
			("irradiance", Value::Vec4F16([f16::ZERO; 4])),
		] {
			self.records.write(Place::from(slot as usize).member(m), v).expect(m);
		}
		for (m, v) in [("life", 1), ("touched", 0), ("cell", NO_SURFEL)] {
			self.set_state(slot, m, v);
		}
	}

	fn granted_rays(&self) -> Vec<(u32, u32)> {
		(0..(self.pool_count("priority_rays") + self.pool_count("regular_rays")) as usize)
			.map(|ray| {
				let r = read_u32(&self.rays, ray);
				(r & 0x00FF_FFFF, r >> 24)
			})
			.collect()
	}

	fn set_estimate(&mut self, slot: u32, member: &str, value: Value) {
		self.irradiance
			.write(Place::from(slot as usize).member(member), value)
			.expect(member);
	}

	fn estimate(&self, slot: u32, member: &str) -> Value {
		self.irradiance.read(Place::from(slot as usize).member(member)).expect(member)
	}

	fn set_record(&mut self, slot: u32, member: &str, value: Value) {
		self.records
			.write(Place::from(slot as usize).member(member), value)
			.expect(member);
	}

	fn set_state(&mut self, slot: u32, member: &str, value: u32) {
		self.states
			.write(Place::from(slot as usize).member(member), Value::U32(value))
			.expect(member);
	}

	fn state(&self, slot: u32, member: &str) -> u32 {
		match self.states.read(Place::from(slot as usize).member(member)).expect(member) {
			Value::U32(v) => v,
			v => panic!("state {member}: {v:?}"),
		}
	}

	fn record(&self, slot: u32, member: &str) -> Value {
		self.records.read(Place::from(slot as usize).member(member)).expect(member)
	}

	fn pool_count(&self, member: &str) -> u32 {
		self.pool.read_as::<u32>(member).expect(member)
	}

	fn set_pool_count(&mut self, member: &str, value: u32) {
		self.pool.write(member, Value::U32(value)).expect(member);
	}

	fn free_slots(&self) -> Vec<u32> {
		(0..self.pool_count("free_count") as usize)
			.map(|i| read_u32(&self.free, i))
			.collect()
	}

	fn listed(&self, cell: u32) -> Vec<u32> {
		self.entries_of(cell).map(|e| e & SLOT_MASK).collect()
	}

	fn listed_as_own(&self, cell: u32) -> Vec<u32> {
		self.entries_of(cell)
			.filter(|e| e & ENTRY_OWN_CELL != 0)
			.map(|e| e & SLOT_MASK)
			.collect()
	}

	fn entries_of(&self, cell: u32) -> impl Iterator<Item = u32> + '_ {
		let start = read_u32(&self.scan, cell as usize);
		let end = read_u32(&self.scan, cell as usize + 1);
		(start..end).map(|e| read_u32(&self.entries, e as usize))
	}

	fn settle(&mut self, slot: u32) {
		self.set_estimate(slot, "rays", Value::F32(SETTLED_RECEIVED));
	}

	fn cell_count(&self, cell: u32) -> u32 {
		match self.cells.read(Place::from("counts").at(cell as usize)).expect("cell count") {
			Value::U32(v) => v,
			v => panic!("cell count: {v:?}"),
		}
	}
}

fn surfel_radius(position: [f32; 3]) -> f32 {
	NEAR_RADIUS * (length(position) / 3.2).max(1.0)
}

fn cell_of(position: [f32; 3]) -> u32 {
	let cell = position.map(|c| (c / 0.2).floor());
	let reach = cell.iter().fold(0.0f32, |r, c| r.max((c + 0.5).abs()));
	let cascade = (reach / 16.0).log2().max(0.0).ceil().min(7.0) as u32;
	let scale = (1u32 << cascade) as f32;
	let [x, y, z] = cell.map(|c| ((c / scale).floor() + 16.0).clamp(0.0, 31.0) as u32);
	x + y * 32 + z * 32 * 32 + cascade * 32 * 32 * 32
}

fn encode_normal(normal: [f32; 3]) -> u32 {
	let l1 = normal.iter().map(|c| c.abs()).sum::<f32>();
	let mut p = [normal[0] / l1, normal[1] / l1];
	if normal[2] < 0.0 {
		let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
		p = [(1.0 - p[1].abs()) * sign(p[0]), (1.0 - p[0].abs()) * sign(p[1])];
	}
	let q = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
	q(p[0]) | (q(p[1]) << 16)
}

fn moments(d: f32) -> [f32; 4] {
	[d, d.powi(2), d.powi(3), d.powi(4)]
}

fn length(v: [f32; 3]) -> f32 {
	v.iter().map(|c| c * c).sum::<f32>().sqrt()
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
	length([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	]
}

fn disc_points(center: [f32; 3], normal: [f32; 3], radius: f32) -> [[f32; 3]; 5] {
	let axis = if normal[0].abs() < 0.9 {
		[1.0, 0.0, 0.0]
	} else {
		[0.0, 1.0, 0.0]
	};
	let first = cross(normal, axis);
	let first = first.map(|c| c / length(first));
	let second = cross(normal, first);
	let along = |d: [f32; 3], s: f32| std::array::from_fn(|a| center[a] + d[a] * s);
	[
		center,
		along(first, radius),
		along(first, -radius),
		along(second, radius),
		along(second, -radius),
	]
}

#[test]
fn surfel_grid_lists_every_cell_a_lookup_weighs_a_surfel_in_and_leaves_counts_zero() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let surfels = [
		(0, [0.5, 0.05, 0.5], UP),
		(1, [0.6, 0.05, 0.5], UP),
		(2, [0.5, 0.05, 0.9], [0.0, 0.0, 1.0]),
		(5, [12.75, 0.05, 0.5], UP),
	];
	for (slot, pos, norm) in surfels {
		set.place(slot, pos, norm);
	}
	set.place(3, [0.55, 0.05, 0.5], UP);
	set.set_state(3, "life", 0);

	for frame in 0..2 {
		passes.run_grid(&mut set);
		for (slot, pos, norm) in surfels {
			let mut points = disc_points(pos, norm, 0.3 * surfel_radius(pos)).to_vec();
			if slot != 5 {
				points.extend(disc_points(pos, norm, 0.95 * LOOKUP_SCALE * surfel_radius(pos)));
				points.push(std::array::from_fn(|a| pos[a] + norm[a] * 0.2));
			}
			for pt in points {
				let listed = set.listed(cell_of(pt));
				assert!(
					listed.contains(&slot),
					"frame {frame}: cell of {pt:?} missing {slot}: {listed:?}"
				);
			}
		}
		assert_eq!(set.pool_count("last_alive"), surfels.len() as u32, "frame {frame}");
	}

	let (_, pos, norm) = surfels[3];
	let cascades = disc_points(pos, norm, 0.3 * surfel_radius(pos)).map(|p| cell_of(p) / 32_768);
	assert!(cascades.contains(&2) && cascades.contains(&3), "{cascades:?}");
	for cell in 0..CELL_COUNT {
		assert_eq!(set.cell_count(cell), 0, "cell {cell}");
		let listed = set.listed(cell);
		let mut distinct = listed.clone();
		distinct.sort_unstable();
		distinct.dedup();
		assert_eq!(distinct.len(), listed.len(), "dup in cell {cell}: {listed:?}");
		assert!(
			listed.iter().all(|s| surfels.iter().any(|(live, ..)| live == s)),
			"free in cell {cell}: {listed:?}"
		);
	}
}

mod filtering;
mod grid;
mod integration;
mod lifecycle;
mod resolve_and_shade;

use grid::*;
use integration::*;
use lifecycle::*;
use resolve_and_shade::*;
