//! Runs the surfel GI passes in the BESL VM on small pools: the grid, the economy, the ray grants, the support check,
//! the hit sort, the shade pass, the estimate update, the allocators, the resolve and its temporal accumulation, and
//! the spatial pass.
//!
//! Every fixture centers the grid and the camera on the origin, so the cascades follow the Reference's grid rule
//! directly.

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

/// Each surfel's guide cells and radial depth cells.
const GUIDE_CELLS: usize = 64;
const DEPTH_CELLS: usize = 16;

/// The pool slots of the fixture pools. The passes read the capacity from the parameters, so a small pool works.
const CAPACITY: u32 = 128;
/// 8 cascades of 32 × 32 × 32 cells.
const CELL_COUNT: u32 = 262_144;
/// The most cells the grid lists one surfel in.
const LISTING_LIMIT: u32 = 32;
const SCAN_GROUP_ELEMENTS: u32 = 1024;
/// The workgroup of every one-dimensional surfel pass.
const WORKGROUP_SIZE: u32 = 256;
const NO_SURFEL: u32 = u32::MAX;
/// The bits of a cell entry that name its surfel's slot.
const SLOT_MASK: u32 = (1 << 24) - 1;
/// The flag of a cell entry in the cell that holds its surfel's center.
const ENTRY_OWN_CELL: u32 = 1 << 31;
const TTL: u32 = 500;
const KILL: u32 = 255;
/// The fixture pools' ray budget, which covers every young surfel of [`CAPACITY`]'s worth of tests.
const RAY_BUDGET: u32 = 1024;
/// The rays a settled surfel traces each frame, and a young one.
const SETTLED_RAYS: u32 = 4;
const YOUNG_RAYS: u32 = 32;
/// A surfel that received this many rays is mature: lookups fully trust it.
const MATURE_RAYS: f32 = 128.0;
/// A surfel traces [`YOUNG_RAYS`] a frame until it received this many rays, and [`SETTLED_RAYS`] after.
const WARM_UP_RAYS: f32 = 512.0;
/// The rays the fixtures' settled surfels have received, well past [`WARM_UP_RAYS`].
const SETTLED_RECEIVED: f32 = 1000.0;
/// The threads that walk one surfel's cells in the count pass and the scatter. Matches `SURFEL_GRID_LANES` in
/// `layouts/surfel_gi.besl`.
const GRID_LANES: u32 = 4;
/// The most spawn requests rays' hits make in a frame.
const MAX_HIT_SPAWNS: usize = 64;
/// A hit's sort key keeps its rank among the hits on its material in this many low bits.
const HIT_RANK_BITS: u32 = 20;
/// A surfel's radius within 3.2 m of the camera.
const NEAR_RADIUS: f32 = 0.24;
/// Lookups weigh a surfel out to this multiple of its radius.
const LOOKUP_SCALE: f32 = 1.25;
/// The resolve fixtures' half-resolution image: one 8x8 resolve workgroup, and one spawn tile.
const RESOLVE_EXTENT: u32 = 8;
/// The distance from the camera to the wall the resolve fixtures see.
const WALL_DEPTH: f32 = 1.0;
/// The normal of the wall, which faces the camera.
const WALL_NORMAL: [f32; 3] = [0.0, 0.0, -1.0];
const UP: [f32; 3] = [0.0, 1.0, 0.0];

/// Runs the production material reconstruction of ray-traced light against a covered planar face at half resolution,
/// testing the taps against the pixel's geometric normal `geometric`.
fn reconstruct_covered_face(geometric: [f32; 3], stored: [f32; 4]) -> [f32; 4] {
	let builtins = besl::Builtins::new();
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
				material_evaluation,
				vec2u(16, 16), vec2u(32, 32), vec3f(0.0, 0.0, 1.0),
				vec3f({}, {}, {}), true
			);
		}}
		"#,
		geometric[0], geometric[1], geometric[2],
	);
	let program = compile(&besl::lex(&builtins, with_engine_modules(source.leak())).expect("reconstruction shader"));
	let mut view = program.buffer("half_resolution_view");
	view.write("pixel_to_ray_mul", Value::Vec2F([0.01, -0.01]))
		.expect("view scale");
	view.write("pixel_to_ray_add", Value::Vec2F([-0.075, 0.075]))
		.expect("view offset");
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
	result.read_as::<[f32; 4]>("light").expect("reconstructed light")
}

/// Verifies a covered surface keeps its GI and occlusion:
///
/// - A face whose triangle plane matches the texels the resolve stored, as an ornamental facet's does even where its
///   smoothed vertex normal lies outside the reconstruction's normal gate, as the native lion census measured.
/// - A surface that no history texel matches, such as a rod or a bevel thinner than a texel, which takes the nearest
///   tap's light and hit fraction. An empty result would count every ray as missed and show the unoccluded sky's
///   reflection as a thin white line.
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

/// The frame-wide surfel passes, in the order a frame records them.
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

	/// Runs one frame of the grid: the economy and cell counts, the three scan passes, and the scatter.
	fn run_grid(&self, set: &mut SurfelSet) {
		let scan_threads = scan_group_count() * WORKGROUP_SIZE;
		dispatch(&self.count, set, CAPACITY * GRID_LANES);
		dispatch(&self.scan_groups, set, scan_threads);
		dispatch(&self.scan_partials, set, WORKGROUP_SIZE);
		dispatch(&self.scan_add, set, scan_threads);
		dispatch(&self.scatter, set, CAPACITY * GRID_LANES);
	}

	/// Runs the support check of frame `frame_index` against `scene`, one thread per eight pool slots.
	fn validate(&self, set: &mut SurfelSet, scene: &AccelerationStructure, frame_index: u32) {
		set.parameters
			.write("frame_index", Value::U32(frame_index))
			.expect("frame index");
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

/// The scan's workgroups: every cell, every slot's wanted priority and regular rays, and the grand total, 1024 elements
/// per workgroup.
fn scan_group_count() -> u32 {
	(CELL_COUNT + CAPACITY * 2 + 1).div_ceil(SCAN_GROUP_ELEMENTS)
}

/// Runs `program` over `threads` threads in workgroups of [`WORKGROUP_SIZE`] lanes, as the frame dispatches the
/// one-dimensional surfel passes.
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

/// One frame-wide surfel set in VM memory, for a grid and a camera at the origin.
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
	/// The environment's specular levels, the same in every direction.
	environment_radiance: Texture,
}

impl SurfelSet {
	/// Creates an empty pool of [`CAPACITY`] slots, laid out as `passes` declare it.
	fn new(passes: &SurfelPasses) -> Self {
		let capacity = CAPACITY as usize;
		let groups = scan_group_count() as usize;
		let array = |program: &ExecutableProgram, name: &str, element_count: usize| program.array_buffer(name, element_count);
		let mut parameters = passes.count.buffer("surfel_parameters");
		for (member, value) in [
			("grid_origin", Value::Vec3F([0.0; 3])),
			("surfel_capacity", Value::U32(CAPACITY)),
			("camera_position", Value::Vec3F([0.0; 3])),
			("ray_budget", Value::U32(RAY_BUDGET)),
			("exposure", Value::F32(1.0)),
			("previous_exposure", Value::F32(1.0)),
			("environment_intensity", Value::F32(1.0)),
		] {
			parameters.write(member, value).expect("surfel parameters");
		}
		Self {
			parameters,
			records: array(&passes.count, "surfel_records", capacity),
			states: array(&passes.count, "surfel_states", capacity),
			free: array(&passes.count, "surfel_free", capacity),
			pool: passes.count.buffer("surfel_pool"),
			cells: passes.count.buffer("surfel_cells"),
			// The group pass writes whole groups, so the scan holds every element of its last group.
			scan: array(&passes.count, "surfel_scan", groups * SCAN_GROUP_ELEMENTS as usize),
			partials: array(&passes.scan_groups, "surfel_scan_partials", groups),
			entries: array(&passes.scatter, "surfel_cell_entries", capacity * LISTING_LIMIT as usize),
			// Each slot's wanted priority rays, then its wanted regular rays.
			ray_wants: array(&passes.count, "surfel_ray_wants", capacity * 2),
			irradiance: array(&passes.integrate, "surfel_irradiance", capacity),
			rays: array(&passes.scatter, "surfel_rays", RAY_BUDGET as usize),
			ray_results: array(&passes.integrate, "surfel_ray_results", RAY_BUDGET as usize),
			hit_keys: array(&passes.sort_scatter, "ray_hit_keys", RAY_BUDGET as usize),
			hit_sort: passes.sort_scan.buffer("ray_hit_sort"),
			sorted_hits: array(&passes.sort_scatter, "ray_sorted_hits", RAY_BUDGET as usize),
			guides: array(&passes.integrate, "surfel_guides", capacity * GUIDE_CELLS),
			depths: array(&passes.integrate, "surfel_depths", capacity * DEPTH_CELLS),
			clearances: array(&passes.integrate, "surfel_clearances", capacity),
			hit_spawns: array(&passes.allocate_hits, "surfel_hit_spawns", MAX_HIT_SPAWNS),
			environment_radiance: Texture::from_texels(1, 1, &[[0.0; 4]]),
		}
	}

	/// Binds the set's resources that `program` declares. Each pass takes only some of the set's layers, at its own set
	/// positions, so the descriptors are looked up by name in the pass.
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

	/// Returns the guide cells of `slot`.
	fn guide(&self, slot: u32) -> Vec<f32> {
		(0..GUIDE_CELLS)
			.map(|cell| match self.guides.read(slot as usize * GUIDE_CELLS + cell) {
				Ok(Value::F16(value)) => value.to_f32(),
				value => panic!("Unexpected guide cell: {value:?}."),
			})
			.collect()
	}

	/// Returns the radial depth cell `cell` of `slot`.
	fn depth(&self, slot: u32, cell: usize) -> [f32; 4] {
		vec4(
			self.depths
				.read(slot as usize * DEPTH_CELLS + cell)
				.expect("radial depth cell"),
		)
	}

	/// Fills every radial depth cell of `slot` as if all its rays went `distance`.
	fn set_depths(&mut self, slot: u32, distance: f32) {
		for cell in 0..DEPTH_CELLS {
			self.depths
				.write(slot as usize * DEPTH_CELLS + cell, Value::Vec4F(moments(distance)))
				.expect("radial depth cell");
		}
	}

	/// Places a newly spawned surfel in `slot` that faces `normal`, fully trusted and without light. Its estimate holds
	/// no rays yet, so it traces as a young surfel.
	fn place(&mut self, slot: u32, position: [f32; 3], normal: [f32; 3]) {
		for (member, value) in [
			("position", Value::Vec3F(position)),
			("radius", Value::F32(surfel_radius(position))),
			("normal", Value::U32(encode_normal(normal))),
			("weight", Value::F32(1.0)),
			("irradiance", Value::Vec4F16([f16::ZERO; 4])),
		] {
			self.records
				.write(Place::from(slot as usize).member(member), value)
				.expect("surfel record");
		}
		for (member, value) in [("life", 1), ("touched", 0), ("cell", NO_SURFEL)] {
			self.set_state(slot, member, value);
		}
	}

	/// Returns the ray records the budget granted this frame, as (slot, sample) pairs in ray order.
	fn granted_rays(&self) -> Vec<(u32, u32)> {
		(0..(self.pool_count("priority_rays") + self.pool_count("regular_rays")) as usize)
			.map(|ray| {
				let record = read_u32(&self.rays, ray);
				(record & 0x00FF_FFFF, record >> 24)
			})
			.collect()
	}

	fn set_estimate(&mut self, slot: u32, member: &str, value: Value) {
		self.irradiance
			.write(Place::from(slot as usize).member(member), value)
			.expect("surfel estimate");
	}

	fn estimate(&self, slot: u32, member: &str) -> Value {
		self.irradiance
			.read(Place::from(slot as usize).member(member))
			.expect("surfel estimate")
	}

	fn set_record(&mut self, slot: u32, member: &str, value: Value) {
		self.records
			.write(Place::from(slot as usize).member(member), value)
			.expect("surfel record");
	}

	fn set_state(&mut self, slot: u32, member: &str, value: u32) {
		self.states
			.write(Place::from(slot as usize).member(member), Value::U32(value))
			.expect("surfel state");
	}

	fn state(&self, slot: u32, member: &str) -> u32 {
		match self
			.states
			.read(Place::from(slot as usize).member(member))
			.expect("surfel state")
		{
			Value::U32(value) => value,
			value => panic!("Unexpected surfel state value: {value:?}."),
		}
	}

	fn record(&self, slot: u32, member: &str) -> Value {
		self.records
			.read(Place::from(slot as usize).member(member))
			.expect("surfel record")
	}

	fn pool_count(&self, member: &str) -> u32 {
		self.pool.read_as::<u32>(member).expect("surfel pool count")
	}

	fn set_pool_count(&mut self, member: &str, value: u32) {
		self.pool.write(member, Value::U32(value)).expect("surfel pool count");
	}

	/// Returns the slots on the free stack, bottom first.
	fn free_slots(&self) -> Vec<u32> {
		(0..self.pool_count("free_count") as usize)
			.map(|index| read_u32(&self.free, index))
			.collect()
	}

	/// Returns the slots the grid lists in `cell`, in the order of its list.
	fn listed(&self, cell: u32) -> Vec<u32> {
		self.entries_of(cell).map(|entry| entry & SLOT_MASK).collect()
	}

	/// Returns the slots the grid lists in `cell` as the cell that holds their center.
	fn listed_as_own(&self, cell: u32) -> Vec<u32> {
		self.entries_of(cell)
			.filter(|entry| entry & ENTRY_OWN_CELL != 0)
			.map(|entry| entry & SLOT_MASK)
			.collect()
	}

	/// Returns the raw entries of `cell`'s list: slots, flagged in their own cell.
	fn entries_of(&self, cell: u32) -> impl Iterator<Item = u32> + '_ {
		let start = read_u32(&self.scan, cell as usize);
		let end = read_u32(&self.scan, cell as usize + 1);
		(start..end).map(|entry| read_u32(&self.entries, entry as usize))
	}

	/// Makes the surfel in `slot` settled: its estimate holds [`SETTLED_RECEIVED`] rays, so it traces [`SETTLED_RAYS`]
	/// a frame.
	fn settle(&mut self, slot: u32) {
		self.set_estimate(slot, "rays", Value::F32(SETTLED_RECEIVED));
	}

	fn cell_count(&self, cell: u32) -> u32 {
		match self
			.cells
			.read(Place::from("counts").at(cell as usize))
			.expect("surfel cell count")
		{
			Value::U32(value) => value,
			value => panic!("Unexpected surfel cell count: {value:?}."),
		}
	}
}

/// Returns the radius of a surfel at `position` for a camera at the origin: the near radius, growing past 3.2 m.
fn surfel_radius(position: [f32; 3]) -> f32 {
	NEAR_RADIUS * (length(position) / 3.2).max(1.0)
}

/// Returns the grid cell that holds `position`: the finest cascade that covers it, indexed x + 32y + 32²z + 32³c.
fn cell_of(position: [f32; 3]) -> u32 {
	let cell = position.map(|coordinate| (coordinate / 0.2).floor());
	let reach = cell.iter().fold(0.0f32, |reach, cell| reach.max((cell + 0.5).abs()));
	let cascade = (reach / 16.0).log2().max(0.0).ceil().min(7.0) as u32;
	let scale = (1u32 << cascade) as f32;
	let [x, y, z] = cell.map(|cell| ((cell / scale).floor() + 16.0).clamp(0.0, 31.0) as u32);
	x + y * 32 + z * 32 * 32 + cascade * 32 * 32 * 32
}

/// Packs a unit normal the way spawn requests carry it: two octahedral 16-bit coordinates.
fn encode_normal(normal: [f32; 3]) -> u32 {
	let length_l1 = normal.iter().map(|coordinate| coordinate.abs()).sum::<f32>();
	let mut projected = [normal[0] / length_l1, normal[1] / length_l1];
	if normal[2] < 0.0 {
		let sign = |value: f32| if value >= 0.0 { 1.0 } else { -1.0 };
		projected = [
			(1.0 - projected[1].abs()) * sign(projected[0]),
			(1.0 - projected[0].abs()) * sign(projected[1]),
		];
	}
	let quantize = |value: f32| ((value * 0.5 + 0.5).clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
	quantize(projected[0]) | (quantize(projected[1]) << 16)
}

/// Returns the first four moments of `distance`, as a radial depth cell holds them.
fn moments(distance: f32) -> [f32; 4] {
	[distance, distance.powi(2), distance.powi(3), distance.powi(4)]
}

fn length(vector: [f32; 3]) -> f32 {
	vector.iter().map(|coordinate| coordinate * coordinate).sum::<f32>().sqrt()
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

/// Returns a disc's center and four points `radius` from it along two directions in the disc's plane.
fn disc_points(center: [f32; 3], normal: [f32; 3], radius: f32) -> [[f32; 3]; 5] {
	let axis = if normal[0].abs() < 0.9 {
		[1.0, 0.0, 0.0]
	} else {
		[0.0, 1.0, 0.0]
	};
	let first = cross(normal, axis);
	let first = first.map(|coordinate| coordinate / length(first));
	let second = cross(normal, first);
	let along = |direction: [f32; 3], scale: f32| std::array::from_fn(|axis| center[axis] + direction[axis] * scale);
	[
		center,
		along(first, radius),
		along(first, -radius),
		along(second, radius),
		along(second, -radius),
	]
}

/// Verifies the grid lists every live surfel wherever a lookup weighs it: out to its lookup radius in its plane, and off
/// its plane as far as its squished distance reaches. It lists a surfel next to a cascade boundary around its center in
/// both cascades, never lists a free slot, and lists the same surfels again the next frame, because each frame's scan
/// leaves the counts at zero.
#[test]
fn surfel_grid_lists_every_cell_a_lookup_weighs_a_surfel_in_and_leaves_counts_zero() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let surfels = [
		(0, [0.5, 0.05, 0.5], UP),
		(1, [0.6, 0.05, 0.5], UP),
		(2, [0.5, 0.05, 0.9], [0.0, 0.0, 1.0]),
		// 12.75 m out, next to the boundary between cascades 2 and 3 at 12.8 m.
		(5, [12.75, 0.05, 0.5], UP),
	];
	for (slot, position, normal) in surfels {
		set.place(slot, position, normal);
	}
	// A free slot whose stale record lies among the live ones.
	set.place(3, [0.55, 0.05, 0.5], UP);
	set.set_state(3, "life", 0);

	for frame in 0..2 {
		passes.run_grid(&mut set);
		for (slot, position, normal) in surfels {
			// Lookups this far from the center read the surfel whatever the cell boundaries do.
			let mut points = disc_points(position, normal, 0.3 * surfel_radius(position)).to_vec();
			// The near surfels reach fewer cells than the grid lists one surfel in, so every point a lookup weighs them
			// at finds them: the edge of the lookup radius in their plane, and a point above it, whose squished distance
			// is 0.2 × (1 + 2 × 0.2) = 0.28 of the lookup radius's 0.3.
			if slot != 5 {
				points.extend(disc_points(position, normal, 0.95 * LOOKUP_SCALE * surfel_radius(position)));
				points.push(std::array::from_fn(|axis| position[axis] + normal[axis] * 0.2));
			}
			for point in points {
				let listed = set.listed(cell_of(point));
				assert!(
					listed.contains(&slot),
					"Frame {frame}: the cell of {point:?} should list surfel {slot}, but lists {listed:?}."
				);
			}
		}
		assert_eq!(set.pool_count("last_alive"), surfels.len() as u32, "frame {frame}");
	}

	// The boundary surfel's lookups above read cells of both cascades.
	let (_, position, normal) = surfels[3];
	let cascades = disc_points(position, normal, 0.3 * surfel_radius(position)).map(|point| cell_of(point) / 32_768);
	assert!(cascades.contains(&2) && cascades.contains(&3), "{cascades:?}");
	for cell in 0..CELL_COUNT {
		assert_eq!(set.cell_count(cell), 0, "cell {cell} should end the frame with a zero count");
		let listed = set.listed(cell);
		let mut distinct = listed.clone();
		distinct.sort_unstable();
		distinct.dedup();
		assert_eq!(distinct.len(), listed.len(), "cell {cell} lists a surfel twice: {listed:?}");
		assert!(
			listed.iter().all(|slot| surfels.iter().any(|(live, ..)| live == slot)),
			"cell {cell} lists a free slot: {listed:?}"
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
