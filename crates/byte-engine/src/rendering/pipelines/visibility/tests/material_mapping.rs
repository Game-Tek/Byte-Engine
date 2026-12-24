//! Tests of material counting, offsets, and pixel mapping.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ListKind {
	Pixels,
	Tiles(u8),
}

pub(super) const PIXELS: &str = "material_pixels";
pub(super) const TILES: &str = "material_tiles";
pub(super) const IDLE_THREADS: &str = "material_idle_threads";
pub(super) const TILE_CURSOR: &str = "material_tile_cursor";
pub(super) const PIXEL_CURSOR: &str = "material_pixel_cursor";
pub(super) const QUAD_WIDTH: u32 = 16;
pub(super) const QUAD_SIZE: usize = 256;
pub(super) const STALE_LIGHT: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
pub(super) const GTAO_NEAR: f32 = 0.1;
pub(super) const GTAO_FAR: f32 = 100.0;
pub(in super::super) const GTAO_DEPTH_NUMERATOR: f32 = GTAO_NEAR * GTAO_FAR / (GTAO_FAR - GTAO_NEAR);
pub(in super::super) const GTAO_DEPTH_OFFSET: f32 = GTAO_NEAR / (GTAO_FAR - GTAO_NEAR);

pub(super) fn read_slot(buffer: &besl::vm::Buffer, member: &str, slot: usize) -> u32 {
	buffer.read_as::<u32>(Place::from(member).at(slot)).expect("slot element")
}

pub(super) fn write_slot(buffer: &mut besl::vm::Buffer, member: &str, slot: usize, value: u32) {
	buffer
		.write(Place::from(member).at(slot), Value::U32(value))
		.expect("slot element");
}

fn slot_counts(counts: &besl::vm::Buffer, slot: usize) -> [u32; 3] {
	[TILES, PIXELS, IDLE_THREADS].map(|m| read_slot(counts, m, slot))
}

fn slot_cursors(scratch: &besl::vm::Buffer, slot: usize) -> [u32; 2] {
	[TILE_CURSOR, PIXEL_CURSOR].map(|m| read_slot(scratch, m, slot))
}

fn sorted_entries(mapping: &besl::vm::Buffer, range: std::ops::Range<usize>) -> Vec<[u16; 2]> {
	let mut entries: Vec<_> = range.map(|i| read_vec2u16(mapping, i)).collect();
	entries.sort_unstable();
	entries
}

pub(super) fn prepass(name: &str) -> ExecutableProgram {
	prepass_for(name, ListKind::Pixels)
}

pub(super) fn prepass_for(name: &str, kind: ListKind) -> ExecutableProgram {
	let material_evaluation = match kind {
		ListKind::Pixels => super::super::MaterialEvaluationMode::Pipelines,
		ListKind::Tiles(threshold) => super::super::MaterialEvaluationMode::PipelineTiles { threshold },
	};
	baked_asset(
		&crate::rendering::shaders::shader_vm_test::asset_source(&format!("visibility/{name}")),
		super::super::VisibilityFeatures {
			material_evaluation,
			subsurface: true,
			..Default::default()
		},
	)
}

pub(super) fn morton_tile(number: u32) -> [u32; 2] {
	let index = number % 64;
	let bits = |first: u32| (0..3).map(|bit| ((index >> (first + 2 * bit)) & 1) << bit).sum::<u32>();
	[(number / 64) * 8 + bits(0), bits(1)]
}

pub(super) fn run_material_count(
	program: &ExecutableProgram,
	tables: &mut PrepassTables,
	visibility_ids: &mut Texture,
	material_counts: &mut besl::vm::Buffer,
	group: u32,
) {
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(MESH_INSTANCES, &mut tables.mesh_instances);
	descriptors.bind_buffer(MATERIAL_EVALUATIONS, &mut tables.evaluations);
	descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut tables.work);
	descriptors.bind_buffer(MATERIAL_COUNT, material_counts);
	descriptors.bind_image(VISIBILITY, visibility_ids);
	run_workgroup_containing::<QUAD_SIZE>(program, descriptors, QUAD_WIDTH, [group * QUAD_WIDTH, 0]);
}

pub(super) fn count_pixels(
	program: &ExecutableProgram,
	tables: &mut PrepassTables,
	visibility_ids: &mut Texture,
) -> besl::vm::Buffer {
	let mut material_counts = program.buffer(MATERIAL_COUNT);
	run_material_count(program, tables, visibility_ids, &mut material_counts, 0);
	material_counts
}

pub(super) struct MappingRun {
	pixel_mapping: besl::vm::Buffer,
	motion_parameters: besl::vm::Buffer,
	images: [Texture; 5],
}

impl MappingRun {
	fn new(program: &ExecutableProgram, width: u32) -> Self {
		let images = std::array::from_fn(|_| Texture::from_texels(width, width, &vec![STALE_LIGHT; (width * width) as usize]));
		Self {
			pixel_mapping: program.buffer(PIXEL_MAPPING),
			motion_parameters: still_motion_parameters(program, width),
			images,
		}
	}

	fn run(
		&mut self,
		program: &ExecutableProgram,
		tables: &mut PrepassTables,
		material_offset_scratch: &mut besl::vm::Buffer,
		visibility_ids: &mut Texture,
		group: u32,
	) {
		let [lit, diffuse_radiance, subsurface_albedo, velocity, reactive] = &mut self.images;
		let mut descriptors = program.bindings();
		descriptors.bind_buffer(MESH_INSTANCES, &mut tables.mesh_instances);
		descriptors.bind_buffer(MATERIAL_EVALUATIONS, &mut tables.evaluations);
		descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut tables.work);
		descriptors.bind_buffer(MATERIAL_OFFSET_SCRATCH, material_offset_scratch);
		descriptors.bind_buffer(PIXEL_MAPPING, &mut self.pixel_mapping);
		descriptors.bind_image(VISIBILITY, visibility_ids);
		descriptors.bind_image(LIT, lit);
		descriptors.bind_image(DIFFUSE_RADIANCE_HISTORY, diffuse_radiance);
		descriptors.bind_image(SUBSURFACE_ALBEDO, subsurface_albedo);
		descriptors.bind_image("velocity_map", velocity);
		descriptors.bind_image("reactive_map", reactive);
		descriptors.bind_buffer("motion_parameters", &mut self.motion_parameters);
		run_workgroup_containing::<QUAD_SIZE>(program, descriptors, QUAD_WIDTH, [group * QUAD_WIDTH, 0]);
	}
}

fn still_motion_parameters(program: &ExecutableProgram, width: u32) -> besl::vm::Buffer {
	use math::{Degrees, Point, UnitVector};

	let camera =
		crate::rendering::View::new_perspective(Degrees::new(60.0), 1.0, 0.1, 100.0, Point::origin(), UnitVector::z_axis());
	let sink = crate::rendering::Sink::new(camera, utils::Extent::rectangle(width, width), 0);
	super::velocity::motion_parameter_buffer(
		program,
		super::super::render_pass::motion_parameters(&sink, camera, 1, true, true),
	)
}

pub(super) fn run_pixel_mapping(
	program: &ExecutableProgram,
	tables: &mut PrepassTables,
	material_offset_scratch: &mut besl::vm::Buffer,
	visibility_ids: &mut Texture,
	width: u32,
) -> (besl::vm::Buffer, [Texture; 5]) {
	let mut run = MappingRun::new(program, width);
	run.run(program, tables, material_offset_scratch, visibility_ids, 0);
	(run.pixel_mapping, run.images)
}

pub(super) struct PrepassTables {
	mesh_instances: besl::vm::Buffer,
	evaluations: besl::vm::Buffer,
	work: besl::vm::Buffer,
}

pub(super) fn mesh_materials(program: &ExecutableProgram, materials: impl IntoIterator<Item = u32>) -> PrepassTables {
	mesh_materials_in_evaluations(program, materials, |material| material)
}

pub(super) fn mesh_materials_in_evaluations(
	program: &ExecutableProgram,
	materials: impl IntoIterator<Item = u32>,
	evaluation: impl Fn(u32) -> u32,
) -> PrepassTables {
	let materials: Vec<_> = materials.into_iter().collect();
	let mesh_count = materials.len().max(FIXTURE_TABLE_LENGTH);
	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, mesh_count);
	let mut evaluations = program.buffer(MATERIAL_EVALUATIONS);
	for (mesh_index, material_index) in materials.into_iter().enumerate() {
		mesh_instances
			.write(Place::from(mesh_index).member("material"), Value::U32(material_index))
			.expect("mesh");
		evaluations
			.write(material_index as usize, Value::U32(evaluation(material_index)))
			.expect("evaluation");
	}
	PrepassTables {
		mesh_instances,
		evaluations,
		work: identity_work(program, mesh_count),
	}
}

pub(super) fn visibility_texture(width: u32, instance: impl Fn(usize) -> u32) -> Texture {
	let mut texture = Texture::new(width, width).expect("visibility fixture");
	for lane in 0..(width * width) as usize {
		texture
			.write_u32(
				[lane as u32 % width, lane as u32 / width],
				instance_visibility(instance(lane)),
			)
			.expect("visibility texel");
	}
	texture
}

pub(super) fn run_material_offset(
	program: &ExecutableProgram,
	material_counts: &mut besl::vm::Buffer,
) -> (besl::vm::Buffer, besl::vm::Buffer, besl::vm::Buffer) {
	let (mut offsets, mut scratch, mut dispatches) = (
		program.buffer(MATERIAL_OFFSET),
		program.buffer(MATERIAL_OFFSET_SCRATCH),
		program.buffer(MATERIAL_DISPATCH),
	);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(MATERIAL_COUNT, material_counts);
	descriptors.bind_buffer(MATERIAL_OFFSET, &mut offsets);
	descriptors.bind_buffer(MATERIAL_OFFSET_SCRATCH, &mut scratch);
	descriptors.bind_buffer(MATERIAL_DISPATCH, &mut dispatches);
	run_workgroup_containing::<256>(program, descriptors, 256, [0, 0]);
	(offsets, scratch, dispatches)
}

#[test]
pub(super) fn material_offset_scans_every_material_count() {
	let count = |m: usize| if m == 1 { 3840 * 2160 } else { (m * 37 % 300) as u32 };
	let tiles = |m: usize| if m > 1 && m % 2 == 1 { count(m) / 8 } else { 0 };
	let idle = |m: usize| if tiles(m) == 0 { 0 } else { (m * 53 % 400) as u32 };
	let program = prepass("material-offset.besl");
	let mut counts = program.buffer(MATERIAL_COUNT);
	for m in 0..super::super::layout::MAX_MATERIALS {
		write_slot(&mut counts, PIXELS, m, count(m) - tiles(m));
		write_slot(&mut counts, TILES, m, tiles(m));
		write_slot(&mut counts, IDLE_THREADS, m, idle(m));
	}
	let (offsets, scratch, dispatches) = run_material_offset(&program, &mut counts);
	let mut expected_offset = 0;
	for m in 0..super::super::layout::MAX_MATERIALS {
		assert_eq!(read_u32(&offsets, m), expected_offset, "material {m} offset");
		assert_eq!(
			slot_cursors(&scratch, m),
			[expected_offset, expected_offset + tiles(m)],
			"material {m} cursors"
		);
		let tile_groups = tiles(m).div_ceil(2);
		let spare = idle(m) + tile_groups * 128 - tiles(m) * 64;
		let groups = tile_groups + (count(m) - tiles(m)).saturating_sub(spare).div_ceil(128);
		assert_eq!(
			read_vec3u(&dispatches, m),
			[groups.min(1024), groups.div_ceil(1024), 1],
			"material {m}"
		);
		expected_offset += count(m);
	}
}

#[test]
pub(super) fn visibility_material_compute_pipeline_counts_offsets_and_maps_valid_pixels() {
	let (count_prog, offset_prog, map_prog) = (
		prepass("material-count.besl"),
		prepass("material-offset.besl"),
		prepass("pixel-mapping.besl"),
	);
	let mut tables = mesh_materials(&count_prog, [2, 5, 2]);
	let mut vis = visibility_texture(2, |t| [0, 1, u32::MAX, 2][t]);

	let mut counts = count_pixels(&count_prog, &mut tables, &mut vis);
	assert_eq!([0, 2, 5].map(|s| read_slot(&counts, PIXELS, s)), [0, 2, 1]);

	let (offsets, mut scratch, dispatches) = run_material_offset(&offset_prog, &mut counts);
	assert_eq!([2, 5, 6].map(|s| read_u32(&offsets, s)), [0, 2, 3]);
	assert_eq!([2, 5].map(|s| read_slot(&counts, PIXELS, s)), [2, 1]);
	assert_eq!(
		[0, 2, 5].map(|s| read_vec3u(&dispatches, s)),
		[[0, 0, 1], [1, 1, 1], [1, 1, 1]]
	);

	let (mapping, _) = run_pixel_mapping(&map_prog, &mut tables, &mut scratch, &mut vis, 2);
	assert_eq!([0, 1, 2].map(|i| read_vec2u16(&mapping, i)), [[1, 1], [2, 2], [2, 1]]);
	assert_eq!([2, 5].map(|s| read_slot(&scratch, PIXEL_CURSOR, s)), [2, 3]);
}

#[test]
pub(super) fn materials_sharing_an_evaluation_slot_share_one_pixel_list() {
	let (count_prog, offset_prog, map_prog) = (
		prepass("material-count.besl"),
		prepass("material-offset.besl"),
		prepass("pixel-mapping.besl"),
	);
	let mut tables = mesh_materials_in_evaluations(&count_prog, [4, 6, 9], |m| u32::from(!matches!(m, 4 | 9)));
	let mut vis = visibility_texture(2, |t| [0, 1, 2, 2][t]);

	let mut counts = count_pixels(&count_prog, &mut tables, &mut vis);
	assert_eq!([0, 1, 4, 6, 9].map(|s| read_slot(&counts, PIXELS, s)), [3, 1, 0, 0, 0]);

	let (offsets, mut scratch, dispatches) = run_material_offset(&offset_prog, &mut counts);
	assert_eq!([0, 1].map(|s| read_u32(&offsets, s)), [0, 3]);
	assert_eq!([0, 1].map(|s| read_vec3u(&dispatches, s)), [[1, 1, 1], [1, 1, 1]]);

	let (mapping, _) = run_pixel_mapping(&map_prog, &mut tables, &mut scratch, &mut vis, 2);
	assert_eq!(sorted_entries(&mapping, 0..3), [[1, 1], [1, 2], [2, 2]]);
	assert_eq!(read_vec2u16(&mapping, 3), [2, 1]);
	assert_eq!([0, 1].map(|s| read_slot(&scratch, PIXEL_CURSOR, s)), [3, 4]);
}

#[test]
pub(super) fn pixel_mapping_maps_a_coherent_tile_once() {
	let program = prepass("pixel-mapping.besl");
	let mut tables = mesh_materials(&program, [7]);
	let mut scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	let mut vis = visibility_texture(QUAD_WIDTH, |_| 0);
	let (mapping, _) = run_pixel_mapping(&program, &mut tables, &mut scratch, &mut vis, QUAD_WIDTH);

	let w = QUAD_WIDTH as usize;
	let mut seen = vec![false; w * w];
	for i in 0..QUAD_SIZE {
		let [x, y] = read_vec2u16(&mapping, i).map(usize::from);
		assert!((1..=w).contains(&x) && (1..=w).contains(&y), "invalid coord [{x}, {y}]");
		let slot = &mut seen[(y - 1) * w + (x - 1)];
		assert!(!*slot, "duplicate coord [{x}, {y}]");
		*slot = true;
	}
	assert!(seen.into_iter().all(|v| v), "omitted coord");
	assert_eq!(read_slot(&scratch, PIXEL_CURSOR, 7), QUAD_SIZE as u32);
}

#[test]
pub(super) fn pixel_mapping_zeroes_uncovered_pixels_only() {
	let instances = [0, u32::MAX, u32::MAX, u32::MAX];
	for kind in [ListKind::Pixels, ListKind::Tiles(1), ListKind::Tiles(32), ListKind::Tiles(64)] {
		let program = prepass_for("pixel-mapping.besl", kind);
		let mut tables = mesh_materials(&program, [3]);
		let mut scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
		let mut vis = visibility_texture(2, |t| instances[t]);
		let (_, images) = run_pixel_mapping(&program, &mut tables, &mut scratch, &mut vis, 2);
		for image in &images {
			assert_eq!(rgba(image, [0, 0]), STALE_LIGHT, "covered pixel ({kind:?})");
			for coord in [[1, 0], [0, 1], [1, 1]] {
				assert_eq!(rgba(image, coord), [0.0; 4], "{coord:?} ({kind:?})");
			}
		}
	}
}

/// The deferred draws skip the background, so its own draw must leave no light of an older frame there.
#[test]
pub(super) fn the_deferred_background_draw_zeroes_the_pixels_it_shades() {
	const IMAGES: [&str; 4] = [DIFFUSE_RADIANCE_HISTORY, SUBSURFACE_ALBEDO, "velocity_map", "reactive_map"];
	let program = baked_asset(
		&crate::rendering::shaders::shader_vm_test::asset_source("visibility/deferred-background.besl"),
		super::super::VisibilityFeatures {
			material_evaluation: super::super::MaterialEvaluationMode::Deferred,
			subsurface: true,
			..Default::default()
		},
	);
	let mut images: [Texture; IMAGES.len()] = std::array::from_fn(|_| Texture::from_texels(2, 2, &[STALE_LIGHT; 4]));
	let mut motion_parameters = still_motion_parameters(&program, 2);
	let mut descriptors = program.bindings();
	for (name, image) in IMAGES.into_iter().zip(&mut images) {
		descriptors.bind_image(name, image);
	}
	descriptors.bind_buffer("motion_parameters", &mut motion_parameters);
	run_at(&program, &mut descriptors, [1, 0]);
	drop(descriptors);
	for (name, image) in IMAGES.into_iter().zip(&images) {
		assert_rgba_close(rgba(image, [1, 0]), [0.0; 4], 1e-4);
		assert_eq!(rgba(image, [0, 0]), STALE_LIGHT, "{name}");
	}
}

#[test]
pub(super) fn prepasses_keep_every_slot_of_a_quad_of_256_slots() {
	let (count_prog, map_prog) = (prepass("material-count.besl"), prepass("pixel-mapping.besl"));
	let mut tables = mesh_materials(&count_prog, 0..QUAD_SIZE as u32);
	let mut vis = visibility_texture(QUAD_WIDTH, |lane| lane as u32);

	let counts = count_pixels(&count_prog, &mut tables, &mut vis);
	let mut scratch = map_prog.buffer(MATERIAL_OFFSET_SCRATCH);
	for m in 0..QUAD_SIZE {
		assert_eq!(read_slot(&counts, PIXELS, m), 1, "material {m} count");
		write_slot(&mut scratch, PIXEL_CURSOR, m, m as u32);
	}
	let (mapping, _) = run_pixel_mapping(&map_prog, &mut tables, &mut scratch, &mut vis, QUAD_WIDTH);
	for m in 0..QUAD_SIZE {
		assert_eq!(
			read_vec2u16(&mapping, m),
			[(m % QUAD_WIDTH as usize) as u16 + 1, (m / QUAD_WIDTH as usize) as u16 + 1],
			"material {m}"
		);
		assert_eq!(read_slot(&scratch, PIXEL_CURSOR, m), m as u32 + 1, "material {m} cursor");
	}
}

#[test]
pub(super) fn pixel_mapping_maps_shared_materials_exactly_once() {
	const MATERIALS: usize = 20;
	const RANGE: usize = 16;
	let program = prepass("pixel-mapping.besl");
	let mut tables = mesh_materials(&program, 0..MATERIALS as u32);
	let mut scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	for m in 0..MATERIALS {
		write_slot(&mut scratch, PIXEL_CURSOR, m, (m * RANGE) as u32);
	}
	let material_of = |t: usize| (t / 2) % MATERIALS;
	let w = QUAD_WIDTH as usize;
	let mut vis = visibility_texture(QUAD_WIDTH, |t| material_of(t) as u32);
	let (mapping, _) = run_pixel_mapping(&program, &mut tables, &mut scratch, &mut vis, QUAD_WIDTH);

	for m in 0..MATERIALS {
		let mut expected: Vec<_> = (0..w * w)
			.filter(|&t| material_of(t) == m)
			.map(|t| [(t % w) as u16 + 1, (t / w) as u16 + 1])
			.collect();
		expected.sort_unstable();
		let base = m * RANGE;
		assert_eq!(
			read_slot(&scratch, PIXEL_CURSOR, m) as usize,
			base + expected.len(),
			"material {m} cursor"
		);
		assert_eq!(
			sorted_entries(&mapping, base..base + expected.len()),
			expected,
			"material {m}"
		);
	}
}

#[test]
pub(super) fn material_count_subgroup_aggregation_counts_a_coherent_tile_once_per_partition() {
	let program = prepass("material-count.besl");
	let mut tables = mesh_materials(&program, [7]);
	let mut vis = visibility_texture(QUAD_WIDTH, |_| 0);
	assert_eq!(
		read_slot(&count_pixels(&program, &mut tables, &mut vis), PIXELS, 7),
		QUAD_SIZE as u32
	);
}

#[test]
pub(super) fn tile_lists_list_each_tile_once_for_each_of_its_slots() {
	let (count_prog, map_prog) = (
		prepass_for("material-count.besl", ListKind::Tiles(1)),
		prepass_for("pixel-mapping.besl", ListKind::Tiles(1)),
	);
	let mut tables = mesh_materials(&count_prog, [0, 1]);
	let width = 2 * QUAD_WIDTH;
	let mut vis = visibility_texture(width, |t| match (t as u32 % width, t as u32 / width) {
		(8.., _) | (_, 7..) => u32::MAX,
		(x, _) => u32::from(x >= 4),
	});
	let counts = count_pixels(&count_prog, &mut tables, &mut vis);
	let mut scratch = map_prog.buffer(MATERIAL_OFFSET_SCRATCH);
	write_slot(&mut scratch, TILE_CURSOR, 1, 5);
	let (mapping, _) = run_pixel_mapping(&map_prog, &mut tables, &mut scratch, &mut vis, width);

	for m in [0, 1] {
		assert_eq!(slot_counts(&counts, m), [1, 0, 36], "material {m}");
	}
	assert_eq!([0, 5].map(|i| read_vec2u16(&mapping, i)), [[1, 1], [1, 1]]);
	assert_eq!([0, 1].map(|s| read_slot(&scratch, TILE_CURSOR, s)), [1, 6]);
}

#[test]
pub(super) fn tile_lists_list_pixels_of_tiles_below_the_threshold() {
	let (count_prog, map_prog) = (
		prepass_for("material-count.besl", ListKind::Tiles(32)),
		prepass_for("pixel-mapping.besl", ListKind::Tiles(32)),
	);
	let mut tables = mesh_materials(&count_prog, [0, 1]);
	let mut vis = visibility_texture(QUAD_WIDTH, |t| match (t as u32 % QUAD_WIDTH, t as u32 / QUAD_WIDTH) {
		(8.., _) | (_, 8..) => u32::MAX,
		(x, _) => u32::from(x >= 6),
	});
	let counts = count_pixels(&count_prog, &mut tables, &mut vis);
	assert_eq!(slot_counts(&counts, 0), [1, 0, 16]);
	assert_eq!(slot_counts(&counts, 1), [0, 16, 0]);

	let mut scratch = map_prog.buffer(MATERIAL_OFFSET_SCRATCH);
	write_slot(&mut scratch, PIXEL_CURSOR, 1, 10);
	let (mapping, _) = run_pixel_mapping(&map_prog, &mut tables, &mut scratch, &mut vis, QUAD_WIDTH);

	assert_eq!(read_vec2u16(&mapping, 0), [1, 1]);
	let mut expected: Vec<_> = (0..8u16).flat_map(|y| [[7, y + 1], [8, y + 1]]).collect();
	expected.sort_unstable();
	assert_eq!(sorted_entries(&mapping, 10..26), expected);
	assert_eq!(slot_cursors(&scratch, 0), [1, 0]);
	assert_eq!(slot_cursors(&scratch, 1), [0, 26]);
}

#[test]
pub(super) fn quads_of_one_slot_two_slots_and_none_count_and_reserve_their_entries() {
	let quads: [(&str, fn(u32) -> u32); 3] = [
		("one slot", |_| 0),
		("two slots", |x| u32::from(x >= 8)),
		("no surface", |_| u32::MAX),
	];
	for kind in [ListKind::Pixels, ListKind::Tiles(32), ListKind::Tiles(64)] {
		let (count_prog, map_prog) = (
			prepass_for("material-count.besl", kind),
			prepass_for("pixel-mapping.besl", kind),
		);
		for (name, instance_of) in quads {
			let mut tables = mesh_materials(&count_prog, [0, 1]);
			let mut vis = visibility_texture(QUAD_WIDTH, |t| instance_of(t as u32 % QUAD_WIDTH));
			let counts = count_pixels(&count_prog, &mut tables, &mut vis);
			let mut scratch = map_prog.buffer(MATERIAL_OFFSET_SCRATCH);
			run_pixel_mapping(&map_prog, &mut tables, &mut scratch, &mut vis, QUAD_WIDTH);
			for slot in [0, 1] {
				let pixels = (0..QUAD_WIDTH).filter(|&x| instance_of(x) == slot).count() as u32 * QUAD_WIDTH;
				let expected = match kind {
					ListKind::Pixels => [0, pixels, 0],
					ListKind::Tiles(_) => [pixels / 64, 0, 0],
				};
				assert_eq!(slot_counts(&counts, slot as usize), expected, "{name} slot {slot} ({kind:?})");
				assert_eq!(
					slot_cursors(&scratch, slot as usize),
					[expected[0], expected[1]],
					"{name} slot {slot} ({kind:?})"
				);
			}
		}
	}
}

#[test]
pub(super) fn tile_lists_take_one_run_of_tiles_and_one_of_pixels_per_slot_of_a_quad() {
	let (count_prog, map_prog) = (
		prepass_for("material-count.besl", ListKind::Tiles(64)),
		prepass_for("pixel-mapping.besl", ListKind::Tiles(64)),
	);
	let mut tables = mesh_materials(&count_prog, [0, 1]);
	let mut vis = visibility_texture(QUAD_WIDTH, |t| {
		let (x, y) = (t as u32 % QUAD_WIDTH, t as u32 / QUAD_WIDTH);
		match (x / 8, y / 8) {
			(0, 0) | (1, 1) => 0,
			(1, 0) => u32::from(!(x < 13 && y == 0)),
			_ => u32::from(!(x < 3 && y == 8)),
		}
	});
	let counts = count_pixels(&count_prog, &mut tables, &mut vis);
	assert_eq!(slot_counts(&counts, 0), [2, 8, 0]);
	assert_eq!(slot_counts(&counts, 1), [0, 120, 0]);

	let mut scratch = map_prog.buffer(MATERIAL_OFFSET_SCRATCH);
	write_slot(&mut scratch, TILE_CURSOR, 0, 4);
	write_slot(&mut scratch, PIXEL_CURSOR, 0, 10);
	write_slot(&mut scratch, PIXEL_CURSOR, 1, 100);
	let (mapping, _) = run_pixel_mapping(&map_prog, &mut tables, &mut scratch, &mut vis, QUAD_WIDTH);

	assert_eq!([4, 5].map(|e| read_vec2u16(&mapping, e)), [[1, 1], [2, 2]]);
	assert_eq!(sorted_entries(&mapping, 10..15), (9..14).map(|x| [x, 1]).collect::<Vec<_>>());
	assert_eq!(sorted_entries(&mapping, 15..18), (1..4).map(|x| [x, 9]).collect::<Vec<_>>());
	assert_eq!(slot_cursors(&scratch, 0), [6, 18]);
	assert_eq!(read_slot(&scratch, PIXEL_CURSOR, 1), 220);
}

#[test]
pub(super) fn prepasses_walk_each_block_in_morton_order() {
	let program = prepass_for("pixel-mapping.besl", ListKind::Tiles(32));
	let mut tables = mesh_materials(&program, [0]);
	let width = 128;
	let mut vis = visibility_texture(width, |_| 0);
	let mut scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	let mut run = MappingRun::new(&program, width);
	let groups = 17;
	for group in 0..groups {
		run.run(&program, &mut tables, &mut scratch, &mut vis, group);
	}
	for tile in 0..groups * 4 {
		let [x, y] = morton_tile(tile);
		assert_eq!(
			read_vec2u16(&run.pixel_mapping, tile as usize),
			[x as u16 + 1, y as u16 + 1],
			"tile {tile}"
		);
	}
	assert_eq!(morton_tile(64), [8, 0]);
	assert_eq!((morton_tile(2), morton_tile(4)), ([0, 1], [2, 0]));
}

#[test]
pub(super) fn material_count_leaves_out_pixels_their_anchor_shades() {
	let program = super::sun_shadows::baked_asset(
		&crate::rendering::shaders::shader_vm_test::asset_source("visibility/material-count.besl"),
		super::super::VisibilityFeatures {
			material_evaluation: super::super::MaterialEvaluationMode::Pipelines,
			shading_rate: true,
			..Default::default()
		},
	);
	let mut rates = Texture::new(2, 2).expect("rate fixture");
	for tile in [[0, 0], [1, 0], [0, 1], [1, 1]] {
		rates.write_u32(tile, 1 | (1 << 2)).expect("rate texel");
	}
	for (instances, shaded) in [(vec![0], 64), (vec![0, 0], 128 + 64)] {
		let columns = instances.len();
		let mut tables = mesh_materials(&program, instances);
		let mut vis = visibility_texture(QUAD_WIDTH, |lane| (lane % QUAD_WIDTH as usize % columns) as u32);
		let mut counts = program.buffer(MATERIAL_COUNT);
		let mut descriptors = program.bindings();
		descriptors.bind_buffer(MESH_INSTANCES, &mut tables.mesh_instances);
		descriptors.bind_buffer(MATERIAL_EVALUATIONS, &mut tables.evaluations);
		descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut tables.work);
		descriptors.bind_buffer(MATERIAL_COUNT, &mut counts);
		descriptors.bind_image(VISIBILITY, &mut vis);
		descriptors.bind_image("shading_rate", &mut rates);
		run_workgroup_containing::<QUAD_SIZE>(&program, descriptors, QUAD_WIDTH, [0, 0]);
		assert_eq!(read_slot(&counts, PIXELS, 0), shaded, "{columns} triangles");
	}
}
