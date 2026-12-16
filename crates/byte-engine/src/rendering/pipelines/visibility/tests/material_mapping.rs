//! Tests of material counting, offsets, and pixel mapping.

use super::*;

/// The `ListKind` enum names what the material prepasses list: each slot's pixels, or the 8x8 tiles where the slot
/// covers at least the threshold's pixels, followed by its pixels of the other tiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ListKind {
	Pixels,
	Tiles(u8),
}

/// The members of `MaterialCount` and `MaterialOffsetScratch` in `layouts/material_dispatch.besl`: each slot's pixels,
/// tiles, and idle threads, and its cursors for tiles and for pixels.
pub(super) const PIXELS: &str = "material_pixels";
pub(super) const TILES: &str = "material_tiles";
pub(super) const IDLE_THREADS: &str = "material_idle_threads";
pub(super) const TILE_CURSOR: &str = "material_tile_cursor";
pub(super) const PIXEL_CURSOR: &str = "material_pixel_cursor";

/// Reads slot `slot` of the per-slot table `member` of a count or cursor buffer.
pub(super) fn read_slot(buffer: &besl::vm::Buffer, member: &str, slot: usize) -> u32 {
	buffer
		.read_as::<u32>(Place::from(member).at(slot))
		.expect("VM per-slot table element")
}

/// Writes `value` into slot `slot` of the per-slot table `member` of a count or cursor buffer.
pub(super) fn write_slot(buffer: &mut besl::vm::Buffer, member: &str, slot: usize, value: u32) {
	buffer
		.write(Place::from(member).at(slot), Value::U32(value))
		.expect("VM per-slot table element");
}

/// Compiles the material prepass asset `name` as a project whose lists hold pixels bakes it.
pub(super) fn prepass(name: &str) -> ExecutableProgram {
	prepass_for(name, ListKind::Pixels)
}

/// Compiles the material prepass asset `name` as a project whose lists hold entries of `kind` bakes it, with the tile
/// lists constant of its mode. The project builds subsurface scattering in, so pixel mapping clears all three images
/// it can clear.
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

/// The workgroup of the count and mapping passes: a 16x16 quad of four 8x8 tiles.
pub(super) const QUAD_WIDTH: u32 = 16;
pub(super) const QUAD_SIZE: usize = 256;

/// Returns tile `number`, in tiles, of the first block row of a count or mapping dispatch, which walks the 64 tiles of
/// each 64x64-pixel block in Morton order, the column in the index's even bits and the row in its odd bits, four tiles
/// a workgroup.
pub(super) fn morton_tile(number: u32) -> [u32; 2] {
	let index = number % 64;
	let bits = |first: u32| (0..3).map(|bit| ((index >> (first + 2 * bit)) & 1) << bit).sum::<u32>();
	[(number / 64) * 8 + bits(0), bits(1)]
}

/// Binds the instance-index image, the mesh table, and the material evaluation slots, and runs material-count
/// workgroup `group` of the first block row.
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

/// Runs the first workgroup of `program`, the material count, and returns the counts it wrote.
pub(super) fn count_pixels(
	program: &ExecutableProgram,
	tables: &mut PrepassTables,
	visibility_ids: &mut Texture,
) -> besl::vm::Buffer {
	let mut material_counts = program.buffer(MATERIAL_COUNT);
	run_material_count(program, tables, visibility_ids, &mut material_counts, 0);
	material_counts
}

/// The light an older frame left in the lit target, the diffuse radiance history, the subsurface albedo, `Velocity`,
/// and `Reactive` before pixel mapping runs.
pub(super) const STALE_LIGHT: [f32; 4] = [0.25, 0.5, 0.75, 1.0];

/// The `MappingRun` struct holds what a pixel-mapping test writes: the lists, and the lit target, the diffuse radiance
/// history, the subsurface albedo, `Velocity`, and `Reactive`, which start full of [`STALE_LIGHT`] at the instance
/// image's size. The camera stands still without jitter, so the background's motion is zero.
pub(super) struct MappingRun {
	pixel_mapping: besl::vm::Buffer,
	motion_parameters: besl::vm::Buffer,
	images: [Texture; 5],
}

impl MappingRun {
	fn new(program: &ExecutableProgram, width: u32) -> Self {
		let images = std::array::from_fn(|_| {
			let mut texture = Texture::new(width, width).expect("light fixture");
			for lane in 0..(width * width) {
				texture.write([lane % width, lane / width], STALE_LIGHT).expect("light texel");
			}
			texture
		});
		Self {
			pixel_mapping: program.buffer(PIXEL_MAPPING),
			motion_parameters: still_motion_parameters(program, width),
			images,
		}
	}

	/// Runs workgroup `group` of the first block row of `program`, the pixel mapping.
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

/// Returns the motion parameters of a camera that stands still without jitter over a square image of `width` pixels,
/// in which a writer of motion writes zero motion.
fn still_motion_parameters(program: &ExecutableProgram, width: u32) -> besl::vm::Buffer {
	use math::{Degrees, Point, UnitVector};

	let camera =
		crate::rendering::View::new_perspective(Degrees::new(60.0), 1.0, 0.1, 100.0, Point::origin(), UnitVector::z_axis());
	let sink = crate::rendering::Sink::new(camera, utils::Extent::rectangle(width, width), 0);
	let parameters = super::super::render_pass::motion_parameters(&sink, camera, 1, true, true);
	super::velocity::motion_parameter_buffer(program, parameters)
}

/// Runs the first workgroup of `program`, the pixel mapping, over the square instance-index image of `width` texels.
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

/// The `PrepassTables` struct holds the mesh table and the material evaluation slots that a material prepass test binds.
pub(super) struct PrepassTables {
	mesh_instances: besl::vm::Buffer,
	evaluations: besl::vm::Buffer,
	/// Work items whose item `n` names instance `n`, which the prepasses decode visibility IDs through.
	work: besl::vm::Buffer,
}

/// Creates the tables of a material prepass test, where mesh `i` uses the `i`th of `materials` and every material is
/// alone in the evaluation slot of its own index, so the prepasses' per-slot results are per-material results.
pub(super) fn mesh_materials(program: &ExecutableProgram, materials: impl IntoIterator<Item = u32>) -> PrepassTables {
	mesh_materials_in_evaluations(program, materials, |material| material)
}

/// Creates the tables of a material prepass test, where mesh `i` uses the `i`th of `materials` and material `m` belongs
/// to the evaluation slot `evaluation(m)`.
pub(super) fn mesh_materials_in_evaluations(
	program: &ExecutableProgram,
	materials: impl IntoIterator<Item = u32>,
	evaluation: impl Fn(u32) -> u32,
) -> PrepassTables {
	let materials = materials.into_iter().collect::<Vec<_>>();
	// A quad of 256 distinct materials needs a mesh for each.
	let mesh_count = materials.len().max(FIXTURE_TABLE_LENGTH);
	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, mesh_count);
	let mut evaluations = program.buffer(MATERIAL_EVALUATIONS);
	for (mesh_index, material_index) in materials.into_iter().enumerate() {
		mesh_instances
			.write(Place::from(mesh_index).member("material"), Value::U32(material_index))
			.expect("VM mesh");
		evaluations
			.write(material_index as usize, Value::U32(evaluation(material_index)))
			.expect("VM material evaluation");
	}
	PrepassTables {
		mesh_instances,
		evaluations,
		work: identity_work(program, mesh_count),
	}
}

/// Fills a square visibility image where texel `lane` holds the ID of instance `instance(lane)` under the prepass
/// tables' work items (see [`instance_visibility`]), or the empty ID for `u32::MAX`.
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

/// Runs the one 256-thread workgroup of `program`, the material-offset pass, over `material_counts`, and returns the
/// buffers it writes: the offsets, the scratch cursors, and the indirect dispatches.
pub(super) fn run_material_offset(
	program: &ExecutableProgram,
	material_counts: &mut besl::vm::Buffer,
) -> (besl::vm::Buffer, besl::vm::Buffer, besl::vm::Buffer) {
	let mut offsets = program.buffer(MATERIAL_OFFSET);
	let mut scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	let mut dispatches = program.buffer(MATERIAL_DISPATCH);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(MATERIAL_COUNT, material_counts);
	descriptors.bind_buffer(MATERIAL_OFFSET, &mut offsets);
	descriptors.bind_buffer(MATERIAL_OFFSET_SCRATCH, &mut scratch);
	descriptors.bind_buffer(MATERIAL_DISPATCH, &mut dispatches);
	run_workgroup_containing::<256>(program, descriptors, 256, [0, 0]);
	(offsets, scratch, dispatches)
}

/// Verifies the offset scan gives every material the exclusive sum of the entries before it, across every thread of its
/// workgroup, starts its pixels after its tiles, and writes an indirect dispatch in rows of 1,024 workgroups: one
/// 128-thread workgroup per two tiles, then one per 128 pixels that the tile workgroups' spare threads, the tiles' idle
/// threads and the empty half of the last workgroup, leave over. Materials with no tiles are pixel lists.
#[test]
pub(super) fn material_offset_scans_every_material_count() {
	// Material 1 covers a whole 3,840 x 2,160 sink, so its pixels need more workgroups than one row holds.
	let count = |material: usize| {
		if material == 1 {
			3840 * 2160
		} else {
			(material * 37 % 300) as u32
		}
	};
	// Odd materials above 1 hold an eighth of their entries as tiles, whose idle threads are more or fewer than their
	// pixels.
	let tiles = |material: usize| {
		if material > 1 && material % 2 == 1 {
			count(material) / 8
		} else {
			0
		}
	};
	let idle_threads = |material: usize| {
		if tiles(material) == 0 {
			0
		} else {
			(material * 53 % 400) as u32
		}
	};
	let program = prepass("material-offset.besl");
	let mut material_counts = program.buffer(MATERIAL_COUNT);
	for material in 0..super::super::layout::MAX_MATERIALS {
		write_slot(&mut material_counts, PIXELS, material, count(material) - tiles(material));
		write_slot(&mut material_counts, TILES, material, tiles(material));
		write_slot(&mut material_counts, IDLE_THREADS, material, idle_threads(material));
	}

	let (offsets, scratch, dispatches) = run_material_offset(&program, &mut material_counts);

	let mut expected_offset = 0;
	for material in 0..super::super::layout::MAX_MATERIALS {
		assert_eq!(
			read_u32(&offsets, material),
			expected_offset,
			"Material {material} has the wrong offset."
		);
		assert_eq!(
			[TILE_CURSOR, PIXEL_CURSOR].map(|member| read_slot(&scratch, member, material)),
			[expected_offset, expected_offset + tiles(material)],
			"Material {material} has the wrong cursors."
		);
		let pixels = count(material) - tiles(material);
		let tile_groups = tiles(material).div_ceil(2);
		let spare_threads = idle_threads(material) + tile_groups * 128 - tiles(material) * 64;
		let groups = tile_groups + pixels.saturating_sub(spare_threads).div_ceil(128);
		assert_eq!(
			read_vec3u(&dispatches, material),
			[groups.min(1024), groups.div_ceil(1024), 1],
			"Material {material}."
		);
		expected_offset += count(material);
	}
}

/// Exercises the production material prepasses as one stateful VM pipeline.
#[test]
pub(super) fn visibility_material_compute_pipeline_counts_offsets_and_maps_valid_pixels() {
	let material_count_program = prepass("material-count.besl");
	let material_offset_program = prepass("material-offset.besl");
	let pixel_mapping_program = prepass("pixel-mapping.besl");

	// Three visible instances span two materials; the remaining texel is the renderer's empty-pixel sentinel.
	let mut tables = mesh_materials(&material_count_program, [2, 5, 2]);
	let mut visibility_ids = visibility_texture(2, |texel| [0, 1, u32::MAX, 2][texel]);

	let mut material_counts = count_pixels(&material_count_program, &mut tables, &mut visibility_ids);
	assert_eq!(read_slot(&material_counts, PIXELS, 2), 2);
	assert_eq!(read_slot(&material_counts, PIXELS, 5), 1);
	assert_eq!(read_slot(&material_counts, PIXELS, 0), 0);

	// The offset pass converts sparse counts into exclusive offsets and one indirect dispatch tuple per material.
	let (material_offsets, mut material_offset_scratch, material_dispatches) =
		run_material_offset(&material_offset_program, &mut material_counts);
	assert_eq!(read_u32(&material_offsets, 2), 0);
	assert_eq!(read_u32(&material_offsets, 5), 2);
	assert_eq!(read_u32(&material_offsets, 6), 3);
	// The offset pass does not clear the counts; evaluation reads them directly for bounds.
	assert_eq!(read_slot(&material_counts, PIXELS, 2), 2);
	assert_eq!(read_slot(&material_counts, PIXELS, 5), 1);
	assert_eq!(read_vec3u(&material_dispatches, 0), [0, 0, 1]);
	assert_eq!(read_vec3u(&material_dispatches, 2), [1, 1, 1]);
	assert_eq!(read_vec3u(&material_dispatches, 5), [1, 1, 1]);

	// Mapping reuses the scratch offsets as atomic cursors and stores one-based coordinates for later zero-sentinel checks.
	let (pixel_mapping, _) = run_pixel_mapping(
		&pixel_mapping_program,
		&mut tables,
		&mut material_offset_scratch,
		&mut visibility_ids,
		2,
	);
	assert_eq!(read_vec2u16(&pixel_mapping, 0), [1, 1]);
	assert_eq!(read_vec2u16(&pixel_mapping, 1), [2, 2]);
	assert_eq!(read_vec2u16(&pixel_mapping, 2), [2, 1]);
	assert_eq!(read_slot(&material_offset_scratch, PIXEL_CURSOR, 2), 2);
	assert_eq!(read_slot(&material_offset_scratch, PIXEL_CURSOR, 5), 3);
}

/// Verifies the prepasses give materials that share an evaluation slot one pixel count, one offset, one indirect
/// dispatch, and one pixel list, so one material-evaluation dispatch shades all of them.
#[test]
pub(super) fn materials_sharing_an_evaluation_slot_share_one_pixel_list() {
	let material_count_program = prepass("material-count.besl");
	let material_offset_program = prepass("material-offset.besl");
	let pixel_mapping_program = prepass("pixel-mapping.besl");

	// Materials 4 and 9 compiled to one pipeline and share slot 0; material 6 is alone in slot 1.
	let mut tables = mesh_materials_in_evaluations(&material_count_program, [4, 6, 9], |material| match material {
		4 | 9 => 0,
		_ => 1,
	});
	// Texel 0 shows material 4, texel 1 material 6, and texels 2 and 3 material 9.
	let mut visibility_ids = visibility_texture(2, |texel| [0, 1, 2, 2][texel]);

	let mut counts = count_pixels(&material_count_program, &mut tables, &mut visibility_ids);
	assert_eq!(read_slot(&counts, PIXELS, 0), 3);
	assert_eq!(read_slot(&counts, PIXELS, 1), 1);
	for material in [4, 6, 9] {
		assert_eq!(
			read_slot(&counts, PIXELS, material),
			0,
			"Material {material} was counted under its own index instead of its evaluation slot."
		);
	}

	let (offsets, mut scratch, dispatches) = run_material_offset(&material_offset_program, &mut counts);
	assert_eq!(read_u32(&offsets, 0), 0);
	assert_eq!(read_u32(&offsets, 1), 3);
	assert_eq!(read_vec3u(&dispatches, 0), [1, 1, 1]);
	assert_eq!(read_vec3u(&dispatches, 1), [1, 1, 1]);

	let (pixel_mapping, _) = run_pixel_mapping(&pixel_mapping_program, &mut tables, &mut scratch, &mut visibility_ids, 2);
	// Slot 0's list holds the pixels of both of its materials, in tile rank order; slot 1's holds material 6's pixel.
	let mut shared = (0..3).map(|index| read_vec2u16(&pixel_mapping, index)).collect::<Vec<_>>();
	shared.sort_unstable();
	assert_eq!(shared, [[1, 1], [1, 2], [2, 2]]);
	assert_eq!(read_vec2u16(&pixel_mapping, 3), [2, 1]);
	assert_eq!(read_slot(&scratch, PIXEL_CURSOR, 0), 3);
	assert_eq!(read_slot(&scratch, PIXEL_CURSOR, 1), 4);
}

/// Verifies a tile of one material maps each of its pixels once, and advances the material's cursor by the tile.
#[test]
pub(super) fn pixel_mapping_maps_a_coherent_tile_once() {
	let program = prepass("pixel-mapping.besl");
	let mut tables = mesh_materials(&program, [7]);
	let mut material_offset_scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	let mut visibility_ids = visibility_texture(QUAD_WIDTH, |_| 0);

	let (pixel_mapping, _) = run_pixel_mapping(
		&program,
		&mut tables,
		&mut material_offset_scratch,
		&mut visibility_ids,
		QUAD_WIDTH,
	);

	let width = QUAD_WIDTH as usize;
	let mut seen = vec![false; width * width];
	for mapping_index in 0..QUAD_SIZE {
		let [x, y] = read_vec2u16(&pixel_mapping, mapping_index).map(usize::from);
		assert!(
			(1..=width).contains(&x) && (1..=width).contains(&y),
			"Pixel Mapping returned an invalid coherent-tile coordinate. The most likely cause is that two subgroups took the same rank."
		);
		let slot = &mut seen[(y - 1) * width + (x - 1)];
		assert!(!*slot, "Pixel Mapping duplicated a coherent-tile coordinate.");
		*slot = true;
	}
	assert!(
		seen.into_iter().all(|coordinate| coordinate),
		"Pixel Mapping omitted a coherent-tile coordinate."
	);
	assert_eq!(
		read_slot(&material_offset_scratch, PIXEL_CURSOR, 7),
		QUAD_SIZE as u32,
		"Pixel Mapping advanced the coherent material cursor incorrectly."
	);
}

/// Verifies pixel mapping zeroes the lit target and both histories, and writes the background's motion and clears its
/// reactive mask, only where no surface was drawn, whichever kind of list is written. The camera stands still, so the
/// background's motion is zero.
#[test]
pub(super) fn pixel_mapping_zeroes_uncovered_pixels_only() {
	// Texel 0 is covered by instance 0; the other three hold the renderer's empty-pixel sentinel.
	let instances = [0, u32::MAX, u32::MAX, u32::MAX];

	for kind in [ListKind::Pixels, ListKind::Tiles(1), ListKind::Tiles(32), ListKind::Tiles(64)] {
		let program = prepass_for("pixel-mapping.besl", kind);
		let mut tables = mesh_materials(&program, [3]);
		let mut material_offset_scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
		let mut visibility_ids = visibility_texture(2, |texel| instances[texel]);
		let mut run = MappingRun::new(&program, 2);
		run.run(&program, &mut tables, &mut material_offset_scratch, &mut visibility_ids, 0);

		for image in &run.images {
			assert_eq!(
				rgba(image, [0, 0]),
				STALE_LIGHT,
				"Pixel mapping touched the covered pixel, which material evaluation writes ({kind:?})."
			);
			for coord in [[1, 0], [0, 1], [1, 1]] {
				assert_eq!(rgba(image, coord), [0.0; 4], "Pixel {coord:?} ({kind:?}).");
			}
		}
	}
}

/// Verifies a quad whose 256 pixels each show a slot of their own counts and maps every pixel once into its own slot's
/// range: the histogram holds every key a quad can hold.
#[test]
pub(super) fn prepasses_keep_every_slot_of_a_quad_of_256_slots() {
	let count_program = prepass("material-count.besl");
	let mapping_program = prepass("pixel-mapping.besl");
	let mut tables = mesh_materials(&count_program, 0..QUAD_SIZE as u32);
	let mut visibility_ids = visibility_texture(QUAD_WIDTH, |lane| lane as u32);

	let counts = count_pixels(&count_program, &mut tables, &mut visibility_ids);
	let mut material_offset_scratch = mapping_program.buffer(MATERIAL_OFFSET_SCRATCH);
	for material_index in 0..QUAD_SIZE {
		assert_eq!(
			read_slot(&counts, PIXELS, material_index),
			1,
			"Unexpected count for material {material_index}. The most likely cause is a dropped or duplicated tile-histogram entry."
		);
		write_slot(
			&mut material_offset_scratch,
			PIXEL_CURSOR,
			material_index,
			material_index as u32,
		);
	}

	let (pixel_mapping, _) = run_pixel_mapping(
		&mapping_program,
		&mut tables,
		&mut material_offset_scratch,
		&mut visibility_ids,
		QUAD_WIDTH,
	);

	for material_index in 0..QUAD_SIZE {
		let expected_coordinate = [
			(material_index % QUAD_WIDTH as usize) as u16 + 1,
			(material_index / QUAD_WIDTH as usize) as u16 + 1,
		];
		assert_eq!(
			read_vec2u16(&pixel_mapping, material_index),
			expected_coordinate,
			"Unexpected coordinate for material {material_index}. The most likely cause is a dropped tile reservation."
		);
		assert_eq!(
			read_slot(&material_offset_scratch, PIXEL_CURSOR, material_index),
			material_index as u32 + 1,
			"Unexpected cursor for material {material_index}. The most likely cause is a duplicated tile reservation."
		);
	}
}

/// Verifies every pixel of a tile maps exactly once into its own material's range when subgroups hold several pixels of
/// one material, some of them in both subgroups of the tile.
#[test]
pub(super) fn pixel_mapping_maps_shared_materials_exactly_once() {
	const MATERIALS: usize = 20;
	// Each material's pixels land in their own range of this many entries, which is more than any material covers.
	const RANGE: usize = 16;
	let program = prepass("pixel-mapping.besl");
	let mut tables = mesh_materials(&program, 0..MATERIALS as u32);
	let mut material_offset_scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	for material_index in 0..MATERIALS {
		write_slot(
			&mut material_offset_scratch,
			PIXEL_CURSOR,
			material_index,
			(material_index * RANGE) as u32,
		);
	}
	// Horizontal pairs of texels share a material, so one subgroup ranks several pixels of most materials.
	let material_of = |texel: usize| (texel / 2) % MATERIALS;
	let width = QUAD_WIDTH as usize;
	let mut visibility_ids = visibility_texture(QUAD_WIDTH, |texel| material_of(texel) as u32);

	let (pixel_mapping, _) = run_pixel_mapping(
		&program,
		&mut tables,
		&mut material_offset_scratch,
		&mut visibility_ids,
		QUAD_WIDTH,
	);

	for material_index in 0..MATERIALS {
		let mut expected = (0..width * width)
			.filter(|&texel| material_of(texel) == material_index)
			.map(|texel| [(texel % width) as u16 + 1, (texel / width) as u16 + 1])
			.collect::<Vec<_>>();
		let base = material_index * RANGE;
		assert_eq!(
			read_slot(&material_offset_scratch, PIXEL_CURSOR, material_index) as usize,
			base + expected.len(),
			"Unexpected cursor for material {material_index}. The most likely cause is a dropped or duplicated reservation."
		);
		let mut mapped = (base..base + expected.len())
			.map(|index| read_vec2u16(&pixel_mapping, index))
			.collect::<Vec<_>>();
		expected.sort_unstable();
		mapped.sort_unstable();
		assert_eq!(
			mapped, expected,
			"Material {material_index} mapped the wrong pixels. The most likely cause is two pixels taking the same rank."
		);
	}
}

/// Verifies subgroup aggregation retains every pixel in a coherent Material Count tile.
#[test]
pub(super) fn material_count_subgroup_aggregation_counts_a_coherent_tile_once_per_partition() {
	let program = prepass("material-count.besl");
	let mut tables = mesh_materials(&program, [7]);
	let mut visibility_ids = visibility_texture(QUAD_WIDTH, |_| 0);

	let material_counts = count_pixels(&program, &mut tables, &mut visibility_ids);

	assert_eq!(read_slot(&material_counts, PIXELS, 7), QUAD_SIZE as u32);
}

/// Verifies tile lists at a threshold of 1 count and list a tile once in the list of every slot it holds pixels of,
/// with the threads the slot's pixels leave idle, and never list a tile no surface covers.
#[test]
pub(super) fn tile_lists_list_each_tile_once_for_each_of_its_slots() {
	let count_program = prepass_for("material-count.besl", ListKind::Tiles(1));
	let mapping_program = prepass_for("pixel-mapping.besl", ListKind::Tiles(1));
	let mut tables = mesh_materials(&count_program, [0, 1]);
	// Tile (0, 0) shows material 0 in its left half and material 1 in its right half, except for one uncovered row;
	// the quad's other tiles show nothing.
	let width = 2 * QUAD_WIDTH;
	let mut visibility_ids = visibility_texture(width, |texel| {
		let (x, y) = (texel as u32 % width, texel as u32 / width);
		match (x, y) {
			(8.., _) | (_, 7..) => u32::MAX,
			_ => u32::from(x >= 4),
		}
	});

	let mut counts = count_program.buffer(MATERIAL_COUNT);
	let mut material_offset_scratch = mapping_program.buffer(MATERIAL_OFFSET_SCRATCH);
	write_slot(&mut material_offset_scratch, TILE_CURSOR, 1, 5);
	let mut run = MappingRun::new(&mapping_program, width);
	// Workgroup 0 covers the quad of tiles (0, 0), (1, 0), (0, 1), and (1, 1).
	run_material_count(&count_program, &mut tables, &mut visibility_ids, &mut counts, 0);
	run.run(
		&mapping_program,
		&mut tables,
		&mut material_offset_scratch,
		&mut visibility_ids,
		0,
	);

	for material in [0, 1] {
		assert_eq!(
			read_slot(&counts, PIXELS, material),
			0,
			"Material {material} listed pixels of a listed tile."
		);
		assert_eq!(
			read_slot(&counts, TILES, material),
			1,
			"Material {material} counted the wrong number of tiles."
		);
		// Each material covers 4 x 7 pixels of its tile.
		assert_eq!(
			read_slot(&counts, IDLE_THREADS, material),
			36,
			"Material {material} counted the wrong number of idle threads."
		);
	}
	assert_eq!(read_vec2u16(&run.pixel_mapping, 0), [1, 1], "Slot 0 lists the wrong tile.");
	assert_eq!(read_vec2u16(&run.pixel_mapping, 5), [1, 1], "Slot 1 lists the wrong tile.");
	assert_eq!(
		read_slot(&material_offset_scratch, TILE_CURSOR, 0),
		1,
		"Slot 0 listed a tile more than once."
	);
	assert_eq!(
		read_slot(&material_offset_scratch, TILE_CURSOR, 1),
		6,
		"Slot 1 listed a tile more than once."
	);
}

/// Verifies a tile list holds a tile where its slot passes the threshold, with the threads the tile leaves idle, and lists
/// a slot's pixels of a tile below the threshold one by one after the slot's tiles.
#[test]
pub(super) fn tile_lists_list_pixels_of_tiles_below_the_threshold() {
	let count_program = prepass_for("material-count.besl", ListKind::Tiles(32));
	let mapping_program = prepass_for("pixel-mapping.besl", ListKind::Tiles(32));
	let mut tables = mesh_materials(&count_program, [0, 1]);
	// Tile (0, 0) shows material 0 in its six left columns, 48 pixels, and material 1 in its two right ones, 16 pixels;
	// the quad's other tiles show nothing.
	let width = QUAD_WIDTH;
	let mut visibility_ids = visibility_texture(width, |texel| {
		let (x, y) = (texel as u32 % width, texel as u32 / width);
		match (x, y) {
			(8.., _) | (_, 8..) => u32::MAX,
			_ => u32::from(x >= 6),
		}
	});

	let mut counts = count_program.buffer(MATERIAL_COUNT);
	run_material_count(&count_program, &mut tables, &mut visibility_ids, &mut counts, 0);
	assert_eq!(
		[PIXELS, TILES, IDLE_THREADS].map(|member| read_slot(&counts, member, 0)),
		[0, 1, 16],
		"Material 0 covers more than the threshold, so it lists its tile."
	);
	assert_eq!(
		[PIXELS, TILES, IDLE_THREADS].map(|member| read_slot(&counts, member, 1)),
		[16, 0, 0],
		"Material 1 covers less than the threshold, so it lists its pixels."
	);

	// Material 1's pixels start at entry 10 of the list.
	let mut material_offset_scratch = mapping_program.buffer(MATERIAL_OFFSET_SCRATCH);
	write_slot(&mut material_offset_scratch, PIXEL_CURSOR, 1, 10);
	let mut run = MappingRun::new(&mapping_program, width);
	run.run(
		&mapping_program,
		&mut tables,
		&mut material_offset_scratch,
		&mut visibility_ids,
		0,
	);

	assert_eq!(read_vec2u16(&run.pixel_mapping, 0), [1, 1], "Slot 0 lists the wrong tile.");
	let mut pixels = (10..26)
		.map(|entry| read_vec2u16(&run.pixel_mapping, entry))
		.collect::<Vec<_>>();
	pixels.sort_unstable();
	let mut expected = (0..8u16).flat_map(|y| [[7, y + 1], [8, y + 1]]).collect::<Vec<_>>();
	expected.sort_unstable();
	assert_eq!(pixels, expected, "Slot 1 lists the wrong pixels.");
	assert_eq!(
		[TILE_CURSOR, PIXEL_CURSOR].map(|member| read_slot(&material_offset_scratch, member, 0)),
		[1, 0],
		"Slot 0 reserved the wrong entries."
	);
	assert_eq!(
		[TILE_CURSOR, PIXEL_CURSOR].map(|member| read_slot(&material_offset_scratch, member, 1)),
		[0, 26],
		"Slot 1 reserved the wrong entries."
	);
}

/// Verifies a quad the vote finds of one slot, a quad whose subgroups each show one slot but not the same one, and a
/// quad no surface covers count and reserve what the histogram would give them, in every kind of list.
#[test]
pub(super) fn quads_of_one_slot_two_slots_and_none_count_and_reserve_their_entries() {
	// Each quad is 16 x 16 pixels; the two slots split the second along its tile columns, so every subgroup, an 8 x 4
	// half of a tile, shows one slot.
	let quads: [(&str, fn(u32) -> u32); 3] = [
		("one slot", |_| 0),
		("two slots", |x| u32::from(x >= 8)),
		("no surface", |_| u32::MAX),
	];
	for kind in [ListKind::Pixels, ListKind::Tiles(32), ListKind::Tiles(64)] {
		let count_program = prepass_for("material-count.besl", kind);
		let mapping_program = prepass_for("pixel-mapping.besl", kind);
		for (name, instance_of) in quads {
			let mut tables = mesh_materials(&count_program, [0, 1]);
			let mut visibility_ids = visibility_texture(QUAD_WIDTH, |texel| instance_of(texel as u32 % QUAD_WIDTH));
			let mut counts = count_program.buffer(MATERIAL_COUNT);
			run_material_count(&count_program, &mut tables, &mut visibility_ids, &mut counts, 0);
			let mut material_offset_scratch = mapping_program.buffer(MATERIAL_OFFSET_SCRATCH);
			let mut run = MappingRun::new(&mapping_program, QUAD_WIDTH);
			run.run(
				&mapping_program,
				&mut tables,
				&mut material_offset_scratch,
				&mut visibility_ids,
				0,
			);

			for slot in [0, 1] {
				let pixels = (0..QUAD_WIDTH).filter(|&x| instance_of(x) == slot).count() as u32 * QUAD_WIDTH;
				// Every tile a slot covers it covers whole, so a tile list lists it.
				let expected = match kind {
					ListKind::Pixels => [0, pixels, 0],
					ListKind::Tiles(_) => [pixels / 64, 0, 0],
				};
				assert_eq!(
					[TILES, PIXELS, IDLE_THREADS].map(|member| read_slot(&counts, member, slot as usize)),
					expected,
					"Slot {slot} of the quad of {name} counted the wrong entries ({kind:?})."
				);
				assert_eq!(
					[TILE_CURSOR, PIXEL_CURSOR].map(|member| read_slot(&material_offset_scratch, member, slot as usize)),
					[expected[0], expected[1]],
					"Slot {slot} of the quad of {name} reserved the wrong entries ({kind:?})."
				);
			}
		}
	}
}

/// Verifies one slot of a quad takes its listed tiles as one run, in tile order, and its pixels of the quad's other tiles
/// as one run after them, tile by tile, at a threshold of 64, where only a tile wholly of the slot is listed.
#[test]
pub(super) fn tile_lists_take_one_run_of_tiles_and_one_of_pixels_per_slot_of_a_quad() {
	let count_program = prepass_for("material-count.besl", ListKind::Tiles(64));
	let mapping_program = prepass_for("pixel-mapping.besl", ListKind::Tiles(64));
	let mut tables = mesh_materials(&count_program, [0, 1]);
	// Material 0 covers the quad's tiles (0, 0) and (1, 1), the first five pixels of tile (1, 0), and the first three of
	// tile (0, 1). Material 1 covers the rest.
	let material_of = |x: u32, y: u32| match (x / 8, y / 8) {
		(0, 0) | (1, 1) => 0,
		(1, 0) => u32::from(!(x < 13 && y == 0)),
		_ => u32::from(!(x < 3 && y == 8)),
	};
	let width = QUAD_WIDTH;
	let mut visibility_ids = visibility_texture(width, |texel| material_of(texel as u32 % width, texel as u32 / width));

	let mut counts = count_program.buffer(MATERIAL_COUNT);
	run_material_count(&count_program, &mut tables, &mut visibility_ids, &mut counts, 0);
	assert_eq!(
		[TILES, PIXELS, IDLE_THREADS].map(|member| read_slot(&counts, member, 0)),
		[2, 8, 0],
		"Material 0 lists its two whole tiles and its eight other pixels."
	);
	assert_eq!(
		[TILES, PIXELS, IDLE_THREADS].map(|member| read_slot(&counts, member, 1)),
		[0, 120, 0],
		"Material 1 covers no whole tile, so it lists its pixels."
	);

	// Material 0's tiles start at entry 4 and its pixels at entry 10.
	let mut material_offset_scratch = mapping_program.buffer(MATERIAL_OFFSET_SCRATCH);
	write_slot(&mut material_offset_scratch, TILE_CURSOR, 0, 4);
	write_slot(&mut material_offset_scratch, PIXEL_CURSOR, 0, 10);
	write_slot(&mut material_offset_scratch, PIXEL_CURSOR, 1, 100);
	let mut run = MappingRun::new(&mapping_program, width);
	run.run(
		&mapping_program,
		&mut tables,
		&mut material_offset_scratch,
		&mut visibility_ids,
		0,
	);

	assert_eq!(
		[4, 5].map(|entry| read_vec2u16(&run.pixel_mapping, entry)),
		[[1, 1], [2, 2]],
		"Material 0's tiles are not one run in tile order."
	);
	let run_of = |entries: std::ops::Range<usize>| {
		let mut pixels = entries
			.map(|entry| read_vec2u16(&run.pixel_mapping, entry))
			.collect::<Vec<_>>();
		pixels.sort_unstable();
		pixels
	};
	assert_eq!(
		run_of(10..15),
		(9..14).map(|x| [x, 1]).collect::<Vec<_>>(),
		"Material 0's pixels of tile (1, 0) don't come first."
	);
	assert_eq!(
		run_of(15..18),
		(1..4).map(|x| [x, 9]).collect::<Vec<_>>(),
		"Material 0's pixels of tile (0, 1) don't follow them."
	);
	assert_eq!(
		[TILE_CURSOR, PIXEL_CURSOR].map(|member| read_slot(&material_offset_scratch, member, 0)),
		[6, 18],
		"Material 0 reserved the wrong entries."
	);
	assert_eq!(
		read_slot(&material_offset_scratch, PIXEL_CURSOR, 1),
		220,
		"Material 1 reserved the wrong entries."
	);
}

/// Verifies the prepasses walk each 64x64-pixel block's tiles in Morton order, block after block, so a list the
/// workgroups append to in launch order holds neighboring tiles close together.
#[test]
pub(super) fn prepasses_walk_each_block_in_morton_order() {
	let program = prepass_for("pixel-mapping.besl", ListKind::Tiles(32));
	let mut tables = mesh_materials(&program, [0]);
	// Two blocks side by side, all one material.
	let width = 128;
	let mut visibility_ids = visibility_texture(width, |_| 0);
	let mut material_offset_scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	let mut run = MappingRun::new(&program, width);
	// The 16 workgroups of the first block, then the first of the second.
	let groups = 17;

	for group in 0..groups {
		run.run(
			&program,
			&mut tables,
			&mut material_offset_scratch,
			&mut visibility_ids,
			group,
		);
	}

	for tile in 0..groups * 4 {
		let [x, y] = morton_tile(tile);
		assert_eq!(
			read_vec2u16(&run.pixel_mapping, tile as usize),
			[x as u16 + 1, y as u16 + 1],
			"Tile {tile}, of workgroup {}, is the wrong tile.",
			tile / 4
		);
	}
	// The second block's first tile follows the first block's last.
	assert_eq!(morton_tile(64), [8, 0]);
	// A block's third tile is below its first, and its fifth two columns right of it.
	assert_eq!((morton_tile(2), morton_tile(4)), ([0, 1], [2, 0]));
}

pub(super) const GTAO_NEAR: f32 = 0.1;
pub(super) const GTAO_FAR: f32 = 100.0;
/// The fixture camera's reversed-depth terms: device depth is `GTAO_DEPTH_NUMERATOR / z - GTAO_DEPTH_OFFSET` for a
/// surface `z` units in front of the camera.
pub(in super::super) const GTAO_DEPTH_NUMERATOR: f32 = GTAO_NEAR * GTAO_FAR / (GTAO_FAR - GTAO_NEAR);
pub(in super::super) const GTAO_DEPTH_OFFSET: f32 = GTAO_NEAR / (GTAO_FAR - GTAO_NEAR);

/// Verifies the material count, under variable rate shading at 2 x 2 in every tile of a quad, counts only the pixels
/// material evaluation shades: each block's anchor, and every pixel whose anchor shows another triangle.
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
	// One triangle over the quad shades one pixel in four. With a triangle per column, every pixel of an odd column
	// shades, since its anchor lies in the even column of the other triangle, and the even columns shade their anchors.
	for (instances, shaded) in [(vec![0], 64), (vec![0, 0], 128 + 64)] {
		let columns = instances.len();
		let mut tables = mesh_materials(&program, instances);
		let mut visibility_ids = visibility_texture(QUAD_WIDTH, |lane| (lane % QUAD_WIDTH as usize % columns) as u32);
		let mut material_counts = program.buffer(MATERIAL_COUNT);
		let mut descriptors = program.bindings();
		descriptors.bind_buffer(MESH_INSTANCES, &mut tables.mesh_instances);
		descriptors.bind_buffer(MATERIAL_EVALUATIONS, &mut tables.evaluations);
		descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut tables.work);
		descriptors.bind_buffer(MATERIAL_COUNT, &mut material_counts);
		descriptors.bind_image(VISIBILITY, &mut visibility_ids);
		descriptors.bind_image("shading_rate", &mut rates);
		run_workgroup_containing::<QUAD_SIZE>(&program, descriptors, QUAD_WIDTH, [0, 0]);
		assert_eq!(
			read_slot(&material_counts, PIXELS, 0),
			shaded,
			"with {columns} triangles across"
		);
	}
}
