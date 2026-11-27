//! Tests of material counting, offsets, and pixel mapping.

use super::*;

/// The light an older frame left in the lit target, the diffuse radiance history, and the subsurface albedo before
/// pixel mapping runs.
pub(super) const STALE_LIGHT: [f32; 4] = [0.25, 0.5, 0.75, 1.0];

/// Runs one 16x16 pixel-mapping workgroup over the square instance-index image of `width` texels in visibility
/// `phase`, zero for opaque and one for transparent. Returns the mapping, the lit target, the diffuse radiance history,
/// and the subsurface albedo, which started full of [`STALE_LIGHT`] at the instance image's size.
pub(super) fn run_pixel_mapping(
	program: &ExecutableProgram,
	tables: &mut PrepassTables,
	material_offset_scratch: &mut besl::vm::Buffer,
	instance_indices: &mut Texture,
	width: u32,
	phase: u32,
) -> (besl::vm::Buffer, [Texture; 3]) {
	let mut pixel_mapping = program.buffer(PIXEL_MAPPING);
	let mut push_constant = program.push_constant_buffer();
	push_constant.write("phase", Value::U32(phase)).expect("pixel mapping phase");
	let mut images = std::array::from_fn(|_| {
		let mut texture = Texture::new(width, width).expect("light fixture");
		for lane in 0..(width * width) {
			texture.write([lane % width, lane / width], STALE_LIGHT).expect("light texel");
		}
		texture
	});
	let [lit, diffuse_radiance, subsurface_albedo] = &mut images;
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(MESH_DATA, &mut tables.meshes);
	descriptors.bind_buffer(MATERIAL_EVALUATIONS, &mut tables.evaluations);
	descriptors.bind_buffer(MATERIAL_OFFSET_SCRATCH, material_offset_scratch);
	descriptors.bind_buffer(PIXEL_MAPPING, &mut pixel_mapping);
	descriptors.bind_image(INSTANCE_INDEX, instance_indices);
	descriptors.bind_image(LIT, lit);
	descriptors.bind_image(DIFFUSE_RADIANCE_HISTORY, diffuse_radiance);
	descriptors.bind_image(SUBSURFACE_ALBEDO, subsurface_albedo);
	descriptors.bind_push_constant(&mut push_constant);
	run_workgroup_containing::<PIXEL_MAPPING_WORKGROUP_SIZE>(program, descriptors, PIXEL_MAPPING_WORKGROUP_WIDTH, [0, 0]);
	(pixel_mapping, images)
}

/// The `PrepassTables` struct holds the mesh table and the material evaluation slots that a material prepass test binds.
pub(super) struct PrepassTables {
	pub(super) meshes: besl::vm::Buffer,
	pub(super) evaluations: besl::vm::Buffer,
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
	let mut meshes = program.array_buffer(MESH_DATA, FIXTURE_TABLE_LENGTH);
	let mut evaluations = program.buffer(MATERIAL_EVALUATIONS);
	for (mesh_index, material_index) in materials.into_iter().enumerate() {
		meshes
			.write(Place::from(mesh_index).member("material"), Value::U32(material_index))
			.expect("VM mesh");
		evaluations
			.write(material_index as usize, Value::U32(evaluation(material_index)))
			.expect("VM material evaluation");
	}
	PrepassTables { meshes, evaluations }
}

/// Fills a square instance-index image where texel `lane` holds `instance(lane)`.
pub(super) fn instance_texture(width: u32, instance: impl Fn(usize) -> u32) -> Texture {
	let mut texture = Texture::new(width, width).expect("instance index fixture");
	for lane in 0..(width * width) as usize {
		texture
			.write_u32([lane as u32 % width, lane as u32 / width], instance(lane))
			.expect("instance index texel");
	}
	texture
}

/// Runs the material-offset pass's one 256-thread workgroup over `material_counts`, and returns the buffers it writes:
/// the offsets, the scratch cursors, and the indirect dispatches.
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

/// Verifies the offset scan gives every material the exclusive sum of the counts before it, across every thread of its
/// workgroup.
#[test]
pub(super) fn material_offset_scans_every_material_count() {
	let program = asset!("material-offset.besl");
	let count = |material: usize| (material * 37 % 300) as u32;
	let mut material_counts = program.buffer(MATERIAL_COUNT);
	for material in 0..super::super::layout::MAX_MATERIALS {
		material_counts
			.write(material, Value::U32(count(material)))
			.expect("material count");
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
			read_u32(&scratch, material),
			expected_offset,
			"Material {material} has the wrong cursor."
		);
		assert_eq!(read_vec3u(&dispatches, material), [count(material).div_ceil(128), 1, 1]);
		expected_offset += count(material);
	}
}

/// Exercises the production material prepasses as one stateful VM pipeline.
#[test]
pub(super) fn visibility_material_compute_pipeline_counts_offsets_and_maps_valid_pixels() {
	let material_count_program = asset!("material-count.besl");
	let material_offset_program = asset!("material-offset.besl");
	let pixel_mapping_program = asset!("pixel-mapping.besl");

	// Three visible instances span two materials; the remaining texel is the renderer's empty-pixel sentinel.
	let mut tables = mesh_materials(&material_count_program, [2, 5, 2]);
	let mut instance_indices = instance_texture(2, |texel| [0, 1, u32::MAX, 2][texel]);

	let mut material_counts = run_material_count(&material_count_program, &mut tables, &mut instance_indices);
	assert_eq!(read_u32(&material_counts, 2), 2);
	assert_eq!(read_u32(&material_counts, 5), 1);
	assert_eq!(read_u32(&material_counts, 0), 0);

	// The offset pass converts sparse counts into exclusive offsets and one indirect dispatch tuple per material.
	let (material_offsets, mut material_offset_scratch, material_dispatches) =
		run_material_offset(&material_offset_program, &mut material_counts);
	assert_eq!(read_u32(&material_offsets, 2), 0);
	assert_eq!(read_u32(&material_offsets, 5), 2);
	assert_eq!(read_u32(&material_offsets, 6), 3);
	// The offset pass does not clear material_count; evaluation reads it directly for bounds.
	assert_eq!(read_u32(&material_counts, 2), 2);
	assert_eq!(read_u32(&material_counts, 5), 1);
	assert_eq!(read_vec3u(&material_dispatches, 0), [0, 1, 1]);
	assert_eq!(read_vec3u(&material_dispatches, 2), [1, 1, 1]);
	assert_eq!(read_vec3u(&material_dispatches, 5), [1, 1, 1]);

	// Mapping reuses the scratch offsets as atomic cursors and stores one-based coordinates for later zero-sentinel checks.
	let (pixel_mapping, _) = run_pixel_mapping(
		&pixel_mapping_program,
		&mut tables,
		&mut material_offset_scratch,
		&mut instance_indices,
		2,
		0,
	);
	assert_eq!(read_vec2u16(&pixel_mapping, 0), [1, 1]);
	assert_eq!(read_vec2u16(&pixel_mapping, 1), [2, 2]);
	assert_eq!(read_vec2u16(&pixel_mapping, 2), [2, 1]);
	assert_eq!(read_u32(&material_offset_scratch, 2), 2);
	assert_eq!(read_u32(&material_offset_scratch, 5), 3);
}

/// Verifies the prepasses give materials that share an evaluation slot one pixel count, one offset, one indirect
/// dispatch, and one pixel list, so one material-evaluation dispatch shades all of them.
#[test]
pub(super) fn materials_sharing_an_evaluation_slot_share_one_pixel_list() {
	let material_count_program = asset!("material-count.besl");
	let material_offset_program = asset!("material-offset.besl");
	let pixel_mapping_program = asset!("pixel-mapping.besl");

	// Materials 4 and 9 compiled to one pipeline and share slot 0; material 6 is alone in slot 1.
	let mut tables = mesh_materials_in_evaluations(&material_count_program, [4, 6, 9], |material| match material {
		4 | 9 => 0,
		_ => 1,
	});
	// Texel 0 shows material 4, texel 1 material 6, and texels 2 and 3 material 9.
	let mut instance_indices = instance_texture(2, |texel| [0, 1, 2, 2][texel]);

	let mut counts = run_material_count(&material_count_program, &mut tables, &mut instance_indices);
	assert_eq!(read_u32(&counts, 0), 3);
	assert_eq!(read_u32(&counts, 1), 1);
	for material in [4, 6, 9] {
		assert_eq!(
			read_u32(&counts, material),
			0,
			"Material {material} was counted under its own index instead of its evaluation slot."
		);
	}

	let (offsets, mut scratch, dispatches) = run_material_offset(&material_offset_program, &mut counts);
	assert_eq!(read_u32(&offsets, 0), 0);
	assert_eq!(read_u32(&offsets, 1), 3);
	assert_eq!(read_vec3u(&dispatches, 0), [1, 1, 1]);
	assert_eq!(read_vec3u(&dispatches, 1), [1, 1, 1]);

	let (pixel_mapping, _) = run_pixel_mapping(&pixel_mapping_program, &mut tables, &mut scratch, &mut instance_indices, 2, 0);
	// Slot 0's list holds the pixels of both of its materials, in tile rank order; slot 1's holds material 6's pixel.
	let mut shared = (0..3).map(|index| read_vec2u16(&pixel_mapping, index)).collect::<Vec<_>>();
	shared.sort_unstable();
	assert_eq!(shared, [[1, 1], [1, 2], [2, 2]]);
	assert_eq!(read_vec2u16(&pixel_mapping, 3), [2, 1]);
	assert_eq!(read_u32(&scratch, 0), 3);
	assert_eq!(read_u32(&scratch, 1), 4);
}

/// Verifies a coherent tile reuses its established local key while preserving every pixel mapping.
#[test]
pub(super) fn pixel_mapping_load_fast_path_preserves_coherent_tile_mappings() {
	let program = asset!("pixel-mapping.besl");
	let mut tables = mesh_materials(&program, [7]);
	let mut material_offset_scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	let mut instance_indices = instance_texture(PIXEL_MAPPING_WORKGROUP_WIDTH, |_| 0);

	let (pixel_mapping, _) = run_pixel_mapping(
		&program,
		&mut tables,
		&mut material_offset_scratch,
		&mut instance_indices,
		PIXEL_MAPPING_WORKGROUP_WIDTH,
		0,
	);

	let width = PIXEL_MAPPING_WORKGROUP_WIDTH as usize;
	let mut seen = vec![false; width * width];
	for mapping_index in 0..PIXEL_MAPPING_WORKGROUP_SIZE {
		let [x, y] = read_vec2u16(&pixel_mapping, mapping_index).map(usize::from);
		assert!(
			(1..=width).contains(&x) && (1..=width).contains(&y),
			"Pixel Mapping returned an invalid coherent-tile coordinate. The most likely cause is that the fast path reused a local rank."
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
		read_u32(&material_offset_scratch, 7),
		PIXEL_MAPPING_WORKGROUP_SIZE as u32,
		"Pixel Mapping advanced the coherent material cursor incorrectly."
	);
}

/// Verifies the opaque phase zeroes the lit target and both histories only where no surface was drawn, and the
/// transparent phase leaves every pixel as it found it.
#[test]
pub(super) fn pixel_mapping_zeroes_uncovered_pixels_in_the_opaque_phase_only() {
	let program = asset!("pixel-mapping.besl");
	let mut tables = mesh_materials(&program, [3]);
	// Texel 0 is covered by instance 0; the other three hold the renderer's empty-pixel sentinel.
	let instances = [0, u32::MAX, u32::MAX, u32::MAX];

	for (phase, uncovered_light) in [(0, [0.0; 4]), (1, STALE_LIGHT)] {
		let mut material_offset_scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
		let mut instance_indices = instance_texture(2, |texel| instances[texel]);

		let (_, images) = run_pixel_mapping(
			&program,
			&mut tables,
			&mut material_offset_scratch,
			&mut instance_indices,
			2,
			phase,
		);

		for image in &images {
			assert_eq!(
				rgba(image, [0, 0]),
				STALE_LIGHT,
				"Phase {phase} touched the covered pixel, which material evaluation writes."
			);
			for coord in [[1, 0], [0, 1], [1, 1]] {
				assert_eq!(rgba(image, coord), uncovered_light, "Phase {phase} at {coord:?}.");
			}
		}
	}
}

/// Verifies tile-local reservations preserve mappings when distinct materials exceed the bounded histogram.
#[test]
pub(super) fn pixel_mapping_tile_reservation_preserves_overflowed_materials() {
	let program = asset!("pixel-mapping.besl");
	let mut tables = mesh_materials(&program, 0..33);
	let mut material_offset_scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	for material_index in 0..33 {
		material_offset_scratch
			.write(material_index, Value::U32(material_index as u32))
			.expect("material mapping offset");
	}
	let mut instance_indices = instance_texture(
		PIXEL_MAPPING_WORKGROUP_WIDTH,
		|lane| if lane < 33 { lane as u32 } else { u32::MAX },
	);

	let (pixel_mapping, _) = run_pixel_mapping(
		&program,
		&mut tables,
		&mut material_offset_scratch,
		&mut instance_indices,
		PIXEL_MAPPING_WORKGROUP_WIDTH,
		0,
	);

	for material_index in 0..33 {
		let expected_coordinate = [
			(material_index % PIXEL_MAPPING_WORKGROUP_WIDTH as usize) as u16 + 1,
			(material_index / PIXEL_MAPPING_WORKGROUP_WIDTH as usize) as u16 + 1,
		];
		assert_eq!(
			read_vec2u16(&pixel_mapping, material_index),
			expected_coordinate,
			"Unexpected coordinate for material {material_index}. The most likely cause is a dropped tile reservation."
		);
		assert_eq!(
			read_u32(&material_offset_scratch, material_index),
			material_index as u32 + 1,
			"Unexpected cursor for material {material_index}. The most likely cause is a duplicated tile reservation."
		);
	}
}

/// Verifies every pixel of a tile maps exactly once into its own material's range when subgroups hold several pixels of
/// one material and the tile holds more materials than histogram slots.
#[test]
pub(super) fn pixel_mapping_maps_shared_and_overflowed_materials_exactly_once() {
	const MATERIALS: usize = 40;
	// Each material's pixels land in their own range of this many entries, which is more than any material covers.
	const RANGE: usize = 16;
	let program = asset!("pixel-mapping.besl");
	let mut tables = mesh_materials(&program, 0..MATERIALS as u32);
	let mut material_offset_scratch = program.buffer(MATERIAL_OFFSET_SCRATCH);
	for material_index in 0..MATERIALS {
		material_offset_scratch
			.write(material_index, Value::U32((material_index * RANGE) as u32))
			.expect("material mapping offset");
	}
	// Horizontal pairs of texels share a material, so one subgroup ranks several pixels of most materials.
	let material_of = |texel: usize| (texel / 2) % MATERIALS;
	let width = PIXEL_MAPPING_WORKGROUP_WIDTH as usize;
	let mut instance_indices = instance_texture(PIXEL_MAPPING_WORKGROUP_WIDTH, |texel| material_of(texel) as u32);

	let (pixel_mapping, _) = run_pixel_mapping(
		&program,
		&mut tables,
		&mut material_offset_scratch,
		&mut instance_indices,
		PIXEL_MAPPING_WORKGROUP_WIDTH,
		0,
	);

	for material_index in 0..MATERIALS {
		let mut expected = (0..width * width)
			.filter(|&texel| material_of(texel) == material_index)
			.map(|texel| [(texel % width) as u16 + 1, (texel / width) as u16 + 1])
			.collect::<Vec<_>>();
		let base = material_index * RANGE;
		assert_eq!(
			read_u32(&material_offset_scratch, material_index) as usize,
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

/// Verifies a tile with more unique materials than histogram slots preserves every count through the overflow path.
#[test]
pub(super) fn material_count_tile_histogram_preserves_overflowed_materials() {
	let program = asset!("material-count.besl");
	let mut tables = mesh_materials(&program, 0..33);
	let mut instance_indices = instance_texture(TILE_WORKGROUP_WIDTH, |lane| (lane % 33) as u32);

	let material_counts = run_material_count(&program, &mut tables, &mut instance_indices);

	for material_index in 0..33 {
		let expected = if material_index < 31 { 2 } else { 1 };
		assert_eq!(
			read_u32(&material_counts, material_index),
			expected,
			"Unexpected count for material {material_index}. The most likely cause is a dropped or duplicated tile-histogram entry."
		);
	}
}

/// Verifies subgroup aggregation retains every pixel in a coherent Material Count tile.
#[test]
pub(super) fn material_count_subgroup_aggregation_counts_a_coherent_tile_once_per_partition() {
	let program = asset!("material-count.besl");
	let mut tables = mesh_materials(&program, [7]);
	let mut instance_indices = instance_texture(TILE_WORKGROUP_WIDTH, |_| 0);

	let material_counts = run_material_count(&program, &mut tables, &mut instance_indices);

	assert_eq!(read_u32(&material_counts, 7), TILE_WORKGROUP_SIZE as u32);
}

/* GTAO */

pub(super) const GTAO_NEAR: f32 = 0.1;
pub(super) const GTAO_FAR: f32 = 100.0;
/// The fixture camera's reversed-depth terms: device depth is `GTAO_DEPTH_NUMERATOR / z - GTAO_DEPTH_OFFSET` for a
/// surface `z` units in front of the camera.
pub(in super::super) const GTAO_DEPTH_NUMERATOR: f32 = GTAO_NEAR * GTAO_FAR / (GTAO_FAR - GTAO_NEAR);
pub(in super::super) const GTAO_DEPTH_OFFSET: f32 = GTAO_NEAR / (GTAO_FAR - GTAO_NEAR);
