//! Tests of the meshlet task stage: frustum and extent culling, grouping, and the level each view draws.

use super::*;

pub(super) const IDENTITY_AFFINE_MATRIX: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
pub(super) const LEVEL_MESHLETS: [[f32; 4]; 5] = [[0.0, 0.0, 0.5, 0.1]; 5];
pub(super) const COARSER_LEVELS: &[(f32, u32)] = &[(0.1, 3), (0.4, 2), (0.6, 1)];

pub(super) const fn horizontally_translated_matrix(translation: f32) -> [f32; 16] {
	let mut matrix = IDENTITY_MATRIX;
	matrix[12] = translation;
	matrix
}

#[derive(Clone, Copy)]
pub(super) struct TaskMeshFixture {
	pub(super) flags: u32,
	pub(super) deformation_bound: u32,
	pub(super) back_facing: bool,
	pub(super) bounding_sphere: [f32; 4],
	pub(super) caster_radius: Option<f32>,
	pub(super) counts: [u8; 2],
	pub(super) lane_meshlets: Option<&'static [u32]>,
	pub(super) counts_meshlets: bool,
	pub(super) coarser_levels: &'static [(f32, u32)],
	pub(super) view_texels: f32,
	pub(super) shadow_level_error: f32,
}

impl Default for TaskMeshFixture {
	fn default() -> Self {
		Self {
			flags: 0,
			deformation_bound: UNBOUNDED_DEFORMATION,
			back_facing: false,
			bounding_sphere: [0.0, 0.0, 0.5, 8.0],
			caster_radius: None,
			counts: [64, 126],
			lane_meshlets: None,
			counts_meshlets: false,
			coarser_levels: &[],
			view_texels: 0.0,
			shadow_level_error: 1.0,
		}
	}
}

pub(super) const fn coarser_level_record(level: usize) -> usize {
	FIXTURE_LEVEL_INDEX + 5 * (level + 1)
}

pub(super) const fn coarser_level_meshlet(level: usize) -> usize {
	FIXTURE_MESHLET_INDEX + TASK_WORKGROUP_SIZE as usize * (level + 1)
}

pub(super) struct TaskRun {
	pub(super) outputs: TaskOutputs,
	pub(super) kept_meshlets: Vec<u32>,
}

impl std::ops::Deref for TaskRun {
	type Target = TaskOutputs;

	fn deref(&self) -> &TaskOutputs {
		&self.outputs
	}
}

pub(super) fn run_meshlet_task_workgroup(
	view_projections: &[[f32; 16]],
	[view_base, view_count]: [u32; 2],
	minimum_caster_extent: f32,
	center_radii: &[[f32; 4]],
	mesh: TaskMeshFixture,
	workgroup_index: u32,
	occlusion: Option<CameraOcclusion<'_>>,
) -> TaskRun {
	let program = asset!("meshlet-task.besl");
	let meshlet_count = center_radii.len() as u32;
	assert!((1..=TASK_WORKGROUP_SIZE).contains(&meshlet_count));

	let mut views = program.buffer(VIEWS);
	for (i, vp) in view_projections.iter().copied().enumerate() {
		views.write(Place::from(i).member("view_projection"), Value::Mat4F(vp)).expect("task view");
		views.write(Place::from(i).member("inverse_view"), Value::Mat4x3F(IDENTITY_AFFINE_MATRIX)).expect("task inverse view");
	}
	if occlusion.is_some() {
		let camera = fixture_camera(2.0);
		for (member, value) in [
			("view_projection", Value::Mat4F(column_major(camera.view_projection()))),
			("view", Value::Mat4x3F(bytemuck::cast(ghi::pod::Mat4x3f::from(camera.view())))),
			("near", Value::F32(camera.near())),
			("far", Value::F32(camera.far())),
		] {
			views.write(Place::from(0).member(member), value).expect("task occlusion camera");
		}
	}

	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, FIXTURE_TABLE_LENGTH);
	write_fixture_mesh_instance(&mut mesh_instances, mesh.flags, [0, mesh.deformation_bound]);

	let mut primitive_lods = program.array_buffer(PRIMITIVE_LODS, FIXTURE_TABLE_LENGTH);
	let caster_radius = mesh.caster_radius.unwrap_or(mesh.bounding_sphere[3]);
	let record = |level: usize| if level == 0 { FIXTURE_LEVEL_INDEX } else { coarser_level_record(level - 1) };
	let [lx, ly, lz, lr] = mesh.bounding_sphere;
	let (aabb_min, aabb_extent) = ([lx - lr, ly - lr, lz - lr], [lr * 2.0; 3]);
	for level in 0..=mesh.coarser_levels.len() {
		let (error, count, first) = if level == 0 {
			(0.0, meshlet_count, FIXTURE_MESHLET_INDEX)
		} else {
			let (err, cnt) = mesh.coarser_levels[level - 1];
			(err, cnt, coarser_level_meshlet(level - 1))
		};
		let coarser = if level < mesh.coarser_levels.len() { record(level + 1) as u32 } else { NO_COARSER_LEVEL };
		write_level(
			&mut primitive_lods,
			record(level),
			ShaderPrimitiveLod {
				bounds_min_radius: [aabb_min[0], aabb_min[1], aabb_min[2], lr],
				bounds_extent_caster: [aabb_extent[0], aabb_extent[1], aabb_extent[2], caster_radius],
				first_meshlet: first as u32,
				meshlet_count: count,
				error,
				coarser,
				..Default::default()
			},
		);
	}

	let mut meshlets = program.array_buffer(MESHLETS, coarser_level_meshlet(mesh.coarser_levels.len()));
	let level_meshlets = std::iter::once((FIXTURE_MESHLET_INDEX, center_radii.len())).chain(
		mesh.coarser_levels.iter().enumerate().map(|(l, &(_, c))| (coarser_level_meshlet(l), c as usize)),
	);
	let cone_cutoff = if mesh.back_facing { 0.5 } else { 2.0 };
	for (first, count) in level_meshlets {
		for (offset, &sphere) in center_radii[..count].iter().enumerate() {
			write_meshlet(
				&mut meshlets,
				first + offset,
				ShaderMeshletData::new(0, 0, mesh.counts, sphere, aabb_min, aabb_extent, lr, [0.0, 0.0, 1.0], cone_cutoff),
			);
		}
	}

	let mut push_constant = program.push_constant_buffer();
	let occlusion_phase = occlusion.as_ref().map_or(OcclusionPhase::Disabled, |o| o.phase) as u32;
	write_pod(
		&mut push_constant,
		&[
			0_u32, view_base, 0, view_count, occlusion_phase, minimum_caster_extent.to_bits(),
			u32::from(mesh.lane_meshlets.is_some()), mesh.view_texels.to_bits(),
		],
	);

	let mut mesh_dispatch_work = program.array_buffer(MESH_DISPATCH_WORK, WORK_HEADER + FIXTURE_TABLE_LENGTH);
	mesh_dispatch_work.write(0, Value::U32(WORK_HEADER as u32)).expect("work range");
	match mesh.lane_meshlets {
		None => {
			let packed = MeshDispatchWorkItem::new(FIXTURE_INSTANCE_INDEX as u32, 0).packed;
			mesh_dispatch_work.write(WORK_HEADER + workgroup_index as usize, Value::U32(packed)).expect("compact work");
		}
		Some(lane_meshlets) => {
			for lane in 0..TASK_WORKGROUP_SIZE as usize {
				let item = lane_meshlets.get(lane).map_or(MeshDispatchWorkItem::EMPTY, |&m| {
					MeshDispatchWorkItem::new(FIXTURE_INSTANCE_INDEX as u32, m)
				});
				mesh_dispatch_work
					.write(WORK_HEADER + (workgroup_index * TASK_WORKGROUP_SIZE) as usize + lane, Value::U32(item.packed))
					.expect("shared work");
			}
		}
	}

	let mut occlusion_visibility = program.array_buffer(OCCLUSION_VISIBILITY, FIXTURE_TABLE_LENGTH);
	if let Some(occlusion) = &occlusion {
		occlusion_visibility.write(workgroup_index as usize, Value::U32(*occlusion.record)).expect("occlusion record");
	}
	let mut frame = program.buffer(FRAME);
	frame.write("counts_meshlets", Value::U32(u32::from(mesh.counts_meshlets))).expect("task frame");
	frame.write("shadow_level_error", Value::F32(mesh.shadow_level_error)).expect("task frame");
	let mut kept_meshlets = program.buffer(KEPT_MESHLETS);

	let mut task_outputs = TaskOutputs::new();
	let lanes: Vec<_> = (0..TASK_WORKGROUP_SIZE)
		.map(|lane| Lane { thread_idx: lane, thread_position: workgroup_index * TASK_WORKGROUP_SIZE + lane, ..Lane::default() })
		.collect();
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(VIEWS, &mut views);
	descriptors.bind_buffer(FRAME, &mut frame);
	descriptors.bind_buffer(KEPT_MESHLETS, &mut kept_meshlets);
	descriptors.bind_buffer(MESH_INSTANCES, &mut mesh_instances);
	descriptors.bind_buffer(PRIMITIVE_LODS, &mut primitive_lods);
	descriptors.bind_buffer(MESHLETS, &mut meshlets);
	descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut mesh_dispatch_work);
	let record = occlusion.map(|o| {
		descriptors.bind_texture(OCCLUSION_PYRAMID, o.pyramid);
		descriptors.bind_buffer(OCCLUSION_VISIBILITY, &mut occlusion_visibility);
		o.record
	});
	descriptors.bind_push_constant(&mut push_constant);
	descriptors.bind_task_outputs(&mut task_outputs);
	run_workgroup(&program, descriptors, &lanes);
	if let Some(record) = record {
		*record = read_u32(&occlusion_visibility, workgroup_index as usize);
	}
	TaskRun {
		outputs: task_outputs,
		kept_meshlets: (0..super::super::layout::VIEW_COUNT).map(|v| read_u32(&kept_meshlets, v)).collect(),
	}
}

pub(super) fn write_fixture_mesh_instance(mesh_instances: &mut Buffer, flags: u32, surface: [u32; 2]) {
	for (member, value) in [
		("model", Value::Mat4x3F(IDENTITY_AFFINE_MATRIX)),
		("level", Value::U32(FIXTURE_LEVEL_INDEX as u32 | flags)),
		("material", Value::U32(0)),
		("surface", Value::Vec2U(surface)),
	] {
		mesh_instances.write(Place::from(FIXTURE_INSTANCE_INDEX).member(member), value).expect("fixture mesh");
	}
}

pub(super) fn write_fixture_level(primitive_lods: &mut Buffer, bounding_sphere: [f32; 4], meshlet_count: u32, vertex_base: u32) {
	write_fixture_level_caster(primitive_lods, bounding_sphere, bounding_sphere[3], meshlet_count, vertex_base);
}

pub(super) fn write_fixture_level_caster(
	primitive_lods: &mut Buffer,
	bounding_sphere: [f32; 4],
	caster_radius: f32,
	meshlet_count: u32,
	vertex_base: u32,
) {
	let [cx, cy, cz, r] = bounding_sphere;
	write_level(
		primitive_lods,
		FIXTURE_LEVEL_INDEX,
		ShaderPrimitiveLod {
			bounds_min_radius: [cx - r, cy - r, cz - r, r],
			bounds_extent_caster: [r * 2.0, r * 2.0, r * 2.0, caster_radius],
			first_meshlet: FIXTURE_MESHLET_INDEX as u32,
			meshlet_count,
			vertex_base,
			..Default::default()
		},
	);
}

pub(super) fn write_level(primitive_lods: &mut Buffer, index: usize, level: ShaderPrimitiveLod) {
	for (member, value) in [
		("bounds_min_radius", Value::Vec4F(level.bounds_min_radius)),
		("bounds_extent_caster", Value::Vec4F(level.bounds_extent_caster)),
		("first_meshlet", Value::U32(level.first_meshlet)),
		("meshlet_count", Value::U32(level.meshlet_count)),
		("first_vertex_index", Value::U32(level.first_vertex_index)),
		("first_triangle", Value::U32(level.first_triangle)),
		("vertex_base", Value::U32(level.vertex_base)),
		("error", Value::F32(level.error)),
		("coarser", Value::U32(level.coarser)),
	] {
		primitive_lods.write(Place::from(index).member(member), value).expect("fixture level");
	}
}

pub(super) fn write_meshlet(meshlets: &mut Buffer, index: usize, meshlet: ShaderMeshletData) {
	for (member, value) in [
		("vertex_info", Value::U32(meshlet.vertex_info)),
		("triangle_info", Value::U32(meshlet.triangle_info)),
		("cone", Value::U32(meshlet.cone)),
		("bounds", Value::U32(meshlet.bounds)),
	] {
		meshlets.write(Place::from(index).member(member), value).expect("fixture meshlet");
	}
}

pub(super) fn camera_task_payload(center_radii: &[[f32; 4]], mesh: TaskMeshFixture, workgroup_index: u32) -> Vec<Value> {
	task_payload(&run_meshlet_task_workgroup(&[IDENTITY_MATRIX], [0, 1], 0.0, center_radii, mesh, workgroup_index, None))
}

pub(super) fn task_group_entries(outputs: &TaskOutputs) -> Vec<Vec<[u32; 4]>> {
	let word = |i: usize| payload_word(outputs, i);
	let entry = |i: usize| (word(i >> 1) >> ((i & 1) * 12)) & 0xfff;
	(0..outputs.mesh_output_count().expect("mesh output count") as usize)
		.map(|group| {
			let first = (word(group) >> 24 & 255) as usize;
			let last = (first..).find(|&i| entry(i) & ENTRY_ENDS_GROUP != 0).expect("group end");
			(first..=last)
				.map(|i| {
					let p = entry(i);
					[p & 31, p >> 5 & 7, word(PAYLOAD_LEVELS + i), word(PAYLOAD_MESHLETS + i)]
				})
				.collect()
		})
		.collect()
}

fn payload_word(outputs: &TaskOutputs, index: usize) -> u32 {
	match outputs.payload_value("meshlet_instances", index) {
		Some(Value::U32(word)) => *word,
		word => panic!("unexpected task payload word: {word:?}"),
	}
}

pub(super) fn task_groups(outputs: &TaskOutputs) -> Vec<Vec<[u32; 2]>> {
	task_group_entries(outputs)
		.into_iter()
		.map(|g| g.into_iter().map(|[lane, view, ..]| [lane, view]).collect())
		.collect()
}

pub(super) fn task_payload(outputs: &TaskOutputs) -> Vec<Value> {
	task_groups(outputs)
		.into_iter()
		.flatten()
		.map(|[lane, view]| batched_meshlet_instance(lane, view))
		.collect()
}

pub(super) fn batched_meshlet_instance(relative_meshlet_index: u32, view_offset: u32) -> Value {
	Value::U32(relative_meshlet_index | (view_offset << VIEW_OFFSET_SHIFT))
}

pub(super) fn group_entry(lane: u32, view_offset: u32, ends_group: bool) -> u32 {
	lane | (view_offset << 5) | if ends_group { ENTRY_ENDS_GROUP } else { 0 }
}

#[derive(Clone, Copy)]
pub(super) struct PayloadEntry {
	pub(super) entry: u32,
	pub(super) meshlet: usize,
	pub(super) level: usize,
}

pub(super) fn mesh_task_payload(entries: &[PayloadEntry], instance: usize, work: u32) -> Vec<Value> {
	let mut words = vec![0u32; PAYLOAD_WORDS];
	for (i, entry) in entries.iter().enumerate() {
		words[i >> 1] |= (entry.entry & 0xfff) << ((i & 1) * 12);
		words[PAYLOAD_MESHLETS + i] = entry.meshlet as u32;
		words[PAYLOAD_LEVELS + i] = entry.level as u32;
	}
	words[PAYLOAD_WORK_WORD] = work;
	words[PAYLOAD_INSTANCES..PAYLOAD_INSTANCES + TASK_WORKGROUP_SIZE as usize].fill(instance as u32);
	words.into_iter().map(Value::U32).collect()
}

#[test]
pub(super) fn task_main_hands_its_work_to_the_mesh_stage() {
	let first = WORK_HEADER as u32;
	let outputs = run_meshlet_task_workgroup(&[IDENTITY_MATRIX], [0, 1], 0.0, &[[0.0, 0.0, 0.5, 0.1]], TaskMeshFixture::default(), 1, None);
	assert_eq!(outputs.payload_value("meshlet_instances", PAYLOAD_WORK_WORD), Some(&Value::U32(first + 1)));
	for lane in 0..TASK_WORKGROUP_SIZE as usize {
		assert_eq!(payload_word(&outputs, PAYLOAD_INSTANCES + lane), FIXTURE_INSTANCE_INDEX as u32);
	}
	let shared = run_meshlet_task_workgroup(
		&[IDENTITY_MATRIX], [0, 1], 0.0, &[[0.0, 0.0, 0.5, 0.1]],
		TaskMeshFixture { lane_meshlets: Some(&[0]), ..Default::default() }, 1, None,
	);
	assert_eq!(
		shared.payload_value("meshlet_instances", PAYLOAD_WORK_WORD),
		Some(&Value::U32((first + TASK_WORKGROUP_SIZE) | PAYLOAD_WORK_SHARED))
	);
}

#[test]
pub(super) fn task_main_groups_small_meshlets_into_full_mesh_grids() {
	let lanes = |counts| -> Vec<Vec<u32>> {
		let mesh = TaskMeshFixture { counts, ..Default::default() };
		let run = run_meshlet_task_workgroup(&[IDENTITY_MATRIX], [0, 1], 0.0, &[[0.0, 0.0, 0.5, 0.1]; 5], mesh, 0, None);
		task_groups(&run).into_iter().map(|g| g.into_iter().map(|[l, _]| l).collect()).collect()
	};
	assert_eq!(lanes([30, 10]), [vec![0, 1, 2, 3], vec![4]]);
	assert_eq!(lanes([8, 100]), [vec![0, 1], vec![2, 3], vec![4]]);
	assert_eq!(lanes([64, 126]), [vec![0, 1], vec![2, 3], vec![4]]);
}

#[test]
pub(super) fn task_main_culls_the_meshlet_each_shared_lane_names() {
	let mesh = TaskMeshFixture { counts: [20, 10], lane_meshlets: Some(&[2, 1, 0]), ..Default::default() };
	let outputs = run_meshlet_task_workgroup(
		&[IDENTITY_MATRIX], [0, 1], 0.0,
		&[[0.0, 0.0, 0.5, 0.1], [4.0, 0.0, 0.5, 0.1], [0.5, 0.0, 0.5, 0.1]],
		mesh, 0, None,
	);
	assert_eq!(task_groups(&outputs), [[[0, 0], [2, 0]]]);
}

#[test]
pub(super) fn task_main_compacts_the_in_frustum_meshlets_in_lane_order() {
	let payload = |radii: &[[f32; 4]], wg| camera_task_payload(radii, TaskMeshFixture::default(), wg);
	assert_eq!(payload(&[[0.0, 0.0, 0.5, 0.1]], 0), [batched_meshlet_instance(0, 0)]);
	assert_eq!(payload(&[[4.0, 0.0, 0.5, 0.1]], 0), []);
	assert_eq!(
		payload(&[[0.0, 0.0, 0.5, 0.1], [4.0, 0.0, 0.5, 0.1], [0.5, 0.0, 0.5, 0.1]], 0),
		[batched_meshlet_instance(0, 0), batched_meshlet_instance(2, 0)]
	);
	assert_eq!(payload(&[[0.0, 0.0, 0.5, 0.1]], 1), [batched_meshlet_instance(0, 0)]);
}

#[test]
fn task_main_culls_displaced_instances_by_bounds_grown_by_their_displacement_bound() {
	let payload = |deformation_bound| {
		let mesh = TaskMeshFixture {
			flags: MESH_INSTANCE_FLAG_DEFORMED,
			deformation_bound,
			bounding_sphere: [4.0, 0.0, 0.5, 0.1],
			..Default::default()
		};
		camera_task_payload(&[[4.0, 0.0, 0.5, 0.1]], mesh, 0)
	};
	assert_eq!(payload(0), []);
	assert_eq!(payload(2_000), []);
	assert_eq!(payload(3_000), [batched_meshlet_instance(0, 0)]);
}

#[test]
pub(super) fn task_main_culls_instances_outside_every_view_unless_skinned() {
	let payload = |flags| {
		let mesh = TaskMeshFixture { flags, bounding_sphere: [4.0, 0.0, 0.5, 0.1], ..Default::default() };
		let center = [if flags == 0 { 0.0 } else { 4.0 }, 0.0, 0.5, 0.1];
		task_payload(&run_meshlet_task_workgroup(&[IDENTITY_MATRIX; 2], [0, 2], 0.0, &[center], mesh, 0, None))
	};
	assert_eq!(payload(0), []);
	assert_eq!(payload(MESH_INSTANCE_FLAG_DEFORMED), [batched_meshlet_instance(0, 0), batched_meshlet_instance(0, 1)]);
}

#[test]
pub(super) fn task_main_skips_casters_narrower_than_the_minimum_extent() {
	let payload = |radius: f32, flags, caster_radius: Option<f32>| {
		let mesh = TaskMeshFixture { flags, bounding_sphere: [0.0, 0.0, 0.5, radius], caster_radius, ..Default::default() };
		let center = [0.0, 0.0, 0.5, if caster_radius.is_some() { 0.1 } else { radius }];
		task_payload(&run_meshlet_task_workgroup(&[IDENTITY_MATRIX], [0, 1], 0.5, &[center], mesh, 0, None))
	};
	assert_eq!(payload(0.2, 0, None), []);
	assert_eq!(payload(0.25, 0, None), [batched_meshlet_instance(0, 0)]);
	assert_eq!(payload(0.2, MESH_INSTANCE_FLAG_DEFORMED, None), [batched_meshlet_instance(0, 0)]);
	assert_eq!(payload(1.0, 0, Some(0.2)), []);
	assert_eq!(payload(1.0, 0, Some(0.25)), [batched_meshlet_instance(0, 0)]);
}

#[test]
pub(super) fn task_main_keeps_back_facing_meshlets_only_for_double_sided_meshes() {
	let count = |flags| camera_task_payload(&[[0.0, 0.0, 0.5, 0.1]], TaskMeshFixture { flags, back_facing: true, ..Default::default() }, 0).len();
	assert_eq!(count(0), 0);
	assert_eq!(count(MESH_INSTANCE_FLAG_DOUBLE_SIDED), 1);
}

#[test]
pub(super) fn task_main_emits_and_counts_one_meshlet_copy_per_view_that_sees_it() {
	let run = |counts_meshlets, radii: &[[f32; 4]]| {
		let mut vps = [horizontally_translated_matrix(4.0); 8];
		vps[3] = IDENTITY_MATRIX;
		vps[5] = IDENTITY_MATRIX;
		run_meshlet_task_workgroup(&vps, [2, 4], 0.0, radii, TaskMeshFixture { counts_meshlets, ..Default::default() }, 0, None)
	};
	assert_eq!(task_payload(&run(false, &[[0.0, 0.0, 0.5, 0.1]])), [batched_meshlet_instance(0, 1), batched_meshlet_instance(0, 3)]);
	let radii = [[0.0, 0.0, 0.5, 0.1], [0.5, 0.0, 0.5, 0.1], [4.0, 0.0, 0.5, 0.1]];
	let counted = run(true, &radii).kept_meshlets;
	assert_eq!((counted[3], counted[5], counted.iter().sum::<u32>()), (2, 2, 4));
	assert!(run(false, &radii).kept_meshlets.iter().all(|&c| c == 0));
}

pub(super) fn view_levels(run: &TaskRun, view_count: u32) -> Vec<[u32; 2]> {
	let entries = task_group_entries(run).concat();
	let level_record = |s: usize| if s == 0 { FIXTURE_LEVEL_INDEX } else { coarser_level_record(s - 1) };
	let first_meshlet = |s: usize| if s == 0 { FIXTURE_MESHLET_INDEX } else { coarser_level_meshlet(s - 1) };
	let steps_of = |rec: u32| (0..=COARSER_LEVELS.len()).find(|&s| level_record(s) as u32 == rec).expect("fixture level");
	for &[lane, _, level, meshlet] in &entries {
		assert_eq!(meshlet, first_meshlet(steps_of(level)) as u32 + lane, "lane {lane}'s meshlet");
	}
	(0..view_count)
		.map(|v| {
			let ve: Vec<_> = entries.iter().filter(|[_, ev, ..]| *ev == v).collect();
			[ve.len() as u32, ve.first().map_or(0, |[_, _, level, _]| steps_of(*level) as u32)]
		})
		.collect()
}

pub(super) fn shadow_view_level(mesh: TaskMeshFixture) -> [u32; 2] {
	let mesh = TaskMeshFixture { coarser_levels: COARSER_LEVELS, ..mesh };
	view_levels(&run_meshlet_task_workgroup(&[IDENTITY_MATRIX; 2], [1, 1], 0.0, &LEVEL_MESHLETS, mesh, 0, None), 1)[0]
}

#[test]
pub(super) fn shadow_views_draw_the_coarsest_level_their_texels_hide() {
	let coarse = TaskMeshFixture { view_texels: 4.0, ..Default::default() };
	for (mesh, expected) in [
		(coarse, [2, 2]),
		(TaskMeshFixture { shadow_level_error: 2.0, ..coarse }, [1, 3]),
		(TaskMeshFixture { view_texels: 1024.0, ..coarse }, [5, 0]),
		(TaskMeshFixture { flags: MESH_INSTANCE_FLAG_DEFORMED, ..coarse }, [5, 0]),
		(TaskMeshFixture { shadow_level_error: 0.0, ..coarse }, [5, 0]),
		(TaskMeshFixture { view_texels: 0.0, ..coarse }, [5, 0]),
	] {
		assert_eq!(shadow_view_level(mesh), expected);
	}
}

#[test]
pub(super) fn each_view_of_a_batch_draws_the_level_its_own_texels_show() {
	let mut wide = IDENTITY_MATRIX;
	wide[0] = 0.25;
	wide[5] = 0.25;
	let mesh = TaskMeshFixture { coarser_levels: COARSER_LEVELS, view_texels: 16.0, ..Default::default() };
	let run = run_meshlet_task_workgroup(&[IDENTITY_MATRIX, IDENTITY_MATRIX, wide], [1, 2], 0.0, &LEVEL_MESHLETS, mesh, 0, None);
	assert_eq!(view_levels(&run, 2), [[3, 1], [2, 2]]);
}

#[test]
pub(super) fn a_perspective_shadow_view_draws_coarser_levels_farther_from_its_light() {
	let light = column_major(fixture_camera(1.0).view_projection());
	let level_at = |z: f32| {
		let mesh = TaskMeshFixture { bounding_sphere: [0.0, 0.0, z, 0.5], coarser_levels: COARSER_LEVELS, view_texels: 4.0, ..Default::default() };
		view_levels(&run_meshlet_task_workgroup(&[light; 2], [1, 1], 0.0, &[[0.0, 0.0, z, 0.1]; 5], mesh, 0, None), 1)[0]
	};
	assert_eq!(level_at(1.2), [3, 1]);
	assert_eq!(level_at(3.0), [1, 3]);
}

pub(super) fn fixture_camera(aspect_ratio: f32) -> crate::rendering::View {
	crate::rendering::View::new_perspective(
		math::Degrees::new(90.0), aspect_ratio, 0.1, 100.0, math::Point::origin(), math::UnitVector::z_axis(),
	)
}
