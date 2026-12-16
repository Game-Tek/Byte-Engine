//! Tests of the meshlet task stage: frustum and extent culling, grouping, and the level each view draws.

use super::*;

/// A column-major affine identity matrix in the BESL VM representation.
pub(super) const IDENTITY_AFFINE_MATRIX: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// Returns a view-projection matrix that moves identity geometry outside the horizontal clip range.
pub(super) const fn horizontally_translated_matrix(translation: f32) -> [f32; 16] {
	let mut matrix = IDENTITY_MATRIX;
	matrix[12] = translation;
	matrix
}

/// The `TaskMeshFixture` struct selects the instance and normal-cone inputs a task-culling test exercises.
#[derive(Clone, Copy)]
pub(super) struct TaskMeshFixture {
	/// The instance's `ShaderMeshInstance` flags, such as [`MESH_INSTANCE_FLAG_DEFORMED`].
	pub(super) flags: u32,
	/// How far a deformed instance's vertices may leave the level's bounds, in millimeters, or
	/// [`UNBOUNDED_DEFORMATION`] for a posed skinned instance, as `ShaderMeshInstance::set_own_vertices` stores it.
	pub(super) deformation_bound: u32,
	/// Gives every meshlet a narrow normal cone facing straight away from the camera at the origin. Otherwise the
	/// cone test is disabled, so the fixture isolates frustum and skinning behavior.
	pub(super) back_facing: bool,
	/// The sphere of the instance's level, which task shaders test before any meshlet and decode the meshlets' spheres
	/// within. The fixture's model is the identity.
	pub(super) bounding_sphere: [f32; 4],
	/// The radius the level casts shadows with, when it differs from its sphere's: one copy's, for a cluster mesh.
	pub(super) caster_radius: Option<f32>,
	/// Every meshlet's vertex and triangle counts. The default fills a mesh grid, so each meshlet draws alone.
	pub(super) counts: [u8; 2],
	/// The meshlet each lane's own work item names, counted from the level's first, for a workgroup whose lanes
	/// have items of their own. `None` runs a workgroup with one item: the instance's first chunk of meshlets.
	pub(super) lane_meshlets: Option<&'static [u32]>,
	/// Whether the frame counts the meshlets each view keeps, as `render.lod.count-meshlets` asks.
	pub(super) counts_meshlets: bool,
	/// The primitive's resident levels coarser than the one the instance record names, from fine to coarse: each
	/// level's error and how many of the fixture's meshlets it holds, counted from the first.
	pub(super) coarser_levels: &'static [(f32, u32)],
	/// The texels across the views' targets, as a shadow pass gives them, or zero as the camera's passes do.
	pub(super) view_texels: f32,
	/// The texels of error a shadow view's level may show this frame, or zero in a frame that forces a level.
	pub(super) shadow_level_error: f32,
}

impl Default for TaskMeshFixture {
	fn default() -> Self {
		Self {
			flags: 0,
			deformation_bound: UNBOUNDED_DEFORMATION,
			back_facing: false,
			// Wide enough to reach every fixture meshlet, so the instance test passes unless a test moves it.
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

/// Returns the record of coarser level `level` of a [`TaskMeshFixture`]. The records lie apart, so only their links
/// lead from one to the next.
pub(super) const fn coarser_level_record(level: usize) -> usize {
	FIXTURE_LEVEL_INDEX + 5 * (level + 1)
}

/// Returns the first meshlet of coarser level `level` of a [`TaskMeshFixture`].
pub(super) const fn coarser_level_meshlet(level: usize) -> usize {
	FIXTURE_MESHLET_INDEX + TASK_WORKGROUP_SIZE as usize * (level + 1)
}

/// The `TaskRun` struct is what one task workgroup left behind: the payload it handed its mesh grids, which it reads
/// as, and the meshlets it counted for each view of the scene's views.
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

/// Executes one exact production task workgroup at its global dispatch position over consecutive meshlets, culling
/// against `view_count` views from `view_base`.
///
/// View `i` draws with `view_projections[i]`, and only instances at least `minimum_caster_extent` normalized device
/// units across. With `occlusion`, the workgroup also culls by occlusion as the camera's passes do, and view zero is
/// [`fixture_camera`] at an aspect ratio of two.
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
	assert!(
		(1..=TASK_WORKGROUP_SIZE).contains(&meshlet_count),
		"Task meshlet fixture must hold between one meshlet and one workgroup of meshlets."
	);
	let mut views = program.buffer(VIEWS);
	for (view_index, view_projection) in view_projections.iter().copied().enumerate() {
		views
			.write(
				Place::from(view_index).member("view_projection"),
				Value::Mat4F(view_projection),
			)
			.expect("task view");
		views
			.write(
				Place::from(view_index).member("inverse_view"),
				Value::Mat4x3F(IDENTITY_AFFINE_MATRIX),
			)
			.expect("task inverse view");
	}
	if occlusion.is_some() {
		let camera = fixture_camera(2.0);
		for (member, value) in [
			("view_projection", Value::Mat4F(column_major(camera.view_projection()))),
			("view", Value::Mat4x3F(bytemuck::cast(ghi::pod::Mat4x3f::from(camera.view())))),
			("near", Value::F32(camera.near())),
			("far", Value::F32(camera.far())),
		] {
			views
				.write(Place::from(0).member(member), value)
				.expect("task occlusion camera");
		}
	}
	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, FIXTURE_TABLE_LENGTH);
	write_fixture_mesh_instance(&mut mesh_instances, mesh.flags, [0, mesh.deformation_bound]);
	let mut primitive_lods = program.array_buffer(PRIMITIVE_LODS, FIXTURE_TABLE_LENGTH);
	let caster_radius = mesh.caster_radius.unwrap_or(mesh.bounding_sphere[3]);
	// The instance's own level, then each coarser one, linked from fine to coarse.
	let record = |level: usize| match level {
		0 => FIXTURE_LEVEL_INDEX,
		level => coarser_level_record(level - 1),
	};
	let [lx, ly, lz, lr] = mesh.bounding_sphere;
	let aabb_min = [lx - lr, ly - lr, lz - lr];
	let aabb_extent = [lr * 2.0; 3];
	for level in 0..=mesh.coarser_levels.len() {
		let (error, meshlet_count, first_meshlet) = match level {
			0 => (0.0, meshlet_count, FIXTURE_MESHLET_INDEX),
			level => {
				let (error, meshlet_count) = mesh.coarser_levels[level - 1];
				(error, meshlet_count, coarser_level_meshlet(level - 1))
			}
		};
		let coarser = if level < mesh.coarser_levels.len() {
			record(level + 1) as u32
		} else {
			NO_COARSER_LEVEL
		};
		write_level(
			&mut primitive_lods,
			record(level),
			ShaderPrimitiveLod {
				bounds_min_radius: [aabb_min[0], aabb_min[1], aabb_min[2], lr],
				bounds_extent_caster: [aabb_extent[0], aabb_extent[1], aabb_extent[2], caster_radius],
				first_meshlet: first_meshlet as u32,
				meshlet_count,
				error,
				coarser,
				..Default::default()
			},
		);
	}
	let mut meshlets = program.array_buffer(MESHLETS, coarser_level_meshlet(mesh.coarser_levels.len()));
	// Every level holds the same meshlets, a coarser one fewer of them.
	let level_meshlets = std::iter::once((FIXTURE_MESHLET_INDEX, center_radii.len())).chain(
		mesh.coarser_levels
			.iter()
			.enumerate()
			.map(|(level, &(_, count))| (coarser_level_meshlet(level), count as usize)),
	);
	for (first_meshlet, center_radius) in level_meshlets.flat_map(|(first, count)| {
		center_radii[..count]
			.iter()
			.copied()
			.enumerate()
			.map(move |(offset, sphere)| (first + offset, sphere))
	}) {
		// A cutoff past one disables cone rejection. The back-facing cone points along +Z, the direction from the
		// camera at the origin to the meshlet.
		let cone_cutoff = if mesh.back_facing { 0.5 } else { 2.0 };
		let meshlet = ShaderMeshletData::new(
			0,
			0,
			mesh.counts,
			center_radius,
			aabb_min,
			aabb_extent,
			lr,
			[0.0, 0.0, 1.0],
			cone_cutoff,
		);
		write_meshlet(&mut meshlets, first_meshlet, meshlet);
	}
	let mut push_constant = program.push_constant_buffer();
	for (member, value) in [
		("work_range", 0),
		("view_base", view_base),
		("layer_base", 0),
		("view_count", view_count),
		(
			"occlusion_phase",
			occlusion
				.as_ref()
				.map_or(OcclusionPhase::Disabled, |occlusion| occlusion.phase) as u32,
		),
		("shared_lanes", u32::from(mesh.lane_meshlets.is_some())),
	] {
		push_constant.write(member, Value::U32(value)).expect("task push constant");
	}
	push_constant
		.write("minimum_caster_extent", Value::F32(minimum_caster_extent))
		.expect("task minimum caster extent");
	push_constant
		.write("view_texels", Value::F32(mesh.view_texels))
		.expect("task view texels");
	let work_length = WORK_HEADER + FIXTURE_TABLE_LENGTH;
	let mut mesh_dispatch_work = program.array_buffer(MESH_DISPATCH_WORK, work_length);
	// The dispatch draws the first work range, whose items follow the ranges.
	mesh_dispatch_work
		.write(0, Value::U32(WORK_HEADER as u32))
		.expect("first work range");
	match mesh.lane_meshlets {
		None => {
			let packed_work = MeshDispatchWorkItem::new(FIXTURE_INSTANCE_INDEX as u32, 0).packed;
			mesh_dispatch_work
				.write(WORK_HEADER + workgroup_index as usize, Value::U32(packed_work))
				.expect("compact mesh dispatch work");
		}
		// Each lane's item, then empty items for the lanes without one.
		Some(lane_meshlets) => {
			for lane in 0..TASK_WORKGROUP_SIZE as usize {
				let item = lane_meshlets.get(lane).map_or(MeshDispatchWorkItem::EMPTY, |&meshlet| {
					MeshDispatchWorkItem::new(FIXTURE_INSTANCE_INDEX as u32, meshlet)
				});
				mesh_dispatch_work
					.write(
						WORK_HEADER + (workgroup_index * TASK_WORKGROUP_SIZE) as usize + lane,
						Value::U32(item.packed),
					)
					.expect("shared mesh dispatch work");
			}
		}
	}
	// The record is keyed by the work item's position among the frame's items.
	let mut occlusion_visibility = program.array_buffer(OCCLUSION_VISIBILITY, FIXTURE_TABLE_LENGTH);
	if let Some(occlusion) = &occlusion {
		occlusion_visibility
			.write(workgroup_index as usize, Value::U32(*occlusion.record))
			.expect("task occlusion record");
	}

	let mut frame = program.buffer(FRAME);
	frame
		.write("counts_meshlets", Value::U32(u32::from(mesh.counts_meshlets)))
		.expect("task frame");
	frame
		.write("shadow_level_error", Value::F32(mesh.shadow_level_error))
		.expect("task frame");
	let mut kept_meshlets = program.buffer(KEPT_MESHLETS);

	let mut task_outputs = TaskOutputs::new();
	let lanes = (0..TASK_WORKGROUP_SIZE)
		.map(|lane| Lane {
			thread_idx: lane,
			thread_position: workgroup_index * TASK_WORKGROUP_SIZE + lane,
			..Lane::default()
		})
		.collect::<Vec<_>>();
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(VIEWS, &mut views);
	descriptors.bind_buffer(FRAME, &mut frame);
	descriptors.bind_buffer(KEPT_MESHLETS, &mut kept_meshlets);
	descriptors.bind_buffer(MESH_INSTANCES, &mut mesh_instances);
	descriptors.bind_buffer(PRIMITIVE_LODS, &mut primitive_lods);
	descriptors.bind_buffer(MESHLETS, &mut meshlets);
	descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut mesh_dispatch_work);
	let record = occlusion.map(|occlusion| {
		descriptors.bind_texture(OCCLUSION_PYRAMID, occlusion.pyramid);
		descriptors.bind_buffer(OCCLUSION_VISIBILITY, &mut occlusion_visibility);
		occlusion.record
	});
	descriptors.bind_push_constant(&mut push_constant);
	descriptors.bind_task_outputs(&mut task_outputs);
	run_workgroup(&program, descriptors, &lanes);
	if let Some(record) = record {
		*record = read_u32(&occlusion_visibility, workgroup_index as usize);
	}
	let kept_meshlets = (0..super::super::layout::VIEW_COUNT)
		.map(|view| read_u32(&kept_meshlets, view))
		.collect();
	TaskRun {
		outputs: task_outputs,
		kept_meshlets,
	}
}

/// Writes the fixture instance's record: the identity model, drawing the fixture level with `flags`, material zero, and
/// the `surface` words.
pub(super) fn write_fixture_mesh_instance(mesh_instances: &mut Buffer, flags: u32, surface: [u32; 2]) {
	for (member, value) in [
		("model", Value::Mat4x3F(IDENTITY_AFFINE_MATRIX)),
		("level", Value::U32(FIXTURE_LEVEL_INDEX as u32 | flags)),
		("material", Value::U32(0)),
		("surface", Value::Vec2U(surface)),
	] {
		mesh_instances
			.write(Place::from(FIXTURE_INSTANCE_INDEX).member(member), value)
			.expect("fixture mesh field");
	}
}

/// Writes the fixture level's record: `meshlet_count` meshlets from the fixture meshlet, inside `bounding_sphere`, over
/// vertices from `vertex_base`.
pub(super) fn write_fixture_level(
	primitive_lods: &mut Buffer,
	bounding_sphere: [f32; 4],
	meshlet_count: u32,
	vertex_base: u32,
) {
	write_fixture_level_caster(
		primitive_lods,
		bounding_sphere,
		bounding_sphere[3],
		meshlet_count,
		vertex_base,
	);
}

/// Writes the fixture level's record as [`write_fixture_level`] does, casting shadows with `caster_radius` where one
/// object casts with its whole sphere.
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

/// Writes `level` at `index` of a level record buffer.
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
		primitive_lods
			.write(Place::from(index).member(member), value)
			.expect("fixture level field");
	}
}

/// Writes `meshlet` at `index` of a meshlet buffer.
pub(super) fn write_meshlet(meshlets: &mut Buffer, index: usize, meshlet: ShaderMeshletData) {
	for (member, value) in [
		("vertex_info", Value::U32(meshlet.vertex_info)),
		("triangle_info", Value::U32(meshlet.triangle_info)),
		("cone", Value::U32(meshlet.cone)),
		("bounds", Value::U32(meshlet.bounds)),
	] {
		meshlets
			.write(Place::from(index).member(member), value)
			.expect("fixture meshlet field");
	}
}

/// Runs one task workgroup against the camera, view zero, and returns every payload word it emitted.
pub(super) fn camera_task_payload(center_radii: &[[f32; 4]], mesh: TaskMeshFixture, workgroup_index: u32) -> Vec<Value> {
	task_payload(&run_meshlet_task_workgroup(
		&[IDENTITY_MATRIX],
		[0, 1],
		0.0,
		center_radii,
		mesh,
		workgroup_index,
		None,
	))
}

/// Reads the groups a task workgroup handed its mesh grids, in grid order: each group's entries as the lane that kept
/// the meshlet, the view's offset into the batch, the level record the view draws, and the meshlet.
pub(super) fn task_group_entries(outputs: &TaskOutputs) -> Vec<Vec<[u32; 4]>> {
	let word = |index: usize| payload_word(outputs, index);
	let entry = |index: usize| (word(index >> 1) >> ((index & 1) * 12)) & 0xfff;
	(0..outputs.mesh_output_count().expect("task mesh output count") as usize)
		.map(|group| {
			let first = (word(group) >> 24 & 255) as usize;
			let last = (first..)
				.find(|&index| entry(index) & ENTRY_ENDS_GROUP != 0)
				.expect("a group ends");
			(first..=last)
				.map(|index| {
					let packed = entry(index);
					[
						packed & 31,
						packed >> 5 & 7,
						word(PAYLOAD_LEVELS + index),
						word(PAYLOAD_MESHLETS + index),
					]
				})
				.collect()
		})
		.collect()
}

/// Reads payload word `index` a task workgroup wrote.
fn payload_word(outputs: &TaskOutputs, index: usize) -> u32 {
	match outputs.payload_value("meshlet_instances", index) {
		Some(Value::U32(word)) => *word,
		word => panic!("Unexpected task payload word: {word:?}."),
	}
}

/// Reads the groups a task workgroup handed its mesh grids, in grid order: each group's entries as the lane that kept
/// the meshlet and the view's offset into the batch.
pub(super) fn task_groups(outputs: &TaskOutputs) -> Vec<Vec<[u32; 2]>> {
	task_group_entries(outputs)
		.into_iter()
		.map(|group| group.into_iter().map(|[lane, view, ..]| [lane, view]).collect())
		.collect()
}

/// Reads every meshlet a task workgroup emitted, in emission order, each as [`batched_meshlet_instance`] writes it.
pub(super) fn task_payload(outputs: &TaskOutputs) -> Vec<Value> {
	task_groups(outputs)
		.into_iter()
		.flatten()
		.map(|[lane, view_offset]| batched_meshlet_instance(lane, view_offset))
		.collect()
}

/// What [`task_payload`] reads for a fixture meshlet seen by the view `view_offset` steps into its batch.
///
/// `relative_meshlet_index` counts from the first meshlet of the instance's level, which is the lane that culls it.
pub(super) fn batched_meshlet_instance(relative_meshlet_index: u32, view_offset: u32) -> Value {
	Value::U32(relative_meshlet_index | (view_offset << VIEW_OFFSET_SHIFT))
}

/// Returns the 12-bit payload entry of `lane`'s meshlet in the view `view_offset` steps into its batch.
pub(super) fn group_entry(lane: u32, view_offset: u32, ends_group: bool) -> u32 {
	let ends = if ends_group { ENTRY_ENDS_GROUP } else { 0 };
	lane | (view_offset << 5) | ends
}

/// The `PayloadEntry` struct is one kept meshlet as a task stage hands it to a mesh grid, which mesh-stage tests build
/// payloads from: its 12-bit [`group_entry`], the scene's meshlet it draws, and the level record of that meshlet.
#[derive(Clone, Copy)]
pub(super) struct PayloadEntry {
	pub(super) entry: u32,
	pub(super) meshlet: usize,
	pub(super) level: usize,
}

/// Returns the payload a task workgroup hands its mesh grids: `entries` forming group zero, `work` in the work word, and
/// `instance` as every lane's instance.
pub(super) fn mesh_task_payload(entries: &[PayloadEntry], instance: usize, work: u32) -> Vec<Value> {
	let mut words = vec![0u32; PAYLOAD_WORDS];
	for (index, entry) in entries.iter().enumerate() {
		words[index >> 1] |= (entry.entry & 0xfff) << ((index & 1) * 12);
		words[PAYLOAD_MESHLETS + index] = entry.meshlet as u32;
		words[PAYLOAD_LEVELS + index] = entry.level as u32;
	}
	words[PAYLOAD_WORK_WORD] = work;
	words[PAYLOAD_INSTANCES..PAYLOAD_INSTANCES + TASK_WORKGROUP_SIZE as usize].fill(instance as u32);
	words.into_iter().map(Value::U32).collect()
}

/// Verifies the task stage hands every mesh grid its workgroup's first work item and each lane's instance.
#[test]
pub(super) fn task_main_hands_its_work_to_the_mesh_stage() {
	let work = |mesh| {
		let outputs = run_meshlet_task_workgroup(&[IDENTITY_MATRIX], [0, 1], 0.0, &[[0.0, 0.0, 0.5, 0.1]], mesh, 1, None);
		outputs.payload_value("meshlet_instances", PAYLOAD_WORK_WORD).cloned()
	};

	// The range's items follow the ranges at the start of the work buffer.
	let first = WORK_HEADER as u32;
	assert_eq!(work(TaskMeshFixture::default()), Some(Value::U32(first + 1)));
	// Every lane of a chunk workgroup names the chunk's instance, which its mesh grids load without the work item.
	let outputs = run_meshlet_task_workgroup(
		&[IDENTITY_MATRIX],
		[0, 1],
		0.0,
		&[[0.0, 0.0, 0.5, 0.1]],
		TaskMeshFixture::default(),
		1,
		None,
	);
	for lane in 0..TASK_WORKGROUP_SIZE as usize {
		assert_eq!(
			payload_word(&outputs, PAYLOAD_INSTANCES + lane),
			FIXTURE_INSTANCE_INDEX as u32
		);
	}
	// Lanes with items of their own take 32 of them to a workgroup.
	let shared = TaskMeshFixture {
		lane_meshlets: Some(&[0]),
		..Default::default()
	};
	assert_eq!(
		work(shared),
		Some(Value::U32((first + TASK_WORKGROUP_SIZE) | PAYLOAD_WORK_SHARED))
	);
}

/// Verifies small meshlets share a mesh grid while its vertices and triangles hold them, and start another when not.
#[test]
pub(super) fn task_main_groups_small_meshlets_into_full_mesh_grids() {
	let groups = |counts| {
		let mesh = TaskMeshFixture {
			counts,
			..Default::default()
		};
		task_groups(&run_meshlet_task_workgroup(
			&[IDENTITY_MATRIX],
			[0, 1],
			0.0,
			&[[0.0, 0.0, 0.5, 0.1]; 5],
			mesh,
			0,
			None,
		))
	};
	let lanes = |groups: Vec<Vec<[u32; 2]>>| -> Vec<Vec<u32>> {
		groups
			.into_iter()
			.map(|group| group.into_iter().map(|[lane, _]| lane).collect())
			.collect()
	};

	// Four meshlets of 30 vertices fit the 128 a grid emits, and a fifth doesn't.
	assert_eq!(lanes(groups([30, 10])), [vec![0, 1, 2, 3], vec![4]]);
	// Triangles bound a group as well: two meshlets of 100 fit the 252 a grid emits.
	assert_eq!(lanes(groups([8, 100])), [vec![0, 1], vec![2, 3], vec![4]]);
	// Two full meshlets share a grid.
	assert_eq!(lanes(groups([64, 126])), [vec![0, 1], vec![2, 3], vec![4]]);
}

/// Verifies lanes with work items of their own cull the meshlets their items name, and lanes without one emit nothing.
#[test]
pub(super) fn task_main_culls_the_meshlet_each_shared_lane_names() {
	let mesh = TaskMeshFixture {
		counts: [20, 10],
		// The second lane's meshlet lies outside the frustum.
		lane_meshlets: Some(&[2, 1, 0]),
		..Default::default()
	};
	let outputs = run_meshlet_task_workgroup(
		&[IDENTITY_MATRIX],
		[0, 1],
		0.0,
		&[[0.0, 0.0, 0.5, 0.1], [4.0, 0.0, 0.5, 0.1], [0.5, 0.0, 0.5, 0.1]],
		mesh,
		0,
		None,
	);

	assert_eq!(task_groups(&outputs), [[[0, 0], [2, 0]]]);
}

/// Verifies camera culling keeps an intersecting meshlet and rejects one outside the frustum, that workgroup barriers
/// and atomics compact the kept meshlets in lane order, and that culling reads the work item the global dispatch
/// position selects.
#[test]
pub(super) fn task_main_compacts_the_in_frustum_meshlets_in_lane_order() {
	let payload =
		|center_radii: &[[f32; 4]], workgroup| camera_task_payload(center_radii, TaskMeshFixture::default(), workgroup);

	assert_eq!(payload(&[[0.0, 0.0, 0.5, 0.1]], 0), [batched_meshlet_instance(0, 0)]);
	assert_eq!(payload(&[[4.0, 0.0, 0.5, 0.1]], 0), []);
	assert_eq!(
		payload(&[[0.0, 0.0, 0.5, 0.1], [4.0, 0.0, 0.5, 0.1], [0.5, 0.0, 0.5, 0.1]], 0),
		[batched_meshlet_instance(0, 0), batched_meshlet_instance(2, 0)]
	);
	assert_eq!(payload(&[[0.0, 0.0, 0.5, 0.1]], 1), [batched_meshlet_instance(0, 0)]);
}

/// Verifies a displaced instance reaches a view exactly when its level's and meshlets' bounds, grown by its
/// displacement bound, reach it: a sphere 3 units right of the view's edge-to-edge range, at x = 4, shows once it grows
/// by more than 2.9 meters.
#[test]
fn task_main_culls_displaced_instances_by_bounds_grown_by_their_displacement_bound() {
	let payload = |deformation_bound| {
		let mesh = TaskMeshFixture {
			flags: MESH_INSTANCE_FLAG_DEFORMED,
			deformation_bound,
			bounding_sphere: [4.0, 0.0, 0.5, 0.1],
			..Default::default()
		};
		task_payload(&run_meshlet_task_workgroup(
			&[IDENTITY_MATRIX],
			[0, 1],
			0.0,
			&[[4.0, 0.0, 0.5, 0.1]],
			mesh,
			0,
			None,
		))
	};

	assert_eq!(payload(0), []);
	assert_eq!(payload(2_000), []);
	assert_eq!(payload(3_000), [batched_meshlet_instance(0, 0)]);
}

/// Verifies the task emits nothing for an instance whose bounds no view reaches, even where its meshlet bounds would
/// pass on their own, while posed geometry reaches every view of the batch, whatever its bind-pose bounds.
#[test]
pub(super) fn task_main_culls_instances_outside_every_view_unless_skinned() {
	let payload = |flags| {
		let mesh = TaskMeshFixture {
			flags,
			bounding_sphere: [4.0, 0.0, 0.5, 0.1],
			..Default::default()
		};
		let center_radius = [if flags == 0 { 0.0 } else { 4.0 }, 0.0, 0.5, 0.1];
		task_payload(&run_meshlet_task_workgroup(
			&[IDENTITY_MATRIX; 2],
			[0, 2],
			0.0,
			&[center_radius],
			mesh,
			0,
			None,
		))
	};

	assert_eq!(payload(0), []);
	assert_eq!(
		payload(MESH_INSTANCE_FLAG_DEFORMED),
		[batched_meshlet_instance(0, 0), batched_meshlet_instance(0, 1)]
	);
}

/// Verifies an orthographic view skips an instance narrower than the minimum caster extent and keeps one at least that
/// wide, while a skinned instance reaches the view whatever its size. A cluster mesh's level is measured by its caster
/// radius: a level whose sphere is wide, because it spans many copies, is skipped when its largest copy is narrower.
#[test]
pub(super) fn task_main_skips_casters_narrower_than_the_minimum_extent() {
	// The identity view-projection is orthographic at one normalized device unit per meter, so a sphere of radius r is
	// 2r across.
	let payload = |radius: f32, flags, caster_radius| {
		let mesh = TaskMeshFixture {
			flags,
			bounding_sphere: [0.0, 0.0, 0.5, radius],
			caster_radius,
			..Default::default()
		};
		let center_radius = [0.0, 0.0, 0.5, if caster_radius.is_some() { 0.1 } else { radius }];
		task_payload(&run_meshlet_task_workgroup(
			&[IDENTITY_MATRIX],
			[0, 1],
			0.5,
			&[center_radius],
			mesh,
			0,
			None,
		))
	};

	assert_eq!(payload(0.2, 0, None), []);
	assert_eq!(payload(0.25, 0, None), [batched_meshlet_instance(0, 0)]);
	assert_eq!(
		payload(0.2, MESH_INSTANCE_FLAG_DEFORMED, None),
		[batched_meshlet_instance(0, 0)]
	);
	// Two units across, well past the half unit the view asks for.
	assert_eq!(payload(1.0, 0, Some(0.2)), []);
	assert_eq!(payload(1.0, 0, Some(0.25)), [batched_meshlet_instance(0, 0)]);
}

/// Verifies the task rejects a meshlet facing away from the view unless its material is double-sided.
#[test]
pub(super) fn task_main_keeps_back_facing_meshlets_only_for_double_sided_meshes() {
	let visible_meshlets = |flags| {
		let mesh = TaskMeshFixture {
			flags,
			back_facing: true,
			..Default::default()
		};
		camera_task_payload(&[[0.0, 0.0, 0.5, 0.1]], mesh, 0).len()
	};

	assert_eq!(visible_meshlets(0), 0);
	assert_eq!(visible_meshlets(MESH_INSTANCE_FLAG_DOUBLE_SIDED), 1);
}

/// Verifies a task culls each meshlet against every view of its batch and tags each emitted copy with the view that
/// kept it, and that a frame that counts meshlets adds each kept meshlet to its view's count, while a frame that
/// doesn't leaves the counts alone.
#[test]
pub(super) fn task_main_emits_and_counts_one_meshlet_copy_per_view_that_sees_it() {
	let run = |counts_meshlets, center_radii: &[[f32; 4]]| {
		let mut view_projections = [horizontally_translated_matrix(4.0); 8];
		view_projections[3] = IDENTITY_MATRIX;
		view_projections[5] = IDENTITY_MATRIX;
		let mesh = TaskMeshFixture {
			counts_meshlets,
			..Default::default()
		};
		// Views 2 through 5: only views 3 and 5, the batch's second and fourth, see the meshlets.
		run_meshlet_task_workgroup(&view_projections, [2, 4], 0.0, center_radii, mesh, 0, None)
	};

	assert_eq!(
		task_payload(&run(false, &[[0.0, 0.0, 0.5, 0.1]])),
		[batched_meshlet_instance(0, 1), batched_meshlet_instance(0, 3)]
	);
	// The last meshlet lies outside both views.
	let center_radii = [[0.0, 0.0, 0.5, 0.1], [0.5, 0.0, 0.5, 0.1], [4.0, 0.0, 0.5, 0.1]];
	let counted = run(true, &center_radii).kept_meshlets;
	assert_eq!((counted[3], counted[5]), (2, 2));
	assert_eq!(counted.iter().sum::<u32>(), 4);
	assert!(run(false, &center_radii).kept_meshlets.iter().all(|&count| count == 0));
}

/* Per-view detail levels */

/// Five meshlets every fixture view sees whole.
pub(super) const LEVEL_MESHLETS: [[f32; 4]; 5] = [[0.0, 0.0, 0.5, 0.1]; 5];
/// Coarser levels of 3, 2, and 1 of those meshlets, with errors of 0.1, 0.4, and 0.6 units.
pub(super) const COARSER_LEVELS: &[(f32, u32)] = &[(0.1, 3), (0.4, 2), (0.6, 1)];

/// Reads what each view of a batch drew of the fixture instance: how many of its meshlets the view kept, and how many
/// levels coarser than the instance's own the level record of the view's entries lies. Asserts each entry names its
/// lane's meshlet of that level.
pub(super) fn view_levels(run: &TaskRun, view_count: u32) -> Vec<[u32; 2]> {
	let entries = task_group_entries(run).concat();
	let level_record = |steps: usize| match steps {
		0 => FIXTURE_LEVEL_INDEX,
		steps => coarser_level_record(steps - 1),
	};
	let first_meshlet = |steps: usize| match steps {
		0 => FIXTURE_MESHLET_INDEX,
		steps => coarser_level_meshlet(steps - 1),
	};
	let steps_of = |record: u32| {
		(0..=COARSER_LEVELS.len())
			.find(|&steps| level_record(steps) as u32 == record)
			.expect("an entry names a fixture level")
	};
	for &[lane, _, level, meshlet] in &entries {
		assert_eq!(
			meshlet,
			(first_meshlet(steps_of(level)) as u32) + lane,
			"lane {lane}'s meshlet"
		);
	}
	(0..view_count)
		.map(|view| {
			let view_entries: Vec<_> = entries.iter().filter(|[_, entry_view, ..]| *entry_view == view).collect();
			let kept = view_entries.len() as u32;
			let steps = view_entries.first().map_or(0, |[_, _, level, _]| steps_of(*level) as u32);
			[kept, steps]
		})
		.collect()
}

/// Runs one shadow batch of the identity view, orthographic at one normalized device unit per world unit, over the
/// fixture instance with [`COARSER_LEVELS`], and returns what the view drew as [`view_levels`] reads it.
pub(super) fn shadow_view_level(mesh: TaskMeshFixture) -> [u32; 2] {
	let mesh = TaskMeshFixture {
		coarser_levels: COARSER_LEVELS,
		..mesh
	};
	let run = run_meshlet_task_workgroup(&[IDENTITY_MATRIX; 2], [1, 1], 0.0, &LEVEL_MESHLETS, mesh, 0, None);
	view_levels(&run, 1)[0]
}

/// Verifies a shadow view draws the coarsest level whose error its texels hide, and the level the instance record
/// names otherwise. With four texels across its two normalized device units, a texel spans half a unit, which hides
/// errors of 0.1 and 0.4 but not of 0.6; twice the allowed error, as `render.lod.bias` at two gives, hides the coarsest
/// level's error too. A view whose texels show every coarser level's error, a posed skinned instance, a frame that
/// forces a level, and the camera's own views, which name no texels, draw the instance's own level.
#[test]
pub(super) fn shadow_views_draw_the_coarsest_level_their_texels_hide() {
	let coarse = TaskMeshFixture {
		view_texels: 4.0,
		..Default::default()
	};
	for (mesh, expected) in [
		(coarse, [2, 2]),
		(
			TaskMeshFixture {
				shadow_level_error: 2.0,
				..coarse
			},
			[1, 3],
		),
		(
			TaskMeshFixture {
				view_texels: 1024.0,
				..coarse
			},
			[5, 0],
		),
		(
			TaskMeshFixture {
				flags: MESH_INSTANCE_FLAG_DEFORMED,
				..coarse
			},
			[5, 0],
		),
		(
			TaskMeshFixture {
				shadow_level_error: 0.0,
				..coarse
			},
			[5, 0],
		),
		(
			TaskMeshFixture {
				view_texels: 0.0,
				..coarse
			},
			[5, 0],
		),
	] {
		assert_eq!(shadow_view_level(mesh), expected);
	}
}

/// Verifies each view of a batch picks its own level: a view that shows a quarter of the detail of its neighbor, at
/// the same texel count, draws a coarser level of the same instance.
#[test]
pub(super) fn each_view_of_a_batch_draws_the_level_its_own_texels_show() {
	// A quarter of a normalized device unit per world unit.
	let mut wide = IDENTITY_MATRIX;
	wide[0] = 0.25;
	wide[5] = 0.25;
	let mesh = TaskMeshFixture {
		coarser_levels: COARSER_LEVELS,
		// A texel spans 0.125 units in the identity view, which hides an error of 0.1, and 0.5 units in the wide one.
		view_texels: 16.0,
		..Default::default()
	};
	let run = run_meshlet_task_workgroup(
		&[IDENTITY_MATRIX, IDENTITY_MATRIX, wide],
		[1, 2],
		0.0,
		&LEVEL_MESHLETS,
		mesh,
		0,
		None,
	);

	assert_eq!(view_levels(&run, 2), [[3, 1], [2, 2]]);
}

/// Verifies a perspective shadow view, such as a cone map, allows more error the farther the instance is from the
/// light, measured from the light to the nearest point of the instance's bounding sphere.
#[test]
pub(super) fn a_perspective_shadow_view_draws_coarser_levels_farther_from_its_light() {
	// A light at the origin facing +Z with a 90 degree cone: one normalized device unit per world unit at unit depth.
	let light = column_major(fixture_camera(1.0).view_projection());
	let level_at = |z: f32| {
		let mesh = TaskMeshFixture {
			bounding_sphere: [0.0, 0.0, z, 0.5],
			coarser_levels: COARSER_LEVELS,
			view_texels: 4.0,
			..Default::default()
		};
		let run = run_meshlet_task_workgroup(&[light; 2], [1, 1], 0.0, &[[0.0, 0.0, z, 0.1]; 5], mesh, 0, None);
		view_levels(&run, 1)[0]
	};

	// Half a unit of error for each unit of distance: 0.35 at 0.7 from the sphere, and 1.25 at 2.5 from it.
	assert_eq!(level_at(1.2), [3, 1]);
	assert_eq!(level_at(3.0), [1, 3]);
}

/* Occlusion culling */

/// The camera of the occlusion and light-cluster fixtures: at the origin, looking down +Z, with a 90 degree field of
/// view and a 0.1 m to 100 m clip range.
pub(super) fn fixture_camera(aspect_ratio: f32) -> crate::rendering::View {
	crate::rendering::View::new_perspective(
		math::Degrees::new(90.0),
		aspect_ratio,
		0.1,
		100.0,
		math::Point::origin(),
		math::UnitVector::z_axis(),
	)
}
