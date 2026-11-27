//! Tests of the mesh work list and the mesh stage's triangles and metadata.

use super::*;

/// The `MeshView` struct selects the view a mesh-shader test draws: the batch its push constants name and the view's
/// offset into it, which the task payload carries.
#[derive(Clone, Copy)]
pub(super) struct MeshView {
	pub(super) view_base: u32,
	pub(super) layer_base: u32,
	pub(super) view_offset: u32,
	pub(super) view_projection: [f32; 16],
	/// How many levels coarser than the instance's own the task stage chose for the view. The fixture's geometry is
	/// then that coarser level's, and the levels before it name no vertices of it.
	pub(super) level_steps: u32,
}

impl MeshView {
	/// The camera's view zero, drawn as a batch of one.
	const CAMERA: Self = Self {
		view_base: 0,
		layer_base: 0,
		view_offset: 0,
		view_projection: IDENTITY_MATRIX,
		level_steps: 0,
	};

	/// The third view of a shadow batch that starts at view five and layer one, shifted right by two.
	const SHADOW: Self = Self {
		view_base: 5,
		layer_base: 1,
		view_offset: 2,
		view_projection: horizontally_translated_matrix(2.0),
		level_steps: 0,
	};
}

/// The `MeshAttributes` enum names the attributes a mesh stage passes to its fragment stage, which a mesh-shader test
/// checks as part of the stage's output contract.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MeshAttributes {
	/// Nothing, for a stage no fragment stage follows, as for opaque shadow casters.
	None,
	/// The instance's material word at location 0 and the UV at location 1, which the masked shadow passes' alpha test
	/// reads.
	MaterialAndUv,
	/// The instance and the primitive at locations 0 and 1, which the visibility pass writes.
	InstanceAndPrimitive,
	/// The instance, its material word, the primitive, and the UV at locations 0 to 3, which the masked visibility pass
	/// writes and tests.
	InstanceMaterialPrimitiveAndUv,
}

impl MeshAttributes {
	/// Returns whether the stage reads UVs to pass on.
	pub(super) fn has_uv(self) -> bool {
		matches!(self, Self::MaterialAndUv | Self::InstanceMaterialPrimitiveAndUv)
	}

	/// Returns how many attribute locations the stage writes.
	pub(super) fn locations(self) -> u8 {
		match self {
			Self::None => 0,
			Self::MaterialAndUv | Self::InstanceAndPrimitive => 2,
			Self::InstanceMaterialPrimitiveAndUv => 4,
		}
	}

	/// Returns the location of the instance, if the stage passes it.
	pub(super) fn instance_location(self) -> Option<usize> {
		matches!(self, Self::InstanceAndPrimitive | Self::InstanceMaterialPrimitiveAndUv).then_some(0)
	}

	/// Returns the location of the instance's material word, if the stage passes it.
	pub(super) fn material_location(self) -> Option<usize> {
		match self {
			Self::MaterialAndUv => Some(0),
			Self::InstanceMaterialPrimitiveAndUv => Some(1),
			Self::None | Self::InstanceAndPrimitive => None,
		}
	}

	/// Returns the location of each triangle's meshlet and place in it, if the stage marks them.
	pub(super) fn primitive_location(self) -> Option<usize> {
		match self {
			Self::InstanceAndPrimitive => Some(1),
			Self::InstanceMaterialPrimitiveAndUv => Some(2),
			Self::None | Self::MaterialAndUv => None,
		}
	}
}

/// The material word of the fixture instance in mesh-stage tests, which the masked stages pass on unchanged.
pub(super) const FIXTURE_MATERIAL_WORD: u32 = 0x8000_0005;

/// Executes one production mesh main over one triangle meshlet placed by `model` and verifies its complete output
/// contract, including that the triangle winds on screen as it does under an identity model.
///
/// With `local_vertices`, the meshlet keeps its vertices in the meshlet vertex buffer and the indexed vertices hold
/// other positions, so the stage must read the meshlet's own.
pub(super) fn assert_triangle_mesh_program(
	program: ExecutableProgram,
	view: MeshView,
	model: [f32; 12],
	base_vertex: u32,
	expected_clip_positions: [[f32; 4]; 3],
	expected_render_target_array_index: Option<u32>,
	attributes: MeshAttributes,
	local_vertices: bool,
) {
	let mut views = program.buffer(VIEWS);
	let mut meshes = program.array_buffer(MESH_DATA, FIXTURE_TABLE_LENGTH);
	write_fixture_mesh(&mut meshes, 0, [0; 2]);
	meshes
		.write(Place::from(FIXTURE_INSTANCE_INDEX).member("model"), Value::Mat4x3F(model))
		.expect("fixture mesh model");
	meshes
		.write(
			Place::from(FIXTURE_INSTANCE_INDEX).member("material"),
			Value::U32(FIXTURE_MATERIAL_WORD),
		)
		.expect("fixture mesh material");
	let mut mesh_levels = program.array_buffer(MESH_LEVELS, FIXTURE_TABLE_LENGTH);
	// The level that holds the fixture's geometry is `level_steps` links from the one the instance names. The levels
	// before it name the same meshlet over vertices that aren't the triangle's, within a sphere without extent.
	let drawn_level = ShaderMeshLevel {
		bounding_sphere: [0.0, 0.0, 0.0, 2.0],
		first_meshlet: FIXTURE_MESHLET_INDEX as u32,
		meshlet_count: 1,
		vertex_base: base_vertex,
		caster_radius: 2.0,
		..Default::default()
	};
	for step in 0..=view.level_steps {
		let level = if step == view.level_steps {
			drawn_level
		} else {
			ShaderMeshLevel {
				bounding_sphere: [0.0; 4],
				vertex_base: base_vertex + 3,
				coarser: coarser_level_record(step as usize) as u32,
				..drawn_level
			}
		};
		let record = match step {
			0 => FIXTURE_LEVEL_INDEX,
			step => coarser_level_record(step as usize - 1),
		};
		write_level(&mut mesh_levels, record, level);
	}
	// The finer levels' vertices follow the triangle's and stay at the origin.
	let vertex_count = base_vertex as usize + 6;
	let mut positions = program.array_buffer(VERTEX_POSITIONS, vertex_count);
	const LEVEL_SPHERE: [f32; 4] = [0.0, 0.0, 0.0, 2.0];
	let corners = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
	let mut meshlet_vertices = local_vertices.then(|| program.array_buffer(MESHLET_VERTICES, FIXTURE_TABLE_LENGTH));
	for (index, position) in corners.into_iter().enumerate() {
		// The indexed vertices lie elsewhere when the meshlet keeps its own.
		let indexed = if local_vertices { [9.0, 9.0, 9.0] } else { position };
		positions
			.write(base_vertex as usize + index, Value::Vec3F(indexed))
			.expect("mesh vertex");
		if let Some(meshlet_vertices) = &mut meshlet_vertices {
			let vertex = ShaderMeshletVertex::new(position, LEVEL_SPHERE, [0; 4]);
			meshlet_vertices
				.write(Place::from(index).member("position"), Value::Vec2U(vertex.position))
				.expect("meshlet vertex");
		}
	}
	// A stage that passes no attributes reads no UVs, so its program keeps no UV binding.
	let mut vertex_uvs = attributes.has_uv().then(|| program.array_buffer(VERTEX_UVS, vertex_count));
	let mut vertex_indices = program.array_buffer(VERTEX_INDICES, 3);
	let mut primitive_indices = program.array_buffer(PRIMITIVE_INDICES, 3);
	for index in 0..3 {
		if let Some(vertex_uvs) = &mut vertex_uvs {
			vertex_uvs
				.write(base_vertex as usize + index, Value::Vec2F16([besl::vm::f16::ZERO; 2]))
				.expect("mesh UV");
		}
		vertex_indices.write(index, Value::U16(index as u16)).expect("vertex index");
		primitive_indices
			.write(index, Value::U8(index as u8))
			.expect("triangle index");
	}
	let mut meshlets = program.array_buffer(MESHLETS, FIXTURE_MESHLET_INDEX + 1);
	let mut meshlet = ShaderMeshletData::new(0, 0, [3, 1], [0.0; 4], LEVEL_SPHERE, [0.0, 0.0, 1.0], 2.0);
	if local_vertices {
		meshlet.counts |= MESHLET_LOCAL_VERTICES;
	}
	write_meshlet(&mut meshlets, FIXTURE_MESHLET_INDEX, meshlet);
	let mut push_constant = program.push_constant_buffer();
	push_constant.write("work_range", Value::U32(0)).expect("mesh work range");
	views
		.write(
			Place::from((view.view_base + view.view_offset) as usize).member("view_projection"),
			Value::Mat4F(view.view_projection),
		)
		.expect("selected mesh view");
	for (member, value) in [
		("view_base", view.view_base),
		("layer_base", view.layer_base),
		("view_count", view.view_offset + 1),
	] {
		push_constant.write(member, Value::U32(value)).expect("mesh view batch");
	}
	let payload = [group_entry(0, view.view_offset, [3, 1], true)];
	// The workgroup's one work item names the fixture instance's first chunk of meshlets.
	let mut mesh_dispatch_work = program.array_buffer(MESH_DISPATCH_WORK, FIXTURE_TABLE_LENGTH);
	mesh_dispatch_work
		.write(
			0,
			Value::U32(MeshDispatchWorkItem::new(FIXTURE_INSTANCE_INDEX as u32, 0).packed),
		)
		.expect("mesh dispatch work");

	let mut mesh_outputs = MeshOutputs::new();
	let mut descriptors = program.bindings();
	let mut payload = mesh_task_payload(&payload, 0);
	// Lane zero's level steps for the view.
	payload[PAYLOAD_LEVELS_WORD] = Value::U32(view.level_steps << (view.view_offset * 3));
	descriptors.bind_task_payload("meshlet_instances", payload);
	descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut mesh_dispatch_work);
	descriptors.bind_buffer(VIEWS, &mut views);
	descriptors.bind_buffer(MESH_DATA, &mut meshes);
	descriptors.bind_buffer(MESH_LEVELS, &mut mesh_levels);
	descriptors.bind_buffer(VERTEX_POSITIONS, &mut positions);
	if let Some(meshlet_vertices) = &mut meshlet_vertices {
		descriptors.bind_buffer(MESHLET_VERTICES, meshlet_vertices);
	}
	if let Some(vertex_uvs) = &mut vertex_uvs {
		descriptors.bind_buffer(VERTEX_UVS, vertex_uvs);
	}
	descriptors.bind_buffer(VERTEX_INDICES, &mut vertex_indices);
	descriptors.bind_buffer(PRIMITIVE_INDICES, &mut primitive_indices);
	descriptors.bind_buffer(MESHLETS, &mut meshlets);
	descriptors.bind_push_constant(&mut push_constant);
	descriptors.bind_mesh_outputs(&mut mesh_outputs);
	// Mesh invocations share their capture just as lanes in one production mesh workgroup share output arrays.
	for thread_idx in 0..3 {
		program
			.run_lane(
				&mut descriptors,
				&config(),
				Lane {
					thread_idx,
					..Lane::default()
				},
			)
			.expect("production mesh shader execution");
	}
	// The first primitive's value at each attribute location the stage writes.
	let out_attributes = (0..attributes.locations())
		.map(|location| descriptors.output_element(location, 0))
		.collect::<Vec<_>>();

	assert_eq!(mesh_outputs.vertex_count(), 3);
	assert_eq!(mesh_outputs.primitive_count(), 1);
	for (index, expected) in expected_clip_positions.into_iter().enumerate() {
		assert_rgba_close(
			mesh_outputs.vertex_position(index).expect("mesh vertex output"),
			expected,
			// A meshlet vertex stores its position to 16 bits of its level's sphere.
			if local_vertices { 0.0001 } else { 0.00001 },
		);
	}
	// The fixture triangle winds counterclockwise as an identity model shows it. Back-face culling decides by winding, so
	// a model that changes the winding on screen would hide the other side.
	let triangle = mesh_outputs.triangle(0).expect("mesh triangle output");
	let mut sorted = triangle;
	sorted.sort_unstable();
	assert_eq!(sorted, [0, 1, 2]);
	let [a, b, c] = triangle.map(|index| mesh_outputs.vertex_position(index as usize).expect("mesh vertex output"));
	let screen_area =
		(b[0] / b[3] - a[0] / a[3]) * (c[1] / c[3] - a[1] / a[3]) - (c[0] / c[3] - a[0] / a[3]) * (b[1] / b[3] - a[1] / a[3]);
	assert!(screen_area > 0.0, "the triangle {triangle:?} winds clockwise on screen");
	if let Some(expected) = expected_render_target_array_index {
		assert_eq!(mesh_outputs.render_target_array_index(0), Some(expected));
	}
	if let Some(location) = attributes.instance_location() {
		assert_eq!(
			out_attributes[location].clone().expect("mesh output"),
			Value::U32(FIXTURE_INSTANCE_INDEX as u32)
		);
	}
	if let Some(location) = attributes.material_location() {
		assert_eq!(
			out_attributes[location].clone().expect("mesh output"),
			Value::U32(FIXTURE_MATERIAL_WORD)
		);
	}
	if let Some(location) = attributes.primitive_location() {
		assert_eq!(
			out_attributes[location].clone().expect("mesh output"),
			Value::U32((FIXTURE_MESHLET_INDEX as u32) << 8)
		);
	}
}

/// Verifies each mesh stage's output contract over one triangle meshlet. The camera's stages draw view zero, and the
/// shadow stages the view their payload names and its layer, offset from the batch's first view and layer. Every stage
/// reads a meshlet's own vertices when it keeps them, and an instance's vertices from the base its record names, as a
/// posed instance's own range is. The shadow stages draw the level the task stage chose for the view, with that level's
/// vertices and sphere. A mirrored instance's triangles keep facing front, so back-face culling hides the same faces it
/// hides when the instance isn't mirrored.
#[test]
pub(super) fn mesh_stages_emit_the_triangle_and_metadata_of_their_view() {
	// A model that mirrors x, as a scale of -1 along it does.
	const MIRRORING: [f32; 12] = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
	let program = |stage| match stage {
		0 => asset!("visibility-mesh.besl"),
		1 => asset!("masked-visibility-mesh.besl"),
		2 => asset!("shadow-mesh.besl"),
		_ => asset!("masked-shadow-mesh.besl"),
	};
	let attributes = [
		MeshAttributes::InstanceAndPrimitive,
		MeshAttributes::InstanceMaterialPrimitiveAndUv,
		MeshAttributes::None,
		MeshAttributes::MaterialAndUv,
	];
	for stage in 0..4 {
		let shadow = stage >= 2;
		// The shadow view is shifted right by two.
		let (view, layer, shift) = if shadow {
			(MeshView::SHADOW, Some(3), 2.0)
		} else {
			(MeshView::CAMERA, None, 0.0)
		};
		let triangle = |mirror: f32| [[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]].map(|[x, y]| [mirror * x + shift, y, 0.0, 1.0]);
		let draws = |view, model, base_vertex, mirror, local_vertices| {
			assert_triangle_mesh_program(
				program(stage),
				view,
				model,
				base_vertex,
				triangle(mirror),
				layer,
				attributes[stage],
				local_vertices,
			);
		};
		for local_vertices in [false, true] {
			draws(view, IDENTITY_AFFINE_MATRIX, 0, 1.0, local_vertices);
			if shadow {
				let coarser = MeshView { level_steps: 2, ..view };
				draws(coarser, IDENTITY_AFFINE_MATRIX, 0, 1.0, local_vertices);
			}
		}
		draws(view, IDENTITY_AFFINE_MATRIX, 7, 1.0, false);
		draws(view, MIRRORING, 0, -1.0, false);
	}
}

/// Runs the masked visibility mesh stage over one group of two meshlets, the second beside the first, each over three
/// vertices of its own, which hold `triangles[0]` and `triangles[1]` triangles naming those vertices. Runs the lanes
/// `0..threads` and returns the mesh outputs and, for each attribute location, the value the stage wrote for every
/// primitive, or `None` for a primitive no lane that ran drew.
pub(super) fn run_meshlet_group(triangles: [usize; 2], threads: u32) -> (MeshOutputs, Vec<Vec<Option<Value>>>) {
	let program = asset!("masked-visibility-mesh.besl");
	let total = triangles[0] + triangles[1];
	let mut views = program.buffer(VIEWS);
	views
		.write(Place::from(0).member("view_projection"), Value::Mat4F(IDENTITY_MATRIX))
		.expect("mesh view");
	let mut meshes = program.array_buffer(MESH_DATA, FIXTURE_TABLE_LENGTH);
	write_fixture_mesh(&mut meshes, 0, [0; 2]);
	let mut mesh_levels = program.array_buffer(MESH_LEVELS, FIXTURE_TABLE_LENGTH);
	write_fixture_level(&mut mesh_levels, [0.0, 0.0, 0.0, 2.0], 2, 0);
	let mut positions = program.array_buffer(VERTEX_POSITIONS, 6);
	let mut vertex_uvs = program.array_buffer(VERTEX_UVS, 6);
	let mut vertex_indices = program.array_buffer(VERTEX_INDICES, 6);
	let mut primitive_indices = program.array_buffer(PRIMITIVE_INDICES, total * 3);
	for (index, [x, y]) in GROUP_CORNERS.into_iter().cycle().take(6).enumerate() {
		positions
			.write(index, Value::Vec3F([x + 4.0 * (index / 3) as f32, y, 0.0]))
			.expect("mesh vertex");
		vertex_uvs
			.write(index, Value::Vec2F16([besl::vm::f16::ZERO; 2]))
			.expect("mesh UV");
		vertex_indices.write(index, Value::U16(index as u16)).expect("vertex index");
	}
	for index in 0..total * 3 {
		primitive_indices
			.write(index, Value::U8((index % 3) as u8))
			.expect("triangle index");
	}
	let mut meshlets = program.array_buffer(MESHLETS, FIXTURE_MESHLET_INDEX + 2);
	for (meshlet, (first_triangle, count)) in [(0, triangles[0]), (triangles[0], triangles[1])].into_iter().enumerate() {
		let record = ShaderMeshletData::new(
			meshlet as u32 * 3,
			first_triangle as u32,
			[3, count as u8],
			[0.0; 4],
			[0.0, 0.0, 0.0, 2.0],
			[0.0, 0.0, 1.0],
			2.0,
		);
		write_meshlet(&mut meshlets, FIXTURE_MESHLET_INDEX + meshlet, record);
	}
	let mut mesh_dispatch_work = program.array_buffer(MESH_DISPATCH_WORK, FIXTURE_TABLE_LENGTH);
	mesh_dispatch_work
		.write(
			0,
			Value::U32(MeshDispatchWorkItem::new(FIXTURE_INSTANCE_INDEX as u32, 0).packed),
		)
		.expect("mesh dispatch work");
	let mut push_constant = program.push_constant_buffer();
	for member in ["work_range", "view_base", "layer_base"] {
		push_constant.write(member, Value::U32(0)).expect("mesh push constant");
	}
	push_constant.write("view_count", Value::U32(1)).expect("mesh view count");
	// The lanes that kept the two meshlets, as one group.
	let payload = [
		group_entry(0, 0, [3, triangles[0] as u32], false),
		group_entry(1, 0, [6, total as u32], true),
	];

	let mut mesh_outputs = MeshOutputs::new();
	let mut descriptors = program.bindings();
	descriptors.bind_task_payload("meshlet_instances", mesh_task_payload(&payload, 0));
	descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut mesh_dispatch_work);
	descriptors.bind_buffer(VIEWS, &mut views);
	descriptors.bind_buffer(MESH_DATA, &mut meshes);
	descriptors.bind_buffer(MESH_LEVELS, &mut mesh_levels);
	descriptors.bind_buffer(VERTEX_POSITIONS, &mut positions);
	descriptors.bind_buffer(VERTEX_UVS, &mut vertex_uvs);
	descriptors.bind_buffer(VERTEX_INDICES, &mut vertex_indices);
	descriptors.bind_buffer(PRIMITIVE_INDICES, &mut primitive_indices);
	descriptors.bind_buffer(MESHLETS, &mut meshlets);
	descriptors.bind_push_constant(&mut push_constant);
	descriptors.bind_mesh_outputs(&mut mesh_outputs);
	for thread_idx in 0..threads {
		program
			.run_lane(
				&mut descriptors,
				&config(),
				Lane {
					thread_idx,
					..Lane::default()
				},
			)
			.expect("production mesh shader execution");
	}
	let out_attributes = (0..MeshAttributes::InstanceMaterialPrimitiveAndUv.locations())
		.map(|location| {
			(0..total)
				.map(|element| descriptors.output_element(location, element))
				.collect()
		})
		.collect();
	(mesh_outputs, out_attributes)
}

/// The corners of each triangle of [`run_meshlet_group`]'s first meshlet; the second's lie four units to the right.
pub(super) const GROUP_CORNERS: [[f32; 2]; 3] = [[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]];

/// Verifies one mesh grid draws every meshlet of its group: each one's vertices after the earlier ones', its triangles
/// naming them there, and each triangle marked with its own meshlet and its place in it. A grid also draws the
/// triangles past its thread count, which each thread draws after the triangle of its own index.
#[test]
pub(super) fn visibility_mesh_main_draws_every_triangle_of_its_group() {
	let (mesh_outputs, attributes) = run_meshlet_group([1, 1], 6);
	assert_eq!((mesh_outputs.vertex_count(), mesh_outputs.primitive_count()), (6, 2));
	for (index, [x, y]) in GROUP_CORNERS.into_iter().cycle().take(6).enumerate() {
		assert_rgba_close(
			mesh_outputs.vertex_position(index).expect("mesh vertex output"),
			[x + 4.0 * (index / 3) as f32, y, 0.0, 1.0],
			0.00001,
		);
	}
	assert_eq!(
		[0, 1].map(|triangle| mesh_outputs.triangle(triangle).expect("mesh triangle output")),
		[[0, 1, 2], [3, 4, 5]]
	);
	for triangle in 0..2 {
		assert_eq!(attributes[0][triangle], Some(Value::U32(FIXTURE_INSTANCE_INDEX as u32)));
		// Each triangle is the first of its own meshlet.
		assert_eq!(
			attributes[2][triangle],
			Some(Value::U32((FIXTURE_MESHLET_INDEX as u32 + triangle as u32) << 8))
		);
	}

	// A full meshlet of 126 triangles, then one of 5, whose triangles are the group's 127th to 131st.
	const FULL: usize = 126;
	const TRIANGLES: usize = 131;
	let (mesh_outputs, attributes) = run_meshlet_group([FULL, TRIANGLES - FULL], TRIANGLES as u32 - MESH_THREADS);
	assert_eq!(
		(mesh_outputs.vertex_count(), mesh_outputs.primitive_count()),
		(6, TRIANGLES as u32)
	);
	// The threads that ran drew the triangle MESH_THREADS past their own: the second meshlet's last three.
	for triangle in FULL + 2..TRIANGLES {
		assert_eq!(mesh_outputs.triangle(triangle).expect("mesh triangle output"), [3, 4, 5]);
		assert_eq!(
			attributes[2][triangle],
			Some(Value::U32(
				((FIXTURE_MESHLET_INDEX as u32 + 1) << 8) | (triangle - FULL) as u32
			))
		);
	}
}

/* Material prepasses */

/// Binds the instance-index image, the mesh table, and the material evaluation slots, and runs one 8x8 material-count
/// workgroup.
pub(super) fn run_material_count(
	program: &ExecutableProgram,
	tables: &mut PrepassTables,
	instance_indices: &mut Texture,
) -> besl::vm::Buffer {
	let mut material_counts = program.buffer(MATERIAL_COUNT);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(MESH_DATA, &mut tables.meshes);
	descriptors.bind_buffer(MATERIAL_EVALUATIONS, &mut tables.evaluations);
	descriptors.bind_buffer(MATERIAL_COUNT, &mut material_counts);
	descriptors.bind_image(INSTANCE_INDEX, instance_indices);
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(program, descriptors, TILE_WORKGROUP_WIDTH, [0, 0]);
	material_counts
}

/// Verifies the frame's work lists each phase's large instances by chunk and then its small instances' meshlets in
/// shared workgroups, in list order, skips hidden instances, and counts the workgroups each range dispatches.
#[test]
pub(super) fn mesh_work_lists_each_phases_chunks_then_its_shared_meshlets() {
	let item = |instance: u32, index: u32| MeshDispatchWorkItem::new(instance, index).packed;
	let empty = MeshDispatchWorkItem::EMPTY.packed;
	// Instance 0 takes two chunks, 1 is hidden, 2 and 3 share a workgroup; instance 4 takes two chunks and 5 shares.
	let opaque = [Some(33), None, Some(2), Some(1)];
	let masked = [Some(40), Some(8)];

	let (items, ranges, dispatches) = build_mesh_work([&opaque, &masked, &[], &[], &[]], 80);

	let mut expected = vec![item(0, 0), item(0, 1), item(2, 0), item(2, 1), item(3, 0)];
	expected.resize(34, empty);
	expected.extend([item(4, 0), item(4, 1)]);
	expected.extend((0..8).map(|meshlet| item(5, meshlet)));
	expected.resize(68, empty);
	assert_eq!(items[..68], expected);
	// Each range's first item and workgroups: a phase's chunks, then its shared workgroups.
	assert_eq!(ranges[..8], [0, 2, 2, 1, 34, 2, 36, 1]);
	assert!(ranges[8..].chunks(2).all(|range| range == [68, 0]));
	assert_eq!(dispatches[..12], [2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1]);
	assert!(dispatches[12..].chunks(3).all(|record| record == [0, 1, 1]));
}

/// Checks that a long phase keeps its chunk and shared meshlets in instance order across group boundaries.
#[test]
pub(super) fn mesh_work_keeps_instance_order_across_a_long_phase() {
	// Each full group contributes two chunks and three shared items. The 65th group has only its chunked instance.
	let masked: [_; 64 * 32 + 1] = std::array::from_fn(|instance| match instance % 32 {
		0 => Some(33),
		1 => Some(3),
		_ => None,
	});
	let (items, ranges, dispatches) = build_mesh_work([&[], &masked, &[], &[], &[Some(1)]], 130 + 192 + 32);
	let (chunks, rest) = items.split_at(130);
	let (shared, transparent) = rest.split_at(192);
	let item = |instance, index| MeshDispatchWorkItem::new(instance, index).packed;
	for (group, chunks) in chunks.chunks_exact(2).enumerate() {
		let instance = (group * 32) as u32;
		assert_eq!(chunks, [item(instance, 0), item(instance, 1)]);
	}
	for (group, shared) in shared.chunks_exact(3).enumerate() {
		let instance = (group * 32 + 1) as u32;
		assert_eq!(shared, [item(instance, 0), item(instance, 1), item(instance, 2)]);
	}
	assert_eq!(transparent[0], item(masked.len() as u32, 0));
	assert_eq!(transparent[1..], [MeshDispatchWorkItem::EMPTY.packed; 31]);
	assert_eq!(ranges[4..8], [0, 130, 130, 6]);
	assert_eq!(dispatches[6..12], [130, 1, 1, 6, 1, 1]);
}

/// Verifies work that doesn't fit the work buffer draws the instances that do: the range that crosses the capacity
/// dispatches the workgroups whose items fit, and the ranges after it none.
#[test]
pub(super) fn mesh_work_draws_what_fits_the_work_buffer() {
	let item = |instance: u32, index: u32| MeshDispatchWorkItem::new(instance, index).packed;
	// The masked phase's 60 chunks start after the opaque phase's two, and 38 of them fit.
	let (items, ranges, dispatches) = build_mesh_work([&[Some(33)], &[Some(60 * 32)], &[], &[], &[Some(1)]], 40);

	assert_eq!(items[..2], [item(0, 0), item(0, 1)]);
	assert!(items[2..].iter().copied().eq((0..38).map(|chunk| item(1, chunk))));
	assert_eq!(ranges[..8], [0, 2, 2, 0, 2, 38, 62, 0]);
	assert!(ranges[8..].chunks(2).all(|range| range == [40, 0]));
	assert_eq!(dispatches[..12], [2, 1, 1, 0, 1, 1, 38, 1, 1, 0, 1, 1]);
	assert!(dispatches[12..].chunks(3).all(|record| record == [0, 1, 1]));
}

/// The side of the square image the subsurface fixtures shade.
pub(super) const SUBSURFACE_FIXTURE_SIDE: u32 = 16;
