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
	/// How many levels coarser than the instance's own the task stage chose for the view, whose record the payload
	/// names. The fixture's geometry is then that coarser level's, and the levels before it name no vertices of it.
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

	/// The third view of a shadow batch that starts at view five and layer one, shifted right by 0.5.
	const SHADOW: Self = Self {
		view_base: 5,
		layer_base: 1,
		view_offset: 2,
		view_projection: horizontally_translated_matrix(0.5),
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
	/// The visibility ID at location 0, which the visibility pass writes.
	Visibility,
	/// The instance's material word, the UV, and the visibility ID at locations 0 to 2, which the masked visibility pass
	/// tests and writes.
	MaterialUvAndVisibility,
	/// The instance at location 0, then each vertex's world normal, UV, and world position, which the transparent
	/// uber shaders shade forward with.
	Forward,
}

impl MeshAttributes {
	/// Returns whether the stage reads UVs to pass on.
	pub(super) fn has_uv(self) -> bool {
		matches!(self, Self::MaterialAndUv | Self::MaterialUvAndVisibility | Self::Forward)
	}

	/// Returns whether the stage reads normals to pass on.
	pub(super) fn has_normals(self) -> bool {
		self == Self::Forward
	}

	/// Returns how many attribute locations the stage writes.
	pub(super) fn locations(self) -> u8 {
		match self {
			Self::None => 0,
			Self::Visibility => 1,
			Self::MaterialAndUv => 2,
			Self::MaterialUvAndVisibility => 3,
			Self::Forward => 4,
		}
	}

	/// Returns the location of the instance's material word, if the stage passes it.
	pub(super) fn material_location(self) -> Option<usize> {
		matches!(self, Self::MaterialAndUv | Self::MaterialUvAndVisibility).then_some(0)
	}

	/// Returns the location of each triangle's visibility ID, if the stage marks it.
	pub(super) fn visibility_location(self) -> Option<usize> {
		match self {
			Self::Visibility => Some(0),
			Self::MaterialUvAndVisibility => Some(2),
			Self::None | Self::MaterialAndUv | Self::Forward => None,
		}
	}
}

/// The work item the mesh-stage fixtures' workgroup starts at, counted after the work header, which their visibility
/// IDs carry as their key.
const FIXTURE_WORK_KEY: u32 = 5;
/// The payload work word of the mesh-stage fixtures' workgroup: a chunk workgroup at `FIXTURE_WORK_KEY`.
const FIXTURE_WORK: u32 = WORK_HEADER as u32 + FIXTURE_WORK_KEY;

/// The material word of the fixture instance in mesh-stage tests, which the masked stages pass on unchanged.
pub(super) const FIXTURE_MATERIAL_WORD: u32 = 0x8000_0005;

/// Executes one production mesh main over one triangle meshlet placed by `model` and verifies its complete output
/// contract, including that the triangle winds on screen as it does under an identity model. Returns the clip position
/// of each vertex.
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
) -> [[f32; 4]; 3] {
	let mut views = program.buffer(VIEWS);
	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, FIXTURE_TABLE_LENGTH);
	let mirrored = super::super::layout::shader_data::model_mirrored_flag(ghi::pod::Mat4x3f::new(
		ghi::pod::Vec3f::new(model[0], model[1], model[2]),
		ghi::pod::Vec3f::new(model[3], model[4], model[5]),
		ghi::pod::Vec3f::new(model[6], model[7], model[8]),
		ghi::pod::Vec3f::new(model[9], model[10], model[11]),
	));
	write_fixture_mesh_instance(&mut mesh_instances, mirrored, [0; 2]);
	mesh_instances
		.write(Place::from(FIXTURE_INSTANCE_INDEX).member("model"), Value::Mat4x3F(model))
		.expect("fixture mesh model");
	mesh_instances
		.write(
			Place::from(FIXTURE_INSTANCE_INDEX).member("material"),
			Value::U32(FIXTURE_MATERIAL_WORD),
		)
		.expect("fixture mesh material");
	let mut primitive_lods = program.array_buffer(PRIMITIVE_LODS, FIXTURE_TABLE_LENGTH);
	// The level that holds the fixture's geometry is `level_steps` links from the one the instance names, and the payload
	// names its record. The levels before it name the same meshlet over vertices that aren't the triangle's, within a
	// sphere without extent, so a stage that drew the instance's own level would miss the triangle.
	const LEVEL_MIN: [f32; 3] = [-2.0, -2.0, -2.0];
	const LEVEL_EXTENT: [f32; 3] = [4.0, 4.0, 4.0];
	let drawn_level = ShaderPrimitiveLod {
		bounds_min_radius: [LEVEL_MIN[0], LEVEL_MIN[1], LEVEL_MIN[2], 2.0],
		bounds_extent_caster: [LEVEL_EXTENT[0], LEVEL_EXTENT[1], LEVEL_EXTENT[2], 2.0],
		first_meshlet: FIXTURE_MESHLET_INDEX as u32,
		meshlet_count: 1,
		vertex_base: base_vertex,
		..Default::default()
	};
	for step in 0..=view.level_steps {
		let level = if step == view.level_steps {
			drawn_level
		} else {
			ShaderPrimitiveLod {
				bounds_min_radius: [0.0; 4],
				bounds_extent_caster: [0.0; 4],
				vertex_base: base_vertex + 3,
				coarser: coarser_level_record(step as usize) as u32,
				..drawn_level
			}
		};
		let record = match step {
			0 => FIXTURE_LEVEL_INDEX,
			step => coarser_level_record(step as usize - 1),
		};
		write_level(&mut primitive_lods, record, level);
	}
	// The finer levels' vertices follow the triangle's and stay at the origin.
	let vertex_count = base_vertex as usize + 6;
	let mut positions = program.array_buffer(VERTEX_POSITIONS, vertex_count);
	let corners = [[-1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0]];
	let mut meshlet_vertices = local_vertices.then(|| program.array_buffer(MESHLET_VERTICES, FIXTURE_TABLE_LENGTH));
	for (index, position) in corners.into_iter().enumerate() {
		// The indexed vertices lie elsewhere when the meshlet keeps its own.
		let indexed = if local_vertices { [9.0, 9.0, 9.0] } else { position };
		positions
			.write(base_vertex as usize + index, Value::Vec3F(indexed))
			.expect("mesh vertex");
		if let Some(meshlet_vertices) = &mut meshlet_vertices {
			let vertex = ShaderMeshletVertex::new(position, LEVEL_MIN, LEVEL_EXTENT, [0; 4], [0; 2]);
			meshlet_vertices
				.write(Place::from(index).member("packed_lo"), Value::U32(vertex.packed[0]))
				.expect("meshlet vertex lo");
			meshlet_vertices
				.write(Place::from(index).member("packed_hi"), Value::U32(vertex.packed[1]))
				.expect("meshlet vertex hi");
		}
	}
	// A stage that passes no attributes reads no UVs, so its program keeps no UV binding.
	let mut vertex_uvs = attributes.has_uv().then(|| program.array_buffer(VERTEX_UVS, vertex_count));
	// The zero encoding decodes to a normal along +z, which no model of the fixtures turns away from the camera.
	let mut vertex_normals = attributes
		.has_normals()
		.then(|| program.array_buffer(VERTEX_NORMALS, vertex_count));
	let mut vertex_indices = program.array_buffer(VERTEX_INDICES, 3);
	let mut meshlet_triangles = program.array_buffer(MESHLET_TRIANGLES, 3);
	for index in 0..3 {
		if let Some(vertex_uvs) = &mut vertex_uvs {
			vertex_uvs
				.write(base_vertex as usize + index, Value::Vec2F16([besl::vm::f16::ZERO; 2]))
				.expect("mesh UV");
		}
		vertex_indices.write(index, Value::U16(index as u16)).expect("vertex index");
		meshlet_triangles
			.write(index, Value::U8(index as u8))
			.expect("triangle index");
	}
	let mut meshlets = program.array_buffer(MESHLETS, FIXTURE_MESHLET_INDEX + 1);
	let mut meshlet = ShaderMeshletData::new(0, 0, [3, 1], [0.0; 4], LEVEL_MIN, LEVEL_EXTENT, 2.0, [0.0, 0.0, 1.0], 2.0);
	if local_vertices {
		meshlet = meshlet.with_local_vertices();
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
		("occlusion_phase", 0),
		("shared_lanes", 0),
	] {
		push_constant.write(member, Value::U32(value)).expect("mesh view batch");
	}
	for member in ["minimum_caster_extent", "view_texels", "viewport_width", "viewport_height"] {
		push_constant
			.write(member, Value::F32(0.0))
			.expect("mesh float push constant");
	}
	let drawn_record = match view.level_steps {
		0 => FIXTURE_LEVEL_INDEX,
		steps => coarser_level_record(steps as usize - 1),
	};
	let payload = [PayloadEntry {
		entry: group_entry(0, view.view_offset, true),
		meshlet: FIXTURE_MESHLET_INDEX,
		level: drawn_record,
	}];

	let mut mesh_outputs = MeshOutputs::new();
	let mut descriptors = program.bindings();
	descriptors.bind_task_payload(
		"meshlet_instances",
		mesh_task_payload(&payload, FIXTURE_INSTANCE_INDEX, FIXTURE_WORK),
	);
	descriptors.bind_buffer(VIEWS, &mut views);
	descriptors.bind_buffer(MESH_INSTANCES, &mut mesh_instances);
	descriptors.bind_buffer(PRIMITIVE_LODS, &mut primitive_lods);
	descriptors.bind_buffer(VERTEX_POSITIONS, &mut positions);
	if let Some(meshlet_vertices) = &mut meshlet_vertices {
		descriptors.bind_buffer(MESHLET_VERTICES, meshlet_vertices);
	}
	if let Some(vertex_uvs) = &mut vertex_uvs {
		descriptors.bind_buffer(VERTEX_UVS, vertex_uvs);
	}
	if let Some(vertex_normals) = &mut vertex_normals {
		descriptors.bind_buffer(VERTEX_NORMALS, vertex_normals);
	}
	descriptors.bind_buffer(VERTEX_INDICES, &mut vertex_indices);
	descriptors.bind_buffer(MESHLET_TRIANGLES, &mut meshlet_triangles);
	descriptors.bind_buffer(MESHLETS, &mut meshlets);
	descriptors.bind_push_constant(&mut push_constant);
	descriptors.bind_mesh_outputs(&mut mesh_outputs);
	// Run all lanes together as one mesh workgroup so the TGSM metadata cache and workgroup_barrier execute as on GPU.
	let lanes: Vec<Lane> = (0..3)
		.map(|thread_idx| Lane {
			thread_idx,
			..Lane::default()
		})
		.collect();
	program
		.run_workgroup(&mut descriptors, &config(), &lanes)
		.expect("production mesh shader execution");
	// The first primitive's value at each attribute location the stage writes.
	let out_attributes = (0..attributes.locations())
		.map(|location| descriptors.output_element(location, 0))
		.collect::<Vec<_>>();
	// The forward stage's world position of each vertex, at location 3.
	let world_positions = (attributes == MeshAttributes::Forward)
		.then(|| std::array::from_fn::<_, 3, _>(|index| descriptors.output_element(3, index)));
	drop(descriptors);

	assert_eq!(mesh_outputs.vertex_count(), 3);
	assert_eq!(mesh_outputs.primitive_count(), 1);
	for (index, expected) in expected_clip_positions.into_iter().enumerate() {
		assert_rgba_close(
			mesh_outputs.vertex_position(index).expect("mesh vertex output"),
			expected,
			// A meshlet vertex stores its position to 14 bits of its level's AABB.
			if local_vertices { 0.0002 } else { 0.00001 },
		);
	}
	// The fixture triangle winds clockwise in Y-up NDC (`FaceWinding::Clockwise`) as an identity model shows it.
	// Back-face culling decides by winding, so a model that changes the winding on screen would hide the other side.
	let triangle = mesh_outputs.triangle(0).expect("mesh triangle output");
	let mut sorted = triangle;
	sorted.sort_unstable();
	assert_eq!(sorted, [0, 1, 2]);
	let [a, b, c] = triangle.map(|index| mesh_outputs.vertex_position(index as usize).expect("mesh vertex output"));
	let screen_area =
		(b[0] / b[3] - a[0] / a[3]) * (c[1] / c[3] - a[1] / a[3]) - (c[0] / c[3] - a[0] / a[3]) * (b[1] / b[3] - a[1] / a[3]);
	assert!(screen_area < 0.0, "the triangle {triangle:?} winds counterclockwise in NDC");
	if let Some(expected) = expected_render_target_array_index {
		assert_eq!(mesh_outputs.render_target_array_index(0), Some(expected));
	}
	if let Some(location) = attributes.material_location() {
		assert_eq!(
			out_attributes[location].clone().expect("mesh output"),
			Value::U32(FIXTURE_MATERIAL_WORD)
		);
	}
	// The workgroup's one chunk item names the fixture meshlet on lane zero, as its first triangle.
	if let Some(location) = attributes.visibility_location() {
		assert_eq!(
			out_attributes[location].clone().expect("mesh output"),
			Value::U32(visibility_id(FIXTURE_WORK_KEY, false, 0, 0))
		);
	}
	if let Some(world_positions) = world_positions {
		assert_eq!(
			out_attributes[0].clone().expect("mesh output"),
			Value::U32(FIXTURE_INSTANCE_INDEX as u32)
		);
		// The model places the corners in the world, and the camera's identity view projection keeps them there.
		for (index, (corner, written)) in corners.into_iter().zip(world_positions).enumerate() {
			let [x, y, z] = corner;
			let world = [
				model[0] * x + model[3] * y + model[6] * z + model[9],
				model[1] * x + model[4] * y + model[7] * z + model[10],
				model[2] * x + model[5] * y + model[8] * z + model[11],
			];
			let Some(Value::Vec3F(written)) = written else {
				panic!("The forward mesh stage wrote no world position for vertex {index}.");
			};
			assert_rgba_close(
				[written[0], written[1], written[2], 1.0],
				[world[0], world[1], world[2], 1.0],
				if local_vertices { 0.0002 } else { 0.00001 },
			);
		}
	}
	std::array::from_fn(|index| mesh_outputs.vertex_position(index).expect("mesh vertex output"))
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
		MeshAttributes::Visibility,
		MeshAttributes::MaterialUvAndVisibility,
		MeshAttributes::None,
		MeshAttributes::MaterialAndUv,
	];
	for stage in 0..4 {
		let shadow = stage >= 2;
		// The shadow view is shifted right by 0.5 so the triangle remains inside the clip frustum.
		let (view, layer, shift) = if shadow {
			(MeshView::SHADOW, Some(3), 0.5)
		} else {
			(MeshView::CAMERA, None, 0.0)
		};
		let triangle = |mirror: f32| [[-1.0, -1.0], [0.0, 1.0], [1.0, -1.0]].map(|[x, y]| [mirror * x + shift, y, 0.0, 1.0]);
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

/// Verifies the forward mesh stage places every vertex exactly where the visibility mesh stage does, bit for bit, and
/// passes the instance and each vertex's world position on. The transparent phase draws its blended meshlets with both
/// and keeps the second draw's fragments only where their depth equals the first's.
#[test]
pub(super) fn forward_mesh_places_vertices_as_the_visibility_mesh_does() {
	// A model that mirrors x and moves the triangle, so every column of the model reaches the positions.
	const MOVED_MIRRORING: [f32; 12] = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.125, -0.25, 0.5];
	for (model, mirror, shift) in [
		(IDENTITY_AFFINE_MATRIX, 1.0, [0.0; 3]),
		(MOVED_MIRRORING, -1.0, [0.125, -0.25, 0.5]),
	] {
		let triangle =
			[[-1.0, -1.0], [0.0, 1.0], [1.0, -1.0]].map(|[x, y]| [mirror * x + shift[0], y + shift[1], shift[2], 1.0]);
		for local_vertices in [false, true] {
			let draw = |program, attributes| {
				assert_triangle_mesh_program(
					program,
					MeshView::CAMERA,
					model,
					0,
					triangle,
					None,
					attributes,
					local_vertices,
				)
			};
			let visibility = draw(asset!("visibility-mesh.besl"), MeshAttributes::Visibility);
			let forward = draw(asset!("forward-mesh.besl"), MeshAttributes::Forward);
			assert_eq!(
				visibility.map(|position| position.map(f32::to_bits)),
				forward.map(|position| position.map(f32::to_bits)),
				"The forward mesh stage moved a vertex (local vertices: {local_vertices})."
			);
		}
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
	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, FIXTURE_TABLE_LENGTH);
	write_fixture_mesh_instance(&mut mesh_instances, 0, [0; 2]);
	let mut primitive_lods = program.array_buffer(PRIMITIVE_LODS, FIXTURE_TABLE_LENGTH);
	write_fixture_level(&mut primitive_lods, [0.0, 0.0, 0.0, 2.0], 2, 0);
	let mut positions = program.array_buffer(VERTEX_POSITIONS, 6);
	let mut vertex_uvs = program.array_buffer(VERTEX_UVS, 6);
	let mut vertex_indices = program.array_buffer(VERTEX_INDICES, 6);
	let mut meshlet_triangles = program.array_buffer(MESHLET_TRIANGLES, total * 3);
	for (index, [x, y]) in GROUP_CORNERS.into_iter().cycle().take(6).enumerate() {
		positions
			.write(index, Value::Vec3F([x + 0.25 * (index / 3) as f32, y, 0.5]))
			.expect("mesh vertex");
		vertex_uvs
			.write(index, Value::Vec2F16([besl::vm::f16::ZERO; 2]))
			.expect("mesh UV");
		vertex_indices.write(index, Value::U16(index as u16)).expect("vertex index");
	}
	for index in 0..total * 3 {
		meshlet_triangles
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
			[-2.0, -2.0, -2.0],
			[4.0, 4.0, 4.0],
			2.0,
			[0.0, 0.0, 1.0],
			2.0,
		);
		write_meshlet(&mut meshlets, FIXTURE_MESHLET_INDEX + meshlet, record);
	}
	let mut push_constant = program.push_constant_buffer();
	for member in ["work_range", "view_base", "layer_base", "occlusion_phase", "shared_lanes"] {
		push_constant.write(member, Value::U32(0)).expect("mesh push constant");
	}
	push_constant.write("view_count", Value::U32(1)).expect("mesh view count");
	for member in ["minimum_caster_extent", "view_texels", "viewport_width", "viewport_height"] {
		push_constant
			.write(member, Value::F32(0.0))
			.expect("mesh float push constant");
	}
	// The lanes that kept the two meshlets, as one group.
	let payload = [0, 1].map(|lane| PayloadEntry {
		entry: group_entry(lane, 0, lane == 1),
		meshlet: FIXTURE_MESHLET_INDEX + lane as usize,
		level: FIXTURE_LEVEL_INDEX,
	});

	let mut mesh_outputs = MeshOutputs::new();
	let mut descriptors = program.bindings();
	descriptors.bind_task_payload(
		"meshlet_instances",
		mesh_task_payload(&payload, FIXTURE_INSTANCE_INDEX, FIXTURE_WORK),
	);
	descriptors.bind_buffer(VIEWS, &mut views);
	descriptors.bind_buffer(MESH_INSTANCES, &mut mesh_instances);
	descriptors.bind_buffer(PRIMITIVE_LODS, &mut primitive_lods);
	descriptors.bind_buffer(VERTEX_POSITIONS, &mut positions);
	descriptors.bind_buffer(VERTEX_UVS, &mut vertex_uvs);
	descriptors.bind_buffer(VERTEX_INDICES, &mut vertex_indices);
	descriptors.bind_buffer(MESHLET_TRIANGLES, &mut meshlet_triangles);
	descriptors.bind_buffer(MESHLETS, &mut meshlets);
	descriptors.bind_push_constant(&mut push_constant);
	descriptors.bind_mesh_outputs(&mut mesh_outputs);
	let lanes: Vec<Lane> = (0..threads)
		.map(|thread_idx| Lane {
			thread_idx,
			..Lane::default()
		})
		.collect();
	program
		.run_workgroup(&mut descriptors, &config(), &lanes)
		.expect("production mesh shader execution");
	let out_attributes = (0..MeshAttributes::MaterialUvAndVisibility.locations())
		.map(|location| {
			(0..total)
				.map(|element| descriptors.output_element(location, element))
				.collect()
		})
		.collect();
	(mesh_outputs, out_attributes)
}

/// The corners of each triangle of [`run_meshlet_group`]'s first meshlet; the second's lie 0.25 units to the right so
/// both remain inside the unit clip frustum.
pub(super) const GROUP_CORNERS: [[f32; 2]; 3] = [[-0.5, -0.5], [0.0, 0.5], [0.5, -0.5]];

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
			[x + 0.25 * (index / 3) as f32, y, 0.5, 1.0],
			0.00001,
		);
	}
	assert_eq!(
		[0, 1].map(|triangle| mesh_outputs.triangle(triangle).expect("mesh triangle output")),
		[[0, 1, 2], [3, 4, 5]]
	);
	for triangle in 0..2 {
		// Each triangle is the first of its own meshlet, which lane `triangle` of the chunk culled.
		assert_eq!(
			attributes[2][triangle],
			Some(Value::U32(visibility_id(FIXTURE_WORK_KEY, false, triangle as u32, 0)))
		);
	}

	// A full meshlet of 126 triangles, then one of 5, whose triangles are the group's 127th to 131st.
	const FULL: usize = 126;
	const TRIANGLES: usize = 131;
	let (mesh_outputs, attributes) = run_meshlet_group([FULL, TRIANGLES - FULL], MESH_THREADS);
	assert_eq!(
		(mesh_outputs.vertex_count(), mesh_outputs.primitive_count()),
		(6, TRIANGLES as u32)
	);
	// Every surviving triangle across both slots is compacted in order: the second meshlet's last three sit at 128..131.
	for triangle in FULL + 2..TRIANGLES {
		assert_eq!(mesh_outputs.triangle(triangle).expect("mesh triangle output"), [3, 4, 5]);
		assert_eq!(
			attributes[2][triangle],
			Some(Value::U32(visibility_id(
				FIXTURE_WORK_KEY,
				false,
				1,
				(triangle - FULL) as u32
			)))
		);
	}
}

/// Verifies `visibility-mesh.besl` culls frustum-outside, back-facing, zero-area, and subpixel triangles while keeping
/// visible, double-sided back-facing, pixel-center-covering, and near-plane-straddling triangles, and emits `(0, 0)`
/// when every triangle in the meshlet is culled.
#[test]
pub(super) fn visibility_mesh_main_culls_frustum_backface_zero_area_and_subpixel_triangles() {
	let program = asset!("visibility-mesh.besl");
	let run = |vertices: &[[f32; 3]],
	           triangles: &[[u8; 3]],
	           flags: u32,
	           view_projection: [f32; 16],
	           viewport: [f32; 2]|
	 -> (MeshOutputs, Vec<Option<Value>>) {
		let mut views = program.array_buffer(VIEWS, 1);
		views
			.write(Place::from(0).member("view_projection"), Value::Mat4F(view_projection))
			.expect("mesh view");
		let mut mesh_instances = program.array_buffer(MESH_INSTANCES, FIXTURE_TABLE_LENGTH);
		write_fixture_mesh_instance(&mut mesh_instances, flags, [0; 2]);
		let mut primitive_lods = program.array_buffer(PRIMITIVE_LODS, FIXTURE_TABLE_LENGTH);
		write_fixture_level(&mut primitive_lods, [0.0, 0.0, 0.0, 10.0], 1, 0);
		let mut positions = program.array_buffer(VERTEX_POSITIONS, vertices.len());
		let mut vertex_indices = program.array_buffer(VERTEX_INDICES, vertices.len());
		for (index, position) in vertices.iter().enumerate() {
			positions.write(index, Value::Vec3F(*position)).expect("vertex position");
			vertex_indices.write(index, Value::U16(index as u16)).expect("vertex index");
		}
		let mut meshlet_triangles = program.array_buffer(MESHLET_TRIANGLES, triangles.len() * 3);
		for (tri_index, tri) in triangles.iter().enumerate() {
			for (corner, &vertex) in tri.iter().enumerate() {
				meshlet_triangles
					.write(tri_index * 3 + corner, Value::U8(vertex))
					.expect("meshlet triangle");
			}
		}
		let mut meshlets = program.array_buffer(MESHLETS, FIXTURE_MESHLET_INDEX + 1);
		let record = ShaderMeshletData::new(
			0,
			0,
			[vertices.len() as u8, triangles.len() as u8],
			[0.0; 4],
			[-10.0, -10.0, -10.0],
			[20.0, 20.0, 20.0],
			10.0,
			[0.0, 0.0, 1.0],
			2.0,
		);
		write_meshlet(&mut meshlets, FIXTURE_MESHLET_INDEX, record);
		let mut push_constant = program.push_constant_buffer();
		for member in ["work_range", "view_base", "layer_base", "occlusion_phase", "shared_lanes"] {
			push_constant.write(member, Value::U32(0)).expect("mesh push constant");
		}
		push_constant.write("view_count", Value::U32(1)).expect("mesh view count");
		push_constant
			.write("minimum_caster_extent", Value::F32(0.0))
			.expect("min caster");
		push_constant.write("view_texels", Value::F32(0.0)).expect("view texels");
		push_constant
			.write("viewport_width", Value::F32(viewport[0]))
			.expect("viewport width");
		push_constant
			.write("viewport_height", Value::F32(viewport[1]))
			.expect("viewport height");

		let payload = [PayloadEntry {
			entry: group_entry(0, 0, true),
			meshlet: FIXTURE_MESHLET_INDEX,
			level: FIXTURE_LEVEL_INDEX,
		}];
		let mut mesh_outputs = MeshOutputs::new();
		let mut descriptors = program.bindings();
		descriptors.bind_task_payload(
			"meshlet_instances",
			mesh_task_payload(&payload, FIXTURE_INSTANCE_INDEX, FIXTURE_WORK),
		);
		descriptors.bind_buffer(VIEWS, &mut views);
		descriptors.bind_buffer(MESH_INSTANCES, &mut mesh_instances);
		descriptors.bind_buffer(PRIMITIVE_LODS, &mut primitive_lods);
		descriptors.bind_buffer(VERTEX_POSITIONS, &mut positions);
		descriptors.bind_buffer(VERTEX_INDICES, &mut vertex_indices);
		descriptors.bind_buffer(MESHLET_TRIANGLES, &mut meshlet_triangles);
		descriptors.bind_buffer(MESHLETS, &mut meshlets);
		descriptors.bind_push_constant(&mut push_constant);
		descriptors.bind_mesh_outputs(&mut mesh_outputs);
		let lane_count = (vertices.len().max(triangles.len()) as u32).max(1);
		let lanes: Vec<Lane> = (0..lane_count)
			.map(|thread_idx| Lane {
				thread_idx,
				..Lane::default()
			})
			.collect();
		program
			.run_workgroup(&mut descriptors, &config(), &lanes)
			.expect("visibility mesh shader execution");
		let all_prim_ids: Vec<_> = (0..triangles.len())
			// The visibility ID is the stage's only output, at location 0.
			.map(|index| descriptors.output_element(0, index))
			.collect();
		drop(descriptors);
		let prim_ids = all_prim_ids[..mesh_outputs.primitive_count() as usize].to_vec();
		(mesh_outputs, prim_ids)
	};

	// Viewport 100x100: NDC x in [-1, 1] maps to pixel px = (x + 1) * 50.
	// Pixel center at px = 50.5 -> x = 0.01; gap between 50.5 and 51.5 is px in [50.6, 51.4] -> x in [0.012, 0.028].
	let vertices = [
		// 0..3: visible front-facing triangle (clockwise in Y-up NDC, det < 0)
		[-0.5, -0.5, 0.5],
		[0.0, 0.5, 0.5],
		[0.5, -0.5, 0.5],
		// 3..6: frustum-outside right (x > w)
		[1.5, -0.5, 0.5],
		[2.0, 0.5, 0.5],
		[2.5, -0.5, 0.5],
		// 6..9: zero-area collinear
		[-0.2, 0.0, 0.5],
		[0.0, 0.0, 0.5],
		[0.2, 0.0, 0.5],
		// 9..12: subpixel triangle strictly between pixel centers 50.5 and 51.5 (px in [50.6, 50.9])
		[0.012, 0.012, 0.5],
		[0.015, 0.018, 0.5],
		[0.018, 0.012, 0.5],
		// 12..15: tiny triangle covering pixel center (50.5, 50.5) (px in [50.4, 50.6] -> x in [0.008, 0.012])
		[0.008, 0.008, 0.5],
		[0.010, 0.012, 0.5],
		[0.012, 0.008, 0.5],
	];
	let triangles = [
		[0, 1, 2],    // tri 0: visible front-facing -> KEEP
		[0, 2, 1],    // tri 1: back-facing -> CULL (single-sided), KEEP (double-sided)
		[3, 4, 5],    // tri 2: frustum-outside -> CULL
		[6, 7, 8],    // tri 3: zero-area -> CULL (even double-sided)
		[9, 10, 11],  // tri 4: subpixel miss -> CULL
		[12, 13, 14], // tri 5: subpixel hit -> KEEP
	];

	// Single-sided: keeps tri 0 and tri 5, compacted to slots 0 and 1.
	let (out, prims) = run(&vertices, &triangles, 0, IDENTITY_MATRIX, [100.0, 100.0]);
	assert_eq!(out.primitive_count(), 2);
	assert_eq!(
		prims,
		vec![
			Some(Value::U32(visibility_id(FIXTURE_WORK_KEY, false, 0, 0))),
			Some(Value::U32(visibility_id(FIXTURE_WORK_KEY, false, 0, 5))),
		]
	);

	// Double-sided: also keeps tri 1 (back-facing), still culls tri 2 (frustum), tri 3 (zero-area), tri 4 (subpixel).
	let (out_ds, prims_ds) = run(
		&vertices,
		&triangles,
		MESH_INSTANCE_FLAG_DOUBLE_SIDED,
		IDENTITY_MATRIX,
		[100.0, 100.0],
	);
	assert_eq!(out_ds.primitive_count(), 3);
	assert_eq!(
		prims_ds,
		vec![
			Some(Value::U32(visibility_id(FIXTURE_WORK_KEY, false, 0, 0))),
			Some(Value::U32(visibility_id(FIXTURE_WORK_KEY, false, 0, 1))),
			Some(Value::U32(visibility_id(FIXTURE_WORK_KEY, false, 0, 5))),
		]
	);

	// All-culled meshlet emits (0, 0).
	let (out_empty, _) = run(
		&vertices,
		&[[0, 2, 1], [3, 4, 5], [9, 10, 11]],
		0,
		IDENTITY_MATRIX,
		[100.0, 100.0],
	);
	assert_eq!((out_empty.vertex_count(), out_empty.primitive_count()), (0, 0));

	// Triangle straddling the near plane (one vertex has w = -0.5 <= 0): must NOT be culled by NDC det/subpixel.
	// Column-major matrix with row 3 = (0, 0, 1, 0) sets clip.w = z.
	let near_straddle_vp = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.5, 0.0];
	let straddle_verts = [[-0.5, -0.5, 1.0], [0.5, -0.5, 1.0], [0.0, 0.5, -0.5]];
	let (out_near, _) = run(&straddle_verts, &[[0, 1, 2]], 0, near_straddle_vp, [100.0, 100.0]);
	assert_eq!(out_near.primitive_count(), 1);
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

	let (items, ranges, dispatches) = build_mesh_work([&opaque, &masked, &[], &[], &[], &[]], 80);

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
	let (items, ranges, dispatches) = build_mesh_work([&[], &masked, &[], &[], &[Some(1)], &[]], 130 + 192 + 32);
	let (chunks, rest) = items.split_at(130);
	let (shared, transparent) = rest.split_at(192);
	let item = |instance, index| MeshDispatchWorkItem::new(instance, index).packed;
	for (group, chunks) in chunks.as_chunks::<2>().0.iter().enumerate() {
		let instance = (group * 32) as u32;
		assert_eq!(*chunks, [item(instance, 0), item(instance, 1)]);
	}
	for (group, shared) in shared.as_chunks::<3>().0.iter().enumerate() {
		let instance = (group * 32 + 1) as u32;
		assert_eq!(*shared, [item(instance, 0), item(instance, 1), item(instance, 2)]);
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
	let (items, ranges, dispatches) = build_mesh_work([&[Some(33)], &[Some(60 * 32)], &[], &[], &[Some(1)], &[]], 40);

	assert_eq!(items[..2], [item(0, 0), item(0, 1)]);
	assert!(items[2..].iter().copied().eq((0..38).map(|chunk| item(1, chunk))));
	assert_eq!(ranges[..8], [0, 2, 2, 0, 2, 38, 62, 0]);
	assert!(ranges[8..].chunks(2).all(|range| range == [40, 0]));
	assert_eq!(dispatches[..12], [2, 1, 1, 0, 1, 1, 38, 1, 1, 0, 1, 1]);
	assert!(dispatches[12..].chunks(3).all(|record| record == [0, 1, 1]));
}

/// The side of the square image the subsurface fixtures shade.
pub(super) const SUBSURFACE_FIXTURE_SIDE: u32 = 16;

/// Verifies `scene.besl`'s decode finds the instance, the meshlet, and the triangle a visibility ID names through the
/// work items, for a chunk's lane, a lane of a shared workgroup, and the largest key an ID holds. Each instance's level
/// carries flags above its index, which the decode masks off.
#[test]
pub(super) fn visibility_ids_decode_to_the_meshlet_every_kind_of_workgroup_drew() {
	const DECODE_SOURCE: &str = r#"
use ::byte_engine::rendering::visibility::layouts::scene_records::*;
use ::byte_engine::rendering::visibility::layouts::scene::*;

DecodeInputs: struct {
	ids: u32[3],
}

DecodeResults: struct {
	values: u32[9],
}

Decode: layer {
	inputs: descriptor<{ type: DecodeInputs, binding: 0, access: read, memory: device }>;
	results: descriptor<{ type: DecodeResults, binding: 1, access: read_write, memory: device }>;
}

main: fn (input: StageInput, scene: Scene, decode: Decode) -> void {
	let index: u32 = input.thread_idx;
	let id: u32 = decode.inputs.ids[index];
	let item: u32 = visible_work_item(scene, id);
	let instance: u32 = work_item_instance(item);
	let level: PrimitiveLod = scene.primitive_lods[scene.mesh_instances[instance].level & MESH_INSTANCE_LEVEL_MASK];
	decode.results.values[index * 3] = instance;
	decode.results.values[index * 3 + 1] = level.first_meshlet + visible_meshlet(id, item);
	decode.results.values[index * 3 + 2] = visibility_triangle(id);
}
"#;
	let program = compile(&asset_program(&besl::Builtins::new(), DECODE_SOURCE));
	let largest_key = super::super::layout::MAX_MESHLET_GROUPS - 1;
	// (key, shared, lane, triangle, the work item's index after the header, its instance and chunk or meshlet, the
	// instance's level and that level's first meshlet, and the meshlet the ID names, counted from the first of all)
	let cases = [
		(3, false, 17, 5, 3, (9, 2), (1, 1000), 1000 + 2 * 32 + 17),
		(40, true, 6, 0, 46, (4, 7), (2, 200), 200 + 7),
		(largest_key, false, 31, 123, largest_key, (2, 127), (0, 0), 127 * 32 + 31),
	];
	let mut work = program.array_buffer(MESH_DISPATCH_WORK, WORK_HEADER + largest_key as usize + 1);
	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, FIXTURE_TABLE_LENGTH);
	let mut primitive_lods = program.array_buffer(PRIMITIVE_LODS, FIXTURE_TABLE_LENGTH);
	let mut inputs = program.buffer("inputs");
	for (index, (key, shared, lane, triangle, item, (instance, chunk), (level, first_meshlet), _)) in
		cases.into_iter().enumerate()
	{
		work.write(
			WORK_HEADER + item as usize,
			Value::U32(MeshDispatchWorkItem::new(instance, chunk).packed),
		)
		.expect("VM work item");
		mesh_instances
			.write(
				Place::from(instance as usize).member("level"),
				Value::U32(level | MESH_INSTANCE_FLAG_DOUBLE_SIDED),
			)
			.expect("VM mesh level");
		primitive_lods
			.write(Place::from(level as usize).member("first_meshlet"), Value::U32(first_meshlet))
			.expect("VM level first meshlet");
		inputs
			.write(
				Place::from("ids").at(index),
				Value::U32(visibility_id(key, shared, lane, triangle)),
			)
			.expect("VM visibility ID");
	}
	let mut results = program.buffer("results");
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut work);
	descriptors.bind_buffer(MESH_INSTANCES, &mut mesh_instances);
	descriptors.bind_buffer(PRIMITIVE_LODS, &mut primitive_lods);
	descriptors.bind_buffer("inputs", &mut inputs);
	descriptors.bind_buffer("results", &mut results);
	let lanes: Vec<Lane> = (0..cases.len() as u32)
		.map(|thread_idx| Lane {
			thread_idx,
			..Lane::default()
		})
		.collect();
	run_workgroup(&program, descriptors, &lanes);

	for (index, (_, _, _, triangle, _, (instance, _), _, meshlet)) in cases.into_iter().enumerate() {
		let decoded = [0, 1, 2].map(|field| {
			results
				.read_as::<u32>(Place::from("values").at(index * 3 + field))
				.expect("VM decoded field")
		});
		assert_eq!(decoded, [instance, meshlet, triangle], "case {index}");
	}
}
