//! Tests of the mesh work list and the mesh stage's triangles and metadata.

use super::*;

#[derive(Clone, Copy)]
struct MeshView {
	view_base: u32,
	layer_base: u32,
	view_offset: u32,
	view_projection: [f32; 16],
	level_steps: u32,
}

impl MeshView {
	const CAMERA: Self = Self {
		view_base: 0,
		layer_base: 0,
		view_offset: 0,
		view_projection: IDENTITY_MATRIX,
		level_steps: 0,
	};
	const SHADOW: Self = Self {
		view_base: 5,
		layer_base: 1,
		view_offset: 2,
		view_projection: horizontally_translated_matrix(0.5),
		level_steps: 0,
	};
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MeshAttributes {
	None,
	MaterialAndUv,
	Visibility,
	MaterialUvAndVisibility,
	Forward,
}

impl MeshAttributes {
	fn has_uv(self) -> bool {
		matches!(self, Self::MaterialAndUv | Self::MaterialUvAndVisibility | Self::Forward)
	}
	fn has_normals(self) -> bool {
		self == Self::Forward
	}
	fn locations(self) -> u8 {
		match self {
			Self::None => 0,
			Self::Visibility => 1,
			Self::MaterialAndUv => 2,
			Self::MaterialUvAndVisibility => 3,
			Self::Forward => 4,
		}
	}
	fn material_location(self) -> Option<usize> {
		matches!(self, Self::MaterialAndUv | Self::MaterialUvAndVisibility).then_some(0)
	}
	fn visibility_location(self) -> Option<usize> {
		match self {
			Self::Visibility => Some(0),
			Self::MaterialUvAndVisibility => Some(2),
			Self::None | Self::MaterialAndUv | Self::Forward => None,
		}
	}
}

const FIXTURE_WORK_KEY: u32 = 5;
const FIXTURE_WORK: u32 = WORK_HEADER as u32 + FIXTURE_WORK_KEY;
const FIXTURE_MATERIAL_WORD: u32 = 0x8000_0005;
const GROUP_CORNERS: [[f32; 2]; 3] = [[-0.5, -0.5], [0.0, 0.5], [0.5, -0.5]];
pub(super) const SUBSURFACE_FIXTURE_SIDE: u32 = 16;

fn thread_lanes(count: u32) -> Vec<Lane> {
	(0..count)
		.map(|thread_idx| Lane {
			thread_idx,
			..Lane::default()
		})
		.collect()
}

fn work_item(instance: u32, index: u32) -> u32 {
	MeshDispatchWorkItem::new(instance, index).packed
}

fn mesh_push_constant(
	program: &ExecutableProgram,
	view_base: u32,
	layer_base: u32,
	view_count: u32,
	viewport: [f32; 2],
) -> Buffer {
	let mut pc = program.push_constant_buffer();
	write_pod(
		&mut pc,
		&[
			0_u32,
			view_base,
			layer_base,
			view_count,
			0,
			0,
			0,
			0,
			viewport[0].to_bits(),
			viewport[1].to_bits(),
		],
	);
	pc
}

struct MeshFixture {
	views: Buffer,
	mesh_instances: Buffer,
	primitive_lods: Buffer,
	positions: Buffer,
	meshlet_vertices: Option<Buffer>,
	vertex_uvs: Option<Buffer>,
	vertex_normals: Option<Buffer>,
	vertex_indices: Buffer,
	meshlet_triangles: Buffer,
	meshlets: Buffer,
	push_constant: Buffer,
}

impl MeshFixture {
	/// Builds a single-instance fixture with identity indices `0..verts.len()` and given meshlet records.
	fn simple(
		program: &ExecutableProgram,
		vp: [f32; 16],
		flags: u32,
		radius: f32,
		verts: &[[f32; 3]],
		tris: &[u8],
		meshlet_recs: &[ShaderMeshletData],
		has_uv: bool,
		viewport: [f32; 2],
	) -> Self {
		let mut views = program.array_buffer(VIEWS, 1);
		views
			.write(Place::from(0).member("view_projection"), Value::Mat4F(vp))
			.unwrap();
		let mut mesh_instances = program.array_buffer(MESH_INSTANCES, FIXTURE_TABLE_LENGTH);
		write_fixture_mesh_instance(&mut mesh_instances, flags, [0; 2]);
		let mut primitive_lods = program.array_buffer(PRIMITIVE_LODS, FIXTURE_TABLE_LENGTH);
		write_fixture_level(&mut primitive_lods, [0.0, 0.0, 0.0, radius], meshlet_recs.len() as u32, 0);
		let mut positions = program.array_buffer(VERTEX_POSITIONS, verts.len());
		write_pod_slice(&mut positions, verts);
		let mut vertex_indices = program.array_buffer(VERTEX_INDICES, verts.len());
		let idx: Vec<u16> = (0..verts.len() as u16).collect();
		write_pod_slice(&mut vertex_indices, &idx);
		let mut meshlet_triangles = program.array_buffer(MESHLET_TRIANGLES, tris.len());
		write_pod_slice(&mut meshlet_triangles, tris);
		let mut meshlets = program.array_buffer(MESHLETS, FIXTURE_MESHLET_INDEX + meshlet_recs.len());
		for (m, &rec) in meshlet_recs.iter().enumerate() {
			write_meshlet(&mut meshlets, FIXTURE_MESHLET_INDEX + m, rec);
		}
		Self {
			views,
			mesh_instances,
			primitive_lods,
			positions,
			meshlet_vertices: None,
			vertex_uvs: has_uv.then(|| program.array_buffer(VERTEX_UVS, verts.len())),
			vertex_normals: None,
			vertex_indices,
			meshlet_triangles,
			meshlets,
			push_constant: mesh_push_constant(program, 0, 0, 1, viewport),
		}
	}

	fn run<'a>(
		&'a mut self,
		program: &'a ExecutableProgram,
		payload: &[PayloadEntry],
		compact_payload: bool,
		out: &'a mut MeshOutputs,
		threads: u32,
	) -> DescriptorBindings<'a> {
		let mut d = program.bindings();
		let payload_values = if compact_payload {
			camera_mesh_task_payload(payload, FIXTURE_INSTANCE_INDEX, FIXTURE_WORK)
		} else {
			mesh_task_payload(payload, FIXTURE_INSTANCE_INDEX, FIXTURE_WORK)
		};
		d.bind_task_payload("meshlet_instances", payload_values);
		for (name, buf) in [
			(VIEWS, &mut self.views),
			(MESH_INSTANCES, &mut self.mesh_instances),
			(PRIMITIVE_LODS, &mut self.primitive_lods),
			(VERTEX_POSITIONS, &mut self.positions),
			(VERTEX_INDICES, &mut self.vertex_indices),
			(MESHLET_TRIANGLES, &mut self.meshlet_triangles),
			(MESHLETS, &mut self.meshlets),
		] {
			d.bind_buffer(name, buf);
		}
		for (name, opt) in [
			(MESHLET_VERTICES, &mut self.meshlet_vertices),
			(VERTEX_UVS, &mut self.vertex_uvs),
			(VERTEX_NORMALS, &mut self.vertex_normals),
		] {
			if let Some(buf) = opt {
				d.bind_buffer(name, buf);
			}
		}
		d.bind_push_constant(&mut self.push_constant);
		d.bind_mesh_outputs(out);
		program
			.run_workgroup(&mut d, &config(), &thread_lanes(threads))
			.expect("mesh shader");
		d
	}
}

fn assert_triangle_mesh_program(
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
		.unwrap();
	mesh_instances
		.write(
			Place::from(FIXTURE_INSTANCE_INDEX).member("material"),
			Value::U32(FIXTURE_MATERIAL_WORD),
		)
		.unwrap();

	const LEVEL_MIN: [f32; 3] = [-2.0, -2.0, -2.0];
	const LEVEL_EXTENT: [f32; 3] = [4.0, 4.0, 4.0];
	let mut primitive_lods = program.array_buffer(PRIMITIVE_LODS, FIXTURE_TABLE_LENGTH);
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
		let record = if step == 0 {
			FIXTURE_LEVEL_INDEX
		} else {
			coarser_level_record(step as usize - 1)
		};
		write_level(&mut primitive_lods, record, level);
	}

	let vertex_count = base_vertex as usize + 6;
	let mut positions = program.array_buffer(VERTEX_POSITIONS, vertex_count);
	let corners = [[-1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0]];
	let mut meshlet_vertices = local_vertices.then(|| program.array_buffer(MESHLET_VERTICES, FIXTURE_TABLE_LENGTH));
	for (i, pos) in corners.into_iter().enumerate() {
		positions
			.write(
				base_vertex as usize + i,
				Value::Vec3F(if local_vertices { [9.0; 3] } else { pos }),
			)
			.unwrap();
		if let Some(mv) = &mut meshlet_vertices {
			let v = ShaderMeshletVertex::new(pos, LEVEL_MIN, LEVEL_EXTENT, [0; 4], [0; 2]);
			mv.write(Place::from(i).member("packed_lo"), Value::U32(v.packed[0])).unwrap();
			mv.write(Place::from(i).member("packed_hi"), Value::U32(v.packed[1])).unwrap();
		}
	}
	let mut vertex_indices = program.array_buffer(VERTEX_INDICES, 3);
	write_pod_slice(&mut vertex_indices, &[0_u16, 1, 2]);
	let mut meshlet_triangles = program.array_buffer(MESHLET_TRIANGLES, 3);
	write_pod_slice(&mut meshlet_triangles, &[0_u8, 1, 2]);
	let mut meshlets = program.array_buffer(MESHLETS, FIXTURE_MESHLET_INDEX + 1);
	let mut meshlet = ShaderMeshletData::new(0, 0, [3, 1], [0.0; 4], LEVEL_MIN, LEVEL_EXTENT, 2.0, [0.0, 0.0, 1.0], 2.0);
	if local_vertices {
		meshlet = meshlet.with_local_vertices();
	}
	write_meshlet(&mut meshlets, FIXTURE_MESHLET_INDEX, meshlet);
	views
		.write(
			Place::from((view.view_base + view.view_offset) as usize).member("view_projection"),
			Value::Mat4F(view.view_projection),
		)
		.unwrap();
	let drawn_record = if view.level_steps == 0 {
		FIXTURE_LEVEL_INDEX
	} else {
		coarser_level_record(view.level_steps as usize - 1)
	};
	let payload = [PayloadEntry {
		entry: group_entry(0, view.view_offset, true),
		meshlet: FIXTURE_MESHLET_INDEX,
		level: drawn_record,
	}];
	let mut fixture = MeshFixture {
		views,
		mesh_instances,
		primitive_lods,
		positions,
		meshlet_vertices,
		vertex_uvs: attributes.has_uv().then(|| program.array_buffer(VERTEX_UVS, vertex_count)),
		vertex_normals: attributes
			.has_normals()
			.then(|| program.array_buffer(VERTEX_NORMALS, vertex_count)),
		vertex_indices,
		meshlet_triangles,
		meshlets,
		push_constant: mesh_push_constant(&program, view.view_base, view.layer_base, view.view_offset + 1, [0.0; 2]),
	};
	let mut out = MeshOutputs::new();
	let compact_payload = expected_render_target_array_index.is_none();
	let descriptors = fixture.run(&program, &payload, compact_payload, &mut out, 3);
	let out_attrs: Vec<_> = (0..attributes.locations())
		.map(|loc| descriptors.output_element(loc, 0))
		.collect();
	let world_positions =
		(attributes == MeshAttributes::Forward).then(|| std::array::from_fn::<_, 3, _>(|i| descriptors.output_element(3, i)));
	drop(descriptors);

	let eps = if local_vertices { 0.0002 } else { 0.00001 };
	assert_eq!((out.vertex_count(), out.primitive_count()), (3, 1));
	for (i, expected) in expected_clip_positions.into_iter().enumerate() {
		assert_rgba_close(out.vertex_position(i).unwrap(), expected, eps);
	}
	let tri = out.triangle(0).unwrap();
	let mut sorted = tri;
	sorted.sort_unstable();
	assert_eq!(sorted, [0, 1, 2]);
	let [a, b, c] = tri.map(|i| out.vertex_position(i as usize).unwrap());
	let area =
		(b[0] / b[3] - a[0] / a[3]) * (c[1] / c[3] - a[1] / a[3]) - (c[0] / c[3] - a[0] / a[3]) * (b[1] / b[3] - a[1] / a[3]);
	assert!(area < 0.0, "triangle {tri:?} must wind CCW in NDC");
	if let Some(expected) = expected_render_target_array_index {
		assert_eq!(out.render_target_array_index(0), Some(expected));
	}
	if let Some(loc) = attributes.material_location() {
		assert_eq!(out_attrs[loc].clone().unwrap(), Value::U32(FIXTURE_MATERIAL_WORD));
	}
	if let Some(loc) = attributes.visibility_location() {
		assert_eq!(
			out_attrs[loc].clone().unwrap(),
			Value::U32(visibility_id(FIXTURE_WORK_KEY, false, 0, 0))
		);
	}
	if let Some(world_positions) = world_positions {
		assert_eq!(out_attrs[0].clone().unwrap(), Value::U32(FIXTURE_INSTANCE_INDEX as u32));
		for (i, ([x, y, z], written)) in corners.into_iter().zip(world_positions).enumerate() {
			let world = [
				model[0] * x + model[3] * y + model[6] * z + model[9],
				model[1] * x + model[4] * y + model[7] * z + model[10],
				model[2] * x + model[5] * y + model[8] * z + model[11],
			];
			let Some(Value::Vec3F(w)) = written else {
				panic!("missing world pos {i}")
			};
			assert_rgba_close([w[0], w[1], w[2], 1.0], [world[0], world[1], world[2], 1.0], eps);
		}
	}
	std::array::from_fn(|i| out.vertex_position(i).unwrap())
}

fn run_meshlet_group(triangles: [usize; 2], threads: u32) -> (MeshOutputs, Vec<Vec<Option<Value>>>) {
	let program = asset!("masked-visibility-mesh.besl");
	let total = triangles[0] + triangles[1];
	let verts: Vec<[f32; 3]> = GROUP_CORNERS
		.into_iter()
		.cycle()
		.take(6)
		.enumerate()
		.map(|(i, [x, y])| [x + 0.25 * (i / 3) as f32, y, 0.5])
		.collect();
	let tris: Vec<u8> = (0..total * 3).map(|i| (i % 3) as u8).collect();
	let recs = [(0, triangles[0]), (triangles[0], triangles[1])]
		.into_iter()
		.enumerate()
		.map(|(m, (first, count))| {
			ShaderMeshletData::new(
				m as u32 * 3,
				first as u32,
				[3, count as u8],
				[0.0; 4],
				[-2.0; 3],
				[4.0; 3],
				2.0,
				[0.0, 0.0, 1.0],
				2.0,
			)
		})
		.collect::<Vec<_>>();
	let payload = [0, 1].map(|lane| PayloadEntry {
		entry: group_entry(lane, 0, lane == 1),
		meshlet: FIXTURE_MESHLET_INDEX + lane as usize,
		level: FIXTURE_LEVEL_INDEX,
	});
	let mut fixture = MeshFixture::simple(&program, IDENTITY_MATRIX, 0, 2.0, &verts, &tris, &recs, true, [0.0; 2]);
	let mut out = MeshOutputs::new();
	let d = fixture.run(&program, &payload, true, &mut out, threads);
	let attrs = (0..MeshAttributes::MaterialUvAndVisibility.locations())
		.map(|loc| (0..total).map(|el| d.output_element(loc, el)).collect())
		.collect();
	drop(d);
	(out, attrs)
}

fn run_visibility_cull(
	verts: &[[f32; 3]],
	tris: &[[u8; 3]],
	flags: u32,
	vp: [f32; 16],
	viewport: [f32; 2],
) -> (MeshOutputs, Vec<Option<Value>>) {
	let program = asset!("visibility-mesh.besl");
	let flat_tris: Vec<u8> = tris.iter().flat_map(|t| *t).collect();
	let rec = ShaderMeshletData::new(
		0,
		0,
		[verts.len() as u8, tris.len() as u8],
		[0.0; 4],
		[-10.0; 3],
		[20.0; 3],
		10.0,
		[0.0, 0.0, 1.0],
		2.0,
	);
	let payload = [PayloadEntry {
		entry: group_entry(0, 0, true),
		meshlet: FIXTURE_MESHLET_INDEX,
		level: FIXTURE_LEVEL_INDEX,
	}];
	let mut fixture = MeshFixture::simple(&program, vp, flags, 10.0, verts, &flat_tris, &[rec], false, viewport);
	let mut out = MeshOutputs::new();
	let d = fixture.run(
		&program,
		&payload,
		true,
		&mut out,
		(verts.len().max(tris.len()) as u32).max(1),
	);
	let prims: Vec<_> = (0..tris.len()).map(|i| d.output_element(0, i)).collect();
	drop(d);
	let count = out.primitive_count() as usize;
	(out, prims[..count].to_vec())
}

#[test]
fn mesh_stages_emit_triangles_and_view_metadata() {
	const MIRRORING: [f32; 12] = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
	let stages = [
		(MeshAttributes::Visibility, false),
		(MeshAttributes::MaterialUvAndVisibility, false),
		(MeshAttributes::None, true),
		(MeshAttributes::MaterialAndUv, true),
	];
	let program = |stage| match stage {
		0 => asset!("visibility-mesh.besl"),
		1 => asset!("masked-visibility-mesh.besl"),
		2 => asset!("shadow-mesh.besl"),
		_ => asset!("masked-shadow-mesh.besl"),
	};
	for (stage, (attrs, shadow)) in stages.into_iter().enumerate() {
		let (view, layer, shift) = if shadow {
			(MeshView::SHADOW, Some(3), 0.5)
		} else {
			(MeshView::CAMERA, None, 0.0)
		};
		let tri = |m: f32| [[-1.0, -1.0], [0.0, 1.0], [1.0, -1.0]].map(|[x, y]| [m * x + shift, y, 0.0, 1.0]);
		let draws = |view, model, base, m, local| {
			assert_triangle_mesh_program(program(stage), view, model, base, tri(m), layer, attrs, local);
		};
		for local in [false, true] {
			draws(view, IDENTITY_AFFINE_MATRIX, 0, 1.0, local);
			if shadow {
				draws(MeshView { level_steps: 2, ..view }, IDENTITY_AFFINE_MATRIX, 0, 1.0, local);
			}
		}
		draws(view, IDENTITY_AFFINE_MATRIX, 7, 1.0, false);
		draws(view, MIRRORING, 0, -1.0, false);
	}
}

#[test]
fn forward_mesh_matches_visibility_mesh_clip_positions_bitwise() {
	const MOVED_MIRRORING: [f32; 12] = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.125, -0.25, 0.5];
	for (model, mirror, shift) in [
		(IDENTITY_AFFINE_MATRIX, 1.0, [0.0; 3]),
		(MOVED_MIRRORING, -1.0, [0.125, -0.25, 0.5]),
	] {
		let tri = [[-1.0, -1.0], [0.0, 1.0], [1.0, -1.0]].map(|[x, y]| [mirror * x + shift[0], y + shift[1], shift[2], 1.0]);
		for local in [false, true] {
			let draw = |prog, attrs| assert_triangle_mesh_program(prog, MeshView::CAMERA, model, 0, tri, None, attrs, local);
			let vis = draw(asset!("visibility-mesh.besl"), MeshAttributes::Visibility);
			let fwd = draw(asset!("forward-mesh.besl"), MeshAttributes::Forward);
			assert_eq!(vis.map(|p| p.map(f32::to_bits)), fwd.map(|p| p.map(f32::to_bits)));
		}
	}
}

#[test]
fn visibility_mesh_emits_every_triangle_in_multi_meshlet_group() {
	let (out, attrs) = run_meshlet_group([1, 1], 6);
	assert_eq!((out.vertex_count(), out.primitive_count()), (6, 2));
	for (i, [x, y]) in GROUP_CORNERS.into_iter().cycle().take(6).enumerate() {
		assert_rgba_close(
			out.vertex_position(i).unwrap(),
			[x + 0.25 * (i / 3) as f32, y, 0.5, 1.0],
			1e-5,
		);
	}
	assert_eq!([0, 1].map(|t| out.triangle(t).unwrap()), [[0, 1, 2], [3, 4, 5]]);
	for tri in 0..2 {
		assert_eq!(
			attrs[2][tri],
			Some(Value::U32(visibility_id(FIXTURE_WORK_KEY, false, tri as u32, 0)))
		);
	}

	const FULL: usize = 126;
	const TRIANGLES: usize = 131;
	let (out, attrs) = run_meshlet_group([FULL, TRIANGLES - FULL], MESH_THREADS);
	assert_eq!((out.vertex_count(), out.primitive_count()), (6, TRIANGLES as u32));
	for tri in FULL + 2..TRIANGLES {
		assert_eq!(out.triangle(tri).unwrap(), [3, 4, 5]);
		assert_eq!(
			attrs[2][tri],
			Some(Value::U32(visibility_id(FIXTURE_WORK_KEY, false, 1, (tri - FULL) as u32)))
		);
	}
}

#[test]
fn visibility_mesh_culls_backface_frustum_degenerate_and_subpixel_triangles() {
	let vertices = [
		[-0.5, -0.5, 0.5],
		[0.0, 0.5, 0.5],
		[0.5, -0.5, 0.5],
		[1.5, -0.5, 0.5],
		[2.0, 0.5, 0.5],
		[2.5, -0.5, 0.5],
		[-0.2, 0.0, 0.5],
		[0.0, 0.0, 0.5],
		[0.2, 0.0, 0.5],
		[0.012, 0.012, 0.5],
		[0.015, 0.018, 0.5],
		[0.018, 0.012, 0.5],
		[0.008, 0.008, 0.5],
		[0.010, 0.012, 0.5],
		[0.012, 0.008, 0.5],
	];
	let triangles = [[0, 1, 2], [0, 2, 1], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]];
	let vid = |t| Some(Value::U32(visibility_id(FIXTURE_WORK_KEY, false, 0, t)));

	let (out, prims) = run_visibility_cull(&vertices, &triangles, 0, IDENTITY_MATRIX, [100.0, 100.0]);
	assert_eq!((out.primitive_count(), prims), (2, vec![vid(0), vid(5)]));

	let (out_ds, prims_ds) = run_visibility_cull(
		&vertices,
		&triangles,
		MESH_INSTANCE_FLAG_DOUBLE_SIDED,
		IDENTITY_MATRIX,
		[100.0, 100.0],
	);
	assert_eq!((out_ds.primitive_count(), prims_ds), (3, vec![vid(0), vid(1), vid(5)]));

	let (out_empty, _) = run_visibility_cull(
		&vertices,
		&[[0, 2, 1], [3, 4, 5], [9, 10, 11]],
		0,
		IDENTITY_MATRIX,
		[100.0, 100.0],
	);
	assert_eq!((out_empty.vertex_count(), out_empty.primitive_count()), (0, 0));

	// A triangle straddling the near plane must not be culled.
	let near_straddle_vp = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.5, 0.0];
	let (out_near, _) = run_visibility_cull(
		&[[-0.5, -0.5, 1.0], [0.5, -0.5, 1.0], [0.0, 0.5, -0.5]],
		&[[0, 1, 2]],
		0,
		near_straddle_vp,
		[100.0, 100.0],
	);
	assert_eq!(out_near.primitive_count(), 1);
}

#[test]
fn mesh_work_lists_phase_chunks_then_shared_meshlets() {
	let empty = MeshDispatchWorkItem::EMPTY.packed;
	let (items, ranges, dispatches) = build_mesh_work(
		[&[Some(33), None, Some(2), Some(1)], &[Some(40), Some(8)], &[], &[], &[], &[]],
		80,
	);
	let mut expected = vec![
		work_item(0, 0),
		work_item(0, 1),
		work_item(2, 0),
		work_item(2, 1),
		work_item(3, 0),
	];
	expected.resize(34, empty);
	expected.extend([work_item(4, 0), work_item(4, 1)]);
	expected.extend((0..8).map(|m| work_item(5, m)));
	expected.resize(68, empty);
	assert_eq!(items[..68], expected);
	assert_eq!(ranges[..8], [0, 2, 2, 1, 34, 2, 36, 1]);
	assert!(ranges[8..].chunks(2).all(|r| r == [68, 0]));
	assert_eq!(dispatches[..12], [2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1]);
	assert!(dispatches[12..].chunks(3).all(|r| r == [0, 1, 1]));
}

#[test]
fn mesh_work_preserves_instance_order_across_long_phase() {
	let masked: [_; 64 * 32 + 1] = std::array::from_fn(|i| match i % 32 {
		0 => Some(33),
		1 => Some(3),
		_ => None,
	});
	let (items, ranges, dispatches) = build_mesh_work([&[], &masked, &[], &[], &[Some(1)], &[]], 130 + 192 + 32);
	let (chunks, rest) = items.split_at(130);
	let (shared, transparent) = rest.split_at(192);
	for (g, c) in chunks.as_chunks::<2>().0.iter().enumerate() {
		let inst = (g * 32) as u32;
		assert_eq!(*c, [work_item(inst, 0), work_item(inst, 1)]);
	}
	for (g, s) in shared.as_chunks::<3>().0.iter().enumerate() {
		let inst = (g * 32 + 1) as u32;
		assert_eq!(*s, [work_item(inst, 0), work_item(inst, 1), work_item(inst, 2)]);
	}
	assert_eq!(transparent[0], work_item(masked.len() as u32, 0));
	assert_eq!(transparent[1..], [MeshDispatchWorkItem::EMPTY.packed; 31]);
	assert_eq!(ranges[4..8], [0, 130, 130, 6]);
	assert_eq!(dispatches[6..12], [130, 1, 1, 6, 1, 1]);
}

/// Verifies the marked phases' work follows the scene's, in ranges of its own, and is what a full buffer leaves out.
#[test]
fn marked_instances_draw_after_the_scene() {
	let phases: [&[Option<u32>]; 9] = [&[Some(33)], &[], &[], &[], &[], &[], &[Some(33)], &[], &[Some(64)]];
	let (items, ranges, _) = build_mesh_work(phases, 6);
	assert_eq!(items[..2], [work_item(0, 0), work_item(0, 1)]);
	assert_eq!(
		items[2..6],
		[work_item(1, 0), work_item(1, 1), work_item(2, 0), work_item(2, 1)]
	);
	assert_eq!([ranges[0], ranges[1]], [0, 2]);
	assert_eq!([ranges[24], ranges[25]], [2, 2]);
	assert_eq!([ranges[32], ranges[33]], [4, 2]);

	let (items, ranges, _) = build_mesh_work(phases, 3);
	assert_eq!(items[..3], [work_item(0, 0), work_item(0, 1), work_item(1, 0)]);
	assert_eq!([ranges[1], ranges[25], ranges[33]], [2, 1, 0]);
}

#[test]
fn mesh_work_clamps_to_work_buffer_capacity() {
	let (items, ranges, dispatches) = build_mesh_work([&[Some(33)], &[Some(60 * 32)], &[], &[], &[Some(1)], &[]], 40);
	assert_eq!(items[..2], [work_item(0, 0), work_item(0, 1)]);
	assert!(items[2..].iter().copied().eq((0..38).map(|chunk| work_item(1, chunk))));
	assert_eq!(ranges[..8], [0, 2, 2, 0, 2, 38, 62, 0]);
	assert!(ranges[8..].chunks(2).all(|r| r == [40, 0]));
	assert_eq!(dispatches[..12], [2, 1, 1, 0, 1, 1, 38, 1, 1, 0, 1, 1]);
	assert!(dispatches[12..].chunks(3).all(|r| r == [0, 1, 1]));
}

#[test]
fn mesh_work_buckets_instances_front_to_back_and_preserves_bucket_order() {
	// Place masked instances across far (50 m), mid (18 m), and near (5 m) buckets, plus two instances sharing the
	// mid bucket across separate 128-entry groups to verify cross-group stability within a bucket.
	let mut foliage: Vec<Option<(u32, [f32; 3])>> = vec![None; 132];
	foliage[0] = Some((2, [0.0, 0.0, 50.0])); // far shared (inst 0)
	foliage[1] = Some((33, [0.0, 0.0, 50.0])); // far chunks (inst 1)
	foliage[2] = Some((2, [0.0, 0.0, 18.0])); // mid shared #1 (inst 2)
	foliage[3] = Some((2, [0.0, 0.0, 5.0])); // near shared (inst 3)
	foliage[4] = Some((33, [0.0, 0.0, 5.0])); // near chunks (inst 4)
	foliage[129] = Some((2, [0.0, 0.0, 18.0])); // mid shared #2 in second group (inst 129)

	let (items, ranges, dispatches) = super::fog_light::build_mesh_work_with_positions(
		[&[], &[], &[], &foliage, &[], &[]],
		[0.0, 0.0, 0.0],
		64,
	);
	// Phase 3 chunks: near (inst 4) before far (inst 1).
	assert_eq!(
		items[..4],
		[work_item(4, 0), work_item(4, 1), work_item(1, 0), work_item(1, 1)]
	);
	// Phase 3 shared: near (inst 3), then mid #1 (inst 2) before mid #2 (inst 129), then far (inst 0).
	assert_eq!(
		items[4..12],
		[
			work_item(3, 0),
			work_item(3, 1),
			work_item(2, 0),
			work_item(2, 1),
			work_item(129, 0),
			work_item(129, 1),
			work_item(0, 0),
			work_item(0, 1),
		]
	);
	assert_eq!(ranges[12..16], [0, 4, 4, 1]);
	assert_eq!(dispatches[18..24], [4, 1, 1, 1, 1, 1]);
}

#[test]
fn visibility_ids_decode_instance_meshlet_and_triangle_for_all_workgroup_kinds() {
	const DECODE_SOURCE: &str = r#"
use ::byte_engine::rendering::visibility::layouts::scene_records::*;
use ::byte_engine::rendering::visibility::layouts::scene::*;
DecodeInputs: struct { ids: u32[3] }
DecodeResults: struct { values: u32[9] }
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
	let cases = [
		(3, false, 17, 5, 3, (9, 2), (1, 1000), 1000 + 2 * 32 + 17),
		(40, true, 6, 0, 46, (4, 7), (2, 200), 200 + 7),
		(largest_key, false, 31, 123, largest_key, (2, 127), (0, 0), 127 * 32 + 31),
	];
	let mut work = program.array_buffer(MESH_DISPATCH_WORK, WORK_HEADER + largest_key as usize + 1);
	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, FIXTURE_TABLE_LENGTH);
	let mut primitive_lods = program.array_buffer(PRIMITIVE_LODS, FIXTURE_TABLE_LENGTH);
	let mut inputs = program.buffer("inputs");
	for (i, (key, shared, lane, tri, item, (inst, chunk), (level, first_meshlet), _)) in cases.into_iter().enumerate() {
		work.write(WORK_HEADER + item as usize, Value::U32(work_item(inst, chunk)))
			.unwrap();
		mesh_instances
			.write(
				Place::from(inst as usize).member("level"),
				Value::U32(level | MESH_INSTANCE_FLAG_DOUBLE_SIDED),
			)
			.unwrap();
		primitive_lods
			.write(Place::from(level as usize).member("first_meshlet"), Value::U32(first_meshlet))
			.unwrap();
		inputs
			.write(Place::from("ids").at(i), Value::U32(visibility_id(key, shared, lane, tri)))
			.unwrap();
	}
	let mut results = program.buffer("results");
	let mut d = program.bindings();
	for (n, b) in [
		(MESH_DISPATCH_WORK, &mut work),
		(MESH_INSTANCES, &mut mesh_instances),
		(PRIMITIVE_LODS, &mut primitive_lods),
		("inputs", &mut inputs),
		("results", &mut results),
	] {
		d.bind_buffer(n, b);
	}
	run_workgroup(&program, d, &thread_lanes(cases.len() as u32));

	for (i, (_, _, _, tri, _, (inst, _), _, meshlet)) in cases.into_iter().enumerate() {
		let decoded = [0, 1, 2].map(|f| results.read_as::<u32>(Place::from("values").at(i * 3 + f)).unwrap());
		assert_eq!(decoded, [inst, meshlet, tri], "case {i}");
	}
}
