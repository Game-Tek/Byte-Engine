//! GPU skinning: deforms bind-pose vertices with matrix or dual-quaternion palettes into each posed instance's range
//! of the resident vertex streams.

use ghi::context::ContextCreate as _;
use ghi::submission::frame::Frame as _;
use math::{AffineMatrix, Orientation, Quaternion, Vector};
use resource_management::resources::ModelSpace;
use resource_management::resources::geometry::skeleton::{SkinBinding, SkinJoint};
use utils::Extent;

use super::super::geometry::GeometryHandles;
use super::super::layout::builders::frame_buffer;
use super::lod::WorldSphere;
use crate::rendering::PipelineManagerClient;
use crate::rendering::pipelines::visibility::layout::set_layouts;

const WORKGROUP_SIZE: u32 = 64;
pub(crate) const MAX_SKINNING_MATRICES: usize = 65_536;

/// The `DualQuaternion` struct is the rigid-transform palette layout consumed by GPU skinning.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DualQuaternion {
	pub(crate) real: [f32; 4],
	pub(crate) dual: [f32; 4],
}

/// The `SkinningPaletteKind` enum selects the palette representation used by one skinning dispatch.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum SkinningPaletteKind {
	#[default]
	Matrix = 0,
	DualQuaternion = 1,
}

/// The `SkinningDispatch` struct identifies one active primitive instance and its palette range; it is also the push constant.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SkinningDispatch {
	pub(crate) source_vertex_base: u32,
	pub(crate) destination_vertex_base: u32,
	pub(crate) palette_base: u32,
	pub(crate) palette_count: u32,
	pub(crate) vertex_count: u32,
	pub(crate) palette_kind: u32,
	/// `1` when the destination range holds last frame's deformed positions; `0` writes zero delta.
	pub(crate) previous_valid: u32,
	pub(crate) bounds_min_x: f32,
	pub(crate) bounds_min_y: f32,
	pub(crate) bounds_min_z: f32,
	pub(crate) bounds_extent_x: f32,
	pub(crate) bounds_extent_y: f32,
	pub(crate) bounds_extent_z: f32,
}

/// The `SkinningPass` struct owns the frame-local palettes that pose every animated instance's vertices.
pub(crate) struct SkinningPass {
	pub(crate) pipeline: crate::rendering::PipelineRef,
	descriptor_set: ghi::DescriptorSetHandle,
	matrix_palette_buffer: ghi::BufferHandle<[ghi::pod::Mat4x3f; MAX_SKINNING_MATRICES]>,
	dual_quaternion_palette_buffer: ghi::BufferHandle<[DualQuaternion; MAX_SKINNING_MATRICES]>,
}

impl SkinningPass {
	/// Creates the frame-local palettes, binds the bind-pose sources and the resident streams the pass writes, and
	/// requests the skinning pipeline.
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: &PipelineManagerClient,
		geometry: &GeometryHandles,
	) -> Self {
		// The CPU writes each frame's palettes into that frame's copy.
		let matrix_palette_buffer = context.build_buffer(frame_buffer("Visibility Skinning Matrix Palette"));
		let dual_quaternion_palette_buffer = context.build_buffer(frame_buffer("Visibility Skinning Dual Quaternion Palette"));
		let descriptor_set =
			set_layouts::create_set(context, set_layouts::SKINNING, "Visibility Skinning Compute Set", |set| {
				[
					set.buffer("source_positions", geometry.skinning_rest_positions),
					set.buffer("source_normals", geometry.skinning_rest_normals),
					set.buffer("source_joints", geometry.skinning_joints),
					set.buffer("source_weights", geometry.skinning_weights),
					set.buffer("matrix_palette", matrix_palette_buffer),
					set.buffer("dual_quaternion_palette", dual_quaternion_palette_buffer),
					set.buffer("vertex_positions", geometry.vertex_positions),
					set.buffer("previous_vertex_deltas", geometry.previous_vertex_deltas),
					set.buffer("vertex_normals", geometry.vertex_normals),
				]
			});
		Self {
			pipeline: pipeline_manager.request_pipeline("byte_engine/rendering/visibility/skinning.pipeline"),
			descriptor_set,
			matrix_palette_buffer,
			dual_quaternion_palette_buffer,
		}
	}

	/// Uploads this frame's palettes. Empty palettes skip the sync.
	pub(crate) fn write_palettes(
		&self,
		frame: &mut ghi::implementation::Frame,
		matrices: &[AffineMatrix],
		dual_quaternions: &[DualQuaternion],
	) {
		if !matrices.is_empty() {
			let palette = frame.map(self.matrix_palette_buffer);
			for (destination, matrix) in palette.iter_mut().zip(matrices) {
				*destination = (*matrix).into();
			}
		}
		if !dual_quaternions.is_empty() {
			frame.map(self.dual_quaternion_palette_buffer)[..dual_quaternions.len()].copy_from_slice(dual_quaternions);
		}
	}

	/// Dispatches one workgroup grid per active skinned primitive.
	pub(crate) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		dispatches: &[SkinningDispatch],
		pipeline: ghi::PipelineHandle,
	) {
		use ghi::submission::command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommandBufferRecording as _,
			CommonCommandBufferMode as _,
		};

		if dispatches.is_empty() {
			return;
		}
		// Each skinned primitive writes a disjoint range of the deformed vertex buffers, so dispatches can overlap
		// instead of serializing behind per-primitive compute barriers.
		c.unordered(|c| {
			let c = c.bind_compute_pipeline(pipeline);
			c.bind_descriptor_sets(&[self.descriptor_set]);
			for dispatch in dispatches.iter().filter(|dispatch| dispatch.vertex_count != 0) {
				debug_assert!(
					(dispatch.palette_base + dispatch.palette_count) as usize <= MAX_SKINNING_MATRICES,
					"Skinning dispatch range exceeds its buffer. The most likely cause is corrupted primitive or skin metadata."
				);
				c.write_push_constant(0, *dispatch);
				c.dispatch(ghi::DispatchExtent::new(
					Extent::line(dispatch.vertex_count),
					Extent::line(WORKGROUP_SIZE),
				));
			}
		});
	}
}

const RIGID_TRANSFORM_EPSILON: f32 = 1.0e-4;

/// Returns a conservative object-space bounding sphere (`[x, y, z, radius]`) that encloses `bind_sphere` after
/// skinning with `binding` and `pose`, or `None` when the pose or binding cannot be bounded safely.
pub(crate) fn skinned_object_sphere(binding: &SkinBinding, pose: &[AffineMatrix], bind_sphere: [f32; 4]) -> Option<[f32; 4]> {
	if binding.entries.is_empty() || !bind_sphere.iter().all(|value| value.is_finite()) || bind_sphere[3] < 0.0 {
		return None;
	}
	let mut min = [f32::INFINITY; 3];
	let mut max = [f32::NEG_INFINITY; 3];
	for entry in &binding.entries {
		let matrix = match entry.joint {
			SkinJoint::Node(node) => *pose.get(node as usize)? * entry.adjusted_inverse_bind_matrix,
			SkinJoint::Identity => AffineMatrix::identity(),
		};
		if !matrix.is_finite() {
			return None;
		}
		let sphere = WorldSphere::new(&matrix.into(), bind_sphere);
		let (center, radius) = (sphere.center(), sphere.radius());
		for axis in 0..3 {
			min[axis] = min[axis].min(center[axis] - radius);
			max[axis] = max[axis].max(center[axis] + radius);
		}
	}
	let center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
	let half = [max[0] - center[0], max[1] - center[1], max[2] - center[2]];
	let radius = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
	Some([center[0], center[1], center[2], radius])
}

/// Appends a dual-quaternion palette when every matrix is a finite proper rigid transform; otherwise appends nothing.
pub(crate) fn append_dual_quaternion_palette(matrices: &[AffineMatrix], output: &mut Vec<DualQuaternion>) -> bool {
	if !matrices.iter().all(is_rigid_transform) {
		return false;
	}
	output.extend(matrices.iter().map(dual_quaternion_from_rigid_transform));
	true
}

/// Checks the orthonormal basis and positive determinant required by a dual quaternion.
fn is_rigid_transform(matrix: &AffineMatrix) -> bool {
	if !matrix.is_finite() {
		return false;
	}
	let [x, y, z, _] = matrix.columns().map(Vector::<ModelSpace>::from_array);
	let unit = |axis: Vector<ModelSpace>| (axis.length_squared() - 1.0).abs() <= RIGID_TRANSFORM_EPSILON;
	let orthogonal = |left: Vector<ModelSpace>, right: Vector<ModelSpace>| left.dot(right).abs() <= RIGID_TRANSFORM_EPSILON;
	unit(x)
		&& unit(y)
		&& unit(z)
		&& orthogonal(x, y)
		&& orthogonal(x, z)
		&& orthogonal(y, z)
		&& (x.dot(y.cross(z)) - 1.0).abs() <= RIGID_TRANSFORM_EPSILON
}

/// Converts one validated rigid matrix into the engine's xyzw dual-quaternion convention.
fn dual_quaternion_from_rigid_transform(matrix: &AffineMatrix) -> DualQuaternion {
	let [[m00, m10, m20], [m01, m11, m21], [m02, m12, m22], translation] = matrix.columns();
	// Extracts the rotation of the orthonormal rotation columns.
	let trace = m00 + m11 + m22;
	let quaternion = if trace > 0.0 {
		let scale = (trace + 1.0).sqrt() * 2.0;
		[(m21 - m12) / scale, (m02 - m20) / scale, (m10 - m01) / scale, scale * 0.25]
	} else if m00 > m11 && m00 > m22 {
		let scale = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
		[scale * 0.25, (m01 + m10) / scale, (m02 + m20) / scale, (m21 - m12) / scale]
	} else if m11 > m22 {
		let scale = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
		[(m01 + m10) / scale, scale * 0.25, (m12 + m21) / scale, (m02 - m20) / scale]
	} else {
		let scale = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
		[(m02 + m20) / scale, (m12 + m21) / scale, scale * 0.25, (m10 - m01) / scale]
	};
	let real = Orientation::try_from_array(quaternion).expect(
		"Rigid rotation columns always give a finite nonzero quaternion. The most likely cause is skipping is_rigid_transform.",
	);
	let dual = Quaternion::new(translation[0], translation[1], translation[2], 0.0) * real.into_maths() * 0.5;
	DualQuaternion {
		real: real.to_array(),
		dual: [dual.x, dual.y, dual.z, dual.w],
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::{Buffer, Place, Value};

	use super::*;
	use crate::rendering::shaders::shader_vm_test::{compile, link_program, run_at};

	/// The exact checked-in shader consumed by the runtime resource path.
	const SKINNING_BESL: &str = include_str!("../../../../../assets/rendering/visibility/skinning.besl");

	/// The skinning layer's descriptors, in the order of the fixture's buffers.
	const DESCRIPTORS: [&str; 9] = [
		"source_positions",
		"source_normals",
		"source_joints",
		"source_weights",
		"matrix_palette",
		"vertex_positions",
		"dual_quaternion_palette",
		"vertex_normals",
		"previous_vertex_deltas",
	];

	/// Binds every skinning descriptor and runs one lane at the origin.
	fn run_skinning(program: &besl::vm::ExecutableProgram, buffers: &mut [Buffer; 9], push_constant: &mut Buffer) {
		let mut descriptors = program.bindings();
		for (name, buffer) in DESCRIPTORS.into_iter().zip(buffers.iter_mut()) {
			descriptors.bind_buffer(name, buffer);
		}
		descriptors.bind_push_constant(push_constant);
		run_at(program, &mut descriptors, [0, 0]);
	}

	fn write_dispatch(push_constant: &mut Buffer, dispatch: SkinningDispatch) {
		for (field, value) in [
			("source_vertex_base", Value::U32(dispatch.source_vertex_base)),
			("destination_vertex_base", Value::U32(dispatch.destination_vertex_base)),
			("palette_base", Value::U32(dispatch.palette_base)),
			("palette_count", Value::U32(dispatch.palette_count)),
			("vertex_count", Value::U32(dispatch.vertex_count)),
			("palette_kind", Value::U32(dispatch.palette_kind)),
			("previous_valid", Value::U32(dispatch.previous_valid)),
			("bounds_min_x", Value::F32(dispatch.bounds_min_x)),
			("bounds_min_y", Value::F32(dispatch.bounds_min_y)),
			("bounds_min_z", Value::F32(dispatch.bounds_min_z)),
			("bounds_extent_x", Value::F32(dispatch.bounds_extent_x)),
			("bounds_extent_y", Value::F32(dispatch.bounds_extent_y)),
			("bounds_extent_z", Value::F32(dispatch.bounds_extent_z)),
		] {
			push_constant
				.write(field, value)
				.expect("Failed to write skinning push constant.");
		}
	}

	/// Positions in [`DESCRIPTORS`] of the resident streams skinning writes.
	const POSITIONS: usize = 5;
	const NORMALS: usize = 7;
	const PREVIOUS_DELTAS: usize = 8;

	fn read_delta(buffers: &[Buffer; 9], index: usize) -> [f32; 3] {
		match buffers[PREVIOUS_DELTAS].read(index).expect("Missing previous vertex delta.") {
			Value::Vec3F16(value) => value.map(half::f16::to_f32),
			other => panic!("Skinning wrote a non-vec3f16 delta: {other:?}"),
		}
	}

	fn read_position(buffers: &[Buffer; 9], index: usize) -> [f32; 3] {
		match buffers[POSITIONS].read(index).expect("Missing skinned position.") {
			Value::Vec3F(value) => value,
			_ => panic!("Skinning wrote a non-vector position."),
		}
	}

	fn read_normal(buffers: &[Buffer; 9], index: usize) -> [u16; 2] {
		match buffers[NORMALS].read(index).expect("Missing skinned normal.") {
			Value::Vec2U16(value) => value,
			_ => panic!("Skinning wrote a non-octahedral normal."),
		}
	}

	/// The resident encoding of `normal`, as the loader writes it.
	fn encoded(normal: [f32; 3]) -> [u16; 2] {
		super::super::super::geometry::encode_octahedral_unit_vector((normal[0], normal[1], normal[2]))
	}

	#[test]
	fn skinning_host_types_match_besl_buffer_layouts() {
		set_layouts::assert_strides(&[
			(set_layouts::SKINNING, "source_positions", std::mem::size_of::<[u32; 2]>()),
			(set_layouts::SKINNING, "source_normals", std::mem::size_of::<[u16; 2]>()),
			(set_layouts::SKINNING, "source_joints", std::mem::size_of::<[u16; 4]>()),
			(set_layouts::SKINNING, "source_weights", std::mem::size_of::<u32>()),
			(
				set_layouts::SKINNING,
				"matrix_palette",
				std::mem::size_of::<ghi::pod::Mat4x3f>(),
			),
			(
				set_layouts::SKINNING,
				"dual_quaternion_palette",
				std::mem::size_of::<DualQuaternion>(),
			),
			(set_layouts::SKINNING, "vertex_positions", std::mem::size_of::<[f32; 3]>()),
			(set_layouts::SKINNING, "vertex_normals", std::mem::size_of::<[u16; 2]>()),
			(
				set_layouts::SKINNING,
				"previous_vertex_deltas",
				std::mem::size_of::<ghi::pod::Vec3f16>(),
			),
		]);
		assert_eq!(std::mem::size_of::<SkinningDispatch>(), 52);
		let pipeline = include_str!("../../../../../assets/rendering/visibility/skinning.pipeline");
		assert!(
			pipeline.contains(&format!("\"size\":{}", std::mem::size_of::<SkinningDispatch>())),
			"skinning.pipeline push constant size must match SkinningDispatch"
		);
	}

	#[test]
	fn rigid_palette_conversion_preserves_rotation_and_translation() {
		let half_sqrt = std::f32::consts::FRAC_1_SQRT_2;
		let columns = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [2.0, 4.0, 6.0]];
		let matrix = AffineMatrix::from_columns(columns);
		let mut output = Vec::new();

		assert!(append_dual_quaternion_palette(&[matrix], &mut output));
		assert_eq!(output.len(), 1);
		for (actual, expected) in output[0].real.into_iter().zip([0.0, 0.0, half_sqrt, half_sqrt]) {
			math::assert_float_eq!(actual, expected);
		}
		let [dual_x, dual_y, dual_z, dual_w] = output[0].dual;
		let [real_x, real_y, real_z, real_w] = output[0].real;
		let recovered_translation =
			Quaternion::new(dual_x, dual_y, dual_z, dual_w) * 2.0 * Quaternion::new(-real_x, -real_y, -real_z, real_w);
		for (actual, expected) in [recovered_translation.x, recovered_translation.y, recovered_translation.z]
			.into_iter()
			.zip(columns[3])
		{
			math::assert_float_eq!(actual, expected);
		}
	}

	#[test]
	fn dual_quaternion_palette_rejects_every_non_rigid_affine_form_without_partial_output() {
		let identity = AffineMatrix::identity();
		let with = |column: usize, row: usize, value: f32| {
			let mut columns = identity.columns();
			columns[column][row] = value;
			AffineMatrix::from_columns(columns)
		};
		let scaled = with(0, 0, 2.0);
		let sheared = with(1, 0, 0.25);
		let reflected = with(0, 0, -1.0);
		let non_finite = with(3, 0, f32::NAN);

		for matrix in [scaled, sheared, reflected, non_finite] {
			let mut output = vec![DualQuaternion::default()];
			assert!(!append_dual_quaternion_palette(&[identity, matrix], &mut output));
			assert_eq!(output, vec![DualQuaternion::default()]);
		}
	}

	/// Creates every skinning binding in [`DESCRIPTORS`] order: runtime-length bind-pose sources first, then fixed palettes
	/// and the resident streams at [`POSITIONS`] and [`NORMALS`].
	fn skinning_buffers(program: &besl::vm::ExecutableProgram) -> [Buffer; 9] {
		const VERTEX_COUNT: usize = 4;
		std::array::from_fn(|index| {
			if index < 4 || index == POSITIONS || index == NORMALS || index == PREVIOUS_DELTAS {
				program.array_buffer(DESCRIPTORS[index], VERTEX_COUNT)
			} else {
				program.buffer(DESCRIPTORS[index])
			}
		})
	}

	/// Executes the production skinning semantics with two weighted joints and checks the deformed vertex.
	#[test]
	fn skinning_besl_vm_blends_joint_matrices_and_writes_resident_position_and_normal() {
		let builtins = besl::Builtins::new();
		let program = compile(&link_program(&builtins, SKINNING_BESL, "visibility skinning shader"));
		let mut buffers = skinning_buffers(&program);
		let mut push_constant = program.push_constant_buffer();
		let [positions, normals, joints, weights, palette, ..] = &mut buffers;
		let bounds_min = [0.0, 0.0, 0.0];
		let bounds_extent = [2.0, 2.0, 2.0];
		positions
			.write(
				1,
				Value::Vec2U(super::super::prepare::encode_position_21_21_22(
					[1.0, 1.0, 1.0],
					bounds_min,
					bounds_extent,
				)),
			)
			.expect("source position");
		normals
			.write(1, Value::Vec2U16(encoded([0.0, 0.0, 1.0])))
			.expect("source normal");
		joints.write(1, Value::Vec4U16([0, 1, 0, 0])).expect("source joints");
		weights
			.write(
				1,
				Value::U32(super::super::prepare::encode_skinning_weights([0.5, 0.5, 0.0, 0.0])),
			)
			.expect("source weights");
		write_translation_matrix(palette, 1, [2.0, 0.0, 0.0]);
		write_translation_matrix(palette, 2, [0.0, 4.0, 0.0]);
		// Pre-fill the destination slot with stale data; first frame (`previous_valid = 0`) must still write zero delta.
		buffers[POSITIONS]
			.write(2, Value::Vec3F([99.0, -42.0, 17.0]))
			.expect("stale destination position");
		write_dispatch(
			&mut push_constant,
			SkinningDispatch {
				source_vertex_base: 1,
				destination_vertex_base: 2,
				palette_base: 1,
				palette_count: 2,
				vertex_count: 1,
				palette_kind: SkinningPaletteKind::Matrix as u32,
				previous_valid: 0,
				bounds_min_x: bounds_min[0],
				bounds_min_y: bounds_min[1],
				bounds_min_z: bounds_min[2],
				bounds_extent_x: bounds_extent[0],
				bounds_extent_y: bounds_extent[1],
				bounds_extent_z: bounds_extent[2],
			},
		);

		run_skinning(&program, &mut buffers, &mut push_constant);

		for (actual, expected) in read_position(&buffers, 2).into_iter().zip([2.0, 3.0, 1.0]) {
			assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
		}
		assert_eq!(read_normal(&buffers, 2), encoded([0.0, 0.0, 1.0]));
		assert_eq!(read_delta(&buffers, 2), [0.0, 0.0, 0.0]);

		// The next pose writes `previous - current` as a `vec3f16` delta, which the velocity stage adds back.
		write_translation_matrix(&mut buffers[4], 2, [0.0, 6.0, 0.0]);
		push_constant
			.write("previous_valid", Value::U32(1))
			.expect("skinning previous_valid");
		run_skinning(&program, &mut buffers, &mut push_constant);
		for (actual, expected) in read_position(&buffers, 2).into_iter().zip([2.0, 4.0, 1.0]) {
			assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
		}
		assert_eq!(read_delta(&buffers, 2), [0.0, -1.0, 0.0]);

		// A still pose on the following frame writes an exact zero delta.
		run_skinning(&program, &mut buffers, &mut push_constant);
		assert_eq!(read_delta(&buffers, 2), [0.0, 0.0, 0.0]);

		// An extreme jump beyond f16 range clamps to finite ±65504 instead of writing infinities.
		buffers[POSITIONS]
			.write(2, Value::Vec3F([1.0e6, -1.0e6, 0.0]))
			.expect("extreme previous position");
		run_skinning(&program, &mut buffers, &mut push_constant);
		let clamped = read_delta(&buffers, 2);
		assert!(clamped.into_iter().all(f32::is_finite), "delta overflowed: {clamped:?}");
		assert_eq!(clamped[0], 65504.0);
		assert_eq!(clamped[1], -65504.0);

		// A malformed legacy joint must produce legal bind-pose output without indexing beyond the palette.
		buffers[2]
			.write(1, Value::Vec4U16([2, 0, 0, 0]))
			.expect("out-of-range source joint");
		push_constant
			.write("destination_vertex_base", Value::U32(3))
			.expect("skinning destination");
		run_skinning(&program, &mut buffers, &mut push_constant);

		for (actual, expected) in read_position(&buffers, 3).into_iter().zip([1.0, 1.0, 1.0]) {
			assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
		}
	}

	/// Demonstrates that rigid dual-quaternion blending preserves radius across an opposing joint twist.
	#[test]
	fn skinning_besl_vm_dual_quaternions_preserve_twist_volume_and_handle_antipodality() {
		let builtins = besl::Builtins::new();
		let program = compile(&link_program(&builtins, SKINNING_BESL, "visibility skinning shader"));
		let mut buffers = skinning_buffers(&program);
		let mut push_constant = program.push_constant_buffer();
		let [positions, normals, joints, weights, _, _, dual_quaternion_palette, _, _] = &mut buffers;
		let bounds_min = [-1.0, 0.0, -1.0];
		let bounds_extent = [2.0, 2.0, 2.0];
		positions
			.write(
				0,
				Value::Vec2U(super::super::prepare::encode_position_21_21_22(
					[0.0, 1.0, 0.0],
					bounds_min,
					bounds_extent,
				)),
			)
			.expect("twist source position");
		normals
			.write(0, Value::Vec2U16(encoded([0.0, 1.0, 0.0])))
			.expect("twist source normal");
		joints
			.write(0, Value::Vec4U16([0, 1, u16::MAX, u16::MAX]))
			.expect("twist joints");
		weights
			.write(
				0,
				Value::U32(super::super::prepare::encode_skinning_weights([2.0, 2.0, 0.0, 0.0])),
			)
			.expect("twist weights");
		let sine = 3.0_f32.sqrt() * 0.5;
		let cosine = 0.5;
		let positive = dual_quaternion_from_rigid_transform(&AffineMatrix::from_columns([
			[1.0, 0.0, 0.0],
			[0.0, cosine, sine],
			[0.0, -sine, cosine],
			[2.0, 0.0, 0.0],
		]));
		write_dual_quaternion(dual_quaternion_palette, 0, positive.real, positive.dual);
		// Negate the equivalent -60-degree transform to exercise per-vertex antipodality correction too.
		let negative = dual_quaternion_from_rigid_transform(&AffineMatrix::from_columns([
			[1.0, 0.0, 0.0],
			[0.0, cosine, -sine],
			[0.0, sine, cosine],
			[2.0, 0.0, 0.0],
		]));
		write_dual_quaternion(
			dual_quaternion_palette,
			1,
			negative.real.map(|component| -component),
			negative.dual.map(|component| -component),
		);
		write_dispatch(
			&mut push_constant,
			SkinningDispatch {
				source_vertex_base: 0,
				destination_vertex_base: 0,
				palette_base: 0,
				palette_count: 2,
				vertex_count: 1,
				palette_kind: SkinningPaletteKind::DualQuaternion as u32,
				previous_valid: 0,
				bounds_min_x: bounds_min[0],
				bounds_min_y: bounds_min[1],
				bounds_min_z: bounds_min[2],
				bounds_extent_x: bounds_extent[0],
				bounds_extent_y: bounds_extent[1],
				bounds_extent_z: bounds_extent[2],
			},
		);

		run_skinning(&program, &mut buffers, &mut push_constant);

		for (actual, expected) in read_position(&buffers, 0).into_iter().zip([2.0, 1.0, 0.0]) {
			assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
		}
		assert_eq!(read_normal(&buffers, 0), encoded([0.0, 1.0, 0.0]));
	}

	#[test]
	fn skinned_object_sphere_tracks_pose_translation_and_rejects_unbounded_inputs() {
		use resource_management::resources::geometry::skeleton::SkinPaletteEntry;

		let binding = SkinBinding {
			entries: vec![
				SkinPaletteEntry {
					joint: SkinJoint::Node(0),
					adjusted_inverse_bind_matrix: AffineMatrix::identity(),
				},
				SkinPaletteEntry {
					joint: SkinJoint::Node(1),
					adjusted_inverse_bind_matrix: AffineMatrix::identity(),
				},
			],
		};
		let translated = |t: [f32; 3]| AffineMatrix::from_columns([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], t]);
		// Both joints moved 50 meters along -Z, so the posed sphere moves with them rather than staying at the origin.
		let pose = [translated([0.0, 0.0, -50.0]), translated([2.0, 0.0, -50.0])];
		let [cx, cy, cz, radius] = skinned_object_sphere(&binding, &pose, [0.0, 1.0, 0.0, 1.0]).expect("bounded pose");
		math::assert_float_eq!(cx, 1.0);
		math::assert_float_eq!(cy, 1.0);
		math::assert_float_eq!(cz, -50.0);
		// Every joint-transformed bind sphere must lie inside the returned sphere.
		for joint_center in [[0.0_f32, 1.0, -50.0], [2.0, 1.0, -50.0]] {
			let distance =
				((joint_center[0] - cx).powi(2) + (joint_center[1] - cy).powi(2) + (joint_center[2] - cz).powi(2)).sqrt();
			assert!(distance + 1.0 <= radius + 1e-4, "radius {radius} missed {joint_center:?}");
		}

		// Empty bindings, out-of-range joints, and non-finite matrices return None so culling falls back conservatively.
		assert_eq!(
			skinned_object_sphere(&SkinBinding { entries: Vec::new() }, &pose, [0.0, 0.0, 0.0, 1.0]),
			None
		);
		assert_eq!(skinned_object_sphere(&binding, &[pose[0]], [0.0, 0.0, 0.0, 1.0]), None);
		let nan_pose = [translated([f32::NAN, 0.0, 0.0]), pose[1]];
		assert_eq!(skinned_object_sphere(&binding, &nan_pose, [0.0, 0.0, 0.0, 1.0]), None);
	}

	/// Writes one column-major translation matrix into the compact VM palette fixture.
	fn write_translation_matrix(palette: &mut Buffer, index: usize, translation: [f32; 3]) {
		let [x, y, z] = translation;
		palette
			.write(index, Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, x, y, z]))
			.expect("Failed to write skinning matrix.");
	}

	fn write_dual_quaternion(palette: &mut Buffer, index: usize, real: [f32; 4], dual: [f32; 4]) {
		palette
			.write(Place::from(index).member("real"), Value::Vec4F(real))
			.expect("Failed to write skinning dual-quaternion real part.");
		palette
			.write(Place::from(index).member("dual"), Value::Vec4F(dual))
			.expect("Failed to write skinning dual-quaternion dual part.");
	}
}
