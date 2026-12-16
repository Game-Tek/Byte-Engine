//! The motion contract every writer of `Velocity` shares: each pixel's motion since the previous frame, without jitter,
//! in pixels. Material evaluation and each mode's background writer call the functions of `layouts/velocity.besl`,
//! which these tests run in the BESL VM. See the `Velocity` target in the rendering reference.

use besl::vm::{ExecutableProgram, Value};
use math::{Degrees, Point, UnitVector};
use utils::Extent;

use super::super::render_pass::{MotionParameters, motion_parameters};
use super::{FIXTURE_TABLE_LENGTH, IDENTITY_AFFINE_MATRIX};
use crate::rendering::shaders::shader_vm_test::{compile, empty_image, link_program, rgba, run_at};
use crate::rendering::{Sink, View};

const EXTENT: u32 = 8;
/// The depth of the wall the fixture camera faces, in meters.
const WALL_Z: f32 = 2.0;

/// A stand-in for a writer of motion: the surface motion of one model-space point of an instance in red and green,
/// as material evaluation computes it from the transform the transform store kept in the previous frame, and the
/// background motion of the pixel in blue and alpha, as the background writers compute it.
const MOTION_TEST_SOURCE: &str = r#"
use ::byte_engine::rendering::visibility::layouts::velocity::*;

MotionFixture: struct {
	model: mat4x3f,
	stored_model: mat4x3f,
	jittered_view_projection: mat4f,
	model_point: vec3f,
}

MotionTest: layer {
	motion_parameters: descriptor<{ type: MotionParameters, binding: 0, access: read }>;
	fixture: descriptor<{ type: MotionFixture, binding: 1, access: read }>;
	motion_output: descriptor<{ type: StorageImage, binding: 2, access: write }>;
}

main: fn (input: StageInput, test: MotionTest) -> void {
	let extent: vec2f = vec2f(8.0, 8.0);
	let point: vec3f = test.fixture.model_point;
	let model_point: vec4f = vec4f(point.x, point.y, point.z, 1.0);
	// The previous frame's transform store turned the stored model by that frame's view.
	let stored: mat4f = clip_from_model(test.motion_parameters.previous_view_projection, test.fixture.stored_model);
	let clip_before: mat4f = previous_clip_from_model(
		test.motion_parameters.previous_transforms_valid,
		stored,
		test.motion_parameters.previous_view_projection,
		test.fixture.model
	);
	let world_point: vec3f = test.fixture.model * model_point;
	let surface: vec2f = surface_motion(
		test.fixture.jittered_view_projection * vec4f(world_point.x, world_point.y, world_point.z, 1.0),
		test.motion_parameters.jitter,
		clip_before * model_point,
		extent
	);
	let background: vec2f = background_motion(
		test.motion_parameters.background_to_previous_clip,
		test.motion_parameters.jitter,
		input.thread_id,
		extent
	);
	write(test.motion_output, input.thread_id, vec4f(surface.x, surface.y, background.x, background.y));
}
"#;

/// The fixture camera at the origin, looking along +Z.
fn camera() -> View {
	View::new_perspective(Degrees::new(60.0), 1.0, 0.1, 100.0, Point::origin(), UnitVector::z_axis())
}

/// The fixture camera moved 0.1 m right of [`camera`].
fn camera_moved_right() -> View {
	View::new_perspective(
		Degrees::new(60.0),
		1.0,
		0.1,
		100.0,
		Point::new(0.1, 0.0, 0.0),
		UnitVector::z_axis(),
	)
}

/// Where `view` shows the world point `point` on the fixture image, in pixels, x right and y down.
fn pixel_of(view: View, point: [f32; 3]) -> [f32; 2] {
	let clip = view.view_projection() * maths_rs::Vec4f::new(point[0], point[1], point[2], 1.0);
	let (x, y) = (clip.x / clip.w, clip.y / clip.w);
	[(x * 0.5 + 0.5) * EXTENT as f32, (0.5 - y * 0.5) * EXTENT as f32]
}

/// Flattens a shader `mat4f` into the column-major floats the VM writes.
fn matrix(value: ghi::pod::Mat4f) -> Value {
	let columns: [[f32; 4]; 4] = value.into();
	Value::Mat4F(bytemuck::cast(columns))
}

/// Returns the buffer bound as `motion_parameters` in `program`, holding `parameters`.
pub(super) fn motion_parameter_buffer(program: &ExecutableProgram, parameters: MotionParameters) -> besl::vm::Buffer {
	let mut buffer = program.buffer("motion_parameters");
	for (member, value) in [
		("current_view_projection", matrix(parameters.current_view_projection)),
		("previous_view_projection", matrix(parameters.previous_view_projection)),
		("background_to_previous_clip", matrix(parameters.background_to_previous_clip)),
		("jitter", Value::Vec2F(parameters.jitter)),
		("instance_slots", Value::U32(parameters.instance_slots)),
		("previous_transforms_valid", Value::U32(parameters.previous_transforms_valid)),
		("writes_motion", Value::U32(parameters.writes_motion)),
	] {
		buffer.write(member, value).expect("motion parameters");
	}
	buffer
}

/// Returns an affine model matrix translated by `offset`.
fn translated(offset: [f32; 3]) -> [f32; 12] {
	let mut model = IDENTITY_AFFINE_MATRIX;
	model[9..12].copy_from_slice(&offset);
	model
}

fn sink(jitter: [f32; 2]) -> Sink {
	Sink::new(camera(), Extent::rectangle(EXTENT, EXTENT), 0).with_jitter(jitter)
}

/// The `Frame` struct names one fixture frame: the sink and the view its previous frame rendered from, the instance's
/// model this frame and the one the previous frame's transform store turned, and whether the store holds the previous
/// frame's transforms.
struct Frame {
	sink: Sink,
	previous: View,
	model_offset: [f32; 3],
	/// `None` leaves the stored model zero, as an instance's first frame has it.
	stored_offset: Option<[f32; 3]>,
	previous_transforms_valid: bool,
}

impl Frame {
	/// A frame of `sink` after one from `previous`, with an instance that stood still at the origin.
	fn still(sink: Sink, previous: View) -> Self {
		Self {
			sink,
			previous,
			model_offset: [0.0; 3],
			stored_offset: Some([0.0; 3]),
			previous_transforms_valid: true,
		}
	}

	/// Runs the stand-in at `pixel` for the model-space point `point` and returns its surface motion and its
	/// background motion.
	fn run(&self, point: [f32; 3], pixel: [u32; 2]) -> ([f32; 2], [f32; 2]) {
		let builtins = besl::Builtins::new();
		let program = compile(&link_program(&builtins, MOTION_TEST_SOURCE, "the motion test shader"));
		let parameters = motion_parameters(
			&self.sink,
			self.previous,
			FIXTURE_TABLE_LENGTH as u32,
			self.previous_transforms_valid,
			true,
		);
		let mut parameter_buffer = motion_parameter_buffer(&program, parameters);
		let mut fixture = program.buffer("fixture");
		fixture
			.write("model", Value::Mat4x3F(translated(self.model_offset)))
			.expect("model");
		fixture
			.write(
				"stored_model",
				Value::Mat4x3F(self.stored_offset.map_or([0.0; 12], translated)),
			)
			.expect("stored model");
		fixture
			.write(
				"jittered_view_projection",
				matrix(self.sink.jittered_view().view_projection().into()),
			)
			.expect("jittered view projection");
		fixture.write("model_point", Value::Vec3F(point)).expect("model point");
		let mut output = empty_image(EXTENT, EXTENT);

		let mut descriptors = program.bindings();
		descriptors.bind_buffer("motion_parameters", &mut parameter_buffer);
		descriptors.bind_buffer("fixture", &mut fixture);
		descriptors.bind_image("motion_output", &mut output);
		run_at(&program, &mut descriptors, pixel);
		let [surface_x, surface_y, background_x, background_y] = rgba(&output, pixel);
		([surface_x, surface_y], [background_x, background_y])
	}
}

/// Asserts `motion` is `expected` within a thousandth of a pixel.
fn assert_motion(motion: [f32; 2], expected: [f32; 2]) {
	assert!(
		(motion[0] - expected[0]).abs() < 1e-3 && (motion[1] - expected[1]).abs() < 1e-3,
		"expected {expected:?}, found {motion:?}"
	);
}

/// A still camera and a still wall give no motion, whatever the jitter, at the surface and on the background.
#[test]
fn a_still_scene_has_no_velocity_under_any_jitter() {
	for jitter in [[0.25, -0.125], [-0.375, 0.4]] {
		let (surface, background) = Frame::still(sink(jitter), camera()).run([0.3, -0.2, WALL_Z], [3, 5]);
		assert_motion(surface, [0.0, 0.0]);
		assert_motion(background, [0.0, 0.0]);
	}
}

/// A wall that moved 0.1 m right since the previous frame moves its points by where the camera shows that step.
#[test]
fn a_moving_wall_moves_its_pixels_by_its_projected_step() {
	let frame = Frame {
		model_offset: [0.1, 0.0, 0.0],
		..Frame::still(sink([0.2, 0.3]), camera())
	};
	let (surface, _) = frame.run([0.0, 0.0, WALL_Z], [4, 4]);
	let step = pixel_of(camera(), [0.1, 0.0, WALL_Z])[0] - pixel_of(camera(), [0.0, 0.0, WALL_Z])[0];
	assert!(step > 0.1, "{step}");
	assert_motion(surface, [step, 0.0]);
}

/// An instance's first frame, which has no previous model yet, stands where it stands now. After a frame that wrote no
/// motion, the stored transforms are an older frame's, so a moved wall counts as still.
#[test]
fn an_instance_without_a_previous_model_has_no_velocity() {
	let moved = Frame {
		model_offset: [0.1, 0.0, 0.0],
		..Frame::still(sink([0.2, 0.3]), camera())
	};
	let first_frame = Frame {
		stored_offset: None,
		..moved
	};
	let after_no_motion = Frame {
		previous_transforms_valid: false,
		..Frame {
			model_offset: [0.1, 0.0, 0.0],
			..Frame::still(sink([0.0, 0.0]), camera())
		}
	};
	for frame in [first_frame, after_no_motion] {
		assert_motion(frame.run([0.0, 0.0, WALL_Z], [4, 4]).0, [0.0, 0.0]);
	}
}

/// A camera that stepped 0.1 m left moves a still wall's points right by the projected step at their depth, and the
/// background, which shows directions, not at all.
#[test]
fn a_moving_camera_moves_still_pixels_by_their_depth() {
	for depth in [WALL_Z, WALL_Z * 3.0] {
		let (surface, background) = Frame::still(sink([0.0, 0.0]), camera_moved_right()).run([0.0, 0.0, depth], [4, 4]);
		let step = pixel_of(camera(), [0.1, 0.0, depth])[0] - pixel_of(camera(), [0.0, 0.0, depth])[0];
		assert_motion(surface, [step, 0.0]);
		assert_motion(background, [0.0, 0.0]);
	}
}

/// A camera that turned moves the background by where the previous camera showed each pixel's direction.
#[test]
fn a_turning_camera_moves_the_background() {
	let turned = View::new_perspective(
		Degrees::new(60.0),
		1.0,
		0.1,
		100.0,
		Point::origin(),
		math::Vector::new(0.1, 0.0, 1.0).normalized().unwrap(),
	);
	let pixel = [4, 4];
	let (_, background) = Frame::still(sink([0.0, 0.0]), turned).run([0.0, 0.0, WALL_Z], pixel);
	// The direction through the pixel's center, far along it, as the previous camera showed it.
	let center = [pixel[0] as f32 + 0.5, pixel[1] as f32 + 0.5];
	let ndc = [center[0] / EXTENT as f32 * 2.0 - 1.0, 1.0 - center[1] / EXTENT as f32 * 2.0];
	let far = math::inverse(camera().view_projection()) * maths_rs::Vec4f::new(ndc[0], ndc[1], 1.0e-6, 1.0);
	let direction = [far.x / far.w, far.y / far.w, far.z / far.w];
	let shown_before = pixel_of(turned, direction);
	assert_motion(background, [center[0] - shown_before[0], center[1] - shown_before[1]]);
	assert!(background[0].abs() > 0.1, "{background:?}");
}

/// Deformed vertex `vec3f16` deltas (`previous - current`) reconstruct the previous model point and match exact
/// projected motion, while zero deltas produce zero motion.
#[test]
fn deformed_vertex_deltas_reconstruct_surface_motion() {
	let source = r#"
use ::byte_engine::rendering::visibility::layouts::scene_records::*;
use ::byte_engine::rendering::visibility::layouts::velocity::*;

DeltaFixture: struct {
	view_projection: mat4f,
	position0: vec3f,
	position1: vec3f,
	position2: vec3f,
	barycentric: vec2f,
	delta0: vec3f16,
	delta1: vec3f16,
	delta2: vec3f16,
}

DeltaTest: layer {
	fixture: descriptor<{ type: DeltaFixture, binding: 0, access: read }>;
	motion_output: descriptor<{ type: StorageImage, binding: 1, access: write }>;
}

main: fn (input: StageInput, test: DeltaTest) -> void {
	let extent: vec2f = vec2f(8.0, 8.0);
	let b: vec2f = test.fixture.barycentric;
	let model_point: vec3f = test.fixture.position0
		+ b.x * (test.fixture.position1 - test.fixture.position0)
		+ b.y * (test.fixture.position2 - test.fixture.position0);
	let d0: vec3f = vec3f(test.fixture.delta0);
	let d1: vec3f = vec3f(test.fixture.delta1);
	let d2: vec3f = vec3f(test.fixture.delta2);
	let previous_model_point: vec3f = model_point + d0 + b.x * (d1 - d0) + b.y * (d2 - d0);
	let motion: vec2f = surface_motion(
		test.fixture.view_projection * vec4f(model_point.x, model_point.y, model_point.z, 1.0),
		vec2f(0.0, 0.0),
		test.fixture.view_projection * vec4f(previous_model_point.x, previous_model_point.y, previous_model_point.z, 1.0),
		extent
	);
	write(test.motion_output, input.thread_id, vec4f(motion.x, motion.y, 0.0, 0.0));
}
"#;
	let builtins = besl::Builtins::new();
	let program = compile(&link_program(&builtins, source, "deformed delta motion test"));
	let run = |deltas: [[f32; 3]; 3]| {
		let mut fixture = program.buffer("fixture");
		fixture
			.write("view_projection", matrix(camera().view_projection().into()))
			.unwrap();
		fixture.write("position0", Value::Vec3F([0.0, 0.0, WALL_Z])).unwrap();
		fixture.write("position1", Value::Vec3F([0.4, 0.0, WALL_Z])).unwrap();
		fixture.write("position2", Value::Vec3F([0.0, 0.4, WALL_Z])).unwrap();
		fixture.write("barycentric", Value::Vec2F([0.25, 0.5])).unwrap();
		for (name, delta) in [("delta0", deltas[0]), ("delta1", deltas[1]), ("delta2", deltas[2])] {
			fixture.write(name, Value::Vec3F16(delta.map(half::f16::from_f32))).unwrap();
		}
		let mut output = empty_image(EXTENT, EXTENT);
		let mut descriptors = program.bindings();
		descriptors.bind_buffer("fixture", &mut fixture);
		descriptors.bind_image("motion_output", &mut output);
		run_at(&program, &mut descriptors, [0, 0]);
		let [mx, my, _, _] = rgba(&output, [0, 0]);
		[mx, my]
	};

	assert_motion(run([[0.0; 3]; 3]), [0.0, 0.0]);

	// Current interpolated point is (0.1, 0.2, WALL_Z); previous vertices were shifted by (-0.05, +0.02, 0).
	let current = [0.1_f32, 0.2, WALL_Z];
	let delta = [-0.05_f32, 0.02, 0.0];
	let previous = [current[0] + delta[0], current[1] + delta[1], current[2] + delta[2]];
	let p_curr = pixel_of(camera(), current);
	let p_prev = pixel_of(camera(), previous);
	assert_motion(run([delta; 3]), [p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]]);
}
