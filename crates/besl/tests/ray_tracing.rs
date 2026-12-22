//! Ray tracing in BESL: language rules, ray queries, and ray tracing pipelines.

use besl::lexer::LexError;
use besl::vm::{
	AccelerationStructure, BottomLevelStructure, Buffer, ExecutableProgram, Instance, Place, RayTracingPipeline,
	ResourceSlot, Value, VmError,
};
use besl::{Builtins, CompilationError, Program, compile_to_besl};

const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
const SCENE: ResourceSlot = ResourceSlot::new(0);
const RESULTS: ResourceSlot = ResourceSlot::new(1);
const TRIANGLE_ASIDE: [[f32; 3]; 3] = [[5.0, 5.0, 1.0], [6.0, 5.0, 1.0], [5.0, 6.0, 1.0]];

const SURFACE_HIT: &str = "SurfaceHit: struct { albedo: vec3f, distance: f32 }";

const RAY_GENERATION: &str = r#"
	SurfaceHit: struct { albedo: vec3f, distance: f32 }
	scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
	surfaces: descriptor<{ type: SurfaceHit[], binding: 1, access: write }>;

	main: fn (input: StageInput) -> void {
		let origin: vec3f = vec3f(f32(input.launch_index.x) * 10.0, 0.0, 0.0);
		let hit: Hit = intersect(scene, 255, origin, vec3f(0.0, 0.0, 1.0), 0.0, 100.0);
		surfaces[input.launch_index.x] = invoke(hit, SurfaceHit(vec3f(0.25, 0.5, 0.75), -1.0));
	}
"#;

fn compile(source: &str) -> ExecutableProgram {
	let builtins = Builtins::new();
	let program = compile_to_besl(source, Program::new(&builtins)).expect("Expected shader to lex");
	ExecutableProgram::compile(&program).expect("Expected shader to compile")
}

fn surface_shader(body: &str) -> ExecutableProgram {
	compile(&format!("{SURFACE_HIT}\n{body}"))
}

fn closest_hit(albedo: &str) -> ExecutableProgram {
	surface_shader(&format!(
		r#"
		main: fn (input: StageInput, payload: SurfaceHit) -> SurfaceHit {{
			let surface: SurfaceHit = payload;
			surface.albedo = {albedo};
			surface.distance = input.hit_distance;
			return surface;
		}}
		"#
	))
}

fn pipeline(hit_groups: Vec<ExecutableProgram>) -> Result<RayTracingPipeline, VmError> {
	RayTracingPipeline::new(compile(RAY_GENERATION), hit_groups)
}

/// Triangle in plane `z` hit by a +z ray from `(x, 0, 0)` at barycentrics `(0.25, 0.25)`.
fn triangle_ahead_of(x: f32, z: f32) -> [[f32; 3]; 3] {
	[[x - 1.0, -1.0, z], [x + 3.0, -1.0, z], [x - 1.0, 3.0, z]]
}

fn instance(transform: [[f32; 4]; 3], custom_index: u32, hit_group_offset: u32, bottom_level: usize) -> Instance {
	Instance {
		transform,
		custom_index,
		mask: 0xFF,
		hit_group_offset,
		bottom_level,
	}
}

fn single(geometries: Vec<Vec<[[f32; 3]; 3]>>) -> AccelerationStructure {
	AccelerationStructure::new(vec![BottomLevelStructure::new(geometries)], vec![instance(IDENTITY, 0, 0, 0)])
}

fn empty_scene() -> AccelerationStructure {
	AccelerationStructure::new(Vec::new(), Vec::new())
}

fn run(executable: &ExecutableProgram, scene: &AccelerationStructure, results: &mut Buffer) -> Result<(), VmError> {
	let mut descriptors = executable.bindings();
	descriptors.bind_acceleration_structure(SCENE, scene);
	descriptors.bind_buffer(RESULTS, results);
	executable.run_main(&mut descriptors)
}

fn trace(
	pipeline: &RayTracingPipeline,
	scene: &AccelerationStructure,
	records: &[u32],
	width: u32,
	surfaces: &mut Buffer,
) -> Result<(), VmError> {
	let mut descriptors = pipeline.bindings();
	descriptors.bind_acceleration_structure("scene", scene);
	descriptors.bind_buffer("surfaces", surfaces);
	pipeline.trace_rays(&mut descriptors, records, [width, 1, 1])
}

fn assert_rule_violation(source: &str, expected_prefix: &str) {
	let builtins = Builtins::new();
	let message = match compile_to_besl(source, Program::new(&builtins)) {
		Err(CompilationError::Lex(LexError::Invalid { message })) => message,
		Err(error) => panic!("Expected a broken language rule, found {error:?}"),
		Ok(_) => panic!("Expected the shader to break a language rule"),
	};
	assert!(message.starts_with(expected_prefix), "{message}");
}

// --- Ray queries ---

#[test]
fn intersect_reports_nearest_triangle_and_record() {
	let executable = compile(
		r#"
		scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
		hits: descriptor<{ type: Hit[], binding: 1, access: write }>;
		main: fn () -> void {
			hits[0] = intersect(scene, 255, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 0.0, 100.0);
		}
		"#,
	);
	// Nearest hit: geometry 1, primitive 1 of instance 1, translated from z = 6 to z = 4.
	let lowered = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -2.0]];
	let scene = AccelerationStructure::new(
		vec![
			BottomLevelStructure::new(vec![vec![triangle_ahead_of(0.0, 8.0)]]),
			BottomLevelStructure::new(vec![
				vec![triangle_ahead_of(0.0, 7.0)],
				vec![TRIANGLE_ASIDE, triangle_ahead_of(0.0, 6.0)],
			]),
		],
		vec![instance(IDENTITY, 7, 0, 0), instance(lowered, 9, 4, 1)],
	);
	let mut hits = executable.array_buffer(RESULTS, 1);
	run(&executable, &scene, &mut hits).expect("Expected query to run");

	let member = |name| hits.read(Place::from(0).member(name)).expect("Expected hit member");
	assert_eq!(member("record"), Value::U32(5));
	assert_eq!(member("distance"), Value::F32(4.0));
	assert_eq!(member("custom_index"), Value::U32(9));
	assert_eq!(member("geometry_index"), Value::U32(1));
	assert_eq!(member("primitive_index"), Value::U32(1));
	assert_eq!(member("barycentrics"), Value::Vec2F([0.25, 0.25]));
	assert_eq!(member("origin"), Value::Vec3F([0.0, 0.0, 0.0]));
	assert_eq!(member("direction"), Value::Vec3F([0.0, 0.0, 1.0]));
}

#[test]
fn ray_queries_filter_instances_by_low_8_mask_bits() {
	let executable = compile(
		r#"
		scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
		distances: descriptor<{ type: f32[], binding: 1, access: write }>;
		main: fn () -> void {
			let origin: vec3f = vec3f(0.0, 0.0, 0.0);
			let direction: vec3f = vec3f(0.0, 0.0, 1.0);
			let far: Hit = intersect(scene, 2, origin, direction, 0.0, 100.0);
			let beyond_low_bits: Hit = intersect(scene, 256, origin, direction, 0.0, 100.0);
			let any: Hit = intersect(scene, 255, origin, direction, 0.0, 100.0);
			distances[0] = far.distance;
			distances[1] = beyond_low_bits.distance;
			distances[2] = any.distance;
		}
		"#,
	);
	let scene = AccelerationStructure::new(
		vec![
			BottomLevelStructure::new(vec![vec![triangle_ahead_of(0.0, 3.0)]]),
			BottomLevelStructure::new(vec![vec![triangle_ahead_of(0.0, 5.0)]]),
		],
		vec![
			Instance { mask: 0b01, ..instance(IDENTITY, 0, 0, 0) },
			Instance { mask: 0b10, ..instance(IDENTITY, 0, 0, 1) },
		],
	);
	let mut distances = executable.array_buffer(RESULTS, 3);
	run(&executable, &scene, &mut distances).expect("Expected queries to run");

	assert_eq!(distances.read(0), Ok(Value::F32(5.0)));
	assert_eq!(distances.read(1), Ok(Value::F32(-1.0)));
	assert_eq!(distances.read(2), Ok(Value::F32(3.0)));
}

#[test]
fn trace_occlusion_includes_interval_endpoints() {
	let executable = compile(
		r#"
		scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
		occluded: descriptor<{ type: u32[], binding: 1, access: write }>;
		main: fn () -> void {
			let origin: vec3f = vec3f(0.0, 0.0, 0.0);
			let direction: vec3f = vec3f(0.0, 0.0, 1.0);
			when trace_occlusion(scene, 255, origin, direction, 0.0, 4.5) { true => { occluded[0] = 1; } false => {} }
			when trace_occlusion(scene, 255, origin, direction, 0.0, 5.0) { true => { occluded[1] = 1; } false => {} }
			when trace_occlusion(scene, 255, origin, direction, 5.0, 100.0) { true => { occluded[2] = 1; } false => {} }
			when trace_occlusion(scene, 255, origin, direction, 5.5, 100.0) { true => { occluded[3] = 1; } false => {} }
		}
		"#,
	);
	let scene = single(vec![vec![triangle_ahead_of(0.0, 5.0)]]);
	let mut occluded = executable.array_buffer(RESULTS, 4);
	run(&executable, &scene, &mut occluded).expect("Expected queries to run");

	let results: Vec<_> = (0..4).map(|i| occluded.read(i).expect("Expected result")).collect();
	assert_eq!(results, [Value::U32(0), Value::U32(1), Value::U32(1), Value::U32(0)]);
}

#[test]
fn ray_queries_reject_inverted_interval() {
	let executable = compile(
		r#"
		scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
		occluded: descriptor<{ type: u32[], binding: 1, access: write }>;
		main: fn () -> void {
			when trace_occlusion(scene, 255, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 2.0, 1.0) {
				true => { occluded[0] = 1; }
				false => {}
			}
		}
		"#,
	);
	let mut occluded = executable.array_buffer(RESULTS, 1);

	assert_eq!(
		run(&executable, &empty_scene(), &mut occluded),
		Err(VmError::InvalidRayInterval {
			t_min: "2.0".to_string(),
			t_max: "1.0".to_string(),
		})
	);
}

// --- Ray tracing pipelines & dispatch ---

#[test]
fn invoke_dispatches_closest_hit_and_preserves_miss_payload() {
	let ray_generation = compile(RAY_GENERATION);
	let mut surfaces = ray_generation.array_buffer(RESULTS, 3);
	let rt_pipeline = RayTracingPipeline::new(
		ray_generation,
		vec![closest_hit("vec3f(1.0, 0.0, 0.0)"), closest_hit("vec3f(0.0, 1.0, 0.0)")],
	)
	.expect("Expected valid pipeline");
	let scene = single(vec![vec![triangle_ahead_of(0.0, 5.0)], vec![triangle_ahead_of(10.0, 3.0)]]);

	trace(&rt_pipeline, &scene, &[1, 0], 3, &mut surfaces).expect("Expected trace to run");

	assert_eq!(surfaces.read(Place::from(0).member("albedo")), Ok(Value::Vec3F([0.0, 1.0, 0.0])));
	assert_eq!(surfaces.read(Place::from(0).member("distance")), Ok(Value::F32(5.0)));
	assert_eq!(surfaces.read(Place::from(1).member("albedo")), Ok(Value::Vec3F([1.0, 0.0, 0.0])));
	assert_eq!(surfaces.read(Place::from(1).member("distance")), Ok(Value::F32(3.0)));
	assert_eq!(surfaces.read(Place::from(2).member("albedo")), Ok(Value::Vec3F([0.25, 0.5, 0.75])));
	assert_eq!(surfaces.read(Place::from(2).member("distance")), Ok(Value::F32(-1.0)));
}

#[test]
fn pipeline_rejects_mismatched_payload_layout() {
	let reordered = compile(
		r#"
		SurfaceHit: struct { distance: f32, albedo: vec3f }
		main: fn (payload: SurfaceHit) -> SurfaceHit { return payload; }
		"#,
	);
	assert!(matches!(
		pipeline(vec![closest_hit("vec3f(1.0, 0.0, 0.0)"), reordered]),
		Err(VmError::PayloadMismatch { hit_group: 1, .. })
	));
}

#[test]
fn invoke_outside_ray_generation_is_rejected() {
	let compute = surface_shader(
		r#"
		scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
		surfaces: descriptor<{ type: SurfaceHit[], binding: 1, access: write }>;
		main: fn () -> void {
			let hit: Hit = Hit(0, 1.0, 0, 0, 0, vec2f(0.0, 0.0), vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0));
			surfaces[0] = invoke(hit, SurfaceHit(vec3f(0.0, 0.0, 0.0), -1.0));
		}
		"#,
	);
	let mut surfaces = compute.array_buffer(RESULTS, 1);

	assert_eq!(
		run(&compute, &empty_scene(), &mut surfaces),
		Err(VmError::InvokeOutsideRayGeneration)
	);
}

#[test]
fn closest_hit_tracing_rays_is_rejected() {
	let invoking = surface_shader(
		r#"
		main: fn (input: StageInput, payload: SurfaceHit) -> SurfaceHit {
			let hit: Hit = Hit(0, 1.0, 0, 0, 0, vec2f(0.0, 0.0), input.ray_origin, input.ray_direction);
			return invoke(hit, payload);
		}
		"#,
	);
	let querying = surface_shader(
		r#"
		scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
		main: fn (input: StageInput, payload: SurfaceHit) -> SurfaceHit {
			let surface: SurfaceHit = payload;
			when trace_occlusion(scene, 255, input.ray_origin, input.ray_direction, 0.0, 1.0) {
				true => { surface.distance = 0.0; }
				false => {}
			}
			return surface;
		}
		"#,
	);

	for (hit_group, tracing) in [invoking, querying].into_iter().enumerate() {
		let mut hit_groups = vec![closest_hit("vec3f(1.0, 0.0, 0.0)")];
		hit_groups.insert(hit_group, tracing);
		assert!(matches!(
			pipeline(hit_groups),
			Err(VmError::RayTracingInClosestHit { hit_group: rejected }) if rejected == hit_group
		));
	}
}

#[test]
fn pipeline_rejects_bailing_closest_hit_main() {
	let bailing = surface_shader("main: fn (payload: SurfaceHit) -> SurfaceHit | () { return (); }");
	assert!(matches!(
		pipeline(vec![bailing]),
		Err(VmError::BailingRayTracingMain { hit_group: Some(0) })
	));
}

#[test]
fn ray_tracing_inputs_require_ray_tracing_stage() {
	let ray_generation = compile(RAY_GENERATION);
	let mut surfaces = ray_generation.array_buffer(RESULTS, 1);

	assert_eq!(
		run(&ray_generation, &empty_scene(), &mut surfaces),
		Err(VmError::RayTracingInputUnavailable { name: "launch_index" })
	);
}

#[test]
fn pipeline_rejects_conflicting_descriptor_slots() {
	let relocating = surface_shader(
		r#"
		surfaces: descriptor<{ type: SurfaceHit[], binding: 0, access: read }>;
		main: fn (input: StageInput, payload: SurfaceHit) -> SurfaceHit {
			let surface: SurfaceHit = payload;
			surface.distance = input.hit_distance + surfaces[0].distance;
			return surface;
		}
		"#,
	);
	assert_eq!(
		pipeline(vec![relocating]).err(),
		Some(VmError::ConflictingDescriptorSlots {
			name: "surfaces".to_string(),
		})
	);
}

// --- Language rules ---

#[test]
fn payloads_must_be_structs_of_scalars_and_vectors() {
	assert_rule_violation(
		r#"
		Flagged: struct { albedo: vec3f, visible: bool }
		main: fn (payload: Flagged) -> Flagged { return payload; }
		"#,
		"Payload `Flagged` can't carry member `visible` of type `bool`.",
	);
	assert_rule_violation(
		"main: fn (payload: vec4f) -> vec4f { return payload; }",
		"`vec4f` can't be a ray tracing payload.",
	);
}

#[test]
fn invoke_calls_in_one_shader_share_one_payload_type() {
	assert_rule_violation(
		r#"
		Color: struct { albedo: vec3f }
		Depth: struct { distance: f32 }
		scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
		main: fn () -> void {
			let hit: Hit = intersect(scene, 255, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 0.0, 100.0);
			let color: Color = invoke(hit, Color(vec3f(0.0, 0.0, 0.0)));
			let depth: Depth = invoke(hit, Depth(0.0));
		}
		"#,
		"`invoke` passes payload `Depth`, but an earlier `invoke` in this shader passes `Color`.",
	);
}

#[test]
fn acceleration_structure_descriptors_are_read_only_and_single() {
	assert_rule_violation(
		r#"
		scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read_write }>;
		main: fn () -> void {}
		"#,
		"Acceleration structure descriptor `scene` declares write access.",
	);
	assert_rule_violation(
		r#"
		scenes: descriptor<{ type: AccelerationStructure, binding: 0, access: read, count: 2 }>;
		main: fn () -> void {}
		"#,
		"Acceleration structure descriptor `scenes` declares a count.",
	);
}
