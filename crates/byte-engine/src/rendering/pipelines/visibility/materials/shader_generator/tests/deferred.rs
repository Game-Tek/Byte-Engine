//! Tests of `deferred` material evaluation: its programs, the G-buffer's packings, and how the lighting shader
//! rebuilds a surface from them.

use super::materials::with_assembled_programs;
use super::*;

/// A deferred bake with every feature whose code the surface and lighting shaders hold.
fn deferred_features() -> VisibilityFeatures {
	VisibilityFeatures {
		material_evaluation: MaterialEvaluationMode::Deferred,
		ssgi: true,
		baked_gi: true,
		subsurface: true,
		debug_views: true,
		..Default::default()
	}
}

/// Verifies every program a deferred bake assembles links: the surface shaders of both opaque kinds, with arms and
/// without, the transparent phase's uber shaders, and the lighting shader.
#[test]
pub(super) fn deferred_material_evaluation_produces_valid_besl() {
	let builtins = besl::Builtins::new();
	with_assembled_programs(deferred_features(), |variant, program| {
		besl::lex(&builtins, program)
			.unwrap_or_else(|error| panic!("the deferred program should link ({variant:?}): {error:?}"));
	});
	let modules = embedded_modules();
	let lighting = material_generator_with(deferred_features())
		.lighting_program(&modules)
		.expect("the lighting program should generate");
	besl::lex(&builtins, lighting).unwrap_or_else(|error| panic!("the lighting program should link: {error:?}"));
	let lighting_local = material_generator_with(deferred_features())
		.lighting_local_program(&modules)
		.expect("the local lighting program should generate");
	besl::lex(&builtins, lighting_local).unwrap_or_else(|error| panic!("the local lighting program should link: {error:?}"));
}

/// Verifies deferred opaque materials (both translucent and non-translucent) share the single opaque surface shader
/// instead of splitting across two fullscreen surface draws.
#[test]
pub(super) fn deferred_opaque_materials_share_one_surface_shader() {
	assert_eq!(
		UberVariant::for_material(MaterialEvaluationMode::Deferred, false, false),
		UberVariant::BACKGROUND
	);
	assert_eq!(
		UberVariant::for_material(MaterialEvaluationMode::Deferred, false, true),
		UberVariant::BACKGROUND
	);
	assert_eq!(
		UberVariant::for_material(MaterialEvaluationMode::Deferred, true, true),
		UberVariant::new(true, true)
	);
	assert_eq!(
		UberVariant::for_material(MaterialEvaluationMode::Uber, false, true),
		UberVariant::new(false, true)
	);
}

/// Verifies the G-buffer's normal packing keeps a direction within 0.07 degrees, the bound of 12:12 octahedral
/// coordinates rounded to the nearest step, across the sphere and on its seams, and keeps the eight-bit share beside it within half a step.
#[test]
pub(super) fn gbuffer_normals_and_shares_round_trip_within_their_quantization_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let worst_cosine: f32 = 1.0;
			let worst_share: f32 = 0.0;
			// A Fibonacci sphere covers every octant evenly; the axes and diagonals lie on the octahedron's seams.
			for (let index: u32 = 0; index < 518; index = index + 1) {
				let normal: vec3f = vec3f(0.0, 0.0, 1.0);
				when index < 512 {
					true => {
						let z: f32 = 1.0 - (f32(index) + 0.5) / 256.0;
						let radius: f32 = sqrt(max(1.0 - z * z, 0.0));
						let angle: f32 = f32(index) * 2.39996322973;
						normal = vec3f(radius * cos(angle), radius * sin(angle), z);
					}
					false => when index == 512 {
						true => {
							normal = vec3f(1.0, 0.0, 0.0);
						}
						false => when index == 513 {
							true => {
								normal = vec3f(0.0, 0.0 - 1.0, 0.0);
							}
							false => when index == 514 {
								true => {
									normal = vec3f(0.0, 0.0, 0.0 - 1.0);
								}
								false => when index == 515 {
									true => {
										normal = normalize(vec3f(1.0, 1.0, 0.0 - 1.0));
									}
									false => when index == 516 {
										true => {
											normal = normalize(vec3f(0.0 - 1.0, 0.0, 0.0 - 0.000001));
										}
										false => {
											normal = normalize(vec3f(0.0 - 1.0, 0.0 - 1.0, 0.0));
										}
									}
								}
							}
						}
					}
				}
				let share: f32 = f32(index % 97) / 96.0;
				let packed: u32 = gbuffer_pack_normal(normal, share);
				worst_cosine = min(worst_cosine, dot(gbuffer_unpack_normal(packed), normal));
				worst_share = max(worst_share, abs(gbuffer_unpack_share(packed) - share));
			}
			results.worst_cosine = worst_cosine;
			results.worst_share = worst_share;
		}
		"#,
		&mut [],
		&[
			GBUFFER_ENCODE_OCTAHEDRAL_SOURCE,
			GBUFFER_PACK_NORMAL_SOURCE,
			GBUFFER_UNPACK_NORMAL_SOURCE,
			GBUFFER_UNPACK_SHARE_SOURCE,
		],
		members("f32", &["worst_cosine", "worst_share"]),
	);
	let worst_cosine = read_f32(&results, "worst_cosine");
	let bound = 0.07f32.to_radians().cos();
	assert!(
		worst_cosine >= bound,
		"A packed normal came back {} degrees off. The most likely cause is an octahedral fold that the packing and \
		 unpacking disagree on.",
		worst_cosine.clamp(-1.0, 1.0).acos().to_degrees()
	);
	let worst_share = read_f32(&results, "worst_share");
	assert!(
		worst_share <= 0.5 / 255.0 + 0.000001,
		"A packed share came back {worst_share} off. The most likely cause is a share stored in other bits than 24 to 31."
	);
}

/// Verifies a decal's box maps its corners and inner points to their coordinates in the cube from -0.5 to 0.5, for a
/// turned box of a different size along each axis, and that the angle fade takes none of a decal at a cosine of 0.2
/// and below, all of it above 0.45, and half halfway, as the rendering reference's decals specify.
#[test]
pub(super) fn decal_boxes_map_into_the_unit_cube_and_fade_at_grazing_angles_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			// A box centered at (1, 2, 3), 2 m along its X axis, 0.5 m along Y, and 0.1 m along Z, turned 90 degrees about
			// world Z, so its X axis runs along world +Y and its Y axis along world -X.
			let decal_to_world: mat4x3f = mat4x3f(
				vec3f(0.0, 2.0, 0.0),
				vec3f(0.0 - 0.5, 0.0, 0.0),
				vec3f(0.0, 0.0, 0.1),
				vec3f(1.0, 2.0, 3.0)
			);
			let corner: vec3f = decal_box_position(decal_to_world, vec3f(0.75, 3.0, 3.05));
			let inner: vec3f = decal_box_position(decal_to_world, vec3f(1.0, 1.5, 3.0));
			results.corner_error = length(corner - vec3f(0.5, 0.5, 0.5));
			results.inner_error = length(inner - vec3f(0.0 - 0.25, 0.0, 0.0));
			results.fade_at_edge = decal_angle_fade(0.2);
			results.fade_halfway = decal_angle_fade(0.325);
			results.fade_full = decal_angle_fade(0.5);
			results.fade_away = decal_angle_fade(0.0 - 1.0);
		}
		"#,
		&mut [],
		&[DECAL_BOX_POSITION_SOURCE, DECAL_ANGLE_FADE_SOURCE],
		members(
			"f32",
			&[
				"corner_error",
				"inner_error",
				"fade_at_edge",
				"fade_halfway",
				"fade_full",
				"fade_away",
			],
		),
	);
	assert!(
		read_f32(&results, "corner_error") < 0.00001,
		"A box corner landed off the cube's corner."
	);
	assert!(
		read_f32(&results, "inner_error") < 0.00001,
		"A point inside the box landed off its cube coordinates."
	);
	assert_eq!(read_f32(&results, "fade_at_edge"), 0.0);
	assert!((read_f32(&results, "fade_halfway") - 0.5).abs() < 0.00001);
	assert_eq!(read_f32(&results, "fade_full"), 1.0);
	assert_eq!(read_f32(&results, "fade_away"), 0.0);
}

/// Verifies the G-buffer's shared-exponent light keeps every channel within half a mantissa step, from a
/// hundred-thousandth up to the format's largest value, and clamps above that and below zero as `RGB9E5` does. A step
/// is 1/256 of the largest channel, except below 2^-15, where the exponent is at its least and a step is 2^-24.
#[test]
pub(super) fn gbuffer_shared_exponent_light_round_trips_within_its_quantization_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let worst_steps: f32 = 0.0;
			// Colors from 0.00001 to 60000, each channel a different share of the largest.
			for (let index: u32 = 0; index < 200; index = index + 1) {
				let largest: f32 = 0.00001 * exp2(f32(index) * 0.1355);
				let light: vec3f = vec3f(largest, largest * f32(index % 7) / 7.0, largest * f32(index % 13) / 13.0);
				let unpacked: vec3f = gbuffer_unpack_shared_exponent(gbuffer_pack_shared_exponent(light));
				let error: f32 = max(max(abs(unpacked.x - light.x), abs(unpacked.y - light.y)), abs(unpacked.z - light.z));
				let half_step: f32 = max(largest / 512.0, exp2(0.0 - 25.0));
				worst_steps = max(worst_steps, error / half_step);
			}
			results.worst_steps = worst_steps;
			let clamped: vec3f = gbuffer_unpack_shared_exponent(gbuffer_pack_shared_exponent(vec3f(1000000.0, 0.0 - 4.0, 0.0)));
			results.clamped_high = clamped.x;
			results.clamped_low = clamped.y;
			let black: vec3f = gbuffer_unpack_shared_exponent(gbuffer_pack_shared_exponent(vec3f(0.0, 0.0, 0.0)));
			results.black = black.x + black.y + black.z;
		}
		"#,
		&mut [],
		&[GBUFFER_PACK_SHARED_EXPONENT_SOURCE, GBUFFER_UNPACK_SHARED_EXPONENT_SOURCE],
		members("f32", &["worst_steps", "clamped_high", "clamped_low", "black"]),
	);
	let worst_steps = read_f32(&results, "worst_steps");
	assert!(
		worst_steps <= 1.0001,
		"A packed light came back {worst_steps} half steps off. The most likely cause is a shared exponent that leaves \
		 the largest mantissa under 256."
	);
	assert_eq!(
		read_f32(&results, "clamped_high"),
		65408.0,
		"Light above the format's range should clamp to 65408."
	);
	assert_eq!(read_f32(&results, "clamped_low"), 0.0, "Negative light should clamp to zero.");
	assert_eq!(read_f32(&results, "black"), 0.0, "Black light should come back black.");
}

/// Verifies the lighting shader's position derivative ends on the neighbor pixel's ray and on the triangle's plane,
/// for a reversed-Z perspective view and a tilted plane: projected, it lands on the neighbor's coordinates, and it
/// runs along the plane.
#[test]
pub(super) fn gbuffer_position_derivative_lands_on_the_neighbor_ray_and_the_plane_in_the_besl_vm() {
	// A reversed-Z perspective with near plane 0.1, looking down -z: clip = (a x, b y, near, -z).
	let (a, b, near) = (1.2f32, 1.6f32, 0.1f32);
	let source = format!(
		r#"
		main: fn () -> void {{
			let view_projection: mat4f = mat4f(
				vec4f({a}, 0.0, 0.0, 0.0),
				vec4f(0.0, {b}, 0.0, 0.0),
				vec4f(0.0, 0.0, 0.0, 0.0 - 1.0),
				vec4f(0.0, 0.0, {near}, 0.0)
			);
			let inverse_view_projection: mat4f = mat4f(
				vec4f({ia}, 0.0, 0.0, 0.0),
				vec4f(0.0, {ib}, 0.0, 0.0),
				vec4f(0.0, 0.0, 0.0, {inear}),
				vec4f(0.0, 0.0, 0.0 - 1.0, 0.0)
			);
			let pixel: vec2f = vec2f(0.1, 0.0 - 0.2);
			// The surface lies 5 meters away, where the reversed depth is near / 5.
			let depth: f32 = {near} / 5.0;
			let homogeneous: vec4f = inverse_view_projection * vec4f(pixel.x, pixel.y, depth, 1.0);
			let position: vec3f = vec3f(homogeneous.x, homogeneous.y, homogeneous.z) / homogeneous.w;
			let plane_normal: vec3f = normalize(vec3f(0.3, 0.0 - 0.2, 1.0));
			let neighbor: vec2f = vec2f(pixel.x + 0.002, pixel.y);
			let near_delta: vec4f = inverse_view_projection[2] * (1.0 - depth);
			let derivative: vec3f = gbuffer_position_derivative(
				homogeneous,
				inverse_view_projection[0] * 0.002,
				near_delta,
				position,
				plane_normal
			);
			let moved: vec3f = position + derivative;
			let clip: vec4f = view_projection * vec4f(moved.x, moved.y, moved.z, 1.0);
			results.ndc_error = abs(clip.x / clip.w - neighbor.x) + abs(clip.y / clip.w - neighbor.y);
			results.plane_error = abs(dot(derivative, plane_normal));
			results.length = length(derivative);
		}}
		"#,
		ia = 1.0 / a,
		ib = 1.0 / b,
		inear = 1.0 / near,
	);
	let results = run_helper_test(
		&source,
		&mut [],
		&[GBUFFER_POSITION_DERIVATIVE_SOURCE],
		members("f32", &["ndc_error", "plane_error", "length"]),
	);
	let ndc_error = read_f32(&results, "ndc_error");
	assert!(
		ndc_error < 0.00001,
		"The moved position projects {ndc_error} away from the neighbor pixel. The most likely cause is a derivative ray that doesn't pass through the neighbor's coordinates."
	);
	let plane_error = read_f32(&results, "plane_error");
	let length = read_f32(&results, "length");
	assert!(
		length > 0.0 && plane_error < length * 0.0001,
		"The derivative leaves the plane by {plane_error} over a length of {length}. The most likely cause is a crossing computed against another plane than the triangle's."
	);
}

/// Verifies none of a deferred bake's shaders (opaque surface, transparent fragment, or lighting) reference `lit_map`
/// as a storage image, so `Lit` can omit `Uses::Storage` and keep hardware lossless compression on Apple Silicon.
#[test]
pub(super) fn deferred_programs_never_touch_lit_map_storage_image() {
	let builtins = besl::Builtins::new();
	let settings = ShaderGenerationSettings::fragment();
	let assert_no_lit_map = |label: &str, program: Node<'_>| {
		let mut lexed = besl::lex(&builtins, program).unwrap_or_else(|error| panic!("{label} should link: {error:?}"));
		let lowered = resource_management::shader::besl::backends::platform::Generator::new()
			.lower(&settings, &mut lexed)
			.unwrap_or_else(|error| panic!("{label} should lower: {error}"));
		assert!(
			!lowered.source.contains("->lit_map") && !lowered.source.contains(".lit_map"),
			"{label} accessed `lit_map` in lowered shader source. The most likely cause is a deferred shader still writing `Lit` via storage image instead of its fragment color attachment."
		);
	};
	with_assembled_programs(deferred_features(), |variant, program| {
		assert_no_lit_map(&format!("deferred {variant:?}"), program);
	});
	let modules = embedded_modules();
	let lighting = material_generator_with(deferred_features())
		.lighting_program(&modules)
		.expect("the lighting program should generate");
	assert_no_lit_map("deferred lighting", lighting);
	let lighting_local = material_generator_with(deferred_features())
		.lighting_local_program(&modules)
		.expect("the local lighting program should generate");
	assert_no_lit_map("deferred lighting local", lighting_local);
}
