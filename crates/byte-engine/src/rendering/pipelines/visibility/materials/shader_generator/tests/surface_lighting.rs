//! Tests of normals, tangent frames, and the diffuse and specular models.

use super::*;

/// Verifies the tangent frame is orthonormal around a smoothed normal and follows glTF's normal map convention: the
/// tangent toward increasing u, the bitangent toward decreasing v, also when the texture is mirrored.
#[test]
pub(super) fn tangent_frame_is_orthonormal_and_points_the_bitangent_toward_decreasing_v_in_the_besl_vm() {
	// A surface in the z = 0 plane under a normal tilted toward +x, with v running down the screen, toward -y, as an
	// image's rows do. u runs along +x, or along -x when the texture is mirrored.
	const SETUP: &str = r#"
	setup: fn () -> void {
		let N: vec3f = normalize(vec3f(0.3, 0.0, 1.0));
		let position_derivative_x: vec3f = vec3f(1.0, 0.0, 0.0);
		let position_derivative_y: vec3f = vec3f(0.0, 0.0 - 1.0, 0.0);
		let uv_derivative_x: vec2f = vec2f(1.0, 0.0);
		let uv_derivative_y: vec2f = vec2f(0.0, 1.0);
	}
	"#;
	const MIRRORED_SETUP: &str = r#"
	setup: fn () -> void {
		let N: vec3f = normalize(vec3f(0.3, 0.0, 1.0));
		let position_derivative_x: vec3f = vec3f(1.0, 0.0, 0.0);
		let position_derivative_y: vec3f = vec3f(0.0, 0.0 - 1.0, 0.0);
		let uv_derivative_x: vec2f = vec2f(0.0 - 1.0, 0.0);
		let uv_derivative_y: vec2f = vec2f(0.0, 1.0);
	}
	"#;

	for (setup, u_direction) in [(SETUP, 1.0f32), (MIRRORED_SETUP, -1.0)] {
		let mut prologue = parse_besl_statements(setup);
		prologue.extend(parse_besl_statements(MATERIAL_EVALUATION_TANGENT_SOURCE));
		let executable = compile_with_prologue(
			prologue,
			r#"
			main: fn () -> void {
				results.tangent = vec3f(T);
				results.bitangent = vec3f(B);
			}
			"#,
			vec![results_binding(members("vec3f", &["tangent", "bitangent"]), 0)],
		);
		let mut results = executable.buffer("results");
		let mut descriptors = executable.bindings();
		descriptors.bind_buffer("results", &mut results);
		run_at(&executable, &mut descriptors, [0, 0]);

		// The tangent is u's direction projected off the normal, and the bitangent, the normal crossed with it, stays on
		// +y, up the image. T and B are half precision, so allow its rounding.
		let tilt = 1.09f32.sqrt();
		for (name, expected) in [
			("tangent", [u_direction / tilt, 0.0, -0.3 * u_direction / tilt]),
			("bitangent", [0.0, 1.0, 0.0]),
		] {
			let Value::Vec3F(actual) = results.read(name).expect("VM result") else {
				panic!("Unexpected {name} type.");
			};
			assert!(
				actual
					.iter()
					.zip(expected)
					.all(|(actual, expected)| (actual - expected).abs() <= 0.002),
				"Unexpected {name} {actual:?}, expected {expected:?}, for u along {u_direction} x. The most likely cause \
				 is a tangent not projected onto the normal's plane or a bitangent along increasing v."
			);
		}
	}
}

/// Verifies double-sided shading keeps front-facing normals and reverses back-facing ones for either winding, and that
/// a mirroring, non-uniformly scaled model keeps a slanted normal square to its surface and pointing out of it, as the
/// quarry's flipped rocks need to be lit like their unflipped copies.
#[test]
pub(super) fn normals_face_the_camera_and_stay_outward_under_a_mirroring_scale_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let to_camera: vec3f = vec3f(0.0, 0.0, 1.0);
			let right: vec3f = vec3f(1.0, 0.0, 0.0);
			let up: vec3f = vec3f(0.0, 1.0, 0.0);
			results.front = facing_normal(vec3f(0.0, 0.0, 1.0), to_camera, right, up).z;
			results.back = facing_normal(vec3f(0.0, 0.0, 0.0 - 1.0), to_camera, right, up).z;
			results.back_mirrored = facing_normal(vec3f(0.0, 0.0, 0.0 - 1.0), to_camera, up, right).z;
			results.grazing_front = facing_normal(normalize(vec3f(1.0, 0.0, 0.2)), to_camera, right, up).z;
			// The surface spans (1, 1, 0) and z; its outward normal is (1, -1, 0). The model mirrors x and stretches it.
			let normal: vec3f = normalize(transform_normal(
				vec3f(0.0 - 3.0, 0.0, 0.0),
				vec3f(0.0, 2.0, 0.0),
				vec3f(0.0, 0.0, 2.0),
				normalize(vec3f(1.0, 0.0 - 1.0, 0.0))
			));
			results.x = normal.x;
			results.y = normal.y;
			results.z = normal.z;
		}
		"#,
		&mut [],
		&[FACING_NORMAL_SOURCE],
		members("f32", &["front", "back", "back_mirrored", "grazing_front", "x", "y", "z"]),
	);
	// The world surface spans (-3, 2, 0) and z, so its normal is (-2, -3, 0) or its opposite. The outward one agrees with
	// the model's image of the outward normal, (-3, -2, 0).
	let length = 13f32.sqrt();
	assert_f32_results(
		&results,
		&[
			("front", 1.0),
			("back", 1.0),
			("back_mirrored", 1.0),
			("grazing_front", 0.2 / (1.04f32).sqrt()),
			("x", -2.0 / length),
			("y", -3.0 / length),
			("z", 0.0),
		],
		"facing_normal does not orient normals by the camera side of the surface plane, or transform_normal does not \
		 turn normals by the model's inverse transpose",
	);
}

/// Verifies the coupled diffuse term keeps the two rules of the lighting design note: diffuse and specular together never
/// reflect more than arrives, and a rough surface keeps its diffuse light at a grazing view.
#[test]
pub(super) fn coupled_diffuse_conserves_energy_and_lights_rough_surfaces_at_grazing_views_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			// For each roughness and view cosine, the specular albedo toward the viewer plus the diffuse albedo of a white
			// surface over every light direction: (1 - E(μv)) / (1 - E_avg) times the cosine-weighted integral of
			// 1 - E(μl), taken with the midpoint rule.
			let worst_total: f32 = 0.0;
			for (let r: u32 = 0; r < 11; r = r + 1) {
				let roughness: f16 = f16(f32(r) / 10.0);
				let average: f32 = f32(average_specular_albedo(roughness));
				let integral: f32 = 0.0;
				for (let l: u32 = 0; l < 64; l = l + 1) {
					let cosine: f32 = (f32(l) + 0.5) / 64.0;
					integral = integral + 2.0 * cosine * f32(diffuse_transmission(f16(cosine), roughness)) / 64.0;
				}
				for (let v: u32 = 0; v < 9; v = v + 1) {
					let view: f16 = f16(f32(v) / 8.0);
					let leaves: f32 = f32(diffuse_transmission(view, roughness));
					worst_total = max(worst_total, (1.0 - leaves) + leaves * integral / (1.0 - average));
				}
			}
			results.worst_total = worst_total;
			results.rough_grazing = f32(diffuse_transmission(f16(0.0), f16(0.87)));
		}
		"#,
		&mut [],
		&[
			ENVIRONMENT_BRDF_SOURCE,
			DIFFUSE_TRANSMISSION_SOURCE,
			AVERAGE_SPECULAR_ALBEDO_SOURCE,
		],
		members("f32", &["worst_total", "rough_grazing"]),
	);
	let worst_total = read_f32(&results, "worst_total");
	// Half precision and the quadratic's fit leave about a percent of slack.
	assert!(
		worst_total <= 1.01,
		"Diffuse and specular together reflect {worst_total} of the arriving light. The most likely cause is an average \
		 specular albedo that no longer matches the environment BRDF fit."
	);
	let rough_grazing = read_f32(&results, "rough_grazing");
	assert!(
		rough_grazing > 0.9,
		"A rough surface seen edge-on keeps only {rough_grazing} of its diffuse light. The most likely cause is a \
		 diffuse weight that follows the Fresnel factor of the macroscopic normal instead of the specular lobe."
	);
}

/// Verifies the occlusion rules material evaluation applies to reflections and traced light:
///
/// - Horizon occlusion keeps a whole reflection above the geometric surface, fades one that dips below it by Russell's
///   squared fit, and keeps none 0.77 or more below the surface's plane.
/// - Cone-cone specular occlusion keeps a whole reflection the open directions hold, none of one they can't, and, for a
///   lobe wider than the open cone, the share of the lobe's solid angle the cone covers.
/// - Lagarde's specular occlusion keeps a whole reflection of an open surface, none of a closed one seen edge on, and
///   between them follows `clamp((N·V + v)^(2^(−16α − 1)) − 1 + v, 0, 1)`.
/// - GTAO darkens a traced source's light only by the occlusion it finds beyond the source's own: not at all where it
///   finds less or where no ray reached the environment, and by the ratio of the two where it finds more.
#[test]
pub(super) fn reflection_and_traced_light_occlusion_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let up: vec3f = vec3f(0.0, 1.0, 0.0);
			let side: vec3f = vec3f(1.0, 0.0, 0.0);
			results.above = horizon_occlusion(normalize(vec3f(1.0, 1.0, 0.0)), up);
			results.along = horizon_occlusion(side, up);
			results.below = horizon_occlusion(normalize(vec3f(1.0, 0.0 - 0.3, 0.0)), up);
			results.under = horizon_occlusion(normalize(vec3f(0.5, 0.0 - 1.0, 0.0)), up);
			results.open = cone_specular_occlusion(up, normalize(vec3f(1.0, 1.0, 0.0)), 1.0, 0.3);
			results.closed = cone_specular_occlusion(up, up, 0.0, 0.3);
			results.smooth_inside = cone_specular_occlusion(up, up, 0.5, 0.1);
			results.smooth_outside = cone_specular_occlusion(up, side, 0.5, 0.1);
			results.rough_inside = cone_specular_occlusion(up, up, 0.5, 1.0);
			results.lagarde_open = lagarde_specular_occlusion(0.7, 1.0, 0.5);
			results.lagarde_closed = lagarde_specular_occlusion(0.0, 0.0, 0.5);
			results.lagarde_half = lagarde_specular_occlusion(0.5, 0.5, 0.25);
			results.same = traced_light_occlusion(0.5, 0.5);
			results.gtao_sees_less = traced_light_occlusion(0.8, 0.5);
			results.gtao_sees_more = traced_light_occlusion(0.4, 0.8);
			results.enclosed = traced_light_occlusion(0.6, 0.0);
		}
		"#,
		&mut [],
		&[
			HORIZON_OCCLUSION_SOURCE,
			FAST_ACOS_SOURCE,
			CONE_SPECULAR_OCCLUSION_SOURCE,
			LAGARDE_SPECULAR_OCCLUSION_SOURCE,
			TRACED_LIGHT_OCCLUSION_SOURCE,
		],
		members(
			"f32",
			&[
				"above",
				"along",
				"below",
				"under",
				"open",
				"closed",
				"smooth_inside",
				"smooth_outside",
				"rough_inside",
				"lagarde_open",
				"lagarde_closed",
				"lagarde_half",
				"same",
				"gtao_sees_less",
				"gtao_sees_more",
				"enclosed",
			],
		),
	);
	let below = 1.0 - 1.3 * 0.3 / (1.0f32 + 0.09).sqrt();
	// A visibility of one half opens a cone whose cosine is √0.5. A lobe of α = 1 has a cosine of 0.1 and holds that
	// whole cone, so it keeps the ratio of the two caps.
	let rough_inside = (1.0 - 0.5f32.sqrt()) / (1.0 - 0.1);
	// N·V + v = 1 at α = 0.25 raises one to 2^−5, which leaves the visibility itself.
	let lagarde_half = 0.5;
	for (name, expected) in [
		("above", 1.0),
		("along", 1.0),
		("below", below * below),
		("under", 0.0),
		("open", 1.0),
		("closed", 0.0),
		("smooth_inside", 1.0),
		("smooth_outside", 0.0),
		("rough_inside", rough_inside),
		("lagarde_open", 1.0),
		("lagarde_closed", 0.0),
		("lagarde_half", lagarde_half),
		("same", 1.0),
		("gtao_sees_less", 1.0),
		("gtao_sees_more", 0.5),
		("enclosed", 1.0),
	] {
		let value = read_f32(&results, name);
		assert!(
			(value - expected).abs() < 0.001,
			"The {name} case kept {value}, not {expected}. The most likely cause is an occlusion rule other than the one \
			 this test documents."
		);
	}
}

#[test]
pub(super) fn trowbridge_reitz_peaks_finitely_and_integrates_to_one_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let normal: vec3f = vec3f(0.0, 0.0, 1.0);
			results.peak = trowbridge_reitz(normal, normal, 0.002025);
			// A half vector 0.001 radians off the normal, where (n·h)² rounds to one in single precision.
			results.near_peak = trowbridge_reitz(normal, normalize(vec3f(0.001, 0.0, 1.0)), 0.002025);
			// The integral of D(h) (n·h) over the hemisphere, by the midpoint rule over the polar angle.
			let integral: f32 = 0.0;
			let steps: u32 = 2048;
			let step: f32 = 1.57079632679 / f32(steps);
			for (let i: u32 = 0; i < steps; i = i + 1) {
				let theta: f32 = (f32(i) + 0.5) * step;
				let half_vector: vec3f = vec3f(sin(theta), 0.0, cos(theta));
				integral = integral + trowbridge_reitz(normal, half_vector, 0.25) * cos(theta) * sin(theta) * 6.28318530718 * step;
			}
			results.integral = integral;
		}
		"#,
		&mut [],
		&[TROWBRIDGE_REITZ_SOURCE],
		members("f32", &["peak", "near_peak", "integral"]),
	);
	let alpha = 0.002025f64;
	let peak = f64::from(read_f32(&results, "peak"));
	let expected_peak = 1.0 / (std::f64::consts::PI * alpha * alpha);
	assert!(
		(peak - expected_peak).abs() < expected_peak * 0.001,
		"The lobe peaks at {peak}, not {expected_peak}. The most likely cause is a distribution that cancels or \
		 overflows where the half vector meets the normal."
	);
	// The textbook form, in f64, at the same angle.
	let cosine = 1.0 / (1.0f64 + 0.001 * 0.001).sqrt();
	let base = cosine * cosine * (alpha * alpha - 1.0) + 1.0;
	let expected_near_peak = alpha * alpha / (std::f64::consts::PI * base * base);
	let near_peak = f64::from(read_f32(&results, "near_peak"));
	assert!(
		(near_peak - expected_near_peak).abs() < expected_near_peak * 0.001,
		"The lobe reads {near_peak} 0.001 radians off its peak, not {expected_near_peak}. The most likely cause is \
		 that 1 - (n·h)² is computed by subtraction, which cancels near the peak."
	);
	let integral = read_f32(&results, "integral");
	assert!(
		(integral - 1.0).abs() < 0.001,
		"The lobe's projected integral is {integral}, not 1. The most likely cause is a wrong normalization constant."
	);
}
