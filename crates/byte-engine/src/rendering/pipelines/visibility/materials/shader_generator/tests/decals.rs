//! Tests of decals: which evaluation shaders hold the decal block, and the box and fade helpers it calls.

use super::materials::{program_reaches, with_assembled_programs};
use super::*;

/// Verifies the opaque shaders of the `uber` and `deferred` modes read the decal table and the cluster masks, that the
/// transparent phase's shaders don't, since decals change opaque pixels only, and that a bake without decals reaches
/// neither binding in any of them.
#[test]
pub(super) fn assembled_opaque_shaders_blend_decals_unless_the_bake_leaves_them_out() {
	let builtins = besl::Builtins::new();
	for material_evaluation in [MaterialEvaluationMode::Uber, MaterialEvaluationMode::Deferred] {
		for decals in [true, false] {
			let features = VisibilityFeatures {
				material_evaluation,
				decals,
				..Default::default()
			};
			with_assembled_programs(features, |variant, program| {
				let program = besl::lex(&builtins, program)
					.unwrap_or_else(|error| panic!("the program should link ({variant:?}, decals: {decals}): {error:?}"));
				for binding in ["decal_table", "decal_cluster_masks"] {
					assert_eq!(
						program_reaches(&program, binding),
						decals && !variant.transparent,
						"`{binding}` in {variant:?} under {material_evaluation:?} with decals: {decals}"
					);
				}
			});
		}
	}
}

/// Verifies a per-material shader that embeds decal materials links, and that the bake of a `Decal` domain material
/// fails for a graph that sets what a decal can't change or reads what the decal loop doesn't hold, as the BEMX
/// reference's `Decal` domain specifies, while a graph within the domain bakes without a shader of its own.
#[test]
pub(super) fn decal_materials_embed_in_material_shaders_and_refuse_graphs_outside_their_domain() {
	let (builtins, modules) = (besl::Builtins::new(), embedded_modules());
	let (surface, parameters) = (graph(DYNAMIC_GRAPH), dynamic_parameters());
	super::materials::with_decal_arms(|arms| {
		let program = material_generator()
			.generate(&surface, &parameters, arms, &modules, &mut |_| {})
			.expect("a material shader with decal arms should generate")
			.expect("the pipelines mode bakes a shader per material")
			.0;
		besl::lex(&builtins, program).unwrap_or_else(|error| panic!("the program should link: {error:?}"));
	});

	let decals = material_generator().decals();
	let (textured, textured_parameters) = (graph(TEXTURED_GRAPH), textured_parameters());
	let own = decals.generate(&textured, &textured_parameters, &[], &modules, &mut |_| {});
	assert!(matches!(own, Ok(None)), "a decal material bakes no shader of its own");
	for (source, reason) in [
		(TRANSLUCENT_GRAPH, "`translucency`"),
		(SKIN_GRAPH, "`subsurface_radius`"),
		(BACKDROP_GRAPH, "scene"),
		(RELIEF_GRAPH, "image"),
	] {
		let outside = graph(source);
		let Err(error) = decals.generate(&outside, &textured_parameters, &[], &modules, &mut |_| {}) else {
			panic!("the Decal domain should refuse a graph that uses {reason}");
		};
		assert!(!error.is_empty());
	}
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
