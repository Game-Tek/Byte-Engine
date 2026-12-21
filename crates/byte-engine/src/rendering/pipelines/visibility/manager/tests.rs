use super::*;
use crate::rendering::lighting::lights::{LightColor, PhotometricIntensity, PointLight};

#[test]
fn resolved_ies_profile_applies_the_per_light_dimmer() {
	let profile_light = Lights::Point(
		PointLight::new(
			LightColor::LinearSrgb([1.0, 1.0, 1.0]),
			PhotometricIntensity::Ies {
				profile: "lights/office.ies".into(),
				dimmer: 0.5,
			},
		)
		.expect("physical IES point light"),
	);
	let analytic_light = Lights::Point(
		PointLight::new(
			LightColor::Kelvin(4_500.0),
			PhotometricIntensity::LuminousIntensity {
				candela: 100.0,
				reference_distance_m: 1.0,
			},
		)
		.expect("physical point light"),
	);
	let profile = IesProfileTexture {
		profile_index: 19,
		intensity_scale_candela: 180.0,
	};
	let mut profiles = HashMap::default();

	assert_eq!(resolve_ies_profile(&profile_light, &profiles), (0.5, None));
	assert_eq!(resolve_ies_profile(&analytic_light, &profiles), (1.0, None));
	profiles.insert("lights/office.ies".to_string(), profile);

	assert_eq!(
		resolve_ies_profile(&profile_light, &profiles),
		(
			90.0,
			Some(IesProfileTexture {
				profile_index: 19,
				intensity_scale_candela: 90.0,
			})
		)
	);
	assert_eq!(resolve_ies_profile(&analytic_light, &profiles), (1.0, None));
}

#[test]
fn gi_technique_lights_the_frame_when_built_in_and_enabled() {
	use IndirectDiffuseSource::{Probes, ScreenSpace, Surfels};

	let features = |ssgi, surfel_gi, probe_gi| VisibilityFeatures {
		ssgi,
		surfel_gi,
		probe_gi,
		..VisibilityFeatures::default()
	};
	let gi = |enabled, technique| GiSettings {
		enabled,
		technique,
		..GiSettings::new(VisibilityFeatures::default())
	};
	// (GI settings, built-in SSGI, surfel GI, and probe GI, ray tracing) and the source that lights the frame.
	let cases = [
		((gi(true, Surfels), (true, true, false), true), Some(Surfels)),
		((gi(true, Surfels), (false, true, false), true), Some(Surfels)),
		((gi(true, ScreenSpace), (true, true, false), true), Some(ScreenSpace)),
		((gi(true, Probes), (false, false, true), true), Some(Probes)),
		((gi(true, Probes), (true, true, true), true), Some(Probes)),
		// Without ray tracing, SSGI lights frames in place of surfel GI or probe GI when it is built in.
		((gi(true, Surfels), (true, true, false), false), Some(ScreenSpace)),
		((gi(true, Probes), (true, false, true), false), Some(ScreenSpace)),
		((gi(true, Surfels), (false, true, false), false), None),
		((gi(true, Probes), (false, false, true), false), None),
		// A technique left out of the shaders lights nothing.
		((gi(true, ScreenSpace), (false, true, false), true), None),
		((gi(true, Probes), (true, true, false), true), None),
		((gi(false, ScreenSpace), (true, true, false), true), None),
		((gi(false, Surfels), (true, true, false), true), None),
		((gi(false, Probes), (false, false, true), true), None),
	];
	for ((settings, (ssgi, surfel_gi, probe_gi), ray_tracing), source) in cases {
		assert_eq!(
			indirect_diffuse_source(settings, features(ssgi, surfel_gi, probe_gi), ray_tracing),
			source,
			"{settings:?}, SSGI {ssgi}, surfel GI {surfel_gi}, probe GI {probe_gi}, ray tracing {ray_tracing}"
		);
	}

	// Lightmaps were traced in the bake, so they light frames on a device that doesn't trace rays.
	let baked = VisibilityFeatures {
		baked_gi: true,
		..VisibilityFeatures::default()
	};
	let lightmaps = gi(true, IndirectDiffuseSource::Baked);
	assert_eq!(
		indirect_diffuse_source(lightmaps, baked, false),
		Some(IndirectDiffuseSource::Baked)
	);
	assert_eq!(indirect_diffuse_source(lightmaps, VisibilityFeatures::default(), true), None);
}

/// Verifies the GI sizes are read from the render parameters, and that each is accepted at the ends of its range and
/// rejected past them with the value and the rule it breaks.
#[test]
fn gi_sizes_are_read_from_the_render_parameters_and_kept_in_range() {
	use resource_management::parameters::Parameter;

	let settings = VisibilityPipelineSettings::from_parameters(
		&[
			Parameter::new(SURFEL_CAPACITY_PARAMETER, "131072"),
			Parameter::new(SURFEL_RAY_BUDGET_PARAMETER, "32768"),
			Parameter::new(PROBE_RAY_BUDGET_PARAMETER, "32768"),
			Parameter::new(PROBE_SPACING_PARAMETER, "2.5"),
		][..],
	);
	assert_eq!(
		(
			settings.surfel_capacity,
			settings.surfel_ray_budget,
			settings.probe_ray_budget,
			settings.probe_spacing
		),
		(131_072, 32_768, 32_768, 2.5)
	);

	let defaults = VisibilityPipelineSettings::default();
	let surfels = |surfel_capacity| VisibilityPipelineSettings {
		surfel_capacity,
		..defaults
	};
	let surfel_rays = |surfel_ray_budget| VisibilityPipelineSettings {
		surfel_ray_budget,
		..defaults
	};
	let probe_rays = |probe_ray_budget| VisibilityPipelineSettings {
		probe_ray_budget,
		..defaults
	};
	let spacing = |probe_spacing| VisibilityPipelineSettings {
		probe_spacing,
		..defaults
	};
	for accepted in [
		surfels(1_024),
		surfels(16_777_216),
		surfel_rays(1_024),
		surfel_rays(1_048_576),
		probe_rays(128),
		probe_rays(1_048_576),
		spacing(0.05),
		spacing(100.0),
	] {
		assert_eq!(accepted.validate(), Ok(()), "{accepted:?}");
	}
	let rejected = [0, 512, 3_000, 33_554_432]
		.map(|capacity| (surfels(capacity), format!("{capacity} is not a power of two")))
		.into_iter()
		.chain([0, 1_000, 1_049_600].map(|rays| (surfel_rays(rays), format!("{rays} is not a multiple of 1024"))))
		.chain([0, 100, 1_048_704].map(|rays| (probe_rays(rays), format!("{rays} is not a multiple of 128"))))
		.chain([0.01, 101.0, f32::NAN].map(|meters| (spacing(meters), "is outside 0.05 through 100 meters".to_owned())));
	for (settings, reason) in rejected {
		let error = settings.validate().unwrap_err();
		assert!(error.contains(&reason), "{error}");
	}
}

#[test]
fn skin_palettes_pack_in_source_order_whatever_lanes_wrote_them() {
	use resource_management::resources::geometry::skeleton::{SkinJoint, SkinPaletteEntry};

	let entry = |joint| SkinPaletteEntry {
		joint: SkinJoint::Node(joint),
		adjusted_inverse_bind_matrix: math::AffineMatrix::identity(),
	};
	let two_joints = SkinBinding {
		entries: vec![entry(0), entry(1)],
	};
	let three_joints = SkinBinding {
		entries: vec![entry(0), entry(1), entry(2)],
	};
	let posed = |scale: f32, x: f32| {
		math::AffineMatrix::from_columns([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, scale], [x, 0.0, 0.0]])
	};
	// Enough palettes for several lanes: rigid poses, which pack as dual quaternions, scaled ones, which pack as
	// matrices, and poses with too few joints, which can't be written.
	let poses: Vec<Vec<math::AffineMatrix>> = (0..96)
		.map(|index| {
			let x = index as f32;
			match index % 3 {
				0 => vec![posed(1.0, x), posed(1.0, x + 0.5), posed(1.0, x + 0.25)],
				1 => vec![posed(2.0, x), posed(1.0, x + 0.5), posed(3.0, x + 0.25)],
				_ => vec![posed(1.0, x)],
			}
		})
		.collect();
	let sources: Vec<PaletteSource<'_>> = poses
		.iter()
		.enumerate()
		.map(|(index, pose)| PaletteSource {
			binding: if index % 2 == 0 { &two_joints } else { &three_joints },
			pose,
		})
		.collect();

	// What writing the palettes one after another gives.
	let mut matrices = Vec::new();
	let mut dual_quaternions = Vec::new();
	let mut expected = Vec::new();
	for source in &sources {
		let mut palette = vec![math::AffineMatrix::identity(); source.binding.entries.len()];
		let mut rigid = vec![DualQuaternion::default(); palette.len()];
		expected.push(if source.binding.write_matrix_palette(source.pose, &mut palette).is_err() {
			None
		} else if write_dual_quaternion_palette(&palette, &mut rigid) {
			dual_quaternions.extend_from_slice(&rigid);
			Some((
				(dual_quaternions.len() - rigid.len()) as u32,
				SkinningPaletteKind::DualQuaternion,
			))
		} else {
			matrices.extend_from_slice(&palette);
			Some(((matrices.len() - palette.len()) as u32, SkinningPaletteKind::Matrix))
		});
	}
	assert!(expected.contains(&None) && !matrices.is_empty() && !dual_quaternions.is_empty());

	let mut alley = Alley::new();
	let frame_allocator = bumpalo::Bump::new();
	let mut frame = SkinningFrame::default();
	let palettes = frame.write(&sources, &mut alley, &frame_allocator);

	assert_eq!(palettes.as_slice(), expected.as_slice());
	assert_eq!(frame.matrices, matrices);
	assert_eq!(frame.dual_quaternions, dual_quaternions);
}
