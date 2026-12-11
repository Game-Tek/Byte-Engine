//! Tests of the light clusters and of the light that reaches fog.

use super::*;

/// Writes `parameters` into the fog light parameter buffer of `program`.
pub(super) fn fog_light_parameters(
	program: &ExecutableProgram,
	parameters: &super::super::render_pass::FogLightShaderParameters,
) -> besl::vm::Buffer {
	let mut buffer = program.buffer(FOG_LIGHT_PARAMETERS);
	for (field, value) in [
		(
			"pixel_to_camera_offset",
			Value::Mat4F(bytemuck::cast(parameters.pixel_to_camera_offset)),
		),
		("view", Value::Mat4x3F(bytemuck::cast(parameters.view))),
		("camera_position", Value::Vec4F(parameters.camera_position)),
		("camera_forward", Value::Vec4F(parameters.camera_forward)),
		("phase", Value::Vec4F(parameters.phase)),
		("albedo", Value::Vec4F(parameters.albedo)),
		("edge_slopes", Value::Vec2F(parameters.edge_slopes)),
		("samples", Value::U32(parameters.samples)),
	] {
		buffer.write(field, value).expect("fog light parameter");
	}
	for index in 0..2 {
		let layer = parameters.layers[index];
		for (field, value) in [
			("shape", layer.shape),
			("bounds_min", layer.bounds_min),
			("bounds_max", layer.bounds_max),
		] {
			buffer
				.write(Place::from("layers").at(index).member(field), Value::Vec4F(value))
				.expect("fog light layer");
		}
		let volume = parameters.volumes[index];
		for (field, value) in [("min", volume.min), ("max", volume.max)] {
			buffer
				.write(Place::from("volumes").at(index).member(field), Value::Vec4F(value))
				.expect("fog light volume");
		}
	}
	buffer
}

/// Uploads `lights` into the light table at `exposure`, as the light cluster and fog light passes bind it.
pub(super) fn light_table(
	program: &ExecutableProgram,
	lights: &[super::super::layout::shader_data::LightData],
	exposure: f32,
) -> besl::vm::Buffer {
	let mut lighting = program.buffer(FOG_LIGHT_LIGHTING);
	lighting
		.write("light_count", Value::U32(lights.len() as u32))
		.expect("light count");
	lighting.write("exposure", Value::F32(exposure)).expect("exposure");
	for (index, light) in lights.iter().enumerate() {
		for (field, value) in [
			("position", Value::Vec3F(light.position.into())),
			("color", Value::Vec3F(light.color.into())),
			("direction", Value::Vec3F(light.direction.into())),
			("cone_cosines", Value::Vec2F(light.cone_cosines)),
			("type", Value::U32(light.light_type)),
			("shadow_view_0", Value::U32(light.shadow_views[0])),
			("shadow_size_class", Value::U32(light.shadow_size_class)),
			("shadow_layer", Value::U32(light.shadow_layer)),
			("reach", Value::F32(light.reach)),
			("blinds", Value::U8(light.blinds)),
		] {
			lighting
				.write(Place::from("lights").at(index).member(field), value)
				.expect("light field");
		}
	}
	lighting
}

/// Runs the fog light tile pass over `lights` for the tile at `column` and `row` of `sink`, and returns its first mask
/// word.
pub(super) fn run_fog_light_tiles(
	fog: &crate::rendering::ExponentialHeightFog,
	sink: &crate::rendering::Sink,
	lights: &[super::super::layout::shader_data::LightData],
	exposure: f32,
	[column, row]: [u32; 2],
) -> u32 {
	let program = asset!("fog-light-tiles.besl");
	let mut parameters = fog_light_parameters(
		&program,
		&super::super::render_pass::fog_light_shader_parameters(fog, sink, 0),
	);
	let mut lighting = light_table(&program, lights, exposure);
	let mut masks = program.buffer(FOG_LIGHT_TILE_MASKS);
	let tile = row * FOG_LIGHT_TILE_COLUMNS + column;
	let lanes: [Lane; 32] = std::array::from_fn(|lane| Lane {
		thread_idx: lane as u32,
		threadgroup_position: tile,
		..Lane::default()
	});
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(FOG_LIGHT_LIGHTING, &mut lighting);
	descriptors.bind_buffer(FOG_LIGHT_PARAMETERS, &mut parameters);
	descriptors.bind_buffer(FOG_LIGHT_TILE_MASKS, &mut masks);
	run_workgroup(&program, descriptors, &lanes);
	read_u32(&masks, tile as usize * 32)
}

/// Returns a camera at the origin that looks along +Z through a 2x2 sink, with a field of view narrow enough that
/// every pixel looks along the axis.
pub(super) fn fog_light_sink() -> crate::rendering::Sink {
	let view = crate::rendering::View::new_perspective(
		math::Degrees::new(0.5),
		1.0,
		0.1,
		100.0,
		math::Point::origin(),
		math::UnitVector::z_axis(),
	);
	crate::rendering::Sink::new(view, utils::Extent::square(2), 0)
}

/// Returns the reverse-Z depth [`fog_light_sink`] stores for a surface `distance` meters ahead.
pub(super) fn fog_light_depth(distance: f32) -> f32 {
	let sink = fog_light_sink();
	let clip = sink.view().projection() * maths_rs::Vec4f::new(0.0, 0.0, distance, 1.0);
	clip.z / clip.w
}

/// The `FogLightShadows` struct holds what a march fixture's shadowed directional light reads: the views of its four
/// cascades from view 1, and the depth every texel of its shadow map stores.
pub(super) struct FogLightShadows {
	pub(super) view_projection: [f32; 16],
	pub(super) stored_depth: f32,
}

/// Marches the single pixel of [`fog_light_sink`]'s half-resolution image through `fog` toward a surface at reverse-Z
/// `depth`, lit by `lights` at `exposure`, every one of which the pixel's tile holds. Returns the scattered light and
/// the distance channel.
pub(super) fn run_fog_light_at_exposure(
	fog: &crate::rendering::ExponentialHeightFog,
	lights: &[super::super::layout::shader_data::LightData],
	exposure: f32,
	depth: f32,
	shadows: Option<FogLightShadows>,
) -> [f32; 4] {
	let program = asset!("fog-light.besl");
	let sink = fog_light_sink();
	let mut parameters = fog_light_parameters(
		&program,
		&super::super::render_pass::fog_light_shader_parameters(fog, &sink, 0),
	);
	let mut lighting = light_table(&program, lights, exposure);
	// The sink's one march pixel lies in the first tile, which holds every light. The tile pass's own tests cover which
	// lights a tile holds.
	let mut masks = program.buffer(FOG_LIGHT_TILE_MASKS);
	masks
		.write(0, Value::U32((1u32 << lights.len()) - 1))
		.expect("fog light tile mask");
	let mut depth_texture = Texture::from_texels(2, 2, &[[depth, 0.0, 0.0, 1.0]; 4]);
	// The middle of the noise's range places every sample in the middle of its step.
	let mut blue_noise = Texture::from_texels(1, 1, &[[0.5, 0.5, 0.0, 1.0]]);
	let mut views = program.buffer(VIEWS);
	let mut shadow_map = Texture::new_3d(4, 4, 4).expect("shadow map");
	if let Some(shadows) = &shadows {
		for cascade in 0..4 {
			views
				.write(
					Place::from(1 + cascade).member("view_projection"),
					Value::Mat4F(shadows.view_projection),
				)
				.expect("cascade view");
			views
				.write(Place::from(1 + cascade).member("far"), Value::F32(1000.0))
				.expect("cascade far");
			for texel in 0..16 {
				shadow_map
					.write_3d([texel % 4, texel / 4, cascade as u32], [shadows.stored_depth, 0.0, 0.0, 1.0])
					.expect("shadow texel");
			}
		}
	}
	let mut output = empty_image(1, 1);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(VIEWS, &mut views);
	descriptors.bind_buffer(FOG_LIGHT_LIGHTING, &mut lighting);
	descriptors.bind_buffer(FOG_LIGHT_PARAMETERS, &mut parameters);
	descriptors.bind_buffer(FOG_LIGHT_TILE_MASKS, &mut masks);
	descriptors.bind_texture(FOG_LIGHT_DEPTH, &mut depth_texture);
	descriptors.bind_texture(FOG_LIGHT_BLUE_NOISE, &mut blue_noise);
	descriptors.bind_texture(FOG_LIGHT_DIRECTIONAL_SHADOW, &mut shadow_map);
	descriptors.bind_image(FOG_LIGHT_OUTPUT, &mut output);
	run_at(&program, &mut descriptors, [0, 0]);
	rgba(&output, [0, 0])
}

/// Marches the single pixel of [`fog_light_sink`]'s half-resolution image at neutral exposure.
pub(super) fn run_fog_light(
	fog: &crate::rendering::ExponentialHeightFog,
	lights: &[super::super::layout::shader_data::LightData],
	depth: f32,
	shadows: Option<FogLightShadows>,
) -> [f32; 4] {
	run_fog_light_at_exposure(fog, lights, 1.0, depth, shadows)
}

/// Returns a sun of `lux` lux whose light travels along `travel`, shadowed from view 1 when `shadowed`.
pub(super) fn fog_light_sun(
	lux: f32,
	travel: math::UnitVector,
	shadowed: bool,
) -> super::super::layout::shader_data::LightData {
	use crate::rendering::lighting::lights::{DirectionalLight, LightColor, Lights, PhotometricIntensity};

	let sun = Lights::Direction(
		DirectionalLight::new(
			LightColor::LinearSrgb([1.0, 1.0, 1.0]),
			PhotometricIntensity::Illuminance {
				lux,
				measurement_distance_m: 1.0,
			},
		)
		.expect("physical directional light"),
	);
	let shadow = if shadowed {
		super::super::shadows::shadow_selection::LightShadow::Directional { slot: 0 }
	} else {
		super::super::shadows::shadow_selection::LightShadow::None
	};
	let transform = crate::simulation::space::Transform::from_position(math::Point::origin())
		.rotation(math::orientation_from_direction(travel));
	super::super::scene::light_data(&sun, &transform, shadow, None)
}

/// Returns uniform fog of `density` per meter, lit by nothing but the lights, that scatters with anisotropy
/// `anisotropy` and takes `samples` light samples.
pub(super) fn uniform_fog(density: f32, anisotropy: f32, samples: u32) -> crate::rendering::ExponentialHeightFog {
	use crate::rendering::{ExponentialHeightFog, FogLayer};

	ExponentialHeightFog::new(FogLayer::new(density).with_height_falloff(0.0))
		.with_anisotropy(anisotropy)
		.with_light_samples(samples)
}

/// Returns the Henyey-Greenstein phase function with anisotropy `g` at a scattering angle whose cosine is `cosine`.
pub(super) fn henyey_greenstein(g: f32, cosine: f32) -> f32 {
	(1.0 - g * g) / (4.0 * std::f32::consts::PI * (1.0 + g * g - 2.0 * g * cosine).powf(1.5))
}

/// Integrates, along the view axis from the camera to `distance`, the light that `intensity` candela at `light`
/// scatter toward the camera in uniform fog of `density`, weighting each point by `falloff` of the direction from the
/// light to it. A reference for the march's estimate.
pub(super) fn reference_local_fog_light(
	light: [f32; 3],
	intensity: f32,
	density: f32,
	anisotropy: f32,
	distance: f32,
	falloff: impl Fn([f32; 3]) -> f32,
) -> f32 {
	const STEPS: usize = 200_000;
	let step = distance / STEPS as f32;
	(0..STEPS)
		.map(|index| {
			let t = (index as f32 + 0.5) * step;
			let to_light = [light[0], light[1], light[2] - t];
			let squared = to_light.iter().map(|axis| axis * axis).sum::<f32>();
			let length = squared.sqrt();
			let light_to_fog = to_light.map(|axis| -axis / length);
			density * (-density * t).exp() * intensity / squared
				* henyey_greenstein(anisotropy, to_light[2] / length)
				* falloff(light_to_fog)
				* step
		})
		.sum()
}

/// Verifies a tile holds directional lights, and point lights whose reach overlaps both the tile's view and the fog,
/// with one bit per light-table entry.
#[test]
pub(super) fn fog_light_tiles_hold_the_lights_that_reach_the_fog() {
	use math::{Point, UnitVector};

	use crate::rendering::{ExponentialHeightFog, FogLayer};

	let sink = crate::rendering::Sink::new(fixture_camera(1.0), utils::Extent::square(64), 0);
	let forward = UnitVector::z_axis();
	let lights = [
		// 20 m ahead, in the fog, on the edge of the tile right of the image's center.
		uploaded_light(light_cluster_fixture_light(false), Point::new(0.0, 0.0, 20.0), forward),
		// Behind the camera, 20 m away.
		uploaded_light(light_cluster_fixture_light(false), Point::new(0.0, 0.0, -20.0), forward),
		fog_light_sun(100_000.0, -UnitVector::y_axis(), false),
	];
	// At this exposure each point light reaches 10 m.
	let dim = 1.0 / 1024.0;
	let center_tile = [16, 9];
	let layer = FogLayer::new(0.1).with_height_falloff(1.0);
	// The density falls to 0.0001 ln(1000) ≈ 6.9 m above the base height.
	let around_the_light = ExponentialHeightFog::new(layer);
	let far_below_the_light = ExponentialHeightFog::new(layer.with_base_height(-20.0));
	let beside_the_light = ExponentialHeightFog::new(
		FogLayer::new(0.1).with_bounds(math::AABB::new(Point::new(20.0, -1.0, 15.0), Point::new(30.0, 1.0, 25.0))),
	);

	assert_eq!(
		run_fog_light_tiles(&around_the_light, &sink, &lights, dim, center_tile),
		0b101
	);
	assert_eq!(
		run_fog_light_tiles(&far_below_the_light, &sink, &lights, dim, center_tile),
		0b100
	);
	assert_eq!(
		run_fog_light_tiles(&beside_the_light, &sink, &lights, dim, center_tile),
		0b100
	);
	// A tile at the image's left edge looks away from the light ahead.
	assert_eq!(run_fog_light_tiles(&around_the_light, &sink, &lights, dim, [0, 9]), 0b100);
}

/// Verifies an unshadowed sun lights the fog by the closed form, without samples: its illuminance times the phase
/// function times the fog's opacity, with the marched distance in alpha.
#[test]
pub(super) fn fog_light_of_an_unshadowed_sun_is_the_closed_form() {
	let density = 0.1;
	let lux = 10.0;
	// Looking straight up the sun's light, which travels toward the camera.
	let sun = fog_light_sun(lux, -math::UnitVector::z_axis(), false);

	let light = run_fog_light(&uniform_fog(density, 0.5, 1), &[sun], fog_light_depth(5.0), None);

	let expected = lux * henyey_greenstein(0.5, 1.0) * (1.0 - (-density * 5.0f32).exp());
	assert_rgba_close(light, [expected, expected, expected, (1.0f32 + 5.0).log2()], expected * 1e-3);
}

/// Verifies the fog march multiplies in the light table's exposure so physical daylight stays well below the half-float
/// ceiling instead of saturating.
#[test]
pub(super) fn fog_light_pre_exposes_high_illuminance() {
	let density = 0.1;
	let lux = 100_000.0;
	let exposure = 1.0 / (1.2 * 32_768.0);
	let sun = fog_light_sun(lux, -math::UnitVector::z_axis(), false);

	let light = run_fog_light_at_exposure(&uniform_fog(density, 0.5, 1), &[sun], exposure, fog_light_depth(5.0), None);

	let expected = lux * exposure * henyey_greenstein(0.5, 1.0) * (1.0 - (-density * 5.0f32).exp());
	assert_rgba_close(light, [expected, expected, expected, (1.0f32 + 5.0).log2()], expected * 1e-3);
}

/// Verifies a sun's blinds weigh the light its fog scatters toward the camera by how straight the camera looks at it:
/// blinds of one keep all of a sun ahead of the camera, half of one 60° off the view ray, and none of one behind it.
#[test]
pub(super) fn fog_light_of_a_sun_follows_its_blinds() {
	use crate::rendering::lighting::lights::{DirectionalLight, LightColor, Lights, PhotometricIntensity};

	let density = 0.1;
	let sun = |travel: math::UnitVector| {
		let light = Lights::Direction(
			DirectionalLight::new(
				LightColor::LinearSrgb([1.0, 1.0, 1.0]),
				PhotometricIntensity::Illuminance {
					lux: 10.0,
					measurement_distance_m: 1.0,
				},
			)
			.and_then(|light| light.with_blinds(1.0))
			.expect("physical directional light"),
		);
		let transform = crate::simulation::space::Transform::from_position(math::Point::origin())
			.rotation(math::orientation_from_direction(travel));
		super::super::scene::light_data(
			&light,
			&transform,
			super::super::shadows::shadow_selection::LightShadow::None,
			None,
		)
	};
	// Isotropic fog, so only the blinds depend on the angle. The camera looks along +Z.
	let fog = uniform_fog(density, 0.0, 1);
	let unblinded = 10.0 * henyey_greenstein(0.0, 1.0) * (1.0 - (-density * 5.0f32).exp());
	let oblique = math::Vector::new(-(3.0f32.sqrt()) / 2.0, 0.0, -0.5)
		.normalized()
		.expect("unit travel");

	for (travel, weight) in [
		(-math::UnitVector::z_axis(), 1.0),
		(oblique, 0.5),
		(math::UnitVector::z_axis(), 0.0),
	] {
		let light = run_fog_light(&fog, &[sun(travel)], fog_light_depth(5.0), None);
		let expected = unblinded * weight;
		assert!(
			// The march pixel's ray leans a little off the view axis, which moves the oblique sun's facing by under 1%.
			(light[0] - expected).abs() <= unblinded * 1e-2,
			"Blinds weighed the sun's fog light wrong. The most likely cause is a facing taken from the wrong direction: got {}, expected {expected}",
			light[0]
		);
	}
}

/// Verifies a shadowed sun lights the fog only where its shadow map leaves it lit: fully with no occluder, and not at
/// all with one above every texel.
#[test]
pub(super) fn fog_light_of_a_shadowed_sun_follows_its_shadow_map() {
	let density = 0.1;
	let sun = fog_light_sun(10.0, -math::UnitVector::z_axis(), true);
	// An orthographic cascade, in columns, that holds the view axis's first 10 m: x across it, z down it, and every point
	// at a depth of 0.5.
	let view_projection = [
		0.1, 0.0, 0.0, 0.0, //
		0.0, 0.0, 0.0, 0.0, //
		0.0, 0.1, 0.0, 0.0, //
		0.0, -0.5, 0.5, 1.0,
	];
	let shadows = |stored_depth| {
		Some(FogLightShadows {
			view_projection,
			stored_depth,
		})
	};
	let fog = uniform_fog(density, 0.0, 8);

	let lit = run_fog_light(&fog, &[sun], fog_light_depth(5.0), shadows(0.0));
	let shadowed = run_fog_light(&fog, &[sun], fog_light_depth(5.0), shadows(1.0));

	let expected = 10.0 * henyey_greenstein(0.0, 1.0) * (1.0 - (-density * 5.0f32).exp());
	assert_rgba_close(lit, [expected, expected, expected, lit[3]], expected * 1e-3);
	assert_rgba_close(shadowed, [0.0, 0.0, 0.0, shadowed[3]], 1e-6);
}

/// Verifies the march's estimate of a point light's light in the fog matches the scattering integral.
#[test]
pub(super) fn fog_light_of_a_point_light_matches_the_scattering_integral() {
	use math::{Point, UnitVector};

	let density = 0.05;
	let anisotropy = 0.3;
	let light = uploaded_light(
		light_cluster_fixture_light(false),
		Point::new(1.0, 0.0, 4.0),
		UnitVector::z_axis(),
	);

	let marched = run_fog_light(&uniform_fog(density, anisotropy, 64), &[light], fog_light_depth(8.0), None);

	let expected = reference_local_fog_light([1.0, 0.0, 4.0], 100.0, density, anisotropy, 8.0, |_| 1.0);
	assert!(
		(marched[0] - expected).abs() <= expected * 0.02,
		"The march's point light estimate is off. The most likely cause is a wrong equi-angular weight: marched {marched:?}, expected {expected}"
	);
}

/// Verifies a cone light lights only the fog inside its cone: a cone above the view axis pointing down at it matches
/// the scattering integral with its angular falloff, and one pointing up lights nothing.
#[test]
pub(super) fn fog_light_of_a_cone_light_stays_inside_its_cone() {
	use math::{Point, UnitVector};

	let density = 0.05;
	let apex = Point::new(0.0, 2.0, 4.0);
	let fog = uniform_fog(density, 0.0, 64);
	let down = uploaded_light(light_cluster_fixture_light(true), apex, -UnitVector::y_axis());
	let up = uploaded_light(light_cluster_fixture_light(true), apex, UnitVector::y_axis());

	let marched = run_fog_light(&fog, &[down], fog_light_depth(8.0), None);
	let away = run_fog_light(&fog, &[up], fog_light_depth(8.0), None);

	// The fixture cone's inner and outer half angles are 15° and 30°.
	let (inner, outer) = (15f32.to_radians().cos(), 30f32.to_radians().cos());
	let expected = reference_local_fog_light([0.0, 2.0, 4.0], 100.0, density, 0.0, 8.0, |direction| {
		((-direction[1] - outer) / (inner - outer)).clamp(0.0, 1.0)
	});
	assert!(
		(marched[0] - expected).abs() <= expected * 0.03,
		"The march's cone light estimate is off. The most likely cause is a wrong cone clip: marched {marched:?}, expected {expected}"
	);
	assert_rgba_close(away, [0.0, 0.0, 0.0, away[3]], 1e-6);
}

/// Runs the three passes that build a frame's mesh work over `phases`, each a raster phase's listed instances as
/// their meshlet counts, or `None` for one that is hidden. Instances are numbered in the order they are listed.
///
/// Returns the work buffer's items, its ranges' first items and workgroup counts, and the dispatch records, of a
/// work buffer with room for `capacity` items after its ranges.
pub(super) fn build_mesh_work(phases: [&[Option<u32>]; 6], capacity: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
	use super::super::geometry::mesh_dispatch::RANGE_LANES;
	use super::super::layout::shader_data::MESH_INSTANCE_FLAG_HIDDEN;

	const GROUP: usize = 32;
	// Three words of indirect dispatch for each work range, two header words of which each range takes.
	const DISPATCH_WORDS: usize = WORK_HEADER / 2 * 3;
	let count = asset!("work-count.besl");
	let ranges = asset!("work-ranges.besl");
	let scatter = asset!("work-scatter.besl");

	let instances = phases.iter().map(|phase| phase.len()).sum::<usize>();
	let mut mesh_instances = count.array_buffer(MESH_INSTANCES, instances.max(1));
	let mut primitive_lods = count.array_buffer(PRIMITIVE_LODS, instances.max(1));
	// Each phase's entries, padded to whole groups with empty ones.
	let mut list = Vec::new();
	let mut phase_ends = [0; 6];
	for (phase, listed) in phases.into_iter().enumerate() {
		for &meshlets in listed {
			let instance = list.iter().filter(|&&entry| entry != u32::MAX).count();
			// Every instance draws a level of its own, which holds its meshlets.
			let flags = if meshlets.is_some() { 0 } else { MESH_INSTANCE_FLAG_HIDDEN };
			mesh_instances
				.write(Place::from(instance).member("level"), Value::U32(instance as u32 | flags))
				.expect("listed mesh level");
			primitive_lods
				.write(
					Place::from(instance).member("meshlet_count"),
					Value::U32(meshlets.unwrap_or(77)),
				)
				.expect("listed level meshlets");
			list.push(instance as u32);
		}
		list.resize(list.len().next_multiple_of(GROUP), u32::MAX);
		phase_ends[phase] = (list.len() / GROUP) as u32;
	}
	let groups = list.len() / GROUP;
	let mut instance_list = count.array_buffer("instance_list", list.len().max(1));
	for (entry, &instance) in list.iter().enumerate() {
		instance_list.write(entry, Value::U32(instance)).expect("instance list entry");
	}
	let mut entry_items = count.array_buffer("entry_items", list.len().max(1));
	let mut group_items = count.array_buffer("group_items", groups.max(1));
	let capacity = capacity + WORK_HEADER as u32;
	let mut work_items = ranges.array_buffer("work_items", capacity as usize);
	let mut work_dispatches = ranges.array_buffer("work_dispatches", DISPATCH_WORDS);
	let group_lanes = |group: usize| -> [Lane; GROUP] {
		std::array::from_fn(|lane| Lane {
			thread_idx: lane as u32,
			threadgroup_position: group as u32,
			..Lane::default()
		})
	};

	let mut push_constant = count.push_constant_buffer();
	push_constant
		.write("entry_count", Value::U32(list.len() as u32))
		.expect("count entries");
	for group in 0..groups {
		let mut descriptors = count.bindings();
		descriptors.bind_buffer(MESH_INSTANCES, &mut mesh_instances);
		descriptors.bind_buffer(PRIMITIVE_LODS, &mut primitive_lods);
		descriptors.bind_buffer("instance_list", &mut instance_list);
		descriptors.bind_buffer("entry_items", &mut entry_items);
		descriptors.bind_buffer("group_items", &mut group_items);
		descriptors.bind_push_constant(&mut push_constant);
		run_workgroup(&count, descriptors, &group_lanes(group));
	}

	let mut push_constant = ranges.push_constant_buffer();
	let ends = [
		"opaque_end",
		"masked_end",
		"double_sided_end",
		"double_sided_masked_end",
		"transparent_end",
		"impostor_end",
	];
	for (member, end) in ends.into_iter().zip(phase_ends) {
		push_constant.write(member, Value::U32(end)).expect("phase end");
	}
	push_constant
		.write("capacity", Value::U32(capacity))
		.expect("ranges capacity");
	let mut descriptors = ranges.bindings();
	descriptors.bind_buffer("group_items", &mut group_items);
	descriptors.bind_buffer("work_items", &mut work_items);
	descriptors.bind_buffer("work_dispatches", &mut work_dispatches);
	descriptors.bind_push_constant(&mut push_constant);
	let range_lanes: [_; RANGE_LANES as usize] = std::array::from_fn(|lane| Lane {
		thread_idx: lane as u32,
		..Lane::default()
	});
	run_workgroup(&ranges, descriptors, &range_lanes);

	let mut push_constant = scatter.push_constant_buffer();
	push_constant
		.write("entry_count", Value::U32(list.len() as u32))
		.expect("scatter entries");
	push_constant
		.write("capacity", Value::U32(capacity))
		.expect("scatter capacity");
	for group in 0..groups {
		let mut descriptors = scatter.bindings();
		descriptors.bind_buffer("instance_list", &mut instance_list);
		descriptors.bind_buffer("entry_items", &mut entry_items);
		descriptors.bind_buffer("group_items", &mut group_items);
		descriptors.bind_buffer("work_items", &mut work_items);
		descriptors.bind_push_constant(&mut push_constant);
		run_workgroup(&scatter, descriptors, &group_lanes(group));
	}

	let read = |buffer: &Buffer, length: usize| (0..length).map(|index| read_u32(buffer, index)).collect::<Vec<_>>();
	let work = read(&work_items, capacity as usize);
	// The ranges name items by their place in the buffer, so they are returned from the first item instead.
	let ranges = work[..WORK_HEADER]
		.chunks(2)
		.flat_map(|range| [range[0] - WORK_HEADER as u32, range[1]])
		.collect();
	(work[WORK_HEADER..].to_vec(), ranges, read(&work_dispatches, DISPATCH_WORDS))
}

/// Returns a white local light of 100 cd, which reaches 10 m at an exposure of 1/1024.
pub(super) fn light_cluster_fixture_light(cone: bool) -> crate::rendering::lighting::lights::Lights {
	use crate::rendering::lighting::lights::{ConeLight, LightColor, Lights, PhotometricIntensity, PointLight};

	let color = LightColor::LinearSrgb([1.0, 1.0, 1.0]);
	let intensity = PhotometricIntensity::LuminousIntensity {
		candela: 100.0,
		reference_distance_m: 1.0,
	};
	if cone {
		Lights::Cone(
			ConeLight::new(
				color,
				intensity,
				math::Degrees::new(15.0).to_radians(),
				math::Degrees::new(30.0).to_radians(),
			)
			.expect("physical cone light"),
		)
	} else {
		Lights::Point(PointLight::new(color, intensity).expect("physical point light"))
	}
}

/// Runs the light-cluster pass for one cluster, seen by [`fixture_camera`] at an aspect ratio of one, and returns its
/// first two mask words.
pub(super) fn run_light_clusters(
	lights: &[super::super::layout::shader_data::LightData],
	exposure: f32,
	cluster: u32,
) -> [u32; 2] {
	let program = asset!("light-clusters.besl");
	let parameters = super::super::layout::shader_data::LightClusterParameters::from(fixture_camera(1.0));
	let mut cluster_parameters = program.buffer("light_cluster_parameters");
	for (field, value) in [
		("view", Value::Mat4x3F(bytemuck::cast(parameters.view))),
		("edge_slopes", Value::Vec2F(parameters.edge_slopes)),
		("near", Value::F32(parameters.near)),
		("depth_slice_scale", Value::F32(parameters.depth_slice_scale)),
	] {
		cluster_parameters.write(field, value).expect("light cluster parameter");
	}
	let mut lighting = light_table(&program, lights, exposure);
	let mut masks = program.buffer("light_cluster_masks");
	let lanes: [Lane; 32] = std::array::from_fn(|lane| Lane {
		thread_idx: lane as u32,
		threadgroup_position: cluster,
		..Lane::default()
	});
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("lighting_data", &mut lighting);
	descriptors.bind_buffer("light_cluster_parameters", &mut cluster_parameters);
	descriptors.bind_buffer("light_cluster_masks", &mut masks);
	run_workgroup(&program, descriptors, &lanes);
	let base = cluster as usize * super::super::layout::LIGHT_CLUSTER_MASK_WORDS;
	[read_u32(&masks, base), read_u32(&masks, base + 1)]
}

/// Returns the index of the cluster at a column, row, and depth slice.
pub(super) fn light_cluster_index(column: u32, row: u32, slice: u32) -> u32 {
	use super::super::layout::{LIGHT_CLUSTER_COLUMNS, LIGHT_CLUSTER_ROWS};

	(slice * LIGHT_CLUSTER_ROWS + row) * LIGHT_CLUSTER_COLUMNS + column
}

/// Verifies each cluster holds exactly the local lights whose reach touches it, with one bit per light-table entry, and
/// never a directional light, which material evaluation lights every pixel with before it reads its cluster.
#[test]
pub(super) fn light_clusters_hold_the_lights_whose_reach_touches_them() {
	use math::{Point, UnitVector};

	use crate::rendering::lighting::lights::{DirectionalLight, LightColor, Lights, PhotometricIntensity};

	let forward = UnitVector::z_axis();
	let sun = Lights::Direction(
		DirectionalLight::new(
			LightColor::LinearSrgb([1.0, 1.0, 1.0]),
			PhotometricIntensity::Illuminance {
				lux: 100_000.0,
				measurement_distance_m: 1.0,
			},
		)
		.expect("physical directional light"),
	);
	// In front of the camera, 20 m away.
	let in_front = uploaded_light(light_cluster_fixture_light(false), Point::new(0.0, 0.0, 20.0), forward);
	let mut lights = vec![
		in_front,
		// Behind the camera, 20 m away.
		uploaded_light(light_cluster_fixture_light(false), Point::new(0.0, 0.0, -20.0), forward),
		uploaded_light(sun, Point::origin(), -UnitVector::y_axis()),
		// Cones 5 m behind the camera, facing away from and toward the view.
		uploaded_light(light_cluster_fixture_light(true), Point::new(0.0, 0.0, -5.0), -forward),
		uploaded_light(light_cluster_fixture_light(true), Point::new(0.0, 0.0, -5.0), forward),
	];
	// Lights without reach fill the rest of the first mask word, so the last light, in front again, lands in the second
	// word.
	lights.resize(40, super::super::layout::shader_data::LightData::default());
	lights.push(in_front);

	// Slice 18 spans about 17 m to 21 m of view depth, and slice 8 spans 1 m to 1.33 m. Column 8 and row 4 sit just
	// right of and below the center of the image.
	let far_cluster = light_cluster_index(8, 4, 18);
	let near_cluster = light_cluster_index(8, 4, 8);
	// At this exposure each light reaches 10 m.
	let dim = 1.0 / 1024.0;

	assert_eq!(run_light_clusters(&lights, dim, far_cluster), [0b1, 1 << 8]);
	assert_eq!(run_light_clusters(&lights, dim, near_cluster), [0b10000, 0]);
	// At an exposure of one each light reaches 320 m, so only the cone facing away stays out of the view.
	assert_eq!(run_light_clusters(&lights, 1.0, far_cluster), [0b10011, 1 << 8]);
}

/* Directional shadow cascade fit */

pub(super) const RECEIVER_BOUNDS: &str = "receiver_bounds";
pub(super) const RECEIVER_FIT: &str = "receiver_fit";
pub(super) const CASCADE_SIZE_STEPS: &str = "cascade_size_steps";
pub(super) const DRAWN_CASCADE_VIEWS: &str = "drawn_views";
/// Pixels one depth pyramid workgroup covers on each side: sixteen threads of two pixels.
pub(super) const RECEIVER_BOUNDS_TILE: u32 = 32;
pub(super) const RECEIVER_FIT_EXTENT: u32 = 64;
pub(super) const RECEIVER_FIT_WALL_Z: f32 = 20.0;
pub(super) const RECEIVER_FIT_WALL_HEIGHT: f32 = 4.0;
