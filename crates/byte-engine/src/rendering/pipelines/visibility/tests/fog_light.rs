//! Tests of light clusters, fog light, and mesh dispatch work building.

use super::*;

pub(super) fn fog_light_parameters(
	program: &ExecutableProgram,
	parameters: &super::super::render_pass::FogLightShaderParameters,
) -> besl::vm::Buffer {
	let mut buffer = program.buffer(FOG_LIGHT_PARAMETERS);
	write_pod(&mut buffer, parameters);
	buffer
}

pub(super) fn light_table(
	program: &ExecutableProgram,
	lights: &[super::super::layout::shader_data::LightData],
	exposure: f32,
) -> besl::vm::Buffer {
	let mut data: super::super::layout::shader_data::LightingData = bytemuck::Zeroable::zeroed();
	data.count = lights.len() as u32;
	data.exposure = exposure;
	data.lights[..lights.len()].copy_from_slice(lights);
	let mut lighting = program.buffer(FOG_LIGHT_LIGHTING);
	write_pod(&mut lighting, &data);
	lighting
}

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
	let lanes: [Lane; 32] = std::array::from_fn(|l| Lane {
		thread_idx: l as u32,
		threadgroup_position: tile,
		..Lane::default()
	});
	let mut d = program.bindings();
	d.bind_buffer(FOG_LIGHT_LIGHTING, &mut lighting);
	d.bind_buffer(FOG_LIGHT_PARAMETERS, &mut parameters);
	d.bind_buffer(FOG_LIGHT_TILE_MASKS, &mut masks);
	run_workgroup(&program, d, &lanes);
	read_u32(&masks, tile as usize * 32)
}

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

pub(super) fn fog_light_depth(distance: f32) -> f32 {
	let clip = fog_light_sink().view().projection() * maths_rs::Vec4f::new(0.0, 0.0, distance, 1.0);
	clip.z / clip.w
}

pub(super) struct FogLightShadows {
	pub(super) view_projection: [f32; 16],
	pub(super) stored_depth: f32,
}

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
	let mut masks = program.buffer(FOG_LIGHT_TILE_MASKS);
	masks.write(0, Value::U32((1u32 << lights.len()) - 1)).expect("tile mask");
	let mut depth_texture = Texture::from_texels(2, 2, &[[depth, 0.0, 0.0, 1.0]; 4]);
	let mut blue_noise = Texture::from_texels(1, 1, &[[0.5, 0.5, 0.0, 1.0]]);
	let mut views = program.buffer(VIEWS);
	let mut shadow_map = Texture::new_3d(4, 4, 4).expect("shadow map");
	if let Some(s) = &shadows {
		for c in 0..4 {
			views
				.write(Place::from(1 + c).member("view_projection"), Value::Mat4F(s.view_projection))
				.expect("vp");
			views
				.write(Place::from(1 + c).member("far"), Value::F32(1000.0))
				.expect("far");
			for t in 0..16 {
				shadow_map
					.write_3d([t % 4, t / 4, c as u32], [s.stored_depth, 0.0, 0.0, 1.0])
					.expect("texel");
			}
		}
	}
	let mut output = empty_image(1, 1);
	let mut d = program.bindings();
	d.bind_buffer(VIEWS, &mut views);
	d.bind_buffer(FOG_LIGHT_LIGHTING, &mut lighting);
	d.bind_buffer(FOG_LIGHT_PARAMETERS, &mut parameters);
	d.bind_buffer(FOG_LIGHT_TILE_MASKS, &mut masks);
	d.bind_texture(FOG_LIGHT_DEPTH, &mut depth_texture);
	d.bind_texture(FOG_LIGHT_BLUE_NOISE, &mut blue_noise);
	d.bind_texture(FOG_LIGHT_DIRECTIONAL_SHADOW, &mut shadow_map);
	d.bind_image(FOG_LIGHT_OUTPUT, &mut output);
	run_at(&program, &mut d, [0, 0]);
	rgba(&output, [0, 0])
}

pub(super) fn run_fog_light(
	fog: &crate::rendering::ExponentialHeightFog,
	lights: &[super::super::layout::shader_data::LightData],
	depth: f32,
	shadows: Option<FogLightShadows>,
) -> [f32; 4] {
	run_fog_light_at_exposure(fog, lights, 1.0, depth, shadows)
}

fn fog_light_sun_with_blinds(
	lux: f32,
	travel: math::UnitVector,
	shadowed: bool,
	blinds: Option<f32>,
) -> super::super::layout::shader_data::LightData {
	use crate::rendering::lighting::lights::{DirectionalLight, LightColor, Lights, PhotometricIntensity};

	let mut dir = DirectionalLight::new(
		LightColor::LinearSrgb([1.0, 1.0, 1.0]),
		PhotometricIntensity::Illuminance {
			lux,
			measurement_distance_m: 1.0,
		},
	)
	.expect("directional light");
	if let Some(b) = blinds {
		dir = dir.with_blinds(b).expect("blinds");
	}
	let shadow = if shadowed {
		super::super::shadows::shadow_selection::LightShadow::Directional { slot: 0 }
	} else {
		super::super::shadows::shadow_selection::LightShadow::None
	};
	let transform = crate::simulation::space::Transform::from_position(math::Point::origin())
		.rotation(math::orientation_from_direction(travel));
	super::super::scene::light_data(&Lights::Direction(dir), &transform, shadow, None)
}

pub(super) fn fog_light_sun(
	lux: f32,
	travel: math::UnitVector,
	shadowed: bool,
) -> super::super::layout::shader_data::LightData {
	fog_light_sun_with_blinds(lux, travel, shadowed, None)
}

pub(super) fn uniform_fog(density: f32, anisotropy: f32, samples: u32) -> crate::rendering::ExponentialHeightFog {
	use crate::rendering::{ExponentialHeightFog, FogLayer};
	ExponentialHeightFog::new(FogLayer::new(density).with_height_falloff(0.0))
		.with_anisotropy(anisotropy)
		.with_light_samples(samples)
}

pub(super) fn henyey_greenstein(g: f32, cosine: f32) -> f32 {
	(1.0 - g * g) / (4.0 * std::f32::consts::PI * (1.0 + g * g - 2.0 * g * cosine).powf(1.5))
}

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
		.map(|i| {
			let t = (i as f32 + 0.5) * step;
			let to_light = [light[0], light[1], light[2] - t];
			let sq = to_light.iter().map(|a| a * a).sum::<f32>();
			let len = sq.sqrt();
			density * (-density * t).exp() * intensity / sq
				* henyey_greenstein(anisotropy, to_light[2] / len)
				* falloff(to_light.map(|a| -a / len))
				* step
		})
		.sum()
}

#[test]
pub(super) fn fog_light_tiles_hold_the_lights_that_reach_the_fog() {
	use math::{Point, UnitVector};

	use crate::rendering::{ExponentialHeightFog, FogLayer};

	let sink = crate::rendering::Sink::new(fixture_camera(1.0), utils::Extent::square(64), 0);
	let forward = UnitVector::z_axis();
	let lights = [
		uploaded_light(light_cluster_fixture_light(false), Point::new(0.0, 0.0, 20.0), forward),
		uploaded_light(light_cluster_fixture_light(false), Point::new(0.0, 0.0, -20.0), forward),
		fog_light_sun(100_000.0, -UnitVector::y_axis(), false),
	];
	let layer = FogLayer::new(0.1).with_height_falloff(1.0);
	let around = ExponentialHeightFog::new(layer);
	let below = ExponentialHeightFog::new(layer.with_base_height(-20.0));
	let beside = ExponentialHeightFog::new(
		FogLayer::new(0.1).with_bounds(math::AABB::new(Point::new(20.0, -1.0, 15.0), Point::new(30.0, 1.0, 25.0))),
	);
	for (fog, tile, expected) in [
		(&around, [16, 9], 0b101),
		(&below, [16, 9], 0b100),
		(&beside, [16, 9], 0b100),
		(&around, [0, 9], 0b100),
	] {
		assert_eq!(run_fog_light_tiles(fog, &sink, &lights, 1.0 / 1024.0, tile), expected);
	}
}

#[test]
pub(super) fn fog_light_of_an_unshadowed_sun_is_the_closed_form() {
	let (density, lux) = (0.1, 10.0);
	let sun = fog_light_sun(lux, -math::UnitVector::z_axis(), false);
	let light = run_fog_light(&uniform_fog(density, 0.5, 1), &[sun], fog_light_depth(5.0), None);
	let expected = lux * henyey_greenstein(0.5, 1.0) * (1.0 - (-density * 5.0f32).exp());
	assert_rgba_close(light, [expected, expected, expected, (1.0f32 + 5.0).log2()], expected * 1e-3);
}

#[test]
pub(super) fn fog_light_pre_exposes_high_illuminance() {
	let (density, lux, exposure) = (0.1, 100_000.0, 1.0 / (1.2 * 32_768.0));
	let sun = fog_light_sun(lux, -math::UnitVector::z_axis(), false);
	let light = run_fog_light_at_exposure(&uniform_fog(density, 0.5, 1), &[sun], exposure, fog_light_depth(5.0), None);
	let expected = lux * exposure * henyey_greenstein(0.5, 1.0) * (1.0 - (-density * 5.0f32).exp());
	assert_rgba_close(light, [expected, expected, expected, (1.0f32 + 5.0).log2()], expected * 1e-3);
}

#[test]
pub(super) fn fog_light_of_a_sun_follows_its_blinds() {
	let density = 0.1;
	let fog = uniform_fog(density, 0.0, 1);
	let unblinded = 10.0 * henyey_greenstein(0.0, 1.0) * (1.0 - (-density * 5.0f32).exp());
	let oblique = math::Vector::new(-(3.0f32.sqrt()) / 2.0, 0.0, -0.5)
		.normalized()
		.expect("unit");

	for (travel, weight) in [
		(-math::UnitVector::z_axis(), 1.0),
		(oblique, 0.5),
		(math::UnitVector::z_axis(), 0.0),
	] {
		let light = run_fog_light(
			&fog,
			&[fog_light_sun_with_blinds(10.0, travel, false, Some(1.0))],
			fog_light_depth(5.0),
			None,
		);
		assert!((light[0] - unblinded * weight).abs() <= unblinded * 1e-2, "got {}", light[0]);
	}
}

#[test]
pub(super) fn fog_light_of_a_shadowed_sun_follows_its_shadow_map() {
	let density = 0.1;
	let sun = fog_light_sun(10.0, -math::UnitVector::z_axis(), true);
	let vp = [
		0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, -0.5, 0.5, 1.0,
	];
	let fog = uniform_fog(density, 0.0, 8);
	let lit = run_fog_light(
		&fog,
		&[sun],
		fog_light_depth(5.0),
		Some(FogLightShadows {
			view_projection: vp,
			stored_depth: 0.0,
		}),
	);
	let shadowed = run_fog_light(
		&fog,
		&[sun],
		fog_light_depth(5.0),
		Some(FogLightShadows {
			view_projection: vp,
			stored_depth: 1.0,
		}),
	);
	let expected = 10.0 * henyey_greenstein(0.0, 1.0) * (1.0 - (-density * 5.0f32).exp());
	assert_rgba_close(lit, [expected, expected, expected, lit[3]], expected * 1e-3);
	assert_rgba_close(shadowed, [0.0, 0.0, 0.0, shadowed[3]], 1e-6);
}

#[test]
pub(super) fn fog_light_of_a_point_light_matches_the_scattering_integral() {
	let (density, anisotropy) = (0.05, 0.3);
	let light = uploaded_light(
		light_cluster_fixture_light(false),
		math::Point::new(1.0, 0.0, 4.0),
		math::UnitVector::z_axis(),
	);
	let marched = run_fog_light(&uniform_fog(density, anisotropy, 64), &[light], fog_light_depth(8.0), None);
	let expected = reference_local_fog_light([1.0, 0.0, 4.0], 100.0, density, anisotropy, 8.0, |_| 1.0);
	assert!(
		(marched[0] - expected).abs() <= expected * 0.02,
		"marched {marched:?}, expected {expected}"
	);
}

#[test]
pub(super) fn fog_light_of_a_cone_light_stays_inside_its_cone() {
	use math::{Point, UnitVector};

	let (density, apex) = (0.05, Point::new(0.0, 2.0, 4.0));
	let fog = uniform_fog(density, 0.0, 64);
	let down = uploaded_light(light_cluster_fixture_light(true), apex, -UnitVector::y_axis());
	let up = uploaded_light(light_cluster_fixture_light(true), apex, UnitVector::y_axis());
	let marched = run_fog_light(&fog, &[down], fog_light_depth(8.0), None);
	let away = run_fog_light(&fog, &[up], fog_light_depth(8.0), None);
	let (inner, outer) = (15f32.to_radians().cos(), 30f32.to_radians().cos());
	let expected = reference_local_fog_light([0.0, 2.0, 4.0], 100.0, density, 0.0, 8.0, |dir| {
		((-dir[1] - outer) / (inner - outer)).clamp(0.0, 1.0)
	});
	assert!(
		(marched[0] - expected).abs() <= expected * 0.03,
		"marched {marched:?}, expected {expected}"
	);
	assert_rgba_close(away, [0.0, 0.0, 0.0, away[3]], 1e-6);
}

/// Builds the work of the first `N` raster phases, leaving the ones after them empty.
pub(super) fn build_mesh_work<const N: usize>(phases: [&[Option<u32>]; N], capacity: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
	let positioned: [Vec<Option<(u32, [f32; 3])>>; N] =
		phases.map(|phase| phase.iter().map(|m| m.map(|count| (count, [0.0; 3]))).collect());
	let slices: [&[Option<(u32, [f32; 3])>]; N] = std::array::from_fn(|i| positioned[i].as_slice());
	build_mesh_work_with_positions(slices, [0.0; 3], capacity)
}

pub(super) fn build_mesh_work_with_positions<const N: usize>(
	phases: [&[Option<(u32, [f32; 3])>]; N],
	camera_eye: [f32; 3],
	capacity: u32,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
	use super::super::geometry::mesh_dispatch::{RANGE_LANES, WORK_BUCKETS};
	use super::super::layout::shader_data::MESH_INSTANCE_FLAG_HIDDEN;

	const GROUP: usize = 128;
	const DISPATCH_WORDS: usize = WORK_HEADER / 2 * 3;
	let (count, ranges, scatter) = (
		asset!("work-count.besl"),
		asset!("work-ranges.besl"),
		asset!("work-scatter.besl"),
	);
	let instances = phases.iter().map(|p| p.len()).sum::<usize>();
	let mut mesh_instances = count.array_buffer(MESH_INSTANCES, instances.max(1));
	let mut primitive_lods = count.array_buffer(PRIMITIVE_LODS, instances.max(1));
	let mut list = Vec::new();
	let mut phase_ends = [0; WORK_HEADER / 4];
	for (phase, listed) in phases.into_iter().enumerate() {
		for &entry in listed {
			let inst = list.iter().filter(|&&e| e != u32::MAX).count();
			let flags = if entry.is_some() { 0 } else { MESH_INSTANCE_FLAG_HIDDEN };
			let (meshlets, pos) = entry.unwrap_or((77, [0.0; 3]));
			mesh_instances
				.write(Place::from(inst).member("level"), Value::U32(inst as u32 | flags))
				.expect("level");
			mesh_instances
				.write(
					Place::from(inst).member("model"),
					Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, pos[0], pos[1], pos[2]]),
				)
				.expect("model");
			primitive_lods
				.write(Place::from(inst).member("meshlet_count"), Value::U32(meshlets))
				.expect("meshlets");
			list.push(inst as u32);
		}
		list.resize(list.len().next_multiple_of(GROUP), u32::MAX);
		phase_ends[phase..].fill((list.len() / GROUP) as u32);
	}
	let groups = list.len() / GROUP;
	let mut instance_list = count.array_buffer("instance_list", list.len().max(1));
	write_pod_slice(&mut instance_list, &list);
	let mut entry_items = count.array_buffer("entry_items", list.len().max(1));
	let mut group_items = count.array_buffer("group_items", (groups * WORK_BUCKETS).max(1));
	let capacity = capacity + WORK_HEADER as u32;
	let mut work_items = ranges.array_buffer("work_items", capacity as usize);
	let mut work_dispatches = ranges.array_buffer("work_dispatches", DISPATCH_WORDS);
	let group_lanes = |g: usize| -> [Lane; GROUP] {
		std::array::from_fn(|l| Lane {
			thread_idx: l as u32,
			threadgroup_position: g as u32,
			..Lane::default()
		})
	};

	let mut pc = count.push_constant_buffer();
	pc.write("entry_count", Value::U32(list.len() as u32)).expect("entry_count");
	pc.write("camera_x", Value::F32(camera_eye[0])).expect("camera_x");
	pc.write("camera_y", Value::F32(camera_eye[1])).expect("camera_y");
	pc.write("camera_z", Value::F32(camera_eye[2])).expect("camera_z");
	for g in 0..groups {
		let mut d = count.bindings();
		for (n, b) in [
			(MESH_INSTANCES, &mut mesh_instances),
			(PRIMITIVE_LODS, &mut primitive_lods),
			("instance_list", &mut instance_list),
			("entry_items", &mut entry_items),
			("group_items", &mut group_items),
		] {
			d.bind_buffer(n, b);
		}
		d.bind_push_constant(&mut pc);
		run_workgroup(&count, d, &group_lanes(g));
	}

	let mut pc = ranges.push_constant_buffer();
	for (m, end) in [
		"opaque_end",
		"masked_end",
		"double_sided_end",
		"double_sided_masked_end",
		"transparent_end",
		"impostor_end",
		"marked_solid_end",
		"marked_masked_end",
		"marked_impostor_end",
	]
	.into_iter()
	.zip(phase_ends)
	{
		pc.write(m, Value::U32(end)).expect(m);
	}
	pc.write("capacity", Value::U32(capacity)).expect("capacity");
	let mut d = ranges.bindings();
	for (n, b) in [
		("group_items", &mut group_items),
		("work_items", &mut work_items),
		("work_dispatches", &mut work_dispatches),
	] {
		d.bind_buffer(n, b);
	}
	d.bind_push_constant(&mut pc);
	let range_lanes: [_; RANGE_LANES as usize] = std::array::from_fn(|l| Lane {
		thread_idx: l as u32,
		..Lane::default()
	});
	run_workgroup(&ranges, d, &range_lanes);

	let mut pc = scatter.push_constant_buffer();
	pc.write("entry_count", Value::U32(list.len() as u32)).expect("entry_count");
	pc.write("capacity", Value::U32(capacity)).expect("capacity");
	for g in 0..groups {
		let mut d = scatter.bindings();
		for (n, b) in [
			("instance_list", &mut instance_list),
			("entry_items", &mut entry_items),
			("group_items", &mut group_items),
			("work_items", &mut work_items),
		] {
			d.bind_buffer(n, b);
		}
		d.bind_push_constant(&mut pc);
		run_workgroup(&scatter, d, &group_lanes(g));
	}

	let read = |buf: &Buffer, len: usize| (0..len).map(|i| read_u32(buf, i)).collect::<Vec<_>>();
	let work = read(&work_items, capacity as usize);
	let ranges = work[..WORK_HEADER]
		.chunks(2)
		.flat_map(|r| [r[0] - WORK_HEADER as u32, r[1]])
		.collect();
	(work[WORK_HEADER..].to_vec(), ranges, read(&work_dispatches, DISPATCH_WORDS))
}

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
			.expect("cone"),
		)
	} else {
		Lights::Point(PointLight::new(color, intensity).expect("point"))
	}
}

pub(super) fn run_light_clusters(
	lights: &[super::super::layout::shader_data::LightData],
	exposure: f32,
	cluster: u32,
) -> [u32; 2] {
	let program = asset!("light-clusters.besl");
	let parameters = super::super::layout::shader_data::LightClusterParameters::from(fixture_camera(1.0));
	let mut cluster_parameters = program.buffer("light_cluster_parameters");
	write_pod(&mut cluster_parameters, &parameters);
	let mut lighting = light_table(&program, lights, exposure);
	let mut masks = program.buffer("light_cluster_masks");
	let lanes: [Lane; 32] = std::array::from_fn(|l| Lane {
		thread_idx: l as u32,
		threadgroup_position: cluster,
		..Lane::default()
	});
	let mut d = program.bindings();
	d.bind_buffer("lighting_data", &mut lighting);
	d.bind_buffer("light_cluster_parameters", &mut cluster_parameters);
	d.bind_buffer("light_cluster_masks", &mut masks);
	run_workgroup(&program, d, &lanes);
	let base = cluster as usize * super::super::layout::LIGHT_CLUSTER_MASK_WORDS;
	[read_u32(&masks, base), read_u32(&masks, base + 1)]
}

pub(super) fn light_cluster_index(column: u32, row: u32, slice: u32) -> u32 {
	use super::super::layout::{LIGHT_CLUSTER_COLUMNS, LIGHT_CLUSTER_ROWS};
	(slice * LIGHT_CLUSTER_ROWS + row) * LIGHT_CLUSTER_COLUMNS + column
}

#[test]
pub(super) fn light_clusters_hold_the_lights_whose_reach_touches_them() {
	use math::{Point, UnitVector};
	let forward = UnitVector::z_axis();
	let in_front = uploaded_light(light_cluster_fixture_light(false), Point::new(0.0, 0.0, 20.0), forward);
	let mut lights = vec![
		in_front,
		uploaded_light(light_cluster_fixture_light(false), Point::new(0.0, 0.0, -20.0), forward),
		fog_light_sun(100_000.0, -UnitVector::y_axis(), false),
		uploaded_light(light_cluster_fixture_light(true), Point::new(0.0, 0.0, -5.0), -forward),
		uploaded_light(light_cluster_fixture_light(true), Point::new(0.0, 0.0, -5.0), forward),
	];
	lights.resize(40, super::super::layout::shader_data::LightData::default());
	lights.push(in_front);

	let (far, near, dim) = (light_cluster_index(8, 4, 18), light_cluster_index(8, 4, 8), 1.0 / 1024.0);
	assert_eq!(run_light_clusters(&lights, dim, far), [0b1, 1 << 8]);
	assert_eq!(run_light_clusters(&lights, dim, near), [0b10000, 0]);
	assert_eq!(run_light_clusters(&lights, 1.0, far), [0b10011, 1 << 8]);
}

pub(super) const RECEIVER_BOUNDS: &str = "receiver_bounds";
pub(super) const RECEIVER_FIT: &str = "receiver_fit";
pub(super) const CASCADE_SIZE_STEPS: &str = "cascade_size_steps";
pub(super) const DRAWN_CASCADE_VIEWS: &str = "drawn_views";
pub(super) const RECEIVER_BOUNDS_TILE: u32 = 32;
pub(super) const RECEIVER_FIT_EXTENT: u32 = 64;
pub(super) const RECEIVER_FIT_WALL_Z: f32 = 20.0;
pub(super) const RECEIVER_FIT_WALL_HEIGHT: f32 = 4.0;

/// Executes `shadow-work-count`, `shadow-work-ranges`, and `shadow-work-scatter` in the BESL VM and verifies that:
/// - out-of-frustum instances and casters narrower than `minimum_caster_extent` produce zero work items,
/// - transparent phase instances are skipped completely,
/// - shadow-view coarser LOD selection compacts large fine-LOD instances down to their coarser meshlet count, and
/// - the camera work prefix `[0..shadow_header]` is never overwritten.
#[test]
pub(super) fn shadow_work_culls_by_frustum_extent_transparent_and_shadow_lod() {
	use super::super::geometry::mesh_dispatch::{RANGE_LANES, SHADOW_WORK_HEADER, SHADOW_WORK_RANGES};

	const GROUP: usize = 128;
	const SHADOW_HEADER: u32 = 32;
	const SHADOW_ITEMS: u32 = 64;
	const TOTAL_CAPACITY: u32 = SHADOW_HEADER + SHADOW_WORK_HEADER as u32 + SHADOW_ITEMS;
	const DISPATCH_WORDS: usize = SHADOW_WORK_RANGES * 3;

	let (count, ranges, scatter) = (
		asset!("shadow-work-count.besl"),
		asset!("shadow-work-ranges.besl"),
		asset!("shadow-work-scatter.besl"),
	);

	// 5 instances across opaque (0..4) and transparent (4):
	// 0: visible large caster with 64 fine meshlets and a coarser shadow LOD with 3 meshlets (error = 0.001)
	// 1: out-of-frustum caster at x = 50.0 (culled)
	// 2: tiny caster inside frustum with caster_radius = 0.01 (culled by minimum_caster_extent = 0.1)
	// 3: visible shared caster with 2 meshlets (kept)
	// 4: transparent caster inside frustum (skipped because transparent never casts shadows)
	let mut mesh_instances = count.array_buffer(MESH_INSTANCES, 8);
	let mut primitive_lods = count.array_buffer(PRIMITIVE_LODS, 8);
	let write_inst = |buf: &mut Buffer, idx: usize, level: u32, pos: [f32; 3]| {
		buf.write(Place::from(idx).member("level"), Value::U32(level))
			.expect("level");
		buf.write(Place::from(idx).member("surface"), Value::Vec2U([0, 0]))
			.expect("surface");
		buf.write(
			Place::from(idx).member("model"),
			Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, pos[0], pos[1], pos[2]]),
		)
		.expect("model");
	};
	let write_lod = |buf: &mut Buffer, idx: usize, radius: f32, caster_radius: f32, meshlets: u32, error: f32, coarser: u32| {
		buf.write(
			Place::from(idx).member("bounds_min_radius"),
			Value::Vec4F([-radius, -radius, -radius, radius]),
		)
		.expect("bounds_min_radius");
		buf.write(
			Place::from(idx).member("bounds_extent_caster"),
			Value::Vec4F([radius * 2.0, radius * 2.0, radius * 2.0, caster_radius]),
		)
		.expect("bounds_extent_caster");
		buf.write(Place::from(idx).member("meshlet_count"), Value::U32(meshlets))
			.expect("meshlet_count");
		buf.write(Place::from(idx).member("error"), Value::F32(error))
			.expect("error");
		buf.write(Place::from(idx).member("coarser"), Value::U32(coarser))
			.expect("coarser");
	};

	write_inst(&mut mesh_instances, 0, 0, [0.0, 0.0, 0.5]);
	write_inst(&mut mesh_instances, 1, 1, [50.0, 0.0, 0.5]);
	write_inst(&mut mesh_instances, 2, 2, [0.0, 0.0, 0.5]);
	write_inst(&mut mesh_instances, 3, 3, [0.0, 0.0, 0.5]);
	write_inst(&mut mesh_instances, 4, 4, [0.0, 0.0, 0.5]);

	// LOD 0 steps to coarser LOD 5 (3 meshlets, error 0.001 <= allowed).
	write_lod(&mut primitive_lods, 0, 0.5, 0.5, 64, 0.0, 5);
	write_lod(&mut primitive_lods, 5, 0.5, 0.5, 3, 0.001, NO_COARSER_LEVEL);
	write_lod(&mut primitive_lods, 1, 0.5, 0.5, 4, 0.0, NO_COARSER_LEVEL);
	write_lod(&mut primitive_lods, 2, 0.01, 0.01, 4, 0.0, NO_COARSER_LEVEL);
	write_lod(&mut primitive_lods, 3, 0.5, 0.5, 2, 0.0, NO_COARSER_LEVEL);
	write_lod(&mut primitive_lods, 4, 0.5, 0.5, 5, 0.0, NO_COARSER_LEVEL);

	// Phase layout: group 0 = opaque (instances 0..4), group 1 = transparent (instance 4).
	let mut list = vec![u32::MAX; GROUP * 2];
	list[0] = 0;
	list[1] = 1;
	list[2] = 2;
	list[3] = 3;
	list[GROUP] = 4;
	let phase_ends = [1u32, 1, 1, 1, 2, 2];

	let mut instance_list = count.array_buffer("instance_list", list.len());
	write_pod_slice(&mut instance_list, &list);
	let mut entry_items = count.array_buffer("entry_items", list.len());
	let mut group_items = count.array_buffer("group_items", 2);
	let mut work_items = ranges.array_buffer("work_items", TOTAL_CAPACITY as usize);
	// Fill camera prefix `[0..SHADOW_HEADER]` with a sentinel to confirm shadow work never touches it.
	let mut initial_work = vec![0u32; TOTAL_CAPACITY as usize];
	initial_work[..SHADOW_HEADER as usize].fill(0xCAFE_BABE);
	write_pod_slice(&mut work_items, &initial_work);
	let mut shadow_dispatches = ranges.array_buffer("shadow_dispatches", DISPATCH_WORDS);

	let mut views = count.buffer(VIEWS);
	views
		.write(Place::from(1).member("view_projection"), Value::Mat4F(IDENTITY_MATRIX))
		.expect("vp");
	views
		.write(
			Place::from(1).member("inverse_view"),
			Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
		)
		.expect("inv");
	let mut frame = count.buffer(FRAME);
	frame
		.write("shadow_level_error", Value::F32(2.0))
		.expect("shadow_level_error");

	let group_lanes = |g: usize| -> [Lane; GROUP] {
		std::array::from_fn(|l| Lane {
			thread_idx: l as u32,
			threadgroup_position: g as u32,
			..Lane::default()
		})
	};

	let mut pc = count.push_constant_buffer();
	pc.write("entry_count", Value::U32(list.len() as u32)).expect("entry_count");
	pc.write("transparent_start", Value::U32(phase_ends[3])).expect("ts");
	pc.write("transparent_end", Value::U32(phase_ends[4])).expect("te");
	pc.write("view_base", Value::U32(1)).expect("vb");
	pc.write("view_count", Value::U32(1)).expect("vc");
	pc.write("minimum_caster_extent", Value::F32(0.1)).expect("mce");
	pc.write("view_texels", Value::F32(512.0)).expect("vt");
	for g in 0..2 {
		let mut d = count.bindings();
		for (n, b) in [
			(MESH_INSTANCES, &mut mesh_instances),
			(PRIMITIVE_LODS, &mut primitive_lods),
			("instance_list", &mut instance_list),
			(VIEWS, &mut views),
			(FRAME, &mut frame),
			("entry_items", &mut entry_items),
			("group_items", &mut group_items),
		] {
			d.bind_buffer(n, b);
		}
		d.bind_push_constant(&mut pc);
		run_workgroup(&count, d, &group_lanes(g));
	}

	let mut pc = ranges.push_constant_buffer();
	for (m, end) in [
		"opaque_end",
		"masked_end",
		"double_sided_end",
		"double_sided_masked_end",
		"transparent_end",
		"impostor_end",
	]
	.into_iter()
	.zip(phase_ends)
	{
		pc.write(m, Value::U32(end)).expect(m);
	}
	pc.write("shadow_header", Value::U32(SHADOW_HEADER)).expect("sh");
	pc.write("capacity", Value::U32(TOTAL_CAPACITY)).expect("cap");
	let mut d = ranges.bindings();
	for (n, b) in [
		("group_items", &mut group_items),
		("work_items", &mut work_items),
		("shadow_dispatches", &mut shadow_dispatches),
	] {
		d.bind_buffer(n, b);
	}
	d.bind_push_constant(&mut pc);
	let range_lanes: [_; RANGE_LANES as usize] = std::array::from_fn(|l| Lane {
		thread_idx: l as u32,
		..Lane::default()
	});
	run_workgroup(&ranges, d, &range_lanes);

	let mut pc = scatter.push_constant_buffer();
	pc.write("entry_count", Value::U32(list.len() as u32)).expect("ec");
	pc.write("transparent_start", Value::U32(phase_ends[3])).expect("ts");
	pc.write("transparent_end", Value::U32(phase_ends[4])).expect("te");
	pc.write("capacity", Value::U32(TOTAL_CAPACITY)).expect("cap");
	for g in 0..2 {
		let mut d = scatter.bindings();
		for (n, b) in [
			("instance_list", &mut instance_list),
			("entry_items", &mut entry_items),
			("group_items", &mut group_items),
			("work_items", &mut work_items),
		] {
			d.bind_buffer(n, b);
		}
		d.bind_push_constant(&mut pc);
		run_workgroup(&scatter, d, &group_lanes(g));
	}

	// Camera prefix untouched.
	for i in 0..SHADOW_HEADER as usize {
		assert_eq!(read_u32(&work_items, i), 0xCAFE_BABE, "Camera word {i} modified.");
	}
	// Opaque chunks = 0 (instance 0 stepped from 64 down to 3 meshlets -> shared!), opaque shared = 1 workgroup (5 items).
	assert_eq!(read_u32(&shadow_dispatches, 0), 0, "No large chunk workgroups expected.");
	assert_eq!(read_u32(&shadow_dispatches, 3), 1, "One shared workgroup for instances 0 and 3.");
	// All other shadow phases have zero dispatches (transparent instance 4 skipped).
	for range in 2..SHADOW_WORK_RANGES {
		assert_eq!(read_u32(&shadow_dispatches, range * 3), 0, "Range {range} should be empty.");
	}
	let shared_base = read_u32(&work_items, SHADOW_HEADER as usize + 2) as usize;
	let emitted: Vec<u32> = (0..5).map(|i| read_u32(&work_items, shared_base + i)).collect();
	assert_eq!(
		emitted,
		vec![0, 1, 2, (3 << 7), (3 << 7) | 1],
		"Only surviving instances 0 (3 coarse meshlets) and 3 (2 meshlets) should scatter."
	);
	assert_eq!(
		read_u32(&work_items, shared_base + 5),
		u32::MAX,
		"Remaining lanes of the shared workgroup should be padded with EMPTY_WORK_ITEM."
	);
}
