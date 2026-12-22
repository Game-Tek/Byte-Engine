//! Runs the proxy surface bake's transfer shader in the BESL VM against small scenes, with fixture closest hits in
//! place of the materials' arms.

use besl::vm::{AccelerationStructure, BottomLevelStructure, Buffer, ExecutableProgram, Instance, RayTracingPipeline};

use super::bake::ProxyTransferParameters;
use crate::rendering::lighting::lightmaps::texels::LightmapTexel;
use crate::rendering::shaders::shader_vm_test::{asset_source, compile, with_engine_modules, write_pod, write_pod_slice};

/// How far apart the fixture's texels lie, and how far above the texel its rays start.
const WIDTH: f32 = 0.5;
const REACH: f32 = 1.0;
/// What a ray does at a surface. Matches `PROXY_TRANSFER_PASSED` and its neighbors in `layouts/proxy_transfer.besl`.
const PASSED: u32 = 0;
const STOPPED: u32 = 1;
const CLEAR: u32 = 2;

fn transfer() -> ExecutableProgram {
	let builtins = besl::Builtins::new();
	compile(
		&besl::lex(&builtins, with_engine_modules(&asset_source("proxies/proxy-transfer.besl")))
			.expect("the transfer shader should link"),
	)
}

/// Returns a closest hit that reports `stop` and a surface of base color `red`, an upward normal, the footprint it was
/// handed as its occlusion, a roughness of 0.5, and a metalness of 0.25.
fn hit(stop: u32, red: f32) -> ExecutableProgram {
	let builtins = besl::Builtins::new();
	let source = format!(
		"
		use ::byte_engine::rendering::proxies::layouts::proxy_transfer::*;
		main: fn (input: StageInput, payload: ProxyTransferSurface) -> ProxyTransferSurface {{
			let read: ProxyTransferSurface = payload;
			read.stop = {stop};
			read.base_color = vec3f({red:?}, 0.0, 1.0);
			read.normal = vec3f(0.0, 1.0, 0.0);
			read.surface = vec3f(payload.footprint, 0.5, 0.25);
			return read;
		}}
		"
	);
	compile(&besl::lex(&builtins, with_engine_modules(&source)).expect("the fixture hit should link"))
}

/// A horizontal rectangle at height `y`, from `left` to `right` along x and 200 meters along z.
fn quad(y: f32, left: f32, right: f32) -> BottomLevelStructure {
	let corner = |x: f32, z: f32| [x, y, z];
	let [a, b, c, d] = [
		corner(left, -100.0),
		corner(right, -100.0),
		corner(right, 100.0),
		corner(left, 100.0),
	];
	BottomLevelStructure::new(vec![vec![[a, b, c], [a, c, d]]])
}

/// A rectangle wide enough that every ray of the fixture's texel meets it. It sits a little off center, so the
/// diagonal its two triangles share passes under none of the rays.
fn floor(y: f32) -> BottomLevelStructure {
	quad(y, -100.0 + 0.3, 100.0 + 0.3)
}

/// Traces one upward texel at the origin against `surfaces`, each with the closest hit that reads it, and returns
/// the texel's color, normal, and surface sums.
fn trace_texel(surfaces: Vec<(BottomLevelStructure, ExecutableProgram)>) -> [[f32; 4]; 3] {
	let (structures, hits): (Vec<_>, Vec<_>) = surfaces.into_iter().unzip();
	// Each surface is an instance whose one hit record runs its own hit group.
	let instances = (0..structures.len() as u32)
		.map(|index| Instance {
			transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
			custom_index: index,
			mask: 0xFF,
			hit_group_offset: index,
			bottom_level: index as usize,
		})
		.collect::<Vec<_>>();
	let record_groups = (0..hits.len() as u32).collect::<Vec<_>>();
	let scene = AccelerationStructure::new(structures, instances);
	let program = transfer();
	let pipeline = RayTracingPipeline::new(transfer(), hits).expect("the fixture hits should run in the transfer");

	let mut parameters = program.buffer("proxy_transfer_parameters");
	write_pod(
		&mut parameters,
		&ProxyTransferParameters {
			texel_count: 1,
			launch_offset: 0,
			width: WIDTH,
			reach: REACH,
		},
	);
	let mut texels = program.array_buffer("proxy_transfer_texels", 1);
	write_pod_slice(
		&mut texels,
		&[LightmapTexel {
			position: [0.0; 3],
			pixel: 0,
			normal: [0.0, 1.0, 0.0],
			offset: 0.0,
		}],
	);
	let mut color = program.array_buffer("proxy_transfer_color", 1);
	let mut normal = program.array_buffer("proxy_transfer_normal", 1);
	let mut surface = program.array_buffer("proxy_transfer_surface", 1);
	let mut descriptors = pipeline.bindings();
	descriptors.bind_buffer("proxy_transfer_parameters", &mut parameters);
	descriptors.bind_buffer("proxy_transfer_texels", &mut texels);
	descriptors.bind_buffer("proxy_transfer_color", &mut color);
	descriptors.bind_buffer("proxy_transfer_normal", &mut normal);
	descriptors.bind_buffer("proxy_transfer_surface", &mut surface);
	descriptors.bind_acceleration_structure("scene_structure", &scene);
	pipeline
		.trace_rays(&mut descriptors, &record_groups, [1, 1, 1])
		.expect("the transfer should run in the VM");
	[&color, &normal, &surface].map(|buffer: &Buffer| buffer.read_as::<[f32; 4]>(0).expect("vec4 element"))
}

/// Verifies the rays run through the proxy: a surface the simplification left below the proxy, or above it, within
/// the reach, is read by all four rays, at a footprint of the texel's width.
#[test]
fn a_texel_reads_the_surface_on_either_side_of_the_proxy() {
	for y in [-0.5, 0.5] {
		let [color, normal, surface] = trace_texel(vec![(floor(y), hit(STOPPED, 0.25))]);

		assert_eq!(color, [1.0, 0.0, 4.0, 4.0], "four rays stopped at y = {y}");
		assert_eq!(normal, [0.0, 4.0, 0.0, 0.0]);
		assert_eq!(surface, [4.0 * WIDTH, 2.0, 1.0, 0.0]);
	}
}

/// Verifies a ray runs twice the reach and no farther, so a texel doesn't record a surface the proxy doesn't stand
/// for.
#[test]
fn a_surface_beyond_the_reach_is_not_read() {
	let [color, normal, _] = trace_texel(vec![(floor(-1.5), hit(STOPPED, 1.0))]);

	assert_eq!(color[3], 0.0, "no ray stopped");
	assert_eq!(normal[3], 0.0, "no ray ended clear");
}

/// Verifies a ray goes on past a surface that doesn't stop it, such as the back of a wall, and reads the one behind.
#[test]
fn a_ray_passes_a_surface_that_does_not_stop_it() {
	let [color, normal, _] = trace_texel(vec![(floor(0.5), hit(PASSED, 1.0)), (floor(-0.5), hit(STOPPED, 0.5))]);

	assert_eq!(color, [2.0, 0.0, 4.0, 4.0], "the rays read the surface behind");
	assert_eq!(normal[3], 0.0);
}

/// Verifies a ray that only met a masked surface where it lets light through ends clear, and one that stops behind the
/// mask is covered.
#[test]
fn a_ray_through_a_mask_is_clear_unless_it_stops_behind_it() {
	let [color, normal, _] = trace_texel(vec![(floor(0.5), hit(CLEAR, 1.0))]);
	assert_eq!([color[3], normal[3]], [0.0, 4.0], "every ray ended clear");

	let [color, normal, _] = trace_texel(vec![(floor(0.5), hit(CLEAR, 1.0)), (floor(-0.5), hit(STOPPED, 1.0))]);
	assert_eq!([color[3], normal[3]], [4.0, 0.0], "every ray stopped behind the mask");
}

/// Verifies the four rays leave from different points of the texel: a surface that ends under the texel's center
/// stops the two rays on its side.
#[test]
fn a_texel_across_a_surfaces_edge_is_covered_by_the_rays_that_meet_it() {
	let [color, normal, _] = trace_texel(vec![(quad(-0.5, 0.0, 100.0), hit(STOPPED, 1.0))]);

	assert_eq!(color, [2.0, 0.0, 2.0, 2.0]);
	assert_eq!(normal[3], 0.0, "the other two rays met nothing");
}

/// Verifies a ray gives up after the eight surfaces it may pass, so stacked geometry can't hold a launch.
#[test]
fn a_ray_passes_at_most_eight_surfaces() {
	let mut surfaces = (0..9)
		.map(|layer| (floor(0.9 - layer as f32 * 0.1), hit(PASSED, 1.0)))
		.collect::<Vec<_>>();
	surfaces.push((floor(-0.5), hit(STOPPED, 1.0)));

	let [color, _, _] = trace_texel(surfaces);

	assert_eq!(color[3], 0.0, "the surface behind the ninth is not reached");
}
