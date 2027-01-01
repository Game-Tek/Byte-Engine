//! Executes the checked-in visibility BESL assets in the BESL VM against small fixtures, and places mesh_instances in the
//! geometry streams.

use besl::vm::{Buffer, DescriptorBindings, ExecutableProgram, Lane, MeshOutputs, Place, TaskOutputs, Texture, Value};

use super::geometry::mesh_dispatch::MeshDispatchWorkItem;
use super::geometry::{GeometryCapacity, GeometryCounts, GeometryRanges, RetiredRanges};
use super::layout::shader_data::{MESH_INSTANCE_FLAG_DEFORMED, MESH_INSTANCE_FLAG_DOUBLE_SIDED, UNBOUNDED_DEFORMATION};
use super::layout::{NO_COARSER_LEVEL, ShaderMeshletData, ShaderMeshletVertex, ShaderPrimitiveLod, VISIBILITY_KEY_SHIFT};
use super::render_pass::{
	DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL, DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL, MAX_DEPTH_PYRAMID_HEIGHT,
	MAX_DEPTH_PYRAMID_MIP_COUNT, MAX_DEPTH_PYRAMID_WIDTH, OcclusionPhase,
};
use crate::rendering::shaders::shader_vm_test::{
	IDENTITY_MATRIX, assert_rgba_close, column_major, compile, config, empty_image, rgba, run_at, write_pod, write_pod_slice,
};

const VIEWS: &str = "views";
const HALF_RESOLUTION_VIEW: &str = "half_resolution_view";
const SCREEN_VIEW: &str = "screen_view";
const GTAO_PARAMETERS: &str = "gtao_parameters";
const MESH_INSTANCES: &str = "mesh_instances";
const MATERIAL_EVALUATIONS: &str = "material_evaluations";
const MATERIAL_COUNT: &str = "material_count_buffer";
const MATERIAL_OFFSET: &str = "material_offset_buffer";
const MATERIAL_OFFSET_SCRATCH: &str = "material_offset_scratch_buffer";
const MATERIAL_DISPATCH: &str = "material_evaluation_dispatches";
const PIXEL_MAPPING: &str = "pixel_mapping_buffer";
const VISIBILITY: &str = "visibility";
/// The visibility ID's flag of a workgroup whose lanes each have a work item of their own, which `scene_records.besl`
/// spells `VISIBILITY_SHARED`.
const VISIBILITY_SHARED: u32 = 1 << (VISIBILITY_KEY_SHIFT - 1);
const LIT: &str = "lit_map";
const DIFFUSE_RADIANCE_HISTORY: &str = "diffuse_radiance_map";
const SUBSURFACE_ALBEDO: &str = "subsurface_albedo";
const MESH_DISPATCH_WORK: &str = "mesh_dispatch_work";
/// The words of ranges at the start of the work buffer, which `scene_records.besl` spells `WORK_HEADER`.
const WORK_HEADER: usize = 36;
const OCCLUSION_PYRAMID: &str = "occlusion_pyramid";
const OCCLUSION_VISIBILITY: &str = "occlusion_visibility";
const OCCLUSION_VISIBILITY_NEXT: &str = "occlusion_visibility_next";
const VERTEX_POSITIONS: &str = "vertex_positions";
const VERTEX_UVS: &str = "vertex_uvs";
const VERTEX_NORMALS: &str = "vertex_normals";
const VERTEX_INDICES: &str = "vertex_indices";
const MESHLET_TRIANGLES: &str = "meshlet_triangles";
const MESHLETS: &str = "meshlets";
const MESHLET_VERTICES: &str = "meshlet_vertices";
const PRIMITIVE_LODS: &str = "primitive_lods";
const FRAME: &str = "frame";
const KEPT_MESHLETS: &str = "kept_meshlets";
const FIXTURE_INSTANCE_INDEX: usize = 3;
/// The fixture instance's level record.
const FIXTURE_LEVEL_INDEX: usize = 2;
/// The length of the fixtures' runtime-sized instance and work tables.
const FIXTURE_TABLE_LENGTH: usize = 64;
const FIXTURE_MESHLET_INDEX: usize = 5;
const MESHLET_INSTANCE_BITS: u32 = 12;
/// Task payload words keep the view's offset into its batch above the meshlet index.
const VIEW_OFFSET_SHIFT: u32 = MESHLET_INSTANCE_BITS;
/// The task payload word that holds the workgroup's work, after the 96 words of packed 12-bit entries and group starts.
const PAYLOAD_WORK_WORD: usize = 96;
/// The first task payload word of each lane's instance, by lane.
const PAYLOAD_INSTANCES: usize = 97;
/// The first task payload word of each entry's meshlet, by entry.
const PAYLOAD_MESHLETS: usize = 129;
/// The first task payload word of each entry's level record, by entry.
const PAYLOAD_LEVELS: usize = 321;
/// The words of a multiview task payload.
const PAYLOAD_WORDS: usize = 513;
/// Compact 1-view camera task payload offsets and size (81 words = 324 bytes).
const CAMERA_PAYLOAD_GROUPS: usize = 8;
const CAMERA_PAYLOAD_WORK: usize = 16;
const CAMERA_PAYLOAD_INSTANCES: usize = 17;
const CAMERA_PAYLOAD_MESHLETS: usize = 49;
const CAMERA_PAYLOAD_WORDS: usize = 81;
const CAMERA_ENTRY_ENDS_GROUP: u32 = 128;
/// The flag of a payload's work word whose lanes each have a work item of their own.
const PAYLOAD_WORK_SHARED: u32 = 1 << 31;
/// The flag of the last 12-bit payload entry of a group.
const ENTRY_ENDS_GROUP: u32 = 1 << 11;
const TASK_WORKGROUP_SIZE: u32 = 32;
/// The threads of one mesh grid, as the mesh shaders' `.bead` files declare them.
const MESH_THREADS: u32 = 128;
const GTAO_WORKGROUP_WIDTH: u32 = 16;
const GTAO_WORKGROUP_SIZE: usize = 128;
/// The linear depth pyramid pass's workgroup.
const DEPTH_PYRAMID_WORKGROUP_WIDTH: u32 = 16;
const DEPTH_PYRAMID_WORKGROUP_HEIGHT: u32 = 16;
const DEPTH_PYRAMID_WORKGROUP_SIZE: usize = 256;
/// The images the linear depth pyramid pass writes its five mips through, from half resolution down.
const REDUCED_DEPTH_NAMES: [&str; 5] = [
	"reduced_depth_1",
	"reduced_depth_2",
	"reduced_depth_3",
	"reduced_depth_4",
	"reduced_depth_5",
];
/// The 8x8 workgroup most visibility compute passes use, such as the occlusion pyramid, the GTAO blur and upscale, the
/// sun visibility resolve, the SSGI trace and temporal passes, and the receiver bounds.
const TILE_WORKGROUP_WIDTH: u32 = 8;
const TILE_WORKGROUP_SIZE: usize = 64;

/// Parses and links one visibility shader source that production baking consumes.
///
/// Returns the program rather than its `main`, because the program owns every function it calls.
fn asset_program<'b>(builtins: &'b besl::Builtins, source: &str) -> besl::Program<'b> {
	let mut root = crate::rendering::shaders::shader_vm_test::with_engine_modules(source);
	// Baking gives every standalone shader the common helpers, such as `octahedral_encode`.
	root.add(crate::rendering::shaders::common_shader_generator::common_shader_module().to_vec());
	let program = besl::lex(builtins, root)
		.expect("Failed to link a visibility shader asset. The most likely cause is an invalid shader declaration.");
	program
		.get_main()
		.expect("Missing visibility shader main. The most likely cause is that a checked-in BESL asset is incomplete.");
	program
}

/// Reads one checked-in visibility asset's source.
macro_rules! asset_source {
	($name:literal) => {
		crate::rendering::shaders::shader_vm_test::asset_source(concat!("visibility/", $name))
	};
}

/// Compiles one checked-in visibility asset for VM execution.
macro_rules! asset {
	($name:literal) => {
		compile(&asset_program(&besl::Builtins::new(), &asset_source!($name)))
	};
}

/// Runs one workgroup with one lane per entry of `lanes`.
fn run_workgroup(program: &ExecutableProgram, mut descriptors: DescriptorBindings<'_>, lanes: &[Lane]) {
	program.run_workgroup(&mut descriptors, &config(), lanes).expect(
		"Failed to run a visibility workgroup in the BESL VM. The most likely cause is a shader regression or a missing fixture binding.",
	);
}

/// Runs the whole workgroup of `N` lanes, `width` lanes wide, that holds `pixel`.
///
/// Shaders that share a tile across their workgroup need every lane to compute any one pixel.
fn run_workgroup_containing<const N: usize>(
	program: &ExecutableProgram,
	descriptors: DescriptorBindings<'_>,
	width: u32,
	pixel: [u32; 2],
) {
	let base = [pixel[0] - pixel[0] % width, pixel[1] - pixel[1] % (N as u32 / width)];
	let lanes: [Lane; N] = std::array::from_fn(|lane| {
		let lane = lane as u32;
		Lane {
			thread_idx: lane,
			thread_id: [base[0] + lane % width, base[1] + lane / width],
			..Lane::default()
		}
	});
	run_workgroup(program, descriptors, &lanes);
}

fn read_u32(buffer: &besl::vm::Buffer, index: usize) -> u32 {
	buffer.read_as::<u32>(index).expect("VM u32 array element")
}

fn read_vec3u(buffer: &besl::vm::Buffer, index: usize) -> [u32; 3] {
	buffer.read_as::<[u32; 3]>(index).expect("VM vec3u array element")
}

fn read_vec2u16(buffer: &besl::vm::Buffer, index: usize) -> [u16; 2] {
	buffer.read_as::<[u16; 2]>(index).expect("VM vec2u16 array element")
}

/// Returns the smaller of two positive depths, ignoring zero-valued background texels.
pub(super) fn nearest_nonzero_depth(a: f32, b: f32) -> f32 {
	if a == 0.0 {
		b
	} else if b == 0.0 {
		a
	} else {
		a.min(b)
	}
}

/// Reduces one 2D single-channel image by 2x2 blocks (clamping odd edges) using `reduce` on channel 0.
pub(super) fn reduce_scalar_mip(
	source: &[[f32; 4]],
	width: u32,
	height: u32,
	reduce: fn(f32, f32) -> f32,
) -> (Vec<[f32; 4]>, u32, u32) {
	let next_width = width.div_ceil(2).max(1);
	let next_height = height.div_ceil(2).max(1);
	let at = |x: u32, y: u32| source[(y.min(height - 1) * width + x.min(width - 1)) as usize][0];
	let next = (0..next_width * next_height)
		.map(|index| {
			let (x, y) = (index % next_width * 2, index / next_width * 2);
			[
				reduce(reduce(at(x, y), at(x + 1, y)), reduce(at(x, y + 1), at(x + 1, y + 1))),
				0.0,
				0.0,
				1.0,
			]
		})
		.collect();
	(next, next_width, next_height)
}

/// Builds a 2D single-channel mip pyramid of `levels` mips from `base` (`width` texels wide), reducing each 2x2 block of
/// channel 0 with `reduce`.
pub(super) fn scalar_mip_pyramid(width: u32, base: &[[f32; 4]], levels: u32, reduce: fn(f32, f32) -> f32) -> Texture {
	let mut height = base.len() as u32 / width;
	let mut pyramid = Texture::from_texels(width, height, base);
	let (mut level, mut level_width) = (base.to_vec(), width);
	for _ in 1..levels {
		(level, level_width, height) = reduce_scalar_mip(&level, level_width, height, reduce);
		pyramid.add_mip(Texture::from_texels(level_width, height, &level));
	}
	pyramid
}

/// Returns the visibility ID a mesh stage writes for triangle `triangle` of the meshlet `lane` of the workgroup at work
/// item `key` (counted after the header) culled, as `visibility_draw_key` in `scene_records.besl` packs it.
pub(super) fn visibility_id(key: u32, shared: bool, lane: u32, triangle: u32) -> u32 {
	let shared = if shared { VISIBILITY_SHARED } else { 0 };
	(key << VISIBILITY_KEY_SHIFT) | shared | (lane << 7) | triangle
}

/// Returns the visibility ID of triangle zero of meshlet zero of `instance` under [`identity_work`]'s items, or
/// `u32::MAX`, the empty ID, for `u32::MAX`. Fixtures that place instances per pixel write these.
pub(super) fn instance_visibility(instance: u32) -> u32 {
	if instance == u32::MAX {
		return u32::MAX;
	}
	visibility_id(instance, true, 0, 0)
}

/// Creates the `mesh_dispatch_work` buffer of `program` whose item `n` after the header names meshlet zero of instance
/// `n`, for the first `instances` instances, so [`instance_visibility`] IDs decode to their instance.
pub(super) fn identity_work(program: &ExecutableProgram, instances: usize) -> Buffer {
	let mut work = program.array_buffer(MESH_DISPATCH_WORK, WORK_HEADER + instances);
	for instance in 0..instances {
		work.write(
			WORK_HEADER + instance,
			Value::U32(MeshDispatchWorkItem::new(instance as u32, 0).packed),
		)
		.expect("VM work item");
	}
	work
}

/// Verifies the visibility fragment preserves the mesh stage's visibility ID, which later compute passes decode.
#[test]
fn visibility_fragment_main_forwards_the_visibility_id() {
	let program = asset!("visibility-fragment.besl");
	let id = visibility_id(0x7_1234, true, 17, 101);

	let mut descriptors = program.bindings();
	descriptors.set_input(0, Value::U32(id));
	program.run_main(&mut descriptors).expect("visibility fragment execution");

	assert_eq!(descriptors.output(0).expect("visibility output"), Value::U32(id));
}

/// Verifies the depth copy returns the source depth under each fragment's pixel as the fragment's depth, so the
/// transparent phase's depth starts as the opaque layer's.
#[test]
fn depth_copy_returns_the_source_depth_as_the_fragment_depth() {
	let program = asset!("depth-copy.besl");
	let mut depth = Texture::from_texels(2, 1, &[[0.25, 0.0, 0.0, 1.0], [0.75, 0.0, 0.0, 1.0]]);
	for (pixel, expected) in [([0, 0], 0.25), ([1, 0], 0.75)] {
		let mut descriptors = program.bindings();
		descriptors.bind_texture("source_depth", &mut depth);
		run_at(&program, &mut descriptors, pixel);
		assert_eq!(
			descriptors.fragment_depth(),
			Some(expected),
			"The depth copied at pixel {pixel:?}"
		);
	}
}

/// Verifies every visibility pass compiles with the platform shader compiler, past BESL linking.
///
/// Each entry's settings mirror the asset's `.bead` file.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[compio::test]
async fn visibility_assets_lower_to_the_platform_shader_language() {
	let builtins = besl::Builtins::new();
	use resource_management::shader::ShaderGenerationSettings as Settings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};
	use utils::Extent;

	// The limits every visibility and shadow mesh shader's `.bead` bakes with: two full meshlets per grid.
	let mesh = || Settings::mesh(128, 252, Extent::line(128));
	let tile = || Settings::compute(Extent::square(8));
	// The surfel passes that run one thread per pool slot or scan element.
	let surfel_slots = || Settings::compute(Extent::line(256));
	// The virtual shadow map's line-shaped page passes.
	let line = || Settings::compute(Extent::line(64));
	for (name, source, settings) in [
		(
			"meshlet_task",
			asset_source!("meshlet-task.besl"),
			Settings::task(Extent::line(32), 96),
		),
		("visibility_mesh", asset_source!("visibility-mesh.besl"), mesh()),
		("masked_visibility_mesh", asset_source!("masked-visibility-mesh.besl"), mesh()),
		("shadow_mesh", asset_source!("shadow-mesh.besl"), mesh()),
		("marked", asset_source!("marked.besl"), tile()),
		("masked_shadow_mesh", asset_source!("masked-shadow-mesh.besl"), mesh()),
		(
			"impostor_visibility_mesh",
			asset_source!("impostor-visibility-mesh.besl"),
			mesh(),
		),
		("impostor_shadow_mesh", asset_source!("impostor-shadow-mesh.besl"), mesh()),
		("virtual_shadow_mesh", asset_source!("virtual-shadow-mesh.besl"), mesh()),
		(
			"masked_virtual_shadow_mesh",
			asset_source!("masked-virtual-shadow-mesh.besl"),
			mesh(),
		),
		(
			"virtual_shadow_fragment",
			asset_source!("virtual-shadow-fragment.besl"),
			Settings::fragment(),
		),
		(
			"visibility_fragment",
			asset_source!("visibility-fragment.besl"),
			Settings::fragment(),
		),
		("depth_copy", asset_source!("depth-copy.besl"), Settings::fragment()),
		// The transparent phase's forward mesh stage, which feeds the transparent uber shaders.
		("forward_mesh", asset_source!("forward-mesh.besl"), mesh()),
		("transparent_ssr_trace", asset_source!("transparent-ssr-trace.besl"), tile()),
		(
			"transparent_ssr_temporal",
			asset_source!("transparent-ssr-temporal.besl"),
			tile(),
		),
		(
			"transparent_ssr_composite",
			asset_source!("transparent-ssr-composite.besl"),
			Settings::fragment(),
		),
		("backdrop", asset_source!("backdrop.besl"), tile()),
		("shading_rate", asset_source!("shading-rate.besl"), tile()),
		("shading_rate_fill", asset_source!("shading-rate-fill.besl"), tile()),
		("shading_rate_hardware", asset_source!("shading-rate-hardware.besl"), tile()),
		(
			"material_offset",
			asset_source!("material-offset.besl"),
			Settings::compute(Extent::line(256)),
		),
		(
			"pixel_mapping",
			asset_source!("pixel-mapping.besl"),
			Settings::compute(Extent::square(16)),
		),
		(
			"hiz_base",
			asset_source!("hiz-base.besl"),
			Settings::compute(Extent::square(8)),
		),
		(
			"hiz_tail",
			asset_source!("hiz-tail.besl"),
			Settings::compute(Extent::rectangle(16, 8)),
		),
		(
			"gtao_depth_pyramid",
			asset_source!("depth-pyramid.besl"),
			Settings::compute(Extent::square(16)),
		),
		(
			"depth_pyramid_level",
			asset_source!("depth-pyramid-level.besl"),
			Settings::compute(Extent::square(8)),
		),
		(
			"depth_pyramid_tail",
			asset_source!("depth-pyramid-tail.besl"),
			Settings::compute(Extent::square(16)),
		),
		(
			"reflection_light_pyramid",
			asset_source!("reflection-light-pyramid.besl"),
			Settings::compute(Extent::square(8)),
		),
		(
			"reflection_light_pyramid_level",
			asset_source!("reflection-light-pyramid-level.besl"),
			Settings::compute(Extent::square(16)),
		),
		("contact_shadows", asset_source!("contact-shadows.besl"), tile()),
		("sun_visibility", asset_source!("sun-visibility.besl"), tile()),
		("ssgi_trace", asset_source!("ssgi-trace.besl"), tile()),
		("ssgi_temporal", asset_source!("ssgi-temporal.besl"), tile()),
		(
			"light_clusters",
			asset_source!("light-clusters.besl"),
			Settings::compute(Extent::line(super::layout::LIGHT_CLUSTER_MASK_WORDS as u32)),
		),
		(
			"decal_clusters",
			asset_source!("decal-clusters.besl"),
			Settings::compute(Extent::line(super::layout::DECAL_CLUSTER_MASK_WORDS as u32)),
		),
		(
			"fog_light_tiles",
			asset_source!("fog-light-tiles.besl"),
			Settings::compute(Extent::line(32)),
		),
		("fog_light", asset_source!("fog-light.besl"), tile()),
		(
			"directional_shadow_cascade_fit",
			asset_source!("directional-shadow-cascade-fit.besl"),
			Settings::compute(Extent::line(4)),
		),
		(
			"shadow_work_count",
			asset_source!("shadow-work-count.besl"),
			Settings::compute(Extent::line(128)),
		),
		(
			"shadow_work_ranges",
			asset_source!("shadow-work-ranges.besl"),
			Settings::compute(Extent::line(64)),
		),
		(
			"shadow_work_scatter",
			asset_source!("shadow-work-scatter.besl"),
			Settings::compute(Extent::line(128)),
		),
		("surfel_count", asset_source!("surfel-count.besl"), surfel_slots()),
		("surfel_scan_groups", asset_source!("surfel-scan-groups.besl"), surfel_slots()),
		(
			"surfel_scan_partials",
			asset_source!("surfel-scan-partials.besl"),
			surfel_slots(),
		),
		("surfel_scan_add", asset_source!("surfel-scan-add.besl"), surfel_slots()),
		("surfel_scatter", asset_source!("surfel-scatter.besl"), surfel_slots()),
		("surfel_validate", asset_source!("surfel-validate.besl"), surfel_slots()),
		(
			"surfel_trace",
			asset_source!("surfel-trace.besl"),
			Settings::compute(Extent::line(64)),
		),
		("ray_hit_sort_scan", asset_source!("ray-hit-sort-scan.besl"), surfel_slots()),
		(
			"ray_hit_sort_scatter",
			asset_source!("ray-hit-sort-scatter.besl"),
			surfel_slots(),
		),
		("surfel_integrate", asset_source!("surfel-integrate.besl"), surfel_slots()),
		(
			"surfel_allocate_hits",
			asset_source!("surfel-allocate-hits.besl"),
			Settings::compute(Extent::line(64)),
		),
		("surfel_resolve", asset_source!("surfel-resolve.besl"), tile()),
		(
			"surfel_allocate",
			asset_source!("surfel-allocate.besl"),
			Settings::compute(Extent::line(64)),
		),
		("surfel_spatial", asset_source!("surfel-spatial.besl"), tile()),
		(
			"probe_schedule",
			asset_source!("probe-schedule.besl"),
			Settings::compute(Extent::line(64)),
		),
		(
			"probe_select",
			asset_source!("probe-select.besl"),
			Settings::compute(Extent::line(1)),
		),
		(
			"probe_gather",
			asset_source!("probe-gather.besl"),
			Settings::compute(Extent::line(64)),
		),
		(
			"probe_trace",
			asset_source!("probe-trace.besl"),
			Settings::compute(Extent::line(64)),
		),
		("probe_update", asset_source!("probe-update.besl"), surfel_slots()),
		("probe_resolve", asset_source!("probe-resolve.besl"), tile()),
		("virtual_shadow_free", asset_source!("virtual-shadow-free.besl"), line()),
		(
			"virtual_shadow_invalidate",
			asset_source!("virtual-shadow-invalidate.besl"),
			line(),
		),
		("virtual_shadow_mark", asset_source!("virtual-shadow-mark.besl"), tile()),
		(
			"virtual_shadow_find_free",
			asset_source!("virtual-shadow-find-free.besl"),
			line(),
		),
		(
			"virtual_shadow_allocate",
			asset_source!("virtual-shadow-allocate.besl"),
			line(),
		),
		(
			"virtual_shadow_clear",
			asset_source!("virtual-shadow-clear.besl"),
			Settings::compute(Extent::line(256)),
		),
		(
			"virtual_shadow_hierarchy",
			asset_source!("virtual-shadow-hierarchy.besl"),
			Settings::compute(Extent::line(256)),
		),
		(
			"virtual_shadow_prepare_dynamic",
			asset_source!("virtual-shadow-prepare-dynamic.besl"),
			Settings::compute(Extent::line(256)),
		),
		(
			"virtual_shadow_cells",
			asset_source!("virtual-shadow-cells.besl"),
			Settings::compute(Extent::line(256)),
		),
		(
			"virtual_shadow_work_count",
			asset_source!("virtual-shadow-work-count.besl"),
			Settings::compute(Extent::line(128)),
		),
	] {
		let mut root = crate::rendering::shaders::shader_vm_test::with_engine_modules(&source);
		// Baking gives every standalone shader the common helpers, such as `octahedral_encode`.
		root.add(crate::rendering::shaders::common_shader_generator::common_shader_module().to_vec());
		// The bake also declares the tile threshold the material prepasses read.
		root.add(vec![super::VisibilityFeatures::default().tile_threshold_constant()]);
		let mut root = besl::lex(&builtins, root).unwrap_or_else(|error| panic!("{name} should link: {error:?}"));
		PlatformShaderCompiler::new()
			.generate(&PlatformToolchain::new(), &settings.name(name.to_string()), &mut root)
			.await
			.unwrap_or_else(|error| panic!("{name} should compile for the platform shader language: {error:?}"));
	}

	// The count and mapping passes compile other code for tile lists, so they lower at tile thresholds too.
	for threshold in [1, super::materials::features::DEFAULT_TILE_THRESHOLD, 64]
		.into_iter()
		.flat_map(|threshold| {
			[
				("material_count_tiles", asset_source!("material-count.besl")),
				("pixel_mapping_tiles", asset_source!("pixel-mapping.besl")),
			]
			.map(|shader| (threshold, shader))
		}) {
		let (threshold, (name, source)) = threshold;
		let settings = Settings::compute(Extent::square(16));
		let tiles = super::VisibilityFeatures {
			material_evaluation: super::MaterialEvaluationMode::PipelineTiles { threshold },
			..Default::default()
		};
		let mut root = crate::rendering::shaders::shader_vm_test::with_engine_modules(&source);
		root.add(crate::rendering::shaders::common_shader_generator::common_shader_module().to_vec());
		root.add(vec![tiles.tile_threshold_constant()]);
		let mut root = besl::lex(&builtins, root).unwrap_or_else(|error| panic!("{name} should link: {error:?}"));
		PlatformShaderCompiler::new()
			.generate(&PlatformToolchain::new(), &settings.name(name.to_string()), &mut root)
			.await
			.unwrap_or_else(|error| panic!("{name} should compile for the platform shader language: {error:?}"));
	}
}

/// Verifies the surfel and probe shade passes and the default hit lower to the running platform's shader language with
/// each layer in its own set, as the bake stacks them, so the closest hit's sets are the first of each shade pass's.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[compio::test]
async fn ray_tracing_shaders_lower_to_the_platform_shader_language() {
	let builtins = besl::Builtins::new();
	use resource_management::shader::ShaderGenerationSettings as Settings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	for (name, asset, settings) in [
		("surfel_shade", "visibility/surfel-shade.besl", Settings::ray_generation()),
		("probe_shade", "visibility/probe-shade.besl", Settings::ray_generation()),
		("default_hit", "visibility/default-hit.besl", Settings::closest_hit()),
	] {
		let mut root = besl::lex(
			&builtins,
			crate::rendering::shaders::shader_vm_test::with_engine_modules(
				&crate::rendering::shaders::shader_vm_test::asset_source(asset),
			),
		)
		.unwrap_or_else(|error| panic!("{name} should link: {error:?}"));
		PlatformShaderCompiler::new()
			.generate(&PlatformToolchain::new(), &settings.name(name.to_string()), &mut root)
			.await
			.unwrap_or_else(|error| panic!("{name} should compile for the platform shader language: {error:?}"));
	}
}

mod surfel_gi;
mod velocity;
mod virtual_shadows;

/// A capacity with room for exactly two [`geometry_fixture_mesh`] mesh_instances in every stream.
fn two_mesh_geometry_capacity() -> GeometryCapacity {
	GeometryCapacity {
		vertices: 200,
		deformed_vertices: 50,
		vertex_indices: 400,
		triangles: 600,
		meshlets: 8,
		levels: 4,
		skinning_vertices: 100,
		meshlet_vertices: true,
	}
}

/// A mesh that uses half of [`two_mesh_geometry_capacity`] in every stream.
fn geometry_fixture_mesh() -> GeometryCounts {
	GeometryCounts {
		vertices: 100,
		vertex_indices: 200,
		meshlet_triangles: 300,
		meshlets: 4,
		levels: 2,
		skinning_vertices: 50,
		flat_triangles: 300,
	}
}

#[test]
fn released_mesh_ranges_are_reused_once_no_frame_in_flight_reads_them() {
	let ranges = std::sync::Mutex::new(GeometryRanges::new(two_mesh_geometry_capacity()));
	let take = |counts| ranges.lock().unwrap().take(&counts);
	let first = take(geometry_fixture_mesh()).expect("the first mesh fits");
	let second = take(geometry_fixture_mesh()).expect("the second mesh fits");
	assert!(take(geometry_fixture_mesh()).is_err());

	// Frame 10 is the first that no longer draws the first mesh; earlier frames may still be on the GPU.
	let mut retired = RetiredRanges::default();
	retired.retire(first.clone(), 10);
	let completed_frame = 10 + ghi::MAX_FRAMES_IN_FLIGHT as u64;
	retired.give_back_completed(completed_frame - 1, &ranges);
	assert!(take(geometry_fixture_mesh()).is_err());
	retired.give_back_completed(completed_frame, &ranges);

	let third = take(geometry_fixture_mesh()).expect("the third mesh fits where the first was");
	assert_eq!(third, first);
	assert_ne!(third, second);
}

#[test]
fn a_mesh_one_stream_cannot_hold_takes_nothing_from_the_others() {
	let ranges = std::sync::Mutex::new(GeometryRanges::new(two_mesh_geometry_capacity()));
	let take = |counts| ranges.lock().unwrap().take(&counts);
	let too_many_meshlets = GeometryCounts {
		meshlets: 9,
		..geometry_fixture_mesh()
	};
	assert!(take(too_many_meshlets).is_err());

	// Two mesh_instances still fill every stream, so the rejected mesh left no range behind.
	assert!(take(geometry_fixture_mesh()).is_ok());
	assert!(take(geometry_fixture_mesh()).is_ok());
}

#[test]
fn deformed_and_static_vertices_occupy_disjoint_partitions() {
	let capacity = two_mesh_geometry_capacity();
	let mut ranges = GeometryRanges::new(capacity);

	let deformed_a = ranges.take_deformed_vertices(30).expect("first deformed range fits");
	let deformed_b = ranges.take_deformed_vertices(20).expect("second deformed range fits");
	assert_eq!(deformed_a, 0..30);
	assert_eq!(deformed_b, 30..50);
	assert!(ranges.take_deformed_vertices(1).is_none());

	let mesh = ranges
		.take(&geometry_fixture_mesh())
		.expect("static mesh fits after deformed prefix");
	assert_eq!(mesh.vertices, 50..150);

	ranges.give_back_deformed_vertices(deformed_a);
	assert_eq!(ranges.take_deformed_vertices(30), Some(0..30));
	ranges.give_back(mesh);
	let reused = ranges
		.take(&geometry_fixture_mesh())
		.expect("freed static mesh range is reused");
	assert_eq!(reused.vertices, 50..150);
}

#[test]
fn zero_deformed_capacity_is_valid_and_overflow_is_rejected() {
	let zero_deformed = GeometryCapacity {
		deformed_vertices: 0,
		..two_mesh_geometry_capacity()
	};
	assert!(zero_deformed.validate().is_ok());
	let mut ranges = GeometryRanges::new(zero_deformed);
	assert!(ranges.take_deformed_vertices(1).is_none());
	let mesh = ranges.take(&geometry_fixture_mesh()).expect("static mesh starts at zero");
	assert_eq!(mesh.vertices, 0..100);

	let overflow = GeometryCapacity {
		vertices: u32::MAX,
		deformed_vertices: 1,
		..two_mesh_geometry_capacity()
	};
	assert!(overflow.validate().is_err());
}

/* Fog light */

const FOG_LIGHT_LIGHTING: &str = "lighting_data";
const FOG_LIGHT_PARAMETERS: &str = "parameters";
const FOG_LIGHT_TILE_MASKS: &str = "tile_masks";
const FOG_LIGHT_DEPTH: &str = "depth";
const FOG_LIGHT_BLUE_NOISE: &str = "blue_noise";
const FOG_LIGHT_DIRECTIONAL_SHADOW: &str = "directional_shadow_map";
const FOG_LIGHT_OUTPUT: &str = "scattered_light";
/// The tile grid's columns, as `fog_light.besl` declares it.
const FOG_LIGHT_TILE_COLUMNS: u32 = 32;

mod ambient_occlusion;
mod cascades;
mod decal_clusters;
mod depth_pyramid_level;
mod fog_light;
mod marked;
mod material_mapping;
mod mesh_stage;
mod occlusion;
mod reflection_light_pyramid;
mod screen_queries;
mod shading_rate;
mod ssgi;
mod subsurface;
mod sun_shadows;
mod task_culling;
mod transparent_reflections;

pub(super) use ambient_occlusion::*;
use fog_light::*;
pub(super) use material_mapping::*;
use mesh_stage::*;
use occlusion::*;
pub(super) use ssgi::*;
use subsurface::*;
use sun_shadows::*;
use task_culling::*;
