//! Surfel global illumination: one shared [`SurfelPool`] updates, traces, and integrates surfels for the first sink, while each sink's [`SurfelResolvePass`] resolves, temporally blends, and filters indirect diffuse light.
//! Follows webgiya / Halén et al. for surfels and kajiya for temporal/spatial reconstruction and hit-spawns (see `THIRD_PARTY_NOTICES.md`).

use std::ops::RangeInclusive;

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::frame::Frame as _;
use utils::Extent;

use super::super::super::layout::shader_data::LightingData;
use super::super::super::loader::ResidentEnvironment;
use super::super::device_buffer;
use super::super::min_depth_pyramid::MinDepthPyramidPass;
use super::super::{ComputeStage, IndirectDiffuseTargets, Pipelines, SinkHistory};
use super::ray_hits::{RayHits, RayStages, RayTracing, ShadeStage};
use crate::configuration::{Read, Setting};
use crate::rendering::debug::debug_views::DEBUG_VIEW_TARGETS_BINDING;
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::pipelines::visibility::materials::features::SURFEL_GI_PIPELINES;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, SetBinder, SetLayout, Sink};

/// Valid power-of-two surfel capacities: whole 1,024-element scan blocks up to the 24-bit ray slot limit.
pub(crate) const SURFEL_CAPACITY_RANGE: RangeInclusive<u32> = 1 << 10..=1 << 24;
/// The surfel capacity of a renderer that doesn't set one.
pub(crate) const DEFAULT_SURFEL_CAPACITY: u32 = 32_768;
/// Ray budgets are whole multiples of this many rays, so every scan over rays covers whole blocks.
pub(crate) const SURFEL_RAY_BUDGET_STEP: u32 = 1_024;
/// The largest ray budget, which bounds the buffers that hold each ray of a frame.
pub(crate) const MAX_SURFEL_RAY_BUDGET: u32 = 1 << 20;
/// The ray budget of a renderer that doesn't set one.
pub(crate) const DEFAULT_SURFEL_RAY_BUDGET: u32 = 16_384;

/// The cells of the grid: 8 cascades of 32 × 32 × 32.
const SURFEL_CELL_COUNT: u32 = 262_144;
/// A cascade-zero cell's side in meters. The grid moves in whole cells of it.
const SURFEL_CELL_SIZE: f32 = 0.2;
/// Max cells per surfel, sizing cell entry storage; matches `SURFEL_LISTING_LIMIT` in `layouts/surfel_gi.besl`.
const SURFEL_LISTING_LIMIT: u32 = 32;
/// Threads per surfel in count and scatter; matches `SURFEL_GRID_LANES` in `layouts/surfel_gi.besl`.
const SURFEL_GRID_LANES: u32 = 4;
/// The elements one workgroup of the scan covers, and its threads.
const SURFEL_SCAN_GROUP_ELEMENTS: u32 = 1_024;
const SURFEL_SCAN_WORKGROUP_SIZE: u32 = 256;
/// The threads of one trace workgroup.
const SURFEL_TRACE_WORKGROUP_SIZE: u32 = 64;
/// The most spawn requests rays' hits make in a frame. Matches `SURFEL_MAX_HIT_SPAWNS` in `layouts/surfel_gi.besl`.
const SURFEL_MAX_HIT_SPAWNS: u32 = 64;
/// Frames between support checks per surfel; matches `SURFEL_VALIDATE_PERIOD` in `surfel-validate.besl`.
const SURFEL_VALIDATE_PERIOD: u32 = 8;
/// Each surfel's guide cells, half floats, and its radial depth cells, four moments each.
const SURFEL_GUIDE_CELLS: u32 = 64;
const SURFEL_DEPTH_CELLS: u32 = 16;
/// Half-resolution resolve/reconstruction divisor and 8×8 workgroup (one spawn tile per group).
const SURFEL_RESOLVE_DIVISOR: u32 = 2;
const SURFEL_RESOLVE_WORKGROUP_WIDTH: u32 = 8;
/// Spawn tile buffer capacity: 16×16-pixel tiles covering 8K (larger sinks spawn only within fitting tiles).
const MAX_SPAWN_TILES: u32 = (7_680 / 16) * (4_320 / 16);
/// Spawn probability at 1m scaled by resolve pixel count (webgiya 5000 / 64); grows with depth to fill distant surfaces.
const SPAWN_RATE: f32 = 78.125;

/// Half-res temporal surfel light (pre-exposed RGB, hit fraction A), filtered into `Indirect Diffuse History`.
pub(crate) const SURFEL_HISTORY_TARGET: &str = "Surfel History";
/// Half-res confidence (R) and luminance variance (G) paired with [`SURFEL_HISTORY_TARGET`].
pub(crate) const SURFEL_HISTORY_WEIGHTS_TARGET: &str = "Surfel History Weights";

/// Per-sink render-graph targets for surfel GI history (created via [`create_surfel_targets`]).
#[derive(Clone, Copy)]
pub(crate) struct SurfelTargets {
	/// Named [`SURFEL_HISTORY_TARGET`].
	pub(crate) history: ghi::ImageHandle,
	/// Named [`SURFEL_HISTORY_WEIGHTS_TARGET`].
	pub(crate) weights: ghi::ImageHandle,
}

/// Creates per-sink surfel GI history targets to pass into [`super::super::SinkTargets`].
pub(crate) fn create_surfel_targets(
	render_pass_builder: &mut crate::rendering::render_pass::RenderPassBuilder<'_>,
) -> SurfelTargets {
	let image = |name, format| ghi::resources::image::Builder::new(format, ghi::Uses::Storage | ghi::Uses::Image).name(name);
	SurfelTargets {
		history: render_pass_builder
			.create_history_target(image(SURFEL_HISTORY_TARGET, ghi::Formats::RGBA16F), SURFEL_RESOLVE_DIVISOR),
		weights: render_pass_builder.create_history_target(
			image(SURFEL_HISTORY_WEIGHTS_TARGET, ghi::Formats::RG16F),
			SURFEL_RESOLVE_DIVISOR,
		),
	}
}

/// Per-frame surfel stage parameters; matches `SurfelGiParameters` in `layouts/surfel_gi.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SurfelGiParameters {
	/// The first sink's camera position, snapped to whole cascade-zero cells.
	grid_origin: ghi::pod::Vec3f,
	surfel_capacity: u32,
	camera_position: ghi::pod::Vec3f,
	ray_budget: u32,
	frame_index: u32,
	exposure: f32,
	previous_exposure: f32,
	environment_intensity: f32,
}

/// Frame exposure and environment scale passed to [`SurfelPool::prepare`].
#[derive(Clone, Copy)]
pub(crate) struct SurfelLight {
	/// Multiplies this frame's stored light, as the lit image's exposure does.
	pub(crate) exposure: f32,
	/// The exposure the light the pool gathered last frame was stored at.
	pub(crate) previous_exposure: f32,
	/// Scales the environment's light, as it does for material evaluation.
	pub(crate) environment_intensity: f32,
}

/// GPU-only surfel light estimate; matches `SurfelIrradiance` in `layouts/surfel_gi.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SurfelIrradiance {
	mean: [f32; 4],
	short_mean: [f32; 4],
	variance: [f32; 4],
	blend: f32,
	inconsistency: f32,
	count: f32,
	guide_mass: f32,
	rays: f32,
	buried: f32,
	updated: u32,
	_padding: u32,
}

/// GPU-only traced ray result; matches `SurfelRayResult` in `layouts/surfel_gi.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SurfelRayResult {
	radiance: ghi::pod::Vec3f,
	distance: f32,
	direction: u32,
	weight: f32,
	flags: u32,
}

/// GPU-only surfel lookup record; matches `SurfelRecord` in `layouts/surfel_gi.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SurfelRecord {
	position: ghi::pod::Vec3f,
	radius: f32,
	normal: u32,
	weight: f32,
	irradiance: ghi::pod::Vec4f16,
}

/// GPU-only pool slot lifecycle; matches `SurfelState` in `layouts/surfel_gi.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SurfelState {
	life: u32,
	touched: u32,
	cell: u32,
	listing: u32,
	supported: u32,
	bounce: u32,
}

/// GPU-only ray-hit spawn request; matches `SurfelHitSpawn` in `layouts/surfel_gi.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SurfelHitSpawn {
	position: ghi::pod::Vec3f,
	normal: u32,
}

/// Pool allocator and readback counters; matches `SurfelPool` in `layouts/surfel_gi.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SurfelPoolCounts {
	free_count: u32,
	high_water: u32,
	alive: u32,
	recycled: u32,
	spawned: u32,
	lost: u32,
	/// The live surfels the last completed grid counted.
	pub(crate) last_alive: u32,
	/// The surfels that grid recycled, and the surfels the frame before it spawned.
	pub(crate) last_recycled: u32,
	pub(crate) last_spawned: u32,
	/// The surfels the frame before voted out because their surface moved or they lay inside geometry.
	pub(crate) last_lost: u32,
	/// The cell entries that grid listed.
	pub(crate) cell_entries: u32,
	/// The rays the priority class wanted in that frame, where its window started, and how many the budget granted.
	pub(crate) priority_wanted: u32,
	priority_cursor: u32,
	pub(crate) priority_rays: u32,
	/// The same for the regular class.
	pub(crate) regular_wanted: u32,
	regular_cursor: u32,
	pub(crate) regular_rays: u32,
	hit_spawns: u32,
	/// The spawn requests the frame before made from rays' hits.
	pub(crate) last_hit_spawns: u32,
	bounced: u32,
	/// The live surfels hits spawned, as the last completed grid counted them.
	pub(crate) last_bounced: u32,
}

/// Per-sink resolve parameters; matches `SurfelResolveParameters` in `layouts/surfel_resolve.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SurfelResolveParameters {
	view_to_world: ghi::pod::Mat4f,
	current_view_to_previous_clip: ghi::pod::Mat4f,
	current_view_to_previous_view: ghi::pod::Mat4f,
	/// The pool slot the first shown debug view writes.
	debug_view_first_slot: u32,
	spawn_tiles_per_row: u32,
	spawn_tile_count: u32,
	spawn_probability: f32,
	history_valid: u32,
	history_exposure_ratio: f32,
	/// The shader's `bool` members: bit 0 shows the surfels, bit 1 their coverage.
	debug_views: u8,
	_padding: [u8; 3],
	_padding_1: u32,
}

/// GPU-only tile spawn request; matches `SurfelSpawn` in `layouts/surfel_resolve.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SurfelSpawn {
	position: ghi::pod::Vec3f,
	normal: u32,
	parent: u32,
	requested: u32,
}

/// Prefix-scan workgroups covering all cells, priority/regular ray wants, and grand total.
fn scan_group_count(capacity: u32) -> u32 {
	(SURFEL_CELL_COUNT + capacity * 2 + 1).div_ceil(SURFEL_SCAN_GROUP_ELEMENTS)
}

/// Snaps `position` to cascade-zero cells so the grid stays stable while the camera moves within a cell.
fn snapped_grid_origin(position: [f32; 3]) -> [f32; 3] {
	position.map(|coordinate| (coordinate / SURFEL_CELL_SIZE).floor() * SURFEL_CELL_SIZE)
}

/// Shared surfel pool and spatial grid following the first sink; call [`Self::prepare`] once per frame for all sinks.
pub(crate) struct SurfelPool {
	/// The layout of [`Self::descriptor_set`], which names its bindings when another environment is bound.
	layout: SetLayout,
	descriptor_set: ghi::DescriptorSetHandle,
	/// Every surfel GI compute pipeline, in the order of [`SURFEL_GI_PIPELINES`].
	pipelines: Pipelines<12>,
	parameters: ghi::BufferHandle<SurfelGiParameters>,
	/// The allocator and counts.
	counts: ghi::BufferHandle<SurfelPoolCounts>,
	/// Each frame's copy of [`Self::counts`], which the CPU reads once the frame completes.
	counts_readback: ghi::BufferHandle<SurfelPoolCounts>,
	capacity: u32,
	ray_budget: u32,
}

/// Returns the write that binds `environment`'s specular levels in the surfel set `set`.
fn environment_writes(set: SetBinder<'_>, environment: ResidentEnvironment) -> [ghi::DescriptorWrite; 1] {
	let ResidentEnvironment {
		specular_image, sampler, ..
	} = environment;
	[set.sampled("surfel_environment_specular", specular_image, sampler)]
}

impl SurfelPool {
	/// Allocates the surfel pool for `capacity` surfels and `ray_budget` rays/frame, and requests its pipelines.
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		capacity: u32,
		ray_budget: u32,
		environment: ResidentEnvironment,
		lighting_data: ghi::BufferHandle<LightingData>,
	) -> Self {
		let surfel_gi_layout = layouts.get(set_layouts::SURFEL_GI);
		let descriptor_set = surfel_gi_layout.create_set(context, "Surfel GI Descriptor Set");
		// Every buffer starts zeroed, which is an empty pool: no live slot, an empty free stack, and zero cell counts.
		let records: ghi::BufferHandle<[SurfelRecord]> = context.build_buffer(device_buffer("Surfel Records", capacity));
		let states: ghi::BufferHandle<[SurfelState]> = context.build_buffer(device_buffer("Surfel States", capacity));
		let free: ghi::BufferHandle<[u32]> = context.build_buffer(device_buffer("Surfel Free Stack", capacity));
		// Each cell's count, fill from the end, fill from the front, and spawn claim, as `SurfelCells` lays them out.
		let cells: ghi::BufferHandle<[u32]> = context.build_buffer(device_buffer("Surfel Cells", SURFEL_CELL_COUNT * 4));
		let scan_groups = scan_group_count(capacity);
		// The group pass writes whole groups, so the scan holds every element of its last group.
		let scan: ghi::BufferHandle<[u32]> =
			context.build_buffer(device_buffer("Surfel Scan", scan_groups * SURFEL_SCAN_GROUP_ELEMENTS));
		let partials: ghi::BufferHandle<[u32]> = context.build_buffer(device_buffer("Surfel Scan Partials", scan_groups));
		let entries: ghi::BufferHandle<[u32]> =
			context.build_buffer(device_buffer("Surfel Cell Entries", capacity * SURFEL_LISTING_LIMIT));
		// Each slot's wanted rays in the priority class, then in the regular class.
		let ray_wants: ghi::BufferHandle<[u32]> = context.build_buffer(device_buffer("Surfel Ray Wants", capacity * 2));
		let irradiance: ghi::BufferHandle<[SurfelIrradiance]> =
			context.build_buffer(device_buffer("Surfel Irradiance", capacity));
		let rays: ghi::BufferHandle<[u32]> = context.build_buffer(device_buffer("Surfel Rays", ray_budget));
		let ray_results: ghi::BufferHandle<[SurfelRayResult]> =
			context.build_buffer(device_buffer("Surfel Ray Results", ray_budget));
		// Every guide cell is a half float, which the host sizes as a 16-bit element.
		let guides: ghi::BufferHandle<[u16]> =
			context.build_buffer(device_buffer("Surfel Guides", capacity * SURFEL_GUIDE_CELLS));
		let depths: ghi::BufferHandle<[[f32; 4]]> =
			context.build_buffer(device_buffer("Surfel Radial Depths", capacity * SURFEL_DEPTH_CELLS));
		let clearances: ghi::BufferHandle<[f32]> = context.build_buffer(device_buffer("Surfel Clearances", capacity));
		let hit_spawns: ghi::BufferHandle<[SurfelHitSpawn]> =
			context.build_buffer(device_buffer("Surfel Hit Spawns", SURFEL_MAX_HIT_SPAWNS));
		let counts = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage | ghi::Uses::TransferSource).name("Surfel Pool"),
		);
		// Each frame copies the counts here, so the CPU reads a completed frame's copy while later frames run.
		let counts_readback = context.build_buffer(super::super::readback_buffer("Surfel Pool Readback"));
		let parameters = context.build_buffer(super::super::frame_buffer("Surfel GI Parameters"));
		let set = surfel_gi_layout.binder(descriptor_set);
		context.write(&[
			set.buffer("surfel_parameters", parameters),
			set.buffer("surfel_records", records),
			set.buffer("surfel_states", states),
			set.buffer("surfel_free", free),
			set.buffer("surfel_pool", counts),
			set.buffer("surfel_cells", cells),
			set.buffer("surfel_scan", scan),
			set.buffer("surfel_scan_partials", partials),
			set.buffer("surfel_cell_entries", entries),
			set.buffer("surfel_ray_wants", ray_wants),
			set.buffer("surfel_irradiance", irradiance),
			set.buffer("surfel_rays", rays),
			set.buffer("surfel_ray_results", ray_results),
			set.buffer("surfel_guides", guides),
			set.buffer("surfel_depths", depths),
			set.buffer("surfel_clearances", clearances),
			set.buffer("surfel_lighting_data", lighting_data),
			set.buffer("surfel_hit_spawns", hit_spawns),
		]);
		context.write(&environment_writes(set, environment));
		Self {
			layout: surfel_gi_layout.clone(),
			descriptor_set,
			pipelines: Pipelines::request(pipeline_manager, SURFEL_GI_PIPELINES),
			parameters,
			counts,
			counts_readback,
			capacity,
			ray_budget,
		}
	}

	/// Descriptor write rebinding `environment`'s specular levels for missed rays.
	pub(crate) fn environment_writes(&self, environment: ResidentEnvironment) -> [ghi::DescriptorWrite; 1] {
		environment_writes(self.layout.binder(self.descriptor_set), environment)
	}

	/// Uploads per-frame surfel parameters and builds frame-wide stages, or `None` while pipelines are compiling.
	pub(crate) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		pipeline_manager: &PipelineManagerClient,
		sink: &Sink,
		light: SurfelLight,
		tracing: RayTracing,
		hits: &RayHits,
	) -> Option<SurfelFrame> {
		let pipelines = pipeline_manager.compute_pipelines();
		let [
			count,
			scan_groups,
			scan_partials,
			scan_add,
			scatter,
			trace,
			validate,
			integrate,
			allocate_hits,
			resolve,
			allocate,
			spatial,
		] = self.pipelines.resolve(&pipelines)?;
		let sort = hits.sort(&pipelines, self.ray_budget)?;
		drop(pipelines);
		let eye = sink.view().eye();
		let camera = [eye.x, eye.y, eye.z];
		*frame.map(self.parameters) = SurfelGiParameters {
			grid_origin: snapped_grid_origin(camera).into(),
			surfel_capacity: self.capacity,
			camera_position: camera.into(),
			ray_budget: self.ray_budget,
			// Only the low bits seed the random draws, so wrapping the frame index is harmless.
			frame_index: frame.key().frame_index() as u32,
			exposure: light.exposure,
			previous_exposure: light.previous_exposure,
			environment_intensity: light.environment_intensity,
		};

		let scan_threads = scan_group_count(self.capacity) * SURFEL_SCAN_WORKGROUP_SIZE;
		let stage = |label, pipeline, threads| ComputeStage {
			label,
			pipeline,
			descriptor_sets: [self.descriptor_set],
			extent: Extent::line(threads),
			workgroup: Extent::line(SURFEL_SCAN_WORKGROUP_SIZE),
		};
		// Scene and RT sets must come first so closest-hit shaders' set indices align.
		let traced_sets = [
			tracing.scene,
			tracing.ray_traced_scene,
			self.descriptor_set,
			hits.descriptor_set(),
		];
		Some(SurfelFrame {
			grid: [
				stage("Surfel Count", count, self.capacity * SURFEL_GRID_LANES),
				stage("Surfel Scan Groups", scan_groups, scan_threads),
				stage("Surfel Scan Partials", scan_partials, SURFEL_SCAN_WORKGROUP_SIZE),
				stage("Surfel Scan Add", scan_add, scan_threads),
				stage("Surfel Scatter", scatter, self.capacity * SURFEL_GRID_LANES),
			],
			validate: ComputeStage {
				label: "Surfel Validate",
				pipeline: validate,
				descriptor_sets: [tracing.scene, tracing.ray_traced_scene, self.descriptor_set],
				// The capacity is a power of two of at least 1,024, so the period divides it.
				extent: Extent::line(self.capacity / SURFEL_VALIDATE_PERIOD),
				workgroup: Extent::line(SURFEL_SCAN_WORKGROUP_SIZE),
			},
			rays: RayStages {
				label: "Surfel Rays",
				trace: ComputeStage {
					label: "Surfel Trace",
					pipeline: trace,
					descriptor_sets: traced_sets,
					extent: Extent::line(self.ray_budget),
					workgroup: Extent::line(SURFEL_TRACE_WORKGROUP_SIZE),
				},
				sort,
				shade: ShadeStage {
					label: "Surfel Shade",
					tracing,
					descriptor_sets: traced_sets,
					rays: self.ray_budget,
				},
			},
			update: [
				stage("Surfel Integrate", integrate, self.capacity),
				stage("Surfel Allocate Hits", allocate_hits, SURFEL_MAX_HIT_SPAWNS),
			],
			counts: (self.counts.into(), self.counts_readback.into()),
			descriptor_set: self.descriptor_set,
			resolve,
			allocate,
			spatial,
		})
	}

	/// Returns the pool's counts as the frame that completed when `frame` started left them, for logging.
	pub(crate) fn counts(&self, frame: &ghi::implementation::Frame) -> Option<SurfelPoolCounts> {
		frame.read(self.counts_readback).copied()
	}
}

/// Frame-wide surfel stages (recorded by the first sink) and pipelines for per-sink resolves.
#[derive(Clone, Copy)]
pub(crate) struct SurfelFrame {
	/// The economy and cell count, the three scan passes, and the scatter, in recording order.
	pub(in super::super) grid: [ComputeStage; 5],
	/// Traces the granted rays, sorts their hits, and lights what they hit.
	pub(in super::super) rays: RayStages<4>,
	/// Validates a slice of surfels against acceleration structures using grid radii.
	pub(in super::super) validate: ComputeStage<3>,
	/// Integrates traced rays into surfel estimates, then spawns surfels from ray-hit requests.
	pub(in super::super) update: [ComputeStage; 2],
	/// The pool counts and the frame's readback copy, which the frame copies them into after the update.
	pub(in super::super) counts: (ghi::BaseBufferHandle, ghi::BaseBufferHandle),
	descriptor_set: ghi::DescriptorSetHandle,
	resolve: ghi::PipelineHandle,
	allocate: ghi::PipelineHandle,
	spatial: ghi::PipelineHandle,
}

/// Per-sink surfel resolve, allocation, and spatial filter; writes SSGI's targets so shading reads either interchangeably.
pub(in super::super) struct SurfelResolvePass {
	/// The screen view constants and the depth pyramid the stages rebuild surfaces from.
	screen_trace_descriptor_set: ghi::DescriptorSetHandle,
	/// The sink's own settings, spawn requests, and the resolve's images.
	descriptor_set: ghi::DescriptorSetHandle,
	/// The history the resolve reprojects and the history it writes.
	temporal_descriptor_set: ghi::DescriptorSetHandle,
	/// The images the spatial pass reads and writes.
	spatial_descriptor_set: ghi::DescriptorSetHandle,
	parameters: ghi::BufferHandle<SurfelResolveParameters>,
}

impl SurfelResolvePass {
	/// Creates descriptor sets for resolve, allocation, temporal accumulation, and spatial filtering (requires `min_depth_pyramid` first).
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		min_depth_pyramid: &MinDepthPyramidPass,
		indirect_diffuse: IndirectDiffuseTargets,
		surfels: SurfelTargets,
		debug_views: &crate::rendering::DebugViews,
	) -> Self {
		let parameters = context.build_buffer(super::super::frame_buffer("Surfel Resolve Parameters"));
		let spawns: ghi::BufferHandle<[SurfelSpawn]> = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Surfel Spawn Requests")
				.length(MAX_SPAWN_TILES as usize),
		);
		let point_sampler = min_depth_pyramid.trace_sampler;
		let descriptor_set = layouts.create_set(context, set_layouts::SURFEL_RESOLVE, "Surfel Resolve Descriptor Set", |set| {
			set.image_elements(DEBUG_VIEW_TARGETS_BINDING, debug_views.targets())
				.chain([
					set.buffer("surfel_resolve_parameters", parameters),
					set.buffer("surfel_spawns", spawns),
					set.image("normal_output", indirect_diffuse.normals),
				])
				.collect::<Vec<_>>()
		});
		let temporal_descriptor_set = layouts.create_set(
			context,
			set_layouts::SURFEL_TEMPORAL,
			"Surfel Temporal Descriptor Set",
			|set| {
				[
					set.sampled_with_frame("surfel_previous_history", surfels.history, point_sampler, -1),
					set.sampled_with_frame("surfel_previous_weights", surfels.weights, point_sampler, -1),
					set.sampled_with_frame(
						"surfel_previous_depth",
						min_depth_pyramid.min_depth_pyramid,
						point_sampler,
						-1,
					),
					set.sampled_with_frame("surfel_previous_normals", indirect_diffuse.normals, point_sampler, -1),
					set.image("surfel_history_output", surfels.history),
					set.image("surfel_weights_output", surfels.weights),
				]
			},
		);
		let spatial_descriptor_set =
			layouts.create_set(context, set_layouts::SURFEL_SPATIAL, "Surfel Spatial Descriptor Set", |set| {
				[
					set.sampled("surfel_temporal_history", surfels.history, point_sampler),
					set.sampled("surfel_temporal_weights", surfels.weights, point_sampler),
					set.sampled("surfel_spatial_normals", indirect_diffuse.normals, point_sampler),
					set.image("surfel_output", indirect_diffuse.history),
				]
			});
		Self {
			screen_trace_descriptor_set: min_depth_pyramid.screen_trace_set(),
			descriptor_set,
			temporal_descriptor_set,
			spatial_descriptor_set,
			parameters,
		}
	}

	/// Uploads resolve parameters and builds the sink's three dispatches (`history` is `None` if last frame wasn't surfel-lit).
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		surfels: &SurfelFrame,
		history: Option<SinkHistory>,
		exposure: f32,
		shown: crate::rendering::ShownDebugViews,
	) -> SurfelResolveStages {
		let extent = sink.extent().scaled_down(SURFEL_RESOLVE_DIVISOR);
		let tiles_per_row = extent.width().div_ceil(SURFEL_RESOLVE_WORKGROUP_WIDTH);
		let tile_count = (tiles_per_row * extent.height().div_ceil(SURFEL_RESOLVE_WORKGROUP_WIDTH)).min(MAX_SPAWN_TILES);
		let (previous_clip, previous_view, history_exposure_ratio) = history
			.map(|previous| previous.reprojection(sink.view(), exposure))
			.unwrap_or((Default::default(), Default::default(), 1.0));
		*frame.map(self.parameters) = SurfelResolveParameters {
			view_to_world: math::inverse(sink.view().view()).into(),
			current_view_to_previous_clip: previous_clip.into(),
			current_view_to_previous_view: previous_view.into(),
			debug_view_first_slot: shown.first_slot,
			spawn_tiles_per_row: tiles_per_row,
			spawn_tile_count: tile_count,
			spawn_probability: SPAWN_RATE / (extent.width() * extent.height()) as f32,
			history_valid: history.is_some() as u32,
			history_exposure_ratio,
			debug_views: shown.views,
			_padding: [0; 3],
			_padding_1: 0,
		};
		let screen_stage = |label, pipeline, descriptor_sets| ComputeStage {
			label,
			pipeline,
			descriptor_sets,
			extent,
			workgroup: Extent::square(SURFEL_RESOLVE_WORKGROUP_WIDTH),
		};
		SurfelResolveStages {
			resolve: screen_stage(
				"Surfel Resolve",
				surfels.resolve,
				[
					self.screen_trace_descriptor_set,
					surfels.descriptor_set,
					self.descriptor_set,
					self.temporal_descriptor_set,
				],
			),
			allocate: ComputeStage {
				label: "Surfel Allocate",
				pipeline: surfels.allocate,
				descriptor_sets: [surfels.descriptor_set, self.descriptor_set],
				extent: Extent::line(tile_count),
				workgroup: Extent::line(64),
			},
			spatial: screen_stage(
				"Surfel Spatial",
				surfels.spatial,
				[
					self.screen_trace_descriptor_set,
					surfels.descriptor_set,
					self.descriptor_set,
					self.spatial_descriptor_set,
				],
			),
		}
	}
}

/// One sink's surfel dispatches, interleaved with screen-space passes of the same rank.
#[derive(Clone, Copy)]
pub(in super::super) struct SurfelResolveStages {
	/// Resolves surfel light, temporally blends by confidence, and elects tile spawn/despawn requests.
	pub(in super::super) resolve: ComputeStage<4>,
	/// Turns the spawn requests into surfels.
	pub(in super::super) allocate: ComputeStage<2>,
	/// Filters the history into the image material evaluation reads, and fills what the history lacks.
	pub(in super::super) spatial: ComputeStage<4>,
}

/// Startup-only surfel GI config values accepted as-is at runtime and rejected on change; see [`super::super::GiSettings`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SurfelGiSettings {
	/// Whether the project built surfel GI into its shaders.
	built_in: bool,
	surfel_capacity: u32,
	ray_budget: u32,
}

impl SurfelGiSettings {
	/// Stores validated startup surfel GI flags and buffer sizes.
	pub(crate) fn new(built_in: bool, surfel_capacity: u32, ray_budget: u32) -> Self {
		Self {
			built_in,
			surfel_capacity,
			ray_budget,
		}
	}

	/// `render.surfel-gi.` settings; startup-only, so unchanged startup values pass and edits fail.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		Setting::bool(
			"enabled",
			|s| Read::Bool(s.built_in),
			|s, r| {
				super::super::keep_built_in(
					r,
					s.built_in,
					["Surfel GI", "surfel GI"],
					"render.gi.technique",
					"render.surfel-gi.enabled",
				)
				.map(|()| s)
			},
		),
		Setting::whole(
			"surfel-capacity",
			0,
			u32::MAX,
			1,
			|s| Read::Whole(s.surfel_capacity),
			|s, r| s.with_startup_size(r, s.surfel_capacity, "Surfel capacity", "surfel-capacity"),
		),
		Setting::whole(
			"ray-budget",
			0,
			u32::MAX,
			1,
			|s| Read::Whole(s.ray_budget),
			|s, r| s.with_startup_size(r, s.ray_budget, "Surfel ray budget", "ray-budget"),
		),
	];

	/// Accepts `read` for the startup size `size` only when it doesn't change it.
	fn with_startup_size(self, read: Read, size: u32, label: &str, parameter: &str) -> Result<Self, String> {
		if read == Read::Whole(size) {
			return Ok(self);
		}
		Err(format!(
			"{label} was not changed from {size}. The most likely cause is that it sizes surfel buffers once, when the renderer starts. Set `render.surfel-gi.{parameter}` in `config.json` and restart the application."
		))
	}
}

#[cfg(test)]
mod tests {
	use std::mem::size_of;

	use super::*;
	use crate::configuration::{ConfigurationValue, apply_setting};

	#[test]
	fn host_records_match_the_strides_their_layers_reflect() {
		set_layouts::assert_strides(&[
			(set_layouts::SURFEL_GI, "surfel_parameters", size_of::<SurfelGiParameters>()),
			(set_layouts::SURFEL_GI, "surfel_records", size_of::<SurfelRecord>()),
			(set_layouts::SURFEL_GI, "surfel_irradiance", size_of::<SurfelIrradiance>()),
			(set_layouts::SURFEL_GI, "surfel_ray_results", size_of::<SurfelRayResult>()),
			(set_layouts::SURFEL_GI, "surfel_states", size_of::<SurfelState>()),
			(set_layouts::SURFEL_GI, "surfel_pool", size_of::<SurfelPoolCounts>()),
			(
				set_layouts::SURFEL_GI,
				"surfel_cells",
				SURFEL_CELL_COUNT as usize * 4 * size_of::<u32>(),
			),
			(set_layouts::SURFEL_GI, "surfel_hit_spawns", size_of::<SurfelHitSpawn>()),
			(set_layouts::SURFEL_GI, "surfel_lighting_data", size_of::<LightingData>()),
			(
				set_layouts::SURFEL_RESOLVE,
				"surfel_resolve_parameters",
				size_of::<SurfelResolveParameters>(),
			),
			(set_layouts::SURFEL_RESOLVE, "surfel_spawns", size_of::<SurfelSpawn>()),
		]);
	}

	#[test]
	fn startup_sizes_keep_their_startup_values() {
		let settings = SurfelGiSettings::new(true, 65_536, 8_192);

		// Startup parameters reach the port as text, and keep the settings as they are.
		let (kept, effective) = apply_setting(
			settings,
			SurfelGiSettings::SETTINGS,
			"",
			"surfel-capacity",
			&ConfigurationValue::Text("65536".to_string()),
		)
		.unwrap();
		assert_eq!(kept, settings);
		assert_eq!(effective, ConfigurationValue::Integer(65_536));
		assert!(
			apply_setting(
				settings,
				SurfelGiSettings::SETTINGS,
				"",
				"ray-budget",
				&ConfigurationValue::Integer(8_192)
			)
			.is_ok()
		);
		assert!(
			apply_setting(
				settings,
				SurfelGiSettings::SETTINGS,
				"",
				"enabled",
				&ConfigurationValue::Text("true".to_string())
			)
			.is_ok()
		);
		assert!(
			apply_setting(
				settings,
				SurfelGiSettings::SETTINGS,
				"",
				"enabled",
				&ConfigurationValue::Bool(false)
			)
			.is_err()
		);

		for (parameter, value) in [("surfel-capacity", 32_768), ("ray-budget", 16_384)] {
			let reason = apply_setting(
				settings,
				SurfelGiSettings::SETTINGS,
				"",
				parameter,
				&ConfigurationValue::Integer(value),
			)
			.unwrap_err();
			assert!(
				reason.contains(&format!("`render.surfel-gi.{parameter}` in `config.json`")),
				"{reason}"
			);
		}
	}
}
