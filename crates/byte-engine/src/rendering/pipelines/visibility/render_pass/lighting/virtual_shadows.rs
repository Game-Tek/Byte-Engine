//! The GPU side of virtual shadow maps: the page table, the physical pool, and the passes that keep them, for the one
//! sun that `render.directional-shadows.technique = virtual` shadows.
//!
//! [`VirtualShadowMaps`] owns the state every sink's sun visibility samples, and records each frame's page passes with
//! the sink that records the frame-wide work: it frees the pages the levels scrolled past and static pages under static
//! casters that changed, marks dynamic-dirty pages under deformed casters without discarding cached static depth, marks
//! the pages that sink's receivers need, allocates physical pages, draws static casters only into newly-allocated pages,
//! bridges static backups to active pages, draws only dynamic casters into dynamic-dirty pages, and reduces their fine
//! and coarse cells. See the [design note](/docs/develop/rendering/visibility/virtual-shadow-maps).
//!
//! Under cascades the state is still created, with a one-page pool, so the sun visibility resolve binds the same sets
//! either way; nothing records.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use ghi::TransferRecording as _;
use ghi::context::ContextCreate as _;
use utils::Extent;

use super::super::super::geometry::mesh_dispatch::ShadowWorkDispatch;
use super::super::super::loader::CoveragePipelines;
use super::super::super::shadows::virtual_shadows::{
	ShaderVirtualShadowFrame, VIRTUAL_SHADOW_LEVELS, VIRTUAL_SHADOW_PAGE_TEXELS, VIRTUAL_SHADOW_PAGES,
	VIRTUAL_SHADOW_RESOLUTION, VirtualShadowSettings,
};
use super::super::min_depth_pyramid::{ScreenViewData, screen_view_data};
use super::super::{OcclusionPhase, Pipelines, opaque_layer_pipelines, record_meshlet_dispatches};
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::render_pass::RenderPassFunction;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, Sink};

/// Page table slots: one per page of every level.
const TABLE_ENTRIES: usize = VIRTUAL_SHADOW_LEVELS * (VIRTUAL_SHADOW_PAGES * VIRTUAL_SHADOW_PAGES) as usize;
/// Each level's hierarchy of dirty pages: 32x32, 16x16, 8x8, 4x4, 2x2, and 1x1 entries, a geometric series.
const HIERARCHY_ENTRIES: usize = (4 * (VIRTUAL_SHADOW_PAGES * VIRTUAL_SHADOW_PAGES) as usize - 1) / 3;
/// Each physical page's min and max depth cells: 16x16 fine (8x8 texels) + 4x4 coarse (32x32 texels).
const PAGE_CELLS: usize = (VIRTUAL_SHADOW_PAGE_TEXELS as usize / 8).pow(2) + (VIRTUAL_SHADOW_PAGE_TEXELS as usize / 32).pow(2);
/// Workgroup width of the line-shaped page passes.
const LINE_WORKGROUP: u32 = 64;

/// The page passes' pipelines, in the order [`VirtualShadowMaps::prepare`] uses them.
const PAGE_PIPELINES: [&str; 10] = [
	"virtual-shadow-free",
	"virtual-shadow-invalidate",
	"virtual-shadow-mark",
	"virtual-shadow-find-free",
	"virtual-shadow-allocate",
	"virtual-shadow-clear",
	"virtual-shadow-hierarchy",
	"virtual-shadow-prepare-dynamic",
	"virtual-shadow-cells",
	"virtual-shadow-work-count",
];

/// The indirect dispatch records the find-free pass writes: allocate, clear, prepare-dynamic, and cells. They match
/// `VIRTUAL_SHADOW_*_DISPATCH` in `layouts/virtual_shadows.besl`.
type Dispatches = [[u32; 3]; 4];
const ALLOCATE_DISPATCH: usize = 0;
const CLEAR_DISPATCH: usize = 1;
const PREPARE_DYNAMIC_DISPATCH: usize = 2;
const CELLS_DISPATCH: usize = 3;

/// The `VirtualShadowMark` struct is one sink's view of its receivers for the marking: its depth and its camera.
///
/// Each sink owns one, created by [`VirtualShadowMaps::create_mark`].
pub(crate) struct VirtualShadowMark {
	descriptor_set: ghi::DescriptorSetHandle,
	view: ghi::BufferHandle<ScreenViewData>,
}

/// The `VirtualShadowMaps` struct holds one sun's virtual shadow map for every sink: the page table, the physical
/// pool, and the bookkeeping the page passes share.
///
/// The visibility pipeline manager owns it through [`super::super::ShadowMaps`]. Every sink's sun visibility binds
/// [`Self::sampling_descriptor_set`]; the sink that records the frame-wide work records [`Self::prepare`] after its
/// depth pyramid, before the screen-space passes.
pub(crate) struct VirtualShadowMaps {
	/// Absent when the map is disabled.
	pages: Option<VirtualShadowPages>,
	pool_pages: u32,
	/// The set every sink's sun visibility resolve reads the map through.
	pub(crate) sampling_descriptor_set: ghi::DescriptorSetHandle,
	/// Each level's hierarchy of dirty pages, which every sink's occlusion set binds for the page draw's culling.
	pub(crate) page_hierarchy: ghi::BaseBufferHandle,
	frame: ghi::BufferHandle<ShaderVirtualShadowFrame>,
	dispatches: ghi::BufferHandle<Dispatches>,
	/// The buffers that must start at zero: page table, static backup table, owners, requests, page lists, and casters'
	/// stored bounds and levels. The passes keep them consistent from then on.
	zeroed: [ghi::BaseBufferHandle; 7],
	/// Set once a recording cleared them. The recording sets it, so a frame given up after preparing clears them again.
	cleared: std::sync::Arc<std::sync::atomic::AtomicBool>,
	/// Hash of the last resolved masked virtual shadow pipelines; when they first compile or rebuild, static pages re-render.
	masked_pipelines_key: std::sync::atomic::AtomicU64,
	/// Set when a masked material texture finishes streaming finer mips so cached static pages re-render with sharp alpha.
	invalidate_pending: std::sync::atomic::AtomicBool,
}

/// The `VirtualShadowPages` struct holds what the page passes and the page draw run with, which only an enabled map has.
struct VirtualShadowPages {
	descriptor_set: ghi::DescriptorSetHandle,
	pipelines: Pipelines<10>,
	draw_pipelines: Pipelines<2>,
}

impl VirtualShadowMaps {
	/// Creates the map's buffers and pool, and requests its pipelines when `enabled`. `settings` sizes the pool; a
	/// disabled map keeps one page, enough to bind. `instance_capacity` is how many instance records the scene holds,
	/// whose bounds the invalidation keeps.
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		enabled: bool,
		settings: VirtualShadowSettings,
		instance_capacity: u32,
	) -> Self {
		let (pool_pages, pages_per_row) = if enabled {
			(settings.pool_pages(), settings.pool_pages_per_row())
		} else {
			(1, 1)
		};
		// A disabled map binds its buffers but never records, so one record each is enough.
		let records = if enabled { instance_capacity as usize } else { 1 };
		let device =
			|name| ghi::resources::buffer::Builder::new(ghi::Uses::Storage | ghi::Uses::TransferDestination).name(name);
		let page_table = context.build_buffer::<[u32; TABLE_ENTRIES]>(device("Virtual Shadow Page Table"));
		let page_static = context.build_buffer::<[u32; TABLE_ENTRIES]>(device("Virtual Shadow Static Page Table"));
		let page_owners = context.build_buffer::<[u32; TABLE_ENTRIES]>(device("Virtual Shadow Page Owners"));
		let page_origins = context.build_buffer::<[f32; TABLE_ENTRIES]>(device("Virtual Shadow Page Origins"));
		// Selected total, dynamic count/total, coverage count, 16 per-level counts, then selected/dynamic/pending slot arrays.
		let requests = context.build_buffer::<[u32; 4 + VIRTUAL_SHADOW_LEVELS + 3 * TABLE_ENTRIES]>(device(
			"Virtual Shadow Page Requests",
		));
		// Free count, unvisited count, allocation cursor, pad, then both page lists.
		let page_lists = context.build_buffer::<[u32; 4 + 2 * TABLE_ENTRIES]>(device("Virtual Shadow Page Lists"));
		let dispatches = context.build_buffer::<Dispatches>(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage | ghi::Uses::Indirect)
				.name("Virtual Shadow Page Dispatches"),
		);
		let page_hierarchy = context
			.build_buffer::<[u32]>(device("Virtual Shadow Page Hierarchy").length(VIRTUAL_SHADOW_LEVELS * HIERARCHY_ENTRIES));
		let page_cells =
			context.build_buffer::<[[f32; 2]]>(device("Virtual Shadow Page Cells").length(pool_pages as usize * PAGE_CELLS));
		let frame = context.build_buffer::<ShaderVirtualShadowFrame>(super::super::frame_buffer("Virtual Shadow Frame"));
		// Each instance record's bounds and level word when the pages last saw it; zero, as cleared, is no record.
		let caster_bounds = context.build_buffer::<[[f32; 4]]>(device("Virtual Shadow Caster Bounds").length(records));
		let caster_levels = context.build_buffer::<[u32]>(device("Virtual Shadow Caster Levels").length(records));
		// Depth codes in 32-bit texels, which the page draw writes through atomics.
		let pool: ghi::BaseImageHandle = context
			.build_image(
				ghi::resources::image::Builder::new(
					ghi::Formats::U32,
					ghi::Uses::Storage | ghi::Uses::Atomic | ghi::Uses::Image,
				)
				.name("Virtual Shadow Pool")
				.extent(Extent::square(pages_per_row * VIRTUAL_SHADOW_PAGE_TEXELS)),
			)
			.into();

		// Without virtual shadows no page pass is built in, so nothing takes the set.
		let pages = enabled.then(|| VirtualShadowPages {
			pipelines: Pipelines::request(pipeline_manager, PAGE_PIPELINES),
			draw_pipelines: Pipelines::sides(pipeline_manager, "virtual-shadow"),
			descriptor_set: layouts.create_set(
				context,
				set_layouts::VIRTUAL_SHADOW_PAGES,
				"Virtual Shadow Pages Descriptor Set",
				|set| {
					[
						set.buffer("page_table", page_table),
						set.buffer("page_owners", page_owners),
						set.buffer("page_origins", page_origins),
						set.buffer("requests", requests),
						set.buffer("page_lists", page_lists),
						set.buffer("dispatches", dispatches),
						set.buffer("page_hierarchy", page_hierarchy),
						set.buffer("page_cells", page_cells),
						set.buffer("page_frame", frame),
						set.buffer("caster_bounds", caster_bounds),
						set.buffer("caster_levels", caster_levels),
						set.image("pool", pool),
						set.buffer("page_static", page_static),
					]
				},
			),
		});
		let pool_sampler = context.build_sampler(super::super::point_sampler());
		let sampling_descriptor_set = layouts.create_set(
			context,
			set_layouts::VIRTUAL_SHADOW_SAMPLING,
			"Virtual Shadow Sampling Descriptor Set",
			|set| {
				[
					set.buffer("sampled_page_table", page_table),
					set.buffer("sampled_page_origins", page_origins),
					set.buffer("sampled_page_cells", page_cells),
					set.buffer("sampled_frame", frame),
					set.sampled("sampled_pool", pool, pool_sampler),
				]
			},
		);
		Self {
			pages,
			pool_pages,
			sampling_descriptor_set,
			page_hierarchy: page_hierarchy.into(),
			frame,
			dispatches,
			zeroed: [
				page_table.into(),
				page_static.into(),
				page_owners.into(),
				requests.into(),
				page_lists.into(),
				caster_bounds.into(),
				caster_levels.into(),
			],
			cleared: Default::default(),
			masked_pipelines_key: std::sync::atomic::AtomicU64::new(0),
			invalidate_pending: std::sync::atomic::AtomicBool::new(false),
		}
	}

	/// Returns whether the sun samples this map instead of cascades.
	pub(crate) fn enabled(&self) -> bool {
		self.pages.is_some()
	}

	/// Forces every cached page to re-render on the next frame (e.g. after a masked material's opacity texture refines).
	pub(crate) fn invalidate_all(&self) {
		self.invalidate_pending
			.store(true, std::sync::atomic::Ordering::Relaxed);
	}

	/// Creates one sink's marking state, which reads `depth`, the sink's opaque depth. Hand it to [`Self::prepare`]
	/// when that sink records the frame-wide work.
	pub(crate) fn create_mark(
		&self,
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		depth: ghi::BaseImageHandle,
	) -> VirtualShadowMark {
		let view = context.build_buffer(super::super::frame_buffer("Virtual Shadow Mark View"));
		let point_sampler = context.build_sampler(super::super::point_sampler());
		let descriptor_set = layouts.create_set(
			context,
			set_layouts::VIRTUAL_SHADOW_MARK,
			"Virtual Shadow Mark Descriptor Set",
			|set| [set.sampled("mark_depth", depth, point_sampler), set.buffer("mark_view", view)],
		);
		VirtualShadowMark { descriptor_set, view }
	}

	/// Uploads this frame's placement and changed records, and returns the page passes and the page draws, or `None` while
	/// a pipeline is still compiling or the map is disabled.
	///
	/// `mark` and `sink` are the recording sink's marking state and sink, whose receivers get pages. `meshlet_sets` are
	/// its base set and occlusion set, which the shared task shader declares. `counter` times the whole stage. Record
	/// the result after the sink's depth pyramid and before its sun visibility resolve, which samples the map.
	#[expect(clippy::too_many_arguments, reason = "Collects frame data, work dispatch, and coverage pipelines for one stage.")]
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
		data: ShaderVirtualShadowFrame,
		mark: &VirtualShadowMark,
		sink: &Sink,
		shadow_work_dispatch: ShadowWorkDispatch,
		meshlet_sets: [ghi::DescriptorSetHandle; 2],
		counter: ghi::CounterHandle,
		coverage: Option<CoveragePipelines<ghi::PipelineHandle>>,
	) -> Option<impl RenderPassFunction + use<>> {
		use ghi::submission::frame::Frame as _;

		let pages = self.pages.as_ref()?;
		let [
			free,
			invalidate,
			mark_pipeline,
			find_free,
			allocate,
			clear,
			hierarchy,
			prepare_dynamic,
			cells,
			vsm_work_count,
		] = pages.pipelines.resolve(pipelines)?;
		let [solid, double_sided] = pages.draw_pipelines.resolve(pipelines)?;

		let masked_pipelines = coverage.and_then(|coverage| coverage.virtual_shadow);
		let masked_key = match masked_pipelines {
			Some(handles) => {
				use std::hash::{Hash as _, Hasher as _};
				let mut hasher = std::collections::hash_map::DefaultHasher::new();
				handles.hash(&mut hasher);
				hasher.finish() | 1
			}
			None => 0,
		};
		let previous_key = self
			.masked_pipelines_key
			.swap(masked_key, std::sync::atomic::Ordering::Relaxed);
		let mut data = data;
		// When masked VSM pipelines first finish compiling (or rebuild after new masked materials load), or when a
		// streamed texture refines, invalidate static pages once so masked foliage draws into every cached page.
		if (masked_key != 0 && masked_key != previous_key)
			|| self
				.invalidate_pending
				.swap(false, std::sync::atomic::Ordering::Relaxed)
		{
			data.free_all = 1;
		}
		let changed_records = data.changed_end.saturating_sub(data.changed_first);
		let minimum_caster_extent = 2.0 * data.minimum_caster_texels / VIRTUAL_SHADOW_RESOLUTION as f32;
		*frame.map(self.frame) = data;
		*frame.map(mark.view) = screen_view_data(sink, sink.extent());

		let cleared = self.cleared.clone();
		let zeroed = self.zeroed;
		let pages = pages.descriptor_set;
		let mark_set = mark.descriptor_set;
		let indirect = self.dispatches;
		let pool_pages = self.pool_pages;
		let extent = sink.extent();
		let mark_extent = Extent::rectangle(extent.width().div_ceil(2), extent.height().div_ceil(2));
		let [scene, occlusion] = meshlet_sets;
		// Masked casters draw through the masked virtual shadow coverage shader so foliage casts crisp shadows.
		// Impostors cast no page shadow, since drawn solid they would cast their proxy box's.
		let draw_pipelines = opaque_layer_pipelines([solid, double_sided], masked_pipelines);

		Some(move |c: &mut ghi::implementation::CommandBufferRecording| {
			use ghi::submission::command_buffer::{
				BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommandBufferRecording as _,
				CommonCommandBufferMode as _, RasterizationRenderPassMode as _,
			};

			let direct = |c: &mut ghi::implementation::CommandBufferRecording,
			              label: &str,
			              pipeline,
			              sets: &[ghi::DescriptorSetHandle],
			              threads: Extent,
			              workgroup: Extent| {
				c.start_region(|region| region.write_str(label));
				let c = c.bind_compute_pipeline(pipeline);
				c.bind_descriptor_sets(sets);
				c.dispatch(ghi::DispatchExtent::new(threads, workgroup));
				c.end_region();
			};
			let indirect_pass = |c: &mut ghi::implementation::CommandBufferRecording, label: &str, pipeline, record| {
				c.start_region(|region| region.write_str(label));
				let c = c.bind_compute_pipeline(pipeline);
				c.bind_descriptor_sets(&[pages]);
				c.indirect_dispatch(indirect, record);
				c.end_region();
			};
			let invalidate_pass =
				|c: &mut ghi::implementation::CommandBufferRecording, label: &str, mode: u32, count: u32| {
					c.start_region(|region| region.write_str(label));
					let c = c.bind_compute_pipeline(invalidate);
					c.bind_descriptor_sets(&[scene, pages]);
					c.write_push_constant(0, [mode]);
					c.dispatch(ghi::DispatchExtent::new(Extent::line(count), Extent::line(LINE_WORKGROUP)));
					c.end_region();
				};
			let line = Extent::line(LINE_WORKGROUP);
			let culled_dispatches = shadow_work_dispatch.dispatches;

			let draw_pages =
				|c: &mut ghi::implementation::CommandBufferRecording, label: &str, dirty_mask: u32, phase| {
					shadow_work_dispatch.record_virtual_shadow(
						c,
						vsm_work_count,
						occlusion,
						dirty_mask,
						minimum_caster_extent,
						VIRTUAL_SHADOW_RESOLUTION as f32,
					);
					c.start_region(|region| region.write_str(label));
					let mut pass = c.render_pass(Extent::square(VIRTUAL_SHADOW_RESOLUTION), &[]);
					let pass_sets = pass.use_sets([scene, occlusion, pages]);
					let ranges = [
						(culled_dispatches.opaque_layer[0].use_in(&mut pass), draw_pipelines[0]),
						(culled_dispatches.opaque_layer[1].use_in(&mut pass), draw_pipelines[1]),
						(culled_dispatches.opaque_layer[2].use_in(&mut pass), draw_pipelines[2]),
						(culled_dispatches.opaque_layer[3].use_in(&mut pass), draw_pipelines[3]),
					];
					let r = pass.begin();
					record_meshlet_dispatches(
						r,
						&pass_sets,
						phase,
						ranges,
						1,
						VIRTUAL_SHADOW_LEVELS,
						minimum_caster_extent,
						VIRTUAL_SHADOW_RESOLUTION as f32,
						Extent::square(VIRTUAL_SHADOW_RESOLUTION),
						None,
					);
					r.end_render_pass();
					c.end_region();
				};

			c.counter(counter, |c| {
				c.start_region(|region| region.write_str("Virtual Shadow Maps"));
				if !cleared.swap(true, std::sync::atomic::Ordering::Relaxed) {
					c.clear_buffers(&zeroed);
				}
				direct(c, "Free Pages", free, &[pages], Extent::line(TABLE_ENTRIES as u32), line);
				if changed_records > 0 {
					invalidate_pass(c, "Invalidate Pages", 0, changed_records);
				}
				direct(
					c,
					"Mark Pages",
					mark_pipeline,
					&[scene, pages, mark_set],
					mark_extent,
					Extent::new(8, 8, 1),
				);
				direct(c, "Find Free Pages", find_free, &[pages], Extent::line(pool_pages), line);
				indirect_pass(c, "Allocate Pages", allocate, ALLOCATE_DISPATCH);
				indirect_pass(c, "Clear Pages", clear, CLEAR_DISPATCH);
				if changed_records > 0 {
					invalidate_pass(c, "Tag Dynamic Pages", 1, changed_records);
				}
				let hierarchy_threads = Extent::line(VIRTUAL_SHADOW_LEVELS as u32 * 256);
				direct(c, "Page Hierarchy", hierarchy, &[pages], hierarchy_threads, Extent::line(256));
				// Static draw culls static casters against static-dirty pages (bit 0); dynamic draw culls deformed
				// casters against dynamic-dirty pages (bit 1) after `prepare_dynamic` backs up / restores static depth.
				draw_pages(c, "Draw Static Pages", 1, OcclusionPhase::Pages);
				indirect_pass(c, "Prepare Dynamic Pages", prepare_dynamic, PREPARE_DYNAMIC_DISPATCH);
				draw_pages(c, "Draw Dynamic Pages", 2, OcclusionPhase::PagesDynamic);
				indirect_pass(c, "Page Cells", cells, CELLS_DISPATCH);
				c.end_region();
			});
		})
	}
}
