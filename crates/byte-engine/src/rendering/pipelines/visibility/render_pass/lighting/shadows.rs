//! Depth-only rendering of the directional cascades, cone layers, and point cube faces selected this frame, and the
//! passes that fit the cascades to the surfaces the camera sees.
//!
//! [`ShadowMaps`] renders the maps that update this frame once for every sink, sizing each image to the maps the shared
//! shadow-map budget gives it. [`CascadeFitPass`] runs per sink, because it reads that sink's depth.

use std::num::NonZeroU32;

use ghi::context::ContextCreate as _;
use smallvec::SmallVec;
use utils::Extent;

use super::super::super::geometry::mesh_dispatch::PhaseDispatches;
use super::super::super::layout::shader_data::ShaderViewData;
use super::super::super::layout::{
	CONE_SHADOW_MAP_FORMAT, DIRECTIONAL_SHADOW_MAP_FORMAT, LOCAL_SHADOW_SIZE_CLASS_COUNT, MAX_DIRECTIONAL_SHADOW_COUNT,
	POINT_SHADOW_FACE_COUNT, POINT_SHADOW_MAP_FORMAT, SHADOW_CASCADE_COUNT, local_shadow_map_resolution,
};
use super::super::super::loader::CoveragePipelines;
use super::super::super::shadows::shadow_selection::{ShadowLayout, SunShadow};
use super::super::super::shadows::shadow_updates::{ShadowDraw, ShadowDraws, ShadowImage};
use super::super::min_depth_pyramid::{ScreenViewData, screen_view_data};
use super::super::{OcclusionPhase, Pipelines, StageCounters, opaque_layer_pipelines, record_meshlet_dispatches_masked};
use crate::rendering::lighting::csm::{CASTER_REACH, CascadeFrame, EDGE_TEXELS, MIN_CASTER_TEXELS, SIZE_STEPS_PER_OCTAVE};
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::render_pass::RenderPassFunction;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, Sink, View};

/// The cascade depth pyramids' first level, as the log2 of its cells' side in shadow-map texels: 3 is 8x8-texel cells.
/// The blocker search and the fully-shadowed probe read it. Tune it together with the constant of the same name in
/// `layouts/shadow_depth_pyramid.besl`; 3 and 4 are valid, see there.
pub(crate) const DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL: u32 = 3;
/// The pyramids' last level, in the same units: 5 is 32x32-texel cells. One sample of it settles wide open ground and
/// deep umbra ahead of the first level's proofs. Tune it together with the constant of the same name in
/// `layouts/shadow_depth_pyramid.besl`; equal to the first level, it builds no coarser level.
pub(crate) const DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL: u32 = 5;
const _: () = assert!(
	DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL >= 3
		&& DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL <= 4
		&& DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL >= DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL
);
/// Mip count of the packed cascade depth pyramids: the first level through the last.
const DIRECTIONAL_SHADOW_DEPTH_PYRAMID_MIP_COUNT: u32 =
	DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL - DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL + 1;
/// Shadow-map texels on each side of one cell of the pyramids' first level.
pub(crate) const DIRECTIONAL_SHADOW_DEPTH_CELL_SIZE: u32 = 1 << DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL;
/// The cascade resolution must be a multiple of this many texels: the first level's base pass reduces 16-texel rows of
/// workgroups, and every level must split into whole cells per cascade, so cascades stay packed at every level.
pub(crate) const DIRECTIONAL_SHADOW_RESOLUTION_MULTIPLE: u32 = if DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL > 4 {
	1 << DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL
} else {
	16
};
/// Encoded bounds per cascade: the lower then the upper corner of the box its receivers fill.
const RECEIVER_BOUNDS_PER_CASCADE: usize = 6;
/// Every sun's cascades, one fitted box each.
const RECEIVER_FIT_CASCADES: usize = SHADOW_CASCADE_COUNT * MAX_DIRECTIONAL_SHADOW_COUNT;

/// Each shadowed sun's cascades, fitted to the camera frustum, by sun slot.
pub(crate) type SunCascades = SmallVec<[[CascadeFrame; SHADOW_CASCADE_COUNT]; MAX_DIRECTIONAL_SHADOW_COUNT]>;

/// The `ShadowWork` struct says which shadow views received lights this frame and how many maps each image holds.
#[derive(Clone, Debug, Default)]
pub(crate) struct ShadowWork {
	/// The shadowed suns by sun slot. Each one runs the whole sun path: cascades, receiver fit, depth pyramids, and sun
	/// visibility.
	pub(crate) suns: SmallVec<[SunShadow; MAX_DIRECTIONAL_SHADOW_COUNT]>,
	/// Texels per side of each directional cascade.
	pub(crate) cascade_resolution: u32,
	/// Each sun's cascades as the CPU fitted them to the camera frustum, when this sink shrinks them to the surfaces its
	/// camera sees. Empty draws them as fitted.
	pub(crate) receiver_fit: SunCascades,
	/// One bit per cascade, bit `4s + c` for cascade `c` of sun slot `s`, set for the cascades that hold a drawn map
	/// after this frame's draws.
	pub(crate) drawn_cascades: u32,
	/// The maps each shadow image keeps this frame, which may exceed the ones drawn. See
	/// [`super::super::super::shadows::shadow_selection::retain_layout`].
	pub(crate) layout: ShadowLayout,
	/// The maps that draw this frame, ordered by image and then layer. See
	/// [`super::super::super::shadows::shadow_updates::ShadowMapStates::plan`].
	pub(crate) draws: ShadowDraws,
}

impl ShadowWork {
	/// Returns one bit per cascade, bit `4s + c` for cascade `c` of sun slot `s`, set for the cascades that draw this
	/// frame. A cascade's directional layer is its bit.
	pub(crate) fn updated_cascades(&self) -> u32 {
		self.draws
			.iter()
			.filter(|draw| draw.image == ShadowImage::Directional)
			.fold(0, |mask, draw| mask | 1 << draw.layer)
	}
}

/// The `ShadowRun` struct is a run of maps of one image that draw in one layered render pass: consecutive layers drawn
/// from consecutive views, with `layer_mask` marking which layers in `first_layer..first_layer + count` are dirty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShadowRun {
	image: ShadowImage,
	first_layer: u32,
	first_view: u32,
	count: u32,
	layer_mask: u32,
}

/// First cascade index within a sun that draws masked foliage solid (depth-only, full Early-Z) instead of alpha-testing
/// through `masked-depth-coverage.uber`, matching virtual shadow maps at far cascade texel sizes.
const SOLID_FOLIAGE_FIRST_CASCADE: u32 = 2;

/// Partitions a directional [`ShadowRun`]'s `layer_mask` into `(near_mask, far_mask)` bits: cascades below
/// [`SOLID_FOLIAGE_FIRST_CASCADE`] (alpha-tested coverage) vs. cascades at or above it (solid depth-only).
fn partition_directional_foliage_masks(run: &ShadowRun) -> (u32, u32) {
	let first_cascade = run.first_layer % SHADOW_CASCADE_COUNT as u32;
	let near_slots = SOLID_FOLIAGE_FIRST_CASCADE.saturating_sub(first_cascade).min(run.count);
	let near_bits = (1u32 << near_slots) - 1;
	(run.layer_mask & near_bits, run.layer_mask & !near_bits)
}

/// Groups `draws`, ordered by image and then layer, into runs drawn in one layered render pass.
/// Non-consecutive directional cascades of the same sun (e.g. `{0, 1, 3}`) merge into a single run with `layer_mask`
/// so the scene task shader dispatches once instead of twice.
fn shadow_runs(draws: &[ShadowDraw]) -> SmallVec<[ShadowRun; 16]> {
	let mut runs = SmallVec::<[ShadowRun; 16]>::new();
	for draw in draws {
		match runs.last_mut() {
			Some(run)
				if run.image == draw.image
					&& run.first_layer + run.count == draw.layer
					&& run.first_view + run.count == draw.view =>
			{
				run.layer_mask |= 1 << run.count;
				run.count += 1;
			}
			Some(run)
				if run.image == ShadowImage::Directional
					&& draw.image == ShadowImage::Directional
					&& draw.layer / SHADOW_CASCADE_COUNT as u32 == run.first_layer / SHADOW_CASCADE_COUNT as u32
					&& draw.layer > run.first_layer
					&& draw.view - run.first_view == draw.layer - run.first_layer =>
			{
				let offset = draw.layer - run.first_layer;
				run.count = offset + 1;
				run.layer_mask |= 1 << offset;
			}
			_ => runs.push(ShadowRun {
				image: draw.image,
				first_layer: draw.layer,
				first_view: draw.view,
				count: 1,
				layer_mask: 1,
			}),
		}
	}
	runs
}

/// The `ReceiverFitShaderData` struct carries what the receiver-bounds and cascade-fit passes need from the CPU: how to
/// rebuild each pixel's view-space position and project it into each sun's cascade, and where the cascades lie.
///
/// Every member is a four-float row, so the CPU and every shader backend agree on its layout. Cascade `c` of sun slot
/// `s` is fitted box `4s + c`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ReceiverFitShaderData {
	/// Three rows per fitted box that map a camera view-space position to the frustum-fitted cascade's normalized
	/// device x, y, and z.
	pub(crate) view_to_cascade_rows: [[f32; 4]; 3 * RECEIVER_FIT_CASCADES],
	/// Per fitted box, the frustum-fitted view's light-space center x and y, half extent, and depth range, in meters.
	pub(crate) cascade_frames: [[f32; 4]; RECEIVER_FIT_CASCADES],
	/// The camera-space distance at which each cascade ends. Splits depend only on the camera, so every sun shares them.
	pub(crate) split_far: [f32; 4],
	/// The pixel-to-ray scale in x and y and offset in z and w. See [`ScreenViewData`].
	pub(crate) pixel_to_ray: [f32; 4],
	/// The depth unprojection numerator in x and denominator offset in y. See [`ScreenViewData`].
	pub(crate) depth_unproject: [f32; 4],
	/// The shadow-map resolution, edge margin in texels, caster reach in meters, and size steps per octave.
	pub(crate) fit_constants: [f32; 4],
	/// One bit per fitted box in x for the cascades that draw this frame, and in y for the ones that hold a drawn map.
	/// A cascade that doesn't draw gets the view it was drawn with, or a view no receiver falls in when it holds none.
	pub(crate) cascade_masks: [u32; 4],
}

impl Default for ReceiverFitShaderData {
	fn default() -> Self {
		bytemuck::Zeroable::zeroed()
	}
}

/// Builds the receiver-fit constants for a camera and each sun's cascades, by sun slot, as the CPU fitted them to its
/// frustum, for cascades of `shadow_map_resolution` texels per side. `updated_cascades` and `drawn_cascades` mark the
/// cascades that draw this frame and the ones that hold a drawn map, one bit per fitted box.
pub(crate) fn receiver_fit_shader_data(
	screen: ScreenViewData,
	camera_view: View,
	suns: &[[CascadeFrame; SHADOW_CASCADE_COUNT]],
	shadow_map_resolution: u32,
	updated_cascades: u32,
	drawn_cascades: u32,
) -> ReceiverFitShaderData {
	let camera_to_world = math::inverse(camera_view.view());
	let mut data = ReceiverFitShaderData {
		pixel_to_ray: [
			screen.pixel_to_ray_mul[0],
			screen.pixel_to_ray_mul[1],
			screen.pixel_to_ray_add[0],
			screen.pixel_to_ray_add[1],
		],
		depth_unproject: [
			screen.depth_unproject_numerator,
			screen.depth_unproject_denominator_offset,
			0.0,
			0.0,
		],
		fit_constants: [shadow_map_resolution as f32, EDGE_TEXELS, CASTER_REACH, SIZE_STEPS_PER_OCTAVE],
		cascade_masks: [updated_cascades, drawn_cascades, 0, 0],
		..Default::default()
	};
	for (slot, cascades) in suns.iter().enumerate() {
		for (cascade, frame) in cascades.iter().enumerate() {
			let fitted_box = slot * SHADOW_CASCADE_COUNT + cascade;
			// Orthographic views are affine, so three rows carry the whole map.
			let view_to_cascade = frame.view.view_projection() * camera_to_world;
			for row in 0..3 {
				data.view_to_cascade_rows[3 * fitted_box + row] =
					std::array::from_fn(|column| view_to_cascade[4 * row + column]);
			}
			data.cascade_frames[fitted_box] = [frame.center[0], frame.center[1], frame.half_extent, frame.depth];
			data.split_far[cascade] = frame.slice_far;
		}
	}
	data
}

/// The `ShadowMaps` struct holds the frame's shadow maps for every sink at once.
///
/// The shadow views come from the first sink, so each sink would render the same maps. The visibility pipeline manager
/// owns one `ShadowMaps` and records it with the first sink only; every sink's material evaluation samples its
/// [`Self::directional`], [`Self::directional_max_depth_pyramid`], [`Self::cone`], and [`Self::point`] images. Each frame
/// renders its maps before it reads them, and the graphics queue orders one frame's reads before the next frame's
/// writes, so frames in flight share the images too.
///
/// Each image holds as many maps as [`ShadowWork::layout`] gives its kind, so their memory together stays within the
/// shadow-map budget. Sun slot `s` draws into directional layers `4s` through `4s + 3`. Cone and point lights keep one
/// image per size class, so each light's map has the size its class gives it.
pub(crate) struct ShadowMaps {
	depth_pyramid_descriptor_set: ghi::DescriptorSetHandle,
	directional_pipelines: Pipelines<2>,
	/// Cone and point maps share one perspective depth format, so they share these pipelines.
	local_pipelines: Pipelines<2>,
	/// Single-pass directional shadow depth pyramid pipeline (builds mips 0, 1, and 2 in one dispatch).
	depth_pyramid_pipeline: Pipelines<1>,
	pub(crate) directional: ghi::BaseImageHandle,
	/// One max-depth cell per [`DIRECTIONAL_SHADOW_DEPTH_CELL_SIZE`] texels of each cascade, one layer's cells below
	/// the previous layer's, with a mip per level through [`DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL`].
	pub(crate) directional_max_depth_pyramid: ghi::BaseImageHandle,
	/// The same cells' min depth, which proves receivers behind every texel of an area fully shadowed.
	pub(crate) directional_min_depth_pyramid: ghi::BaseImageHandle,
	/// One image per size class, the smallest first.
	pub(crate) cone: [ghi::BaseImageHandle; LOCAL_SHADOW_SIZE_CLASS_COUNT],
	/// One image per size class, the smallest first.
	pub(crate) point: [ghi::BaseImageHandle; LOCAL_SHADOW_SIZE_CLASS_COUNT],
}

/// The fewest layers the cone image keeps: Metal requires two to create the array texture that material evaluation
/// always binds.
const MIN_CONE_SHADOW_LAYERS: usize = 2;

/// Returns the max-depth pyramid's first-level extent for `suns` suns' cascades of `resolution` texels per side. It
/// keeps one sun's cells without a sun, so its storage descriptors always bind an image.
fn depth_pyramid_extent(resolution: u32, suns: usize) -> Extent {
	let cells = resolution / DIRECTIONAL_SHADOW_DEPTH_CELL_SIZE;
	Extent::rectangle(cells, cells * (SHADOW_CASCADE_COUNT * suns.max(1)) as u32)
}

impl ShadowMaps {
	/// Creates the shadow maps and requests their depth pipelines. `resolution` sizes the cascade depth pyramid for
	/// cascades of that many texels per side, a multiple of [`DIRECTIONAL_SHADOW_RESOLUTION_MULTIPLE`] so every pyramid
	/// level reduces them in whole cells; every frame's
	/// [`ShadowWork::cascade_resolution`] draws them at it. Every map image starts empty, and [`Self::prepare`] sizes
	/// it to the maps the budget gives it.
	///
	/// Next, write [`Self::directional`], [`Self::directional_max_depth_pyramid`], [`Self::cone`], and [`Self::point`] into
	/// each sink's material-evaluation descriptor set, as [`super::super::VisibilityRenderPass::new`] does, and record
	/// [`Self::prepare`] with the first sink each frame.
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		resolution: u32,
	) -> Self {
		fn depth_map(format: ghi::Formats, name: &str) -> ghi::resources::image::Builder<'_> {
			ghi::resources::image::Builder::new(format, ghi::Uses::DepthStencil | ghi::Uses::Image)
				.name(name)
				.optimized_clear_value(ghi::ClearValue::Depth(0.0))
		}
		let directional: ghi::BaseImageHandle = context
			.build_image(
				depth_map(DIRECTIONAL_SHADOW_MAP_FORMAT, "Directional Shadow Map")
					.array_layers(NonZeroU32::new(SHADOW_CASCADE_COUNT as u32)),
			)
			.into();
		// The cells are the maximum or minimum of 16-bit depths, which is one of those depths, so 16-bit unorm cells
		// hold them exactly and the probes' comparisons stay exact.
		let depth_pyramid = |name| {
			ghi::resources::image::Builder::new(ghi::Formats::R16UNORM, ghi::Uses::Storage | ghi::Uses::Image)
				.name(name)
				.extent(depth_pyramid_extent(resolution, 1))
				.mip_levels(DIRECTIONAL_SHADOW_DEPTH_PYRAMID_MIP_COUNT)
		};
		let directional_max_depth_pyramid: ghi::BaseImageHandle = context
			.build_image(depth_pyramid("Directional Shadow Max Depth Pyramid"))
			.into();
		let directional_min_depth_pyramid: ghi::BaseImageHandle = context
			.build_image(depth_pyramid("Directional Shadow Min Depth Pyramid"))
			.into();
		// Images start at zero extent, so no map has backing memory until a visible light uses it.
		let cone = std::array::from_fn(|_| {
			context
				.build_image(
					depth_map(CONE_SHADOW_MAP_FORMAT, "Cone Shadow Map")
						.array_layers(NonZeroU32::new(MIN_CONE_SHADOW_LAYERS as u32)),
				)
				.into()
		});
		let point = std::array::from_fn(|_| {
			context
				.build_image(depth_map(POINT_SHADOW_MAP_FORMAT, "Point Shadow Map").cube_array_compatible(NonZeroU32::MIN))
				.into()
		});
		// The pyramid gathers texel quads, which no sampler filter or reduction touches.
		let source_sampler = context.build_sampler(ghi::resources::sampler::Builder::new());
		let depth_pyramid_descriptor_set = layouts.create_set(
			context,
			set_layouts::SHADOW_DEPTH_PYRAMID,
			"Directional Shadow Depth Pyramid Descriptor Set",
			|set| {
				[
					set.sampled("source_depth", directional, source_sampler),
					set.image_mip("reduced_max_depth", directional_max_depth_pyramid, 0),
					set.image_mip("reduced_min_depth", directional_min_depth_pyramid, 0),
					set.image_mip("reduced_max_depth_1", directional_max_depth_pyramid, 1),
					set.image_mip("reduced_min_depth_1", directional_min_depth_pyramid, 1),
					set.image_mip("reduced_max_depth_2", directional_max_depth_pyramid, 2),
					set.image_mip("reduced_min_depth_2", directional_min_depth_pyramid, 2),
				]
			},
		);
		Self {
			depth_pyramid_descriptor_set,
			directional_pipelines: Pipelines::sides(pipeline_manager, "directional-shadow"),
			local_pipelines: Pipelines::sides(pipeline_manager, "cone-shadow"),
			depth_pyramid_pipeline: Pipelines::request(pipeline_manager, ["directional-shadow-depth-pyramid"]),
			directional,
			directional_max_depth_pyramid,
			directional_min_depth_pyramid,
			cone,
			point,
		}
	}

	/// Returns the writes that bind the local maps to a set's `cone_shadow_maps` and `point_shadow_maps`, one image of
	/// each size class, which a light picks by its class.
	pub(crate) fn local_map_writes<'a>(
		&'a self,
		set: crate::rendering::SetBinder<'a>,
		sampler: ghi::SamplerHandle,
	) -> impl Iterator<Item = ghi::DescriptorWrite> + 'a {
		(0..)
			.zip(self.cone.iter().zip(&self.point))
			.flat_map(move |(size_class, (cone, point))| {
				[
					set.sampled_element("cone_shadow_maps", *cone, sampler, size_class),
					set.sampled_element("point_shadow_maps", *point, sampler, size_class),
				]
			})
	}

	/// Prepares this frame's shadow maps, or `None` while a pipeline is still compiling.
	///
	/// Record the result after the cascade fit of the sink the views were made for, see [`CascadeFitPass::prepare`].
	/// Blend materials have no alpha-aware shadow shader, so only opaque and masked geometry casts shadows.
	///
	/// `descriptor_sets` are the recording sink's meshlet sets: the base set and its occlusion culling set. The shadow
	/// passes share the camera's task shader, which declares the occlusion resources, so they bind them but never cull
	/// by occlusion. `counters` are that sink's stage counters; the maps and the pyramid record theirs only when they
	/// record.
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
		dispatches: PhaseDispatches,
		work: &ShadowWork,
		descriptor_sets: [ghi::DescriptorSetHandle; 2],
		counters: StageCounters,
		coverage: Option<CoveragePipelines<ghi::PipelineHandle>>,
	) -> Option<impl RenderPassFunction + use<>> {
		use ghi::submission::frame::Frame as _;

		let directional_solid = self.directional_pipelines.resolve(pipelines)?;
		let directional_pipelines =
			opaque_layer_pipelines(directional_solid, coverage.map(|coverage| coverage.directional));
		// Far directional cascades (2 and 3) draw masked foliage solid (depth-only, no fragment shader) to keep Early-Z.
		let directional_far_pipelines = opaque_layer_pipelines(directional_solid, Some(directional_solid));
		let local_pipelines = opaque_layer_pipelines(
			self.local_pipelines.resolve(pipelines)?,
			coverage.map(|coverage| coverage.local),
		);
		// Impostors cast the shadow of their blended silhouette, which the impostor depth shader cuts and writes.
		let [directional_impostor, local_impostor] = [1, 2].map(|pass| coverage.map(|coverage| coverage.impostor[pass]));
		let [depth_pyramid_pipeline] = self.depth_pyramid_pipeline.resolve(pipelines)?;
		// The layout counts only the suns that draw cascades, none under virtual shadow maps.
		let cascade_count = SHADOW_CASCADE_COUNT * work.suns.len().min(work.layout.suns);
		let updated_cascades = work.updated_cascades();
		let runs = shadow_runs(&work.draws);
		// One thread per 4x4 texel block: each 8x8 workgroup covers one 32x32 tile and writes mips 0, 1, and 2.
		let pyramid_dispatch_extent = Extent::rectangle(
			work.cascade_resolution / 4,
			work.cascade_resolution / 4 * cascade_count as u32,
		);
		let depth_pyramid_descriptor_set = self.depth_pyramid_descriptor_set;
		let (directional, cone, point) = (self.directional, self.cone, self.point);
		let directional_extent = Extent::square(work.cascade_resolution);
		// Normalized device x spans two units across a map.
		let minimum_cascade_caster_extent = 2.0 * MIN_CASTER_TEXELS / work.cascade_resolution as f32;
		let class_extent = |size_class| Extent::square(local_shadow_map_resolution(size_class));

		// An image without maps drops its memory; one with maps holds every map the budget kept for its kind. Every image
		// keeps the fewest layers its array view needs.
		let resize = |frame: &mut ghi::implementation::Frame, image, extent, layers: usize, min_layers: usize| {
			let extent = if layers == 0 { Extent::square(0) } else { extent };
			let layers = NonZeroU32::new(layers.max(min_layers) as u32).expect("Shadow map images keep at least one layer.");
			frame.resize_image_layers(image, extent, layers);
		};
		let layout = work.layout;
		resize(
			frame,
			directional,
			directional_extent,
			SHADOW_CASCADE_COUNT * layout.suns,
			SHADOW_CASCADE_COUNT,
		);
		for size_class in 0..LOCAL_SHADOW_SIZE_CLASS_COUNT {
			let extent = class_extent(size_class);
			resize(
				frame,
				cone[size_class],
				extent,
				layout.cones[size_class],
				MIN_CONE_SHADOW_LAYERS,
			);
			resize(
				frame,
				point[size_class],
				extent,
				POINT_SHADOW_FACE_COUNT * layout.points[size_class],
				POINT_SHADOW_FACE_COUNT,
			);
		}
		for pyramid in [self.directional_max_depth_pyramid, self.directional_min_depth_pyramid] {
			frame.resize_image(pyramid, depth_pyramid_extent(work.cascade_resolution, layout.suns));
		}

		Some(move |c: &mut ghi::implementation::CommandBufferRecording| {
			use ghi::submission::command_buffer::{
				CommandBufferRecording as _, CommonCommandBufferMode as _, RasterizationRenderPassMode as _,
			};

			// Draws every work range into one run of layers: layer `first_layer + n` shows view `first_view + n`. One task
			// workgroup culls its meshlets against a batch of views, so each instance's data is read once per batch instead
			// of once per view. Only the run's layers are cleared, so every other map keeps what it holds.
			let record_run = |c: &mut ghi::implementation::CommandBufferRecording, run: &ShadowRun| {
				// Only orthographic cascades skip small casters; a perspective map's widths change with distance.
				let (name, target, extent, pipelines, impostor_pipeline, minimum_caster_extent) = match run.image {
					ShadowImage::Directional => (
						"Directional Shadow Map",
						directional,
						directional_extent,
						directional_pipelines,
						directional_impostor,
						minimum_cascade_caster_extent,
					),
					ShadowImage::Cone(size_class) => (
						"Cone Shadow Map",
						cone[size_class],
						class_extent(size_class),
						local_pipelines,
						local_impostor,
						0.0,
					),
					ShadowImage::Point(size_class) => (
						"Point Shadow Map",
						point[size_class],
						class_extent(size_class),
						local_pipelines,
						local_impostor,
						0.0,
					),
				};
				c.start_region(|label| label.write_str(name));
				let full_mask = (1u32 << run.count) - 1;
				let has_clean_gap = run.layer_mask != full_mask;
				if has_clean_gap {
					// Clear only the dirty contiguous sub-ranges so cached layers inside the span keep their depth.
					let mut offset = 0u32;
					while offset < run.count {
						if (run.layer_mask & (1 << offset)) == 0 {
							offset += 1;
							continue;
						}
						let start = offset;
						while offset < run.count && (run.layer_mask & (1 << offset)) != 0 {
							offset += 1;
						}
						let clear_attachments = [ghi::AttachmentInformation::depth(
							target,
							ghi::Layouts::RenderTarget,
							ghi::LoadOp::Clear(ghi::ClearValue::Depth(0.0)),
							ghi::StoreOp::Store,
						)
						.layers(run.first_layer + start, offset - start)];
						let clear_pass = c.start_render_pass(extent, &clear_attachments);
						clear_pass.end_render_pass();
					}
				}
				let load_op = if has_clean_gap {
					ghi::LoadOp::Load
				} else {
					ghi::LoadOp::Clear(ghi::ClearValue::Depth(0.0))
				};
				let attachments =
					[
						ghi::AttachmentInformation::depth(target, ghi::Layouts::RenderTarget, load_op, ghi::StoreOp::Store)
							.layers(run.first_layer, run.count),
					];
				let c = c.start_render_pass(extent, &attachments);
				let (first_view, count) = (run.first_view as usize, run.count as usize);
				let active_mask = if has_clean_gap { run.layer_mask } else { 0 };
				let mut dispatch = |ranges: &[(_, Option<ghi::PipelineHandle>)], mask: u32| {
					record_meshlet_dispatches_masked(
						c,
						&descriptor_sets,
						OcclusionPhase::Disabled,
						ranges.iter().copied(),
						first_view,
						count,
						mask,
						minimum_caster_extent,
						extent.width() as f32,
						extent,
						None,
					);
				};
				let (near_mask, far_mask) = if run.image == ShadowImage::Directional {
					partition_directional_foliage_masks(run)
				} else {
					(run.layer_mask, 0)
				};
				if near_mask != 0 && far_mask != 0 {
					// Near cascades (0–1) alpha-test foliage while far cascades (2–3) draw it solid for Early-Z; opaque
					// phases and impostors still dispatch once across the full run.
					dispatch(
						&[
							(dispatches.opaque_layer[0], directional_pipelines[0]),
							(dispatches.opaque_layer[2], directional_pipelines[2]),
							(dispatches.impostor, impostor_pipeline),
						],
						active_mask,
					);
					dispatch(
						&[
							(dispatches.opaque_layer[1], directional_pipelines[1]),
							(dispatches.opaque_layer[3], directional_pipelines[3]),
						],
						near_mask,
					);
					dispatch(
						&[
							(dispatches.opaque_layer[1], directional_far_pipelines[1]),
							(dispatches.opaque_layer[3], directional_far_pipelines[3]),
						],
						far_mask,
					);
				} else {
					let layer_pipelines = if far_mask != 0 {
						directional_far_pipelines
					} else {
						pipelines
					};
					let ranges = [
						(dispatches.opaque_layer[0], layer_pipelines[0]),
						(dispatches.opaque_layer[1], layer_pipelines[1]),
						(dispatches.opaque_layer[2], layer_pipelines[2]),
						(dispatches.opaque_layer[3], layer_pipelines[3]),
						(dispatches.impostor, impostor_pipeline),
					];
					dispatch(&ranges, active_mask);
				}
				c.end_render_pass();
				c.end_region();
			};

			// Every map draws before the pyramid, so the raster passes stay back to back in one stretch of render work.
			if !runs.is_empty() {
				c.counter(counters.shadow_maps, |c| {
					for run in &runs {
						record_run(c, run);
					}
				});
			}
			if cascade_count > 0 && updated_cascades != 0 {
				c.counter(counters.shadow_depth_pyramid, |c| {
					use ghi::submission::command_buffer::{BoundComputePipelineMode as _, BoundPipelineLayoutMode as _};

					c.start_region(|label| label.write_str("Directional Shadow Depth Pyramid"));
					let bound = c.bind_compute_pipeline(depth_pyramid_pipeline);
					bound.bind_descriptor_sets(&[depth_pyramid_descriptor_set]);
					bound.write_push_constant(0, [updated_cascades]);
					bound.dispatch(ghi::DispatchExtent::new(pyramid_dispatch_extent, Extent::square(8)));
					c.end_region();
				});
			}
		})
	}
}

/// The `CascadeFitPass` struct shrinks every shadowed sun's cascades to the surfaces one sink's camera sees.
///
/// Each sink owns one, because the fit reads that sink's depth. Only the sink the views were made for fits them; see
/// [`ShadowWork::receiver_fit`].
pub(in super::super) struct CascadeFitPass {
	receiver_fit_descriptor_set: ghi::DescriptorSetHandle,
	receiver_fit_parameters: ghi::BufferHandle<ReceiverFitShaderData>,
	/// The box each cascade's receivers fill. The linear depth pyramid pass merges every frame's receivers into it,
	/// and the fit resets it after reading, so it is cleared once, before its first frame.
	receiver_bounds: ghi::BufferHandle<[u32; RECEIVER_BOUNDS_PER_CASCADE * RECEIVER_FIT_CASCADES]>,
	bounds_cleared: std::sync::atomic::AtomicBool,
	pipelines: Pipelines<1>,
}

impl CascadeFitPass {
	/// Creates the fit's buffers and requests its pipeline. `views` is the scene's views buffer, whose cascade views
	/// the fit rewrites through its own set, the only one that binds them for writing. Hand
	/// [`Self::receiver_bounds`] and [`Self::receiver_fit_parameters`] to the sink's [`super::super::MinDepthPyramidPass`],
	/// which finds the bounds.
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		views: ghi::BaseBufferHandle,
	) -> Self {
		let receiver_fit_parameters =
			context.build_buffer(super::super::frame_buffer("Directional Shadow Receiver Fit Parameters"));
		let device_buffer = |name, uses| ghi::resources::buffer::Builder::new(ghi::Uses::Storage | uses).name(name);
		let receiver_bounds = context.build_buffer(device_buffer(
			"Directional Shadow Receiver Bounds",
			ghi::Uses::TransferDestination,
		));
		// The fit clamps whatever size a new buffer holds to a valid one, so it needs no initial contents.
		let cascade_size_steps: ghi::BufferHandle<[u32; RECEIVER_FIT_CASCADES]> =
			context.build_buffer(device_buffer("Directional Shadow Cascade Size Steps", ghi::Uses::empty()));
		// The fit reads a cascade's drawn view only once a frame that drew it has written it.
		let drawn_views: ghi::BufferHandle<[ShaderViewData; RECEIVER_FIT_CASCADES]> =
			context.build_buffer(device_buffer("Directional Shadow Drawn Cascade Views", ghi::Uses::empty()));
		let receiver_fit_descriptor_set = layouts.create_set(
			context,
			set_layouts::CASCADE_FIT,
			"Directional Shadow Receiver Fit Descriptor Set",
			|set| {
				[
					set.buffer("views", views),
					set.buffer("receiver_bounds", receiver_bounds),
					set.buffer("receiver_fit", receiver_fit_parameters),
					set.buffer("cascade_size_steps", cascade_size_steps),
					set.buffer("drawn_views", drawn_views),
				]
			},
		);
		Self {
			receiver_fit_descriptor_set,
			receiver_fit_parameters,
			receiver_bounds,
			bounds_cleared: std::sync::atomic::AtomicBool::new(false),
			pipelines: Pipelines::request(pipeline_manager, ["directional-shadow-cascade-fit"]),
		}
	}

	/// The box each cascade's receivers fill, for the pass that finds them.
	pub(in super::super) fn receiver_bounds(&self) -> ghi::BaseBufferHandle {
		self.receiver_bounds.into()
	}

	/// The CPU's cascade fit the bounds are measured against, for the pass that finds them.
	pub(in super::super) fn receiver_fit_parameters(&self) -> ghi::BaseBufferHandle {
		self.receiver_fit_parameters.into()
	}

	/// Prepares this frame's cascade fit, or `None` while a pipeline is still compiling.
	///
	/// The result fits the cascades of every sun in `receiver_fit`, by sun slot as the CPU fitted them to the camera
	/// frustum, to `sink`'s opaque surfaces, and records nothing without them. Only the cascades `updated_cascades`
	/// marks are fitted; every other one gets the view it was drawn with when `drawn_cascades` marks it, or a view no
	/// receiver falls in otherwise. Record it after the depth pyramid pass, which finds the receiver bounds, and the
	/// shadow maps after it.
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
		receiver_fit: &[[CascadeFrame; SHADOW_CASCADE_COUNT]],
		cascade_resolution: u32,
		[updated_cascades, drawn_cascades]: [u32; 2],
		sink: &Sink,
	) -> Option<impl RenderPassFunction + use<>> {
		use ghi::submission::frame::Frame as _;

		let [cascade_fit_pipeline] = self.pipelines.resolve(pipelines)?;
		let fitted_cascades = (SHADOW_CASCADE_COUNT * receiver_fit.len()) as u32;
		let fits_receivers = fitted_cascades > 0;
		if fits_receivers {
			*frame.map(self.receiver_fit_parameters) = receiver_fit_shader_data(
				screen_view_data(sink, sink.extent()),
				sink.view(),
				receiver_fit,
				cascade_resolution,
				updated_cascades,
				drawn_cascades,
			);
		}
		// A new buffer holds anything; the fit zeroes it after every read from then on.
		let clear_bounds = fits_receivers && !self.bounds_cleared.swap(true, std::sync::atomic::Ordering::Relaxed);
		let receiver_fit_descriptor_set = self.receiver_fit_descriptor_set;
		let receiver_bounds = self.receiver_bounds;

		Some(move |c: &mut ghi::implementation::CommandBufferRecording| {
			use ghi::submission::command_buffer::{
				BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommandBufferRecording as _,
				CommonCommandBufferMode as _,
			};

			if !fits_receivers {
				return;
			}
			c.start_region(|label| label.write_str("Directional Shadow Receiver Fit"));
			if clear_bounds {
				c.clear_buffers(&[receiver_bounds.into()]);
			}
			// One thread per cascade of every sun rewrites its view in the scene's views buffer, one workgroup per sun.
			let fit = c.bind_compute_pipeline(cascade_fit_pipeline);
			fit.bind_descriptor_sets(&[receiver_fit_descriptor_set]);
			fit.dispatch(ghi::DispatchExtent::new(
				Extent::line(fitted_cascades),
				Extent::line(SHADOW_CASCADE_COUNT as u32),
			));
			c.end_region();
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn directional_foliage_masks_partition_near_and_far_cascades() {
		let run = |first_layer, count, layer_mask| ShadowRun {
			image: ShadowImage::Directional,
			first_layer,
			first_view: first_layer,
			count,
			layer_mask,
		};
		assert_eq!(partition_directional_foliage_masks(&run(0, 1, 0b1)), (0b1, 0));
		assert_eq!(partition_directional_foliage_masks(&run(0, 2, 0b11)), (0b11, 0));
		assert_eq!(partition_directional_foliage_masks(&run(0, 3, 0b101)), (0b001, 0b100));
		assert_eq!(partition_directional_foliage_masks(&run(0, 4, 0b1001)), (0b0001, 0b1000));
		assert_eq!(partition_directional_foliage_masks(&run(2, 2, 0b11)), (0, 0b11));
		// Second sun slot (layers 4..8) partitions by cascade index within the sun.
		assert_eq!(partition_directional_foliage_masks(&run(4, 4, 0b1011)), (0b0011, 0b1000));
	}
}
