#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use ghi::{
	context::ContextCreate as _,
	submission::command_buffer::{
		BoundComputePipelineMode as _, BoundPassPipelineLayoutMode as _, BoundPipelineLayoutMode as _,
		BoundRasterizationPipelineMode as _, BoundScreenPipelineMode as _, CommandBufferRecording as _,
		CommonCommandBufferMode as _, RasterizationRenderPassMode, TransferRecording as _,
	},
	submission::frame::Frame as _,
};
use utils::{Extent, RGBA, hash::HashMap};

use super::{
	geometry::Geometry,
	geometry::transform::Rotation,
	layout::{ClipMask, engine},
	style::{Color, EdgeFeather, LayerKind, SHADOW_EXTENT_SIGMAS, Shadow},
};
use crate::{
	core::Entity,
	rendering::{
		SetLayout, Sink,
		render_pass::{PassHints, RenderFeature, RenderPass, RenderPassBuilder, RenderPassReturn},
		warn_once,
	},
	ui::{
		components::{
			container::{ContainerShape, Sector, Trapezoid},
			curve::{CurvePoint, CurveSegment},
		},
		font::TextSystem,
	},
};

// Group draw preparation and geometry generation by responsibility.
mod blur;
mod cache;
mod damage;
mod data;
mod fill;
mod geometry;
mod slug;
mod snapshot;
mod uploads;

pub(crate) use slug::{BAND_OVERLAP, PackedOutline, SlugCurves};

#[cfg(all(test, feature = "ui-render-bench"))]
mod benchmarks;

use blur::*;
use cache::*;
use damage::*;
use data::*;
use fill::*;
use geometry::*;
use slug::*;
use snapshot::update_from_render;
use uploads::*;

use crate::ui::components::image::ImageSource;

/// Descriptor sets of a [`UiRenderPass`], created lazily on the first frame its pipelines are published.
struct UiDescriptorSets {
	/// The layout of [`Self::descriptor_set`], which names the ubershader's bindings when frames rebind them.
	layout: SetLayout,
	descriptor_set: ghi::DescriptorSetHandle,
	/// One descriptor set per blur stage, indexed like [`UI_BLUR_STAGES`].
	blur_sets: [ghi::DescriptorSetHandle; UI_BLUR_STAGES.len()],
	blur_resolve_descriptor_set: ghi::DescriptorSetHandle,
	/// Descriptor set for [`Presentation::Over`] or [`Presentation::Composite`]; `None` for [`Presentation::Layer`].
	present_set: Option<ghi::DescriptorSetHandle>,
}

/// The `UiText` struct owns the glyph outlines and GPU buffers of the text renderer.
struct UiText {
	glyphs: UiGlyphCurves,
	curve_buffer: ghi::BufferHandle<[[f32; 4]; UI_SLUG_CURVE_CAPACITY]>,
	band_buffer: ghi::BufferHandle<[u32; UI_SLUG_BAND_CAPACITY]>,
}

impl UiText {
	/// Identifies the current glyph packing; a prepared frame built against an older one is stale.
	fn generation(&self) -> u64 {
		self.glyphs.generation()
	}
}

/// Names of the backdrop blur chain's images. The first three are full resolution and the rest half resolution.
const UI_BLUR_IMAGES: [&str; 6] = [
	"UI Backdrop Blur Source",
	"UI Backdrop Blur Full Scratch",
	"UI Backdrop Blur Full Output",
	"UI Backdrop Blur Half Source",
	"UI Backdrop Blur Half Scratch",
	"UI Backdrop Blur Half Output",
];
/// The scene and layer resolved under a blur's footprint, or a shadow's caster; every stage chain starts here.
const UI_BLUR_BACKDROP: usize = 0;
const UI_BLUR_FULL_SCRATCH: usize = 1;
/// The full resolution result the ubershader samples.
const UI_BLUR_FULL_OUTPUT: usize = 2;
const UI_BLUR_HALF_SOURCE: usize = 3;
const UI_BLUR_HALF_SCRATCH: usize = 4;
/// The half resolution result the ubershader samples.
const UI_BLUR_HALF_OUTPUT: usize = 5;

/// Blur stages as `(label, source, output)` indexing [`UI_BLUR_IMAGES`] (full X/Y and half downsample + X/Y).
const UI_BLUR_STAGES: [(&str, usize, usize); 5] = [
	("UI Backdrop Blur Half Downsample", UI_BLUR_BACKDROP, UI_BLUR_HALF_SOURCE),
	("UI Backdrop Blur Full X", UI_BLUR_BACKDROP, UI_BLUR_FULL_SCRATCH),
	("UI Backdrop Blur Full Y", UI_BLUR_FULL_SCRATCH, UI_BLUR_FULL_OUTPUT),
	("UI Backdrop Blur Half X", UI_BLUR_HALF_SOURCE, UI_BLUR_HALF_SCRATCH),
	("UI Backdrop Blur Half Y", UI_BLUR_HALF_SCRATCH, UI_BLUR_HALF_OUTPUT),
];
const UI_BLUR_HALF_DOWNSAMPLE: usize = 0;
const UI_BLUR_FULL_X: usize = 1;
const UI_BLUR_FULL_Y: usize = 2;
const UI_BLUR_HALF_X: usize = 3;
const UI_BLUR_HALF_Y: usize = 4;

/// Draws UI primitives from a storage buffer via one ubershader into a persistent damaged layer, splitting draws at backdrop blurs.
pub struct UiRenderPass {
	/// The pass's name, which its state, GPU counter, and render targets go by.
	name: &'static str,
	pipeline_manager: crate::rendering::PipelineManagerClient,
	pipeline: crate::rendering::PipelineRef,
	/// The ubershader with blending disabled: a scissored quad is the hardware clear for one damaged region.
	clear_pipeline: crate::rendering::PipelineRef,
	/// Shutter-averaged ubershader for moving primitives (still primitives skip its loop).
	moving_pipeline: crate::rendering::PipelineRef,
	/// The application's UI material loader, which every UI pass shares.
	materials: crate::ui::material::UiMaterials,
	/// What the pass knows of each material an element painted with, by asset ID.
	material_states: HashMap<String, UiMaterialState>,
	/// The prepared frame's material parameter entries, which material records index through their paint's `axis.z`.
	material_parameters: Vec<[f32; 4]>,
	material_parameter_buffer: ghi::BufferHandle<[[f32; 4]; MAX_UI_MATERIAL_PARAMETERS]>,
	/// Redraws the layer once pending/compiling UI materials settle.
	material_waiting: bool,
	reported_material_capacity: bool,
	/// One copy per frame in flight, so a rebuild never rewrites records an earlier frame still draws.
	primitive_buffer: ghi::BufferHandle<[UiPrimitive; MAX_UI_PRIMITIVES]>,
	mask_buffer: ghi::BufferHandle<[UiClipMaskEntry; MAX_UI_MASKS]>,
	paint_buffer: ghi::BufferHandle<[UiPaintEntry; MAX_UI_PAINTS]>,
	/// Which frame sequences' copies of the primitive and mask buffers hold the prepared frame's records.
	primitive_copies_current: [bool; ghi::MAX_FRAMES_IN_FLIGHT],
	/// Created lazily on the first frame the UI pipelines are published.
	sets: Option<UiDescriptorSets>,
	/// Placeholder 1x1 texture bound to unused ubershader texture slots.
	unused_texture: ghi::BaseImageHandle,
	/// Scene image under the UI, or `None` on a camera-less window.
	scene: Option<ghi::ImageOrSwapchain>,
	image_sampler: ghi::SamplerHandle,
	image_textures: HashMap<u64, UiImageTexture>,
	/// Owned image textures no slot uses, kept for the next bitmap, since GHI images are never destroyed.
	spare_image_textures: Vec<ghi::BaseImageHandle>,
	/// Carries the texels of UI images and the glyph atlas into their images.
	uploads: UiUploadStaging,
	path_curve_buffer: ghi::BufferHandle<[[f32; 4]; UI_SLUG_CURVE_CAPACITY]>,
	path_band_buffer: ghi::BufferHandle<[u32; UI_SLUG_BAND_CAPACITY]>,
	blur_downsample_pipeline: crate::rendering::PipelineRef,
	blur_filter_pipeline: crate::rendering::PipelineRef,
	/// The blur chain's images, indexed like [`UI_BLUR_IMAGES`].
	blur_images: [ghi::BaseImageHandle; UI_BLUR_IMAGES.len()],
	/// Whether the ubershader's blur bindings hold the blur outputs, which exist once a blur sizes them.
	blur_textures_bound: bool,
	/// Persistent premultiplied UI layer; only damaged regions are cleared and redrawn.
	layer: ghi::BaseImageHandle,
	/// Scene under layer for one region: a blur's backdrop, or the frame output of a [`Presentation::Composite`].
	composite_pipeline: crate::rendering::PipelineRef,
	/// How the layer reaches the sink's frame.
	presentation: Presentation,
	/// Quad record clearing damaged regions (transparent record 0, or trailing opaque record when layer is the frame).
	layer_clear: u32,
	/// Full-res blur target extent from [`blur_image_extent`] (half-res targets use half).
	blur_extent: Extent,
	/// Frame-free geometry, damage, and outline staging state borrowed directly by [`RenderPass::build`].
	geometry: UiGeometryState,
	reported_capacity_limit: bool,
	reported_dropped_glyphs: bool,
	reported_image_limit: bool,
	reported_dropped_paths: bool,
	/// Matches [`UiOverlay::font_revision`] so newly loaded fonts reset the text system and glyph cache once.
	font_revision: u64,
}

impl Entity for UiRenderPass {}

/// Makes `own`, a sink's copy of the adopted UI, a copy of `adopted`, unless it already is, and drops the cached
/// geometry of surfaces the UI no longer has.
fn adopt_render(own: &mut AdoptedRender, caches: &mut UiGeometryCaches, adopted: &AdoptedRender) {
	if own.revision == adopted.revision {
		return;
	}
	if own.surface_revision != adopted.surface_revision {
		caches.retain_surfaces(&adopted.surface_ids);
	}
	own.clone_from(adopted);
}

/// Owned frame-free geometry and staging state for [`UiRenderPass`], borrowed directly by [`RenderPass::build`] so
/// CPU geometry work can run off-thread while GPU resources stay on the render pass.
struct UiGeometryState {
	/// Revision and extent whose pixels the layer currently holds.
	layer_revision: Option<engine::RenderRevision>,
	layer_extent: Option<Extent>,
	/// Whether a scene lies under the UI, so every visible backdrop blur must follow it each frame.
	follows_scene: bool,
	/// This sink's copy of the adopted UI, so each sink draws it on its own schedule.
	adopted: AdoptedRender,
	caches: UiGeometryCaches,
	damage: Vec<UiPixelRegion>,
	text: UiText,
	paths: UiPathCurves,
	prepared: Option<UiPreparedFrame>,
	masks: UiMaskTable,
	paints: UiPaintTable,
	text_system: TextSystem,
	/// Prepared records kept across frames so each frame-in-flight copy uploads on its own turn.
	primitives: Vec<UiPrimitive>,
	/// The geometry [`Self::build_geometry`] built, which [`UiRenderPass::apply_geometry`] uploads and records.
	built: UiBuilt,
	/// Whether `built` holds geometry that no frame applied yet.
	built_pending: bool,
	/// The extent the work of [`RenderPass::build`] staged this frame for, so [`UiRenderPass::prepare_ui`] doesn't stage again.
	staged: Option<(Extent, bool)>,
}

/// Computes pixel damage for one UI frame: incremental when the retained layer matches `adopted.damage_base`, full on
/// revision/extent mismatch, plus GPU images and backdrop blurs (skipping per-frame scene blur damage when the scene
/// beneath was restored unchanged from cache).
fn compute_frame_damage(
	adopted: &AdoptedRender,
	layer_revision: Option<engine::RenderRevision>,
	layer_extent: Option<Extent>,
	extent: Extent,
	follows_scene: bool,
	scene_changed: bool,
	damage: &mut Vec<UiPixelRegion>,
) {
	damage.clear();
	let relative = layer_revision.is_some() && layer_revision == adopted.damage_base && layer_extent == Some(extent);
	if relative {
		pixel_damage(&adopted.damage_rects, adopted.data.layout_size, extent, damage);
	} else if layer_revision != adopted.revision || layer_extent != Some(extent) {
		damage.push(UiPixelRegion::full(extent));
	}
	// GPU images first, since a blur over one reads the picture it changes.
	gpu_image_footprints(&adopted.data, extent, damage);
	let scene_coverage = (follows_scene && scene_changed).then_some(&adopted.coverage);
	blur_footprints(&adopted.data, extent, scene_coverage, damage);
	merge_damage(damage, extent);
}

impl UiGeometryState {
	/// Computes pixel damage (incremental when layer matches `damage_base`, else full; always includes active blurs/GPU images).
	fn frame_damage(&mut self, extent: Extent, scene_changed: bool) {
		compute_frame_damage(
			&self.adopted,
			self.layer_revision,
			self.layer_extent,
			extent,
			self.follows_scene,
			scene_changed,
			&mut self.damage,
		);
	}

	/// Does the part of a frame's preparation that needs no frame: works out the frame's damage and, when the adopted
	/// draw list, the extent, or the damage changed, builds the geometry for [`UiRenderPass::apply_geometry`].
	///
	/// [`UiRenderPass::prepare_ui`] calls it, unless [`RenderPass::build`] already ran it for the frame on another thread.
	fn stage(
		&mut self,
		extent: Extent,
		scene_changed: bool,
		motion_blur: Option<crate::rendering::render_passes::camera_effects::motion_blur::MotionBlurPassSettings>,
		allocator: &bumpalo::Bump,
	) {
		self.frame_damage(extent, scene_changed);
		let glyph_generation = self.text.generation();
		let path_generation = self.paths.generation();
		if !self.damage.is_empty()
			&& !self.prepared.as_ref().is_some_and(|prepared| {
				prepared.matches(self.adopted.revision, extent, glyph_generation, path_generation, &self.damage)
			}) {
			self.build_geometry(extent, motion_blur, allocator);
		}
	}

	/// Builds the primitives, glyph and path outlines, masks, and paints of the adopted draw list at `extent` into
	/// `self.built`. It touches no frame, so it may run on a thread other than the one that prepares the frame.
	fn build_geometry(
		&mut self,
		extent: Extent,
		motion_blur: Option<crate::rendering::render_passes::camera_effects::motion_blur::MotionBlurPassSettings>,
		frame_allocator: &bumpalo::Bump,
	) {
		let _span = tracing::debug_span!("Ui::build_geometry").entered();
		let damage = Some(self.damage.as_slice());
		assert!(
			self.adopted.data.texts.is_empty() || (extent.width() > 0 && extent.height() > 0),
			"UI text geometry requires a non-zero viewport extent. The most likely cause is that text rendering ran before swapchain extent validation."
		);
		self.masks.clear();
		self.paints.clear();
		let blur = motion_blur.map_or(UiMotionBlur::OFF, |settings| {
			UiMotionBlur::new(settings, self.adopted.data.motion_interval)
		});
		self.masks.set_motions(&self.adopted.data.motions, blur);
		// The outline buffers are mirrored into each frame's copy by `upload_frame_copies`.
		let text = (!self.adopted.data.texts.is_empty()).then(|| {
			build_ui_slug_geometry(
				&self.adopted.data,
				extent,
				&mut self.text_system,
				&mut self.text.glyphs,
				&mut self.masks,
				frame_allocator,
				damage,
			)
		});
		let paths = (!self.adopted.data.paths.is_empty()).then(|| {
			build_ui_path_geometry(
				&self.adopted.data,
				extent,
				&mut self.paths,
				&mut self.masks,
				&mut self.paints,
				frame_allocator,
				damage,
			)
		});
		// Reuse the larger retained primitive buffer so steady-state rebuilds never allocate.
		if self.built.primitives.capacity() < self.primitives.capacity() {
			std::mem::swap(&mut self.built.primitives, &mut self.primitives);
		}
		build_ui_primitives(
			&self.adopted.data,
			extent,
			frame_allocator,
			&mut self.built,
			Some(&mut self.caches),
			&mut self.masks,
			&mut self.paints,
			text.as_ref(),
			paths.as_ref(),
			damage,
		);
		self.built_pending = true;
	}
}

/// The `UiMaterialState` enum is what a UI render pass knows of one material an element paints with.
enum UiMaterialState {
	/// The material is being read from the resource store.
	Reading,
	/// The material is read, and its pipeline is requested.
	Ready {
		layout: crate::ui::material::UiMaterialLayout,
		pipeline: crate::rendering::PipelineRef,
	},
	/// The material can't be drawn; the reason was logged once.
	Failed,
}

/// The pipeline a run of records draws with: the still or moving ubershader, or a material's own pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UiRun {
	Still,
	Moving,
	/// The material at this index in [`UiPreparedFrame::material_pipelines`].
	Material(u32),
}

/// How the UI layer reaches the sink's frame (avoids a full-screen composite image unless required).
#[derive(Clone, Copy)]
enum Presentation {
	/// Blends the layer in place onto `main` over only the painted region.
	Over {
		pipeline: crate::rendering::PipelineRef,
		main: ghi::ImageOrSwapchain,
	},
	/// The sink has no scene, so the layer is `main`: it is cleared to opaque black, and later passes read it directly.
	Layer,
	/// Compute-composites scene + layer into a replacement `main` (used when `main` is unblendable or terminal without a scene).
	Composite { output: ghi::ImageOrSwapchain },
}

/// Drawable UI snapshot converted via [`Self::adopt`] so [`engine::Render`] drops immediately and returns buffers to the engine; pass to [`UiRenderPass::update`].
#[derive(Default)]
pub struct AdoptedRender {
	data: UiDrawList,
	revision: Option<engine::RenderRevision>,
	surface_revision: Option<engine::RenderRevision>,
	/// Live surface identities, copied only when the surface set changes.
	surface_ids: Vec<u32>,
	/// Layout-unit damage of the adopted render and the revision it is relative to.
	damage_base: Option<engine::RenderRevision>,
	damage_rects: Vec<Geometry>,
	/// The layout-unit rectangle that holds everything the adopted render paints; see [`engine::Render::painted`].
	painted: Option<Geometry>,
	/// What the adopted render covers of the scene under it, as fractions of the frame; computed once on adoption.
	coverage: crate::rendering::ScreenCoverage,
}

impl Clone for AdoptedRender {
	fn clone(&self) -> Self {
		Self {
			data: self.data.clone(),
			revision: self.revision,
			surface_revision: self.surface_revision,
			surface_ids: self.surface_ids.clone(),
			damage_base: self.damage_base,
			damage_rects: self.damage_rects.clone(),
			painted: self.painted,
			coverage: self.coverage,
		}
	}
	/// Reuses every list and entry buffer, so a sink taking a same-shaped render allocates nothing.
	fn clone_from(&mut self, source: &Self) {
		self.data.clone_from(&source.data);
		self.revision = source.revision;
		self.surface_revision = source.surface_revision;
		self.surface_ids.clone_from(&source.surface_ids);
		self.damage_base = source.damage_base;
		self.damage_rects.clone_from(&source.damage_rects);
		self.painted = source.painted;
		self.coverage = source.coverage;
	}
}

impl AdoptedRender {
	/// Converts `render` into drawable form (`false` if revision already adopted); drop `render` and pass to [`UiRenderPass::update`].
	pub fn adopt(&mut self, render: &engine::Render) -> bool {
		if self.revision == Some(render.revision()) {
			return false;
		}
		if self.surface_revision != Some(render.surface_revision) {
			self.surface_ids.clone_from(&render.surface_ids);
			self.surface_revision = Some(render.surface_revision);
		}
		update_from_render(render, &mut self.data);
		self.revision = Some(render.revision());
		self.painted = render.painted();
		let [width, height] = [self.data.layout_size[0].max(1.0), self.data.layout_size[1].max(1.0)];
		let fractions = |rect: &Geometry| {
			[
				rect.x() / width,
				rect.y() / height,
				rect.right() / width,
				rect.bottom() / height,
			]
		};
		let mut coverage = crate::rendering::ScreenCoverage::default();
		for rect in render.opaque() {
			coverage.push_opaque(fractions(rect));
		}
		for rect in render.blurred() {
			coverage.push_blurred(fractions(rect));
		}
		self.coverage = coverage;
		self.damage_rects.clear();
		self.damage_base = render.damage().map(|(base, rects)| {
			self.damage_rects.extend_from_slice(rects);
			base
		});
		true
	}

	/// Returns the revision of the adopted render, or `None` before the first one.
	pub fn revision(&self) -> Option<engine::RenderRevision> {
		self.revision
	}

	/// Opaque and backdrop-blurred scene coverage fractions hinted via [`crate::rendering::render_pass::PassHints::coverage`] for VRS.
	pub(crate) fn coverage(&self) -> crate::rendering::ScreenCoverage {
		self.coverage
	}
}

impl UiRenderPass {
	/// Requests shared shader resources before sink-local images and descriptors are needed.
	pub(crate) fn request_pipelines(
		pipeline_manager: &crate::rendering::PipelineManagerClient,
	) -> [crate::rendering::PipelineRef; 8] {
		[
			"byte_engine/rendering/ui/ui.pipeline",
			"byte_engine/rendering/ui/layer-clear.pipeline",
			"byte_engine/rendering/ui/ui-moving.pipeline",
			"byte_engine/rendering/ui/backdrop-blur-downsample.pipeline",
			"byte_engine/rendering/ui/backdrop-blur-filter.pipeline",
			"byte_engine/rendering/ui/composite.pipeline",
			// Sinks are created after this request, so whether one has a scene under the UI is not known yet.
			"byte_engine/rendering/ui/layer-composite.pipeline",
			LAYER_OVER_PIPELINE,
		]
		.map(|path| pipeline_manager.request_pipeline(path))
	}

	/// Creates a UI pass named `name` (targets `<name>` / `<name> layer`) using [`crate::ui::Fonts`] matching [`crate::ui::Engine`] and `materials`.
	// Keep pipeline and fixed-buffer setup together since every handle is needed by frame preparation.
	#[allow(clippy::too_many_lines)]
	pub fn new(
		render_pass_builder: &mut RenderPassBuilder<'_>,
		name: &'static str,
		fonts: crate::ui::Fonts<'_>,
		materials: crate::ui::material::UiMaterials,
	) -> Self {
		// Blend over `main` in place when possible (including final target post-terminal).
		let over = render_pass_builder.draw_over_main(&[MAIN_ATTACHMENT_FORMAT]);
		// A sink without a scene pipeline has no `main`; the UI then composites over black.
		let scene: Option<ghi::ImageOrSwapchain> = match over {
			Some(main) => Some(main.into()),
			None => render_pass_builder.try_read_from("main").map(Into::into),
		};
		// Persistent layer omits `Storage` so Metal keeps compression; leaked name outlives the builder.
		let layer_name: &'static str = format!("{name} layer").leak();
		// A layer presented on its own clears to opaque black. Every composited layer clears to transparent black.
		let layer_is_frame = scene.is_none() && !render_pass_builder.is_terminal();
		let main_attachment = render_pass_builder.create_persistent_render_target(
			ghi::resources::image::Builder::new(MAIN_ATTACHMENT_FORMAT, ghi::Uses::RenderTarget | ghi::Uses::Image)
				.name(layer_name)
				.optimized_clear_value(ghi::ClearValue::Color(layer_clear_color(layer_is_frame))),
		);
		let pipeline_manager = render_pass_builder.pipeline_manager().clone();
		let [
			pipeline,
			clear_pipeline,
			moving_pipeline,
			blur_downsample_pipeline,
			blur_filter_pipeline,
			scene_composite_pipeline,
			layer_composite_pipeline,
			layer_over_pipeline,
		] = Self::request_pipelines(&pipeline_manager);

		let context = render_pass_builder.context();
		let uploads = UiUploadStaging::new(context);

		let primitive_buffer: ghi::BufferHandle<[UiPrimitive; MAX_UI_PRIMITIVES]> =
			context.build_buffer(per_frame_storage("UI Primitives"));
		let mask_buffer: ghi::BufferHandle<[UiClipMaskEntry; MAX_UI_MASKS]> =
			context.build_buffer(per_frame_storage("UI Clip Masks"));
		let material_parameter_buffer: ghi::BufferHandle<[[f32; 4]; MAX_UI_MATERIAL_PARAMETERS]> =
			context.build_buffer(per_frame_storage("UI Material Parameters"));
		let paint_buffer: ghi::BufferHandle<[UiPaintEntry; MAX_UI_PAINTS]> =
			context.build_buffer(per_frame_storage("UI Paints"));
		let path_curve_buffer = context.build_buffer(per_frame_storage("UI Path Curves"));
		let path_band_buffer = context.build_buffer(per_frame_storage("UI Path Bands"));
		let image_sampler = context.build_sampler(ghi::resources::sampler::Builder::new());
		// Every texture binding of the ubershader needs a texture, so unused ones share this one.
		let unused_texture: ghi::BaseImageHandle = context
			.build_image(
				ghi::resources::image::Builder::new(
					ghi::Formats::RGBA8UNORM,
					ghi::Uses::Image | ghi::Uses::TransferDestination,
				)
				.name("UI Unused Texture")
				.extent(Extent::square(1)),
			)
			.into();
		let text = {
			let curve_buffer = context.build_buffer(per_frame_storage("UI Glyph Curves"));
			let band_buffer = context.build_buffer(per_frame_storage("UI Glyph Bands"));
			UiText {
				glyphs: UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY),
				curve_buffer,
				band_buffer,
			}
		};
		let blur_images: [ghi::BaseImageHandle; UI_BLUR_IMAGES.len()] = std::array::from_fn(|index| {
			// Shadows draw their caster into the backdrop, so it is a render target as well as the resolve's output.
			let uses = if index == UI_BLUR_BACKDROP {
				ghi::Uses::Image | ghi::Uses::Storage | ghi::Uses::RenderTarget
			} else {
				ghi::Uses::Image | ghi::Uses::Storage
			};
			context
				.build_image(
					ghi::resources::image::Builder::new(MAIN_ATTACHMENT_FORMAT, uses)
						.name(UI_BLUR_IMAGES[index])
						.copies(ghi::Copies::PerFrame),
				)
				.into()
		});
		let main_attachment_image: ghi::BaseImageHandle = main_attachment.into();
		// Without a scene the composites place the layer over black, so their sets have no scene binding.
		let composite_pipeline = match scene {
			Some(_) => scene_composite_pipeline,
			None => layer_composite_pipeline,
		};
		// Composite into a new `main` when incoming `main` isn't blendable or a terminal pass has no `main`.
		let presentation = match (over, scene) {
			(Some(main), _) => {
				// The final target has the swapchain's format, which the same blend is built for.
				let layer_over_pipeline = if main.format() == MAIN_ATTACHMENT_FORMAT {
					layer_over_pipeline
				} else {
					pipeline_manager.request_pipeline_for_target(LAYER_OVER_PIPELINE, main.format())
				};
				let main = main.into();
				Presentation::Over {
					pipeline: layer_over_pipeline,
					main,
				}
			}
			(None, None) if layer_is_frame => {
				render_pass_builder.alias(layer_name, "main");
				Presentation::Layer
			}
			_ => {
				let output = render_pass_builder
					.create_main_render_target(
						ghi::resources::image::Builder::new(MAIN_ATTACHMENT_FORMAT, ghi::Uses::Storage | ghi::Uses::Image)
							.name(name),
					)
					.into();
				Presentation::Composite { output }
			}
		};
		Self {
			name,
			pipeline_manager,
			pipeline,
			clear_pipeline,
			moving_pipeline,
			materials,
			material_states: HashMap::default(),
			material_parameters: Vec::new(),
			material_parameter_buffer,
			material_waiting: false,
			reported_material_capacity: false,
			primitive_buffer,
			mask_buffer,
			paint_buffer,
			primitive_copies_current: [false; ghi::MAX_FRAMES_IN_FLIGHT],
			sets: None,
			unused_texture,
			scene,
			image_sampler,
			image_textures: HashMap::default(),
			spare_image_textures: Vec::new(),
			path_curve_buffer,
			path_band_buffer,
			blur_downsample_pipeline,
			blur_filter_pipeline,
			blur_images,
			blur_textures_bound: false,
			layer: main_attachment_image,
			composite_pipeline,
			presentation,
			layer_clear: 0,
			blur_extent: Extent::square(0),
			geometry: UiGeometryState {
				layer_revision: None,
				layer_extent: None,
				follows_scene: scene.is_some(),
				adopted: AdoptedRender::default(),
				caches: UiGeometryCaches::default(),
				damage: Vec::new(),
				text,
				paths: UiPathCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY),
				prepared: None,
				masks: UiMaskTable::default(),
				paints: UiPaintTable::default(),
				text_system: TextSystem::with_fonts(fonts),
				primitives: Vec::new(),
				built: UiBuilt::default(),
				built_pending: false,
				staged: None,
			},
			reported_capacity_limit: false,
			reported_dropped_glyphs: false,
			reported_image_limit: false,
			reported_dropped_paths: false,
			font_revision: 0,
			uploads,
		}
	}

	/// Creates and writes the pass's descriptor sets once its compiled pipelines publish their layouts.
	fn ensure_sets(&mut self, frame: &mut ghi::implementation::Frame) -> bool {
		if self.sets.is_some() {
			return true;
		}
		let Some(layout) = self.pipeline_manager.layout(self.pipeline, UI_LAYER) else {
			return false;
		};
		let composite_layer = match self.scene {
			Some(_) => UI_COMPOSITE_LAYER,
			None => UI_LAYER_COMPOSITE_LAYER,
		};
		let Some(composite_layout) = self.pipeline_manager.layout(self.composite_pipeline, composite_layer) else {
			return false;
		};
		let Some(blur_layout) = self.pipeline_manager.layout(self.blur_downsample_pipeline, UI_BLUR_LAYER) else {
			return false;
		};
		let over_layout = match self.presentation {
			Presentation::Over { pipeline, .. } => {
				let Some(over_layout) = self.pipeline_manager.layout(pipeline, UI_LAYER_OVER_LAYER) else {
					return false;
				};
				Some(over_layout)
			}
			_ => None,
		};

		let descriptor_set = layout.create_set(frame, "UI");
		frame.write(&[
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("primitives"), self.primitive_buffer.into()),
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("masks"), self.mask_buffer.into()),
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("paints"), self.paint_buffer.into()),
			ghi::DescriptorWrite::buffer(
				descriptor_set,
				layout.slot("material_parameters"),
				self.material_parameter_buffer.into(),
			),
			ghi::DescriptorWrite::combined_image_sampler(
				descriptor_set,
				layout.slot("full_blurred_texture"),
				self.unused_texture,
				self.image_sampler,
				ghi::Layouts::Read,
			),
			ghi::DescriptorWrite::combined_image_sampler(
				descriptor_set,
				layout.slot("half_blurred_texture"),
				self.unused_texture,
				self.image_sampler,
				ghi::Layouts::Read,
			),
			ghi::DescriptorWrite::buffer(
				descriptor_set,
				layout.slot("glyph_curves"),
				self.geometry.text.curve_buffer.into(),
			),
			ghi::DescriptorWrite::buffer(
				descriptor_set,
				layout.slot("glyph_bands"),
				self.geometry.text.band_buffer.into(),
			),
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("path_curves"), self.path_curve_buffer.into()),
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("path_bands"), self.path_band_buffer.into()),
		]);
		for slot in 0..UI_TEXTURE_SLOTS {
			frame.write(&[ghi::DescriptorWrite::combined_image_sampler_array(
				descriptor_set,
				layout.slot("textures"),
				self.unused_texture,
				self.image_sampler,
				ghi::Layouts::Read,
				slot,
			)]);
		}

		let blur_resolve_descriptor_set = composite_layout.create_set(frame, "UI Backdrop Resolve");
		let layer = self.layer;
		let scene = self.scene;
		let write_composite_set =
			|frame: &mut ghi::implementation::Frame, set: ghi::DescriptorSetHandle, result: ghi::ImageOrSwapchain| {
				frame.write(&[
					ghi::DescriptorWrite::image(set, composite_layout.slot("layer"), layer, ghi::Layouts::General),
					match result {
						ghi::ImageOrSwapchain::Image(image) => {
							ghi::DescriptorWrite::image(set, composite_layout.slot("result"), image, ghi::Layouts::General)
						}
						ghi::ImageOrSwapchain::Swapchain(swapchain) => {
							ghi::DescriptorWrite::swapchain(set, composite_layout.slot("result"), swapchain)
						}
					},
				]);
				match scene {
					Some(ghi::ImageOrSwapchain::Image(scene)) => frame.write(&[ghi::DescriptorWrite::image(
						set,
						composite_layout.slot("scene"),
						scene,
						ghi::Layouts::General,
					)]),
					// A blur over the final target resolves its backdrop from the window's own image.
					Some(ghi::ImageOrSwapchain::Swapchain(scene)) => {
						frame.write(&[ghi::DescriptorWrite::swapchain(set, composite_layout.slot("scene"), scene)]);
					}
					None => {}
				}
			};
		write_composite_set(frame, blur_resolve_descriptor_set, self.blur_images[UI_BLUR_BACKDROP].into());

		let present_set = match self.presentation {
			Presentation::Over { .. } => {
				let over_layout = over_layout.expect("Presentation::Over checked its layout above.");
				let set = over_layout.create_set(frame, "UI Layer Over");
				let binder = over_layout.binder(set);
				frame.write(&[binder.sampled("layer", self.layer, self.image_sampler)]);
				Some(set)
			}
			Presentation::Layer => None,
			Presentation::Composite { output } => {
				let set = composite_layout.create_set(frame, "UI Composite");
				write_composite_set(frame, set, output);
				Some(set)
			}
		};

		let blur_sets = UI_BLUR_STAGES.map(|(name, source, output)| {
			let set = blur_layout.create_set(frame, name);
			let binder = blur_layout.binder(set);
			frame.write(&[
				binder.sampled("source_texture", self.blur_images[source], self.image_sampler),
				binder.image("result_texture", self.blur_images[output]),
			]);
			set
		});

		self.sets = Some(UiDescriptorSets {
			layout,
			descriptor_set,
			blur_sets,
			blur_resolve_descriptor_set,
			present_set,
		});
		true
	}

	/// Binds an image to a texture slot and returns `(slot, Option<owned_to_upload>)`, or `None` if all slots are active.
	fn ensure_image_texture(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		source: usize,
	) -> Option<(u32, Option<ghi::BaseImageHandle>)> {
		let image = &self.geometry.adopted.data.images[source];
		let (image_id, version, extent) = (image.image_id, image.version, (image.source_width, image.source_height));
		let external = match &image.source {
			ImageSource::Gpu(handle) => Some(ghi::BaseImageHandle::from(*handle)),
			ImageSource::Pixels(_) => None,
		};

		// The slot the image is bound to, and the binding it had: none for an image that just took a slot.
		let (slot, bound) = match self.image_textures.get(&image_id) {
			Some(texture) => (texture.slot, Some(texture.binding)),
			None => {
				let slot = (UI_FIRST_IMAGE_TEXTURE_SLOT..UI_TEXTURE_SLOTS)
					.find(|slot| self.image_textures.values().all(|texture| texture.slot != *slot))
					.or_else(|| {
						// Evict an unused slot and recycle its owned texture.
						let shown = &self.geometry.adopted.data.images;
						let stale = self
							.image_textures
							.keys()
							.copied()
							.find(|id| shown.iter().all(|image| image.image_id != *id))?;
						let texture = self.image_textures.remove(&stale)?;
						if let UiImageBinding::Owned(owned) = texture.binding {
							self.spare_image_textures.push(owned);
						}
						Some(texture.slot)
					})?;
				(slot, None)
			}
		};

		// A GPU image binds where it is; a bitmap keeps its owned texture, or takes a spare or a new one.
		let binding = match (external, bound) {
			(Some(external), _) => UiImageBinding::External(external),
			(None, Some(owned @ UiImageBinding::Owned(_))) => owned,
			(None, _) => UiImageBinding::Owned(self.spare_image_textures.pop().unwrap_or_else(|| {
				frame
					.build_image(
						ghi::resources::image::Builder::new(
							ghi::Formats::RGBA8UNORM,
							ghi::Uses::Image | ghi::Uses::TransferDestination,
						)
						.name("UI Image")
						.extent(Extent::rectangle(extent.0, extent.1)),
					)
					.into()
			})),
		};
		if bound != Some(binding) {
			// A slot that switches to a GPU image gives its owned texture back for the next bitmap.
			if let Some(UiImageBinding::Owned(owned)) = bound {
				self.spare_image_textures.push(owned);
			}
			let sets = self.sets.as_ref().expect("UI descriptor sets are created before applying geometry.");
			frame.write(&[ghi::DescriptorWrite::combined_image_sampler_array(
				sets.descriptor_set,
				sets.layout.slot("textures"),
				binding.image(),
				self.image_sampler,
				ghi::Layouts::Read,
				slot,
			)]);
		}

		let texture = self.image_textures.entry(image_id).or_insert(UiImageTexture {
			version: u64::MAX,
			extent: (0, 0),
			binding,
			slot,
		});
		// A newly bound owned texture holds no texels yet.
		if bound != Some(binding) {
			texture.version = u64::MAX;
		}
		texture.binding = binding;
		match binding {
			UiImageBinding::Owned(owned) if texture.version != version || texture.extent != extent => {
				frame.resize_image(owned, Extent::rectangle(extent.0, extent.1));
				texture.version = version;
				texture.extent = extent;
				Some((slot, Some(owned)))
			}
			_ => Some((slot, None)),
		}
	}

	/// Stages changed bitmap texels for pre-draw buffer-to-image copies.
	fn stage_uploads(&mut self, frame: &mut ghi::implementation::Frame, images: &[(ghi::BaseImageHandle, usize)]) {
		let sources = &self.geometry.adopted.data.images;
		let image_region = |source: usize| ghi::resources::image::Region {
			offset: [0, 0],
			size: [sources[source].source_width, sources[source].source_height],
		};
		let size: usize = images
			.iter()
			.map(|&(_, source)| {
				let region = image_region(source);
				if region.size[0] == 0 || region.size[1] == 0 {
					0
				} else {
					region_layout(ghi::Formats::RGBA8UNORM, region).padded_size
				}
			})
			.sum();
		if size == 0 {
			return;
		}
		let mut writer = self.uploads.begin(frame, size);
		for &(image, source) in images {
			// Only bitmaps get an owned texture to copy into.
			let Some(pixels) = sources[source].source.pixels() else {
				continue;
			};
			let region = image_region(source);
			// UI images hold compact RGBA8 rows.
			let stride = region.size[0] as usize * 4;
			writer.copy(image, ghi::Formats::RGBA8UNORM, region, pixels, stride);
		}
	}

	/// Adopts an [`AdoptedRender`] (revisions are per-[`engine::Engine`]; unchanged revisions skip geometry rebuilds).
	pub fn update(&mut self, adopted: &AdoptedRender) {
		adopt_render(&mut self.geometry.adopted, &mut self.geometry.caches, adopted);
	}

	/// Replaces this pass's fonts when [`UiOverlay::font_revision`] advanced, resetting cached glyphs so text redraws
	/// with the newly loaded faces.
	fn sync_fonts(&mut self, fonts: crate::ui::Fonts<'_>, revision: u64) {
		if self.font_revision != revision {
			self.font_revision = revision;
			self.geometry.text_system = TextSystem::with_fonts(fonts);
			self.geometry.text.glyphs.reset();
			self.geometry.layer_revision = None;
			self.geometry.prepared = None;
		}
	}

	/// Pixel bounds of all painted UI (plus damage margin), or `None` if empty.
	fn painted_region(&self, extent: Extent) -> Option<UiPixelRegion> {
		let rect = self.geometry.adopted.painted?;
		let [sx, sy] = pixel_scale(extent, self.geometry.adopted.data.layout_size);
		UiPixelRegion::from_bounds(scaled_bounds(rect, sx, sy), UI_DAMAGE_MARGIN_PIXELS, extent)
	}

	/// Resolves every core GPU pipeline handle needed to record a frame, or `None` while any is still compiling.
	fn resolve_pipelines(&self) -> Option<ResolvedPipelines> {
		Some(ResolvedPipelines {
			still: self.pipeline_manager.pipeline(self.pipeline)?,
			moving: self.pipeline_manager.pipeline(self.moving_pipeline)?,
			clear: self.pipeline_manager.pipeline(self.clear_pipeline)?,
			blur_downsample: self.pipeline_manager.pipeline(self.blur_downsample_pipeline)?,
			blur_filter: self.pipeline_manager.pipeline(self.blur_filter_pipeline)?,
			composite: self.pipeline_manager.pipeline(self.composite_pipeline)?,
		})
	}

	/// Whether every pipeline a frame records with is compiled.
	fn pipelines_ready(&self) -> bool {
		self.resolve_pipelines().is_some()
	}

	/// Uploads the geometry [`UiGeometryState::build_geometry`] built and describes it as the prepared frame.
	// Keep every upload in one rebuild so the prepared frame always describes what the GPU buffers hold.
	#[allow(clippy::too_many_lines)]
	fn apply_geometry(&mut self, frame: &mut ghi::implementation::Frame, extent: Extent, frame_allocator: &bumpalo::Bump) {
		let _span = tracing::debug_span!("Ui::apply_geometry", pass = self.name).entered();
		// Taken so the pass's own methods run below; the lists go back at the end to keep their storage.
		let mut primitives = std::mem::take(&mut self.geometry.built);

		let mut images_without_texture = 0;
		let mut image_uploads = bumpalo::collections::Vec::new_in(frame_allocator);
		for &(primitive, source) in &primitives.images {
			match self.ensure_image_texture(frame, source as usize) {
				Some((slot, upload)) => {
					primitives.primitives[primitive as usize].data0 = slot;
					image_uploads.extend(upload.map(|image| (image, source as usize)));
				}
				None => {
					// An empty quad rasterizes nothing, which keeps the records after it in place.
					primitives.primitives[primitive as usize].bounds = [0.0; 4];
					images_without_texture += 1;
				}
			}
		}
		self.stage_uploads(frame, &image_uploads);
		let material_pipelines = self.place_materials(&primitives.materials, &mut primitives.primitives, extent);

		warn_once(&mut self.reported_capacity_limit, primitives.truncated, || {
			format!(
				"UI primitive capacity exceeded; some elements were not drawn, or lost their clip or gradient. The most likely cause is that the UI needs more than {MAX_UI_PRIMITIVES} rectangles, glyphs, images, and curve pieces, more than {MAX_UI_MASKS} clip masks, or more than {MAX_UI_PAINTS} gradients in a single frame. Draw fewer elements at once, for example by virtualizing long lists."
			)
		});
		warn_once(&mut self.reported_dropped_glyphs, primitives.dropped_glyphs > 0, || {
			format!(
				"UI glyph capacity exceeded; {} glyphs were not drawn. The most likely cause is that one frame uses more distinct glyphs than the glyph curve buffers can hold.",
				primitives.dropped_glyphs
			)
		});
		warn_once(&mut self.reported_image_limit, images_without_texture > 0, || {
			format!(
				"UI image capacity exceeded; {images_without_texture} images were not drawn. The most likely cause is that the UI shows more than {} distinct images at once.",
				UI_TEXTURE_SLOTS - UI_FIRST_IMAGE_TEXTURE_SLOT
			)
		});

		warn_once(&mut self.reported_dropped_paths, primitives.dropped_paths > 0, || {
			format!(
				"UI path capacity exceeded; {} path fills were not drawn. The most likely cause is that one frame draws more distinct path outlines than the path curve buffers can hold.",
				primitives.dropped_paths
			)
		});

		// Earlier frames may still draw the previous records, so each frame's copy receives these on its own frame.
		self.geometry.primitives = std::mem::take(&mut primitives.primitives);
		self.primitive_copies_current = [false; ghi::MAX_FRAMES_IN_FLIGHT];

		self.prepare_blur_targets(frame, &primitives.steps, extent);

		// The previous frame is replaced below; retain its step, damage, and run allocations across rebuilds.
		let (mut steps, mut damage, mut runs) = self
			.geometry
			.prepared
			.take()
			.map(|prepared| (prepared.steps, prepared.damage, prepared.runs))
			.unwrap_or_default();
		steps.clear();
		steps.extend_from_slice(&primitives.steps);
		damage.clone_from(&self.geometry.damage);
		// Record moving and material runs (materials always draw still).
		runs.clear();
		let push_run = |runs: &mut Vec<(u32, u32, UiRun)>, index: u32, kind: UiRun| match runs.last_mut() {
			Some((_, end, last)) if *end == index && *last == kind => *end = index + 1,
			_ => runs.push((index, index + 1, kind)),
		};
		for &(index, slot) in &material_pipelines.records {
			push_run(&mut runs, index, UiRun::Material(slot));
		}
		if self.geometry.masks.has_motion() {
			let mut materials = material_pipelines.records.iter().map(|&(index, _)| index).peekable();
			for (index, primitive) in self.geometry.primitives.iter().enumerate() {
				let index = index as u32;
				if materials.next_if_eq(&index).is_none() && self.geometry.masks.moves(primitive.mask()) {
					push_run(&mut runs, index, UiRun::Moving);
				}
			}
			// The two lists are each in record order and never overlap, so ordering by start interleaves them.
			runs.sort_unstable_by_key(|&(first, ..)| first);
		}

		// Keep record 0 transparent for shadow casters; append an opaque clear quad when `Presentation::Layer`.
		self.layer_clear = 0;
		if matches!(self.presentation, Presentation::Layer) && self.geometry.primitives.len() < MAX_UI_PRIMITIVES {
			self.layer_clear = self.geometry.primitives.len() as u32;
			self.geometry.primitives.push(UiPrimitive {
				color: [0.0, 0.0, 0.0, 1.0],
				..clear_primitive(extent)
			});
		}

		self.geometry.prepared = Some(UiPreparedFrame {
			revision: self.geometry.adopted.revision,
			extent,
			glyph_generation: self.geometry.text.generation(),
			path_generation: self.geometry.paths.generation(),
			damage,
			steps,
			runs,
			material_pipelines: material_pipelines.pipelines,
		});
		self.geometry.built = primitives;
	}

	/// Grows active blur images to fit `steps`'s largest backdrop and binds the blur outputs on first use.
	fn prepare_blur_targets(&mut self, frame: &mut ghi::implementation::Frame, steps: &[UiStep], extent: Extent) {
		let (uses_full, uses_half, needed) =
			steps
				.iter()
				.fold((false, false, [0, 0]), |(full, half, needed), step| match step {
					UiStep::Blur(blur) => (
						full || blur_uses_full_resolution(blur.resolution_mix),
						half || blur_uses_half_resolution(blur.resolution_mix),
						[
							needed[0].max(blur.backdrop.extent.width()),
							needed[1].max(blur.backdrop.extent.height()),
						],
					),
					UiStep::Draw { .. } => (full, half, needed),
				});
		if !uses_full && !uses_half {
			return;
		}
		// Grow blur images only to the largest active backdrop (not full viewport) and only for active paths.
		self.blur_extent = blur_image_extent(self.blur_extent, needed, extent);
		frame.resize_image(self.blur_images[UI_BLUR_BACKDROP], self.blur_extent);
		if uses_full {
			frame.resize_image(self.blur_images[UI_BLUR_FULL_SCRATCH], self.blur_extent);
			frame.resize_image(self.blur_images[UI_BLUR_FULL_OUTPUT], self.blur_extent);
		}
		if uses_half {
			let half_extent = blur_half_extent(self.blur_extent);
			for image in &self.blur_images[UI_BLUR_HALF_SOURCE..=UI_BLUR_HALF_OUTPUT] {
				frame.resize_image(*image, half_extent);
			}
		}
		if !self.blur_textures_bound {
			let sets = self.sets.as_ref().expect("UI descriptor sets are created before applying geometry.");
			let bind = |name, image| {
				ghi::DescriptorWrite::combined_image_sampler(
					sets.descriptor_set,
					sets.layout.slot(name),
					self.blur_images[image],
					self.image_sampler,
					ghi::Layouts::Read,
				)
			};
			frame.write(&[
				bind("full_blurred_texture", UI_BLUR_FULL_OUTPUT),
				bind("half_blurred_texture", UI_BLUR_HALF_OUTPUT),
			]);
			self.blur_textures_bound = true;
		}
	}

	/// Packs material-fill scale/parameters into records and returns their pipelines (unready materials zero their bounds and set `material_waiting`).
	fn place_materials(
		&mut self,
		materials: &[(u32, u32)],
		primitives: &mut [UiPrimitive],
		extent: Extent,
	) -> UiMaterialPlacement {
		self.material_parameters.clear();
		let mut placement = UiMaterialPlacement::default();
		if materials.is_empty() {
			return placement;
		}
		self.poll_materials();
		let pixels_per_unit = pixel_scale(extent, self.geometry.adopted.data.layout_size);
		let mut over_capacity = false;
		for &(record, fill) in materials {
			let fill = &self.geometry.adopted.data.materials[fill as usize];
			let primitive = &mut primitives[record as usize];
			let state = if let Some(state) = self.material_states.get(fill.material.id.as_ref()) {
				state
			} else {
				self.materials.request(&fill.material.id);
				self.material_states
					.entry(fill.material.id.to_string())
					.or_insert(UiMaterialState::Reading)
			};
			let ready = match state {
				UiMaterialState::Ready { layout, pipeline } if self.pipeline_manager.pipeline(*pipeline).is_some() => {
					Some((&*layout, *pipeline))
				}
				// Read but not compiled, or a compile that failed and logged why; only a pending one is waited on.
				UiMaterialState::Ready { pipeline, .. } => {
					self.material_waiting |=
						matches!(self.pipeline_manager.get(*pipeline), crate::rendering::PipelineState::Pending);
					None
				}
				UiMaterialState::Reading => {
					self.material_waiting = true;
					None
				}
				UiMaterialState::Failed => None,
			};
			let Some((layout, pipeline)) = ready else {
				primitive.bounds = [0.0; 4];
				continue;
			};
			let first = self.material_parameters.len();
			// A material fill has no gradient, so its paint entry carries its placement instead.
			let paint = if first + layout.entries.len() <= MAX_UI_MATERIAL_PARAMETERS {
				self.geometry.paints.push(UiPaintEntry {
					axis: [
						pixels_per_unit[0] * fill.scale[0],
						pixels_per_unit[1] * fill.scale[1],
						first as f32,
						0.0,
					],
					..UiPaintEntry::default()
				})
			} else {
				0
			};
			if paint == 0 {
				over_capacity = true;
				primitive.bounds = [0.0; 4];
				continue;
			}
			// Each entry takes the element's value when it sets one of the parameter's type, else the material's.
			self.material_parameters.extend(layout.entries.iter().map(|(name, default)| {
				fill.material
					.parameters
					.iter()
					.find(|(set, value)| set == name && value.width == default.width)
					.map_or(default.components, |(_, value)| value.components)
			}));
			primitive.set_paint(paint);
			let slot = placement
				.pipelines
				.iter()
				.position(|placed| *placed == pipeline)
				.unwrap_or_else(|| {
					placement.pipelines.push(pipeline);
					placement.pipelines.len() - 1
				});
			placement.records.push((record, slot as u32));
		}
		warn_once(&mut self.reported_material_capacity, over_capacity, || {
			format!(
				"UI material parameter capacity exceeded; some material fills were not drawn. The most likely cause is that one frame paints more than {MAX_UI_MATERIAL_PARAMETERS} material parameter values. Paint fewer elements with materials, or give their materials fewer parameters."
			)
		});
		placement
	}

	/// Takes the materials the loader finished reading, requesting the pipeline of each one that can draw.
	fn poll_materials(&mut self) {
		for (id, state) in self.material_states.iter_mut() {
			if !matches!(state, UiMaterialState::Reading) {
				continue;
			}
			*state = match self.materials.read(id) {
				crate::ui::material::UiMaterialRead::Reading => continue,
				crate::ui::material::UiMaterialRead::Ready(layout) => UiMaterialState::Ready {
					pipeline: self
						.pipeline_manager
						.request_pipeline_with_shader(crate::ui::material::UI_MATERIAL_PIPELINE, &layout.shader),
					layout,
				},
				crate::ui::material::UiMaterialRead::Failed => UiMaterialState::Failed,
			};
		}
	}

	/// Returns whether every material the prepared frame waited for is read and compiled, or failed.
	fn materials_settled(&self) -> bool {
		self.material_states.values().all(|state| match state {
			UiMaterialState::Reading => false,
			UiMaterialState::Ready { pipeline, .. } => {
				!matches!(self.pipeline_manager.get(*pipeline), crate::rendering::PipelineState::Pending)
			}
			UiMaterialState::Failed => true,
		})
	}

	/// Uploads primitives, masks, paints, and outlines into the current frame-in-flight copy if dirty.
	fn upload_frame_copies(&mut self, frame: &mut ghi::implementation::Frame) {
		self.geometry
			.text
			.glyphs
			.upload(frame, self.geometry.text.curve_buffer, self.geometry.text.band_buffer);
		self.geometry
			.paths
			.upload(frame, self.path_curve_buffer, self.path_band_buffer);

		let sequence = frame.key().sequence_index() as usize;
		if self.primitive_copies_current[sequence] {
			return;
		}
		frame.map(self.primitive_buffer)[..self.geometry.primitives.len()].copy_from_slice(&self.geometry.primitives);
		let masks = self.geometry.masks.entries();
		frame.map(self.mask_buffer)[..masks.len()].copy_from_slice(masks);
		// Entry zero is never read, so a frame without gradients or materials copies nothing.
		let paints = self.geometry.paints.entries();
		if paints.len() > 1 {
			frame.map(self.paint_buffer)[..paints.len()].copy_from_slice(paints);
		}
		if !self.material_parameters.is_empty() {
			frame.map(self.material_parameter_buffer)[..self.material_parameters.len()]
				.copy_from_slice(&self.material_parameters);
		}
		self.primitive_copies_current[sequence] = true;
	}
}

/// Compiled GPU pipeline handles needed to record a UI frame.
#[derive(Clone, Copy)]
struct ResolvedPipelines {
	still: ghi::PipelineHandle,
	moving: ghi::PipelineHandle,
	clear: ghi::PipelineHandle,
	blur_downsample: ghi::PipelineHandle,
	blur_filter: ghi::PipelineHandle,
	composite: ghi::PipelineHandle,
}

/// Clear color for the UI layer: opaque black when it is the frame itself, transparent when composited over a scene.
fn layer_clear_color(layer_is_frame: bool) -> RGBA {
	if layer_is_frame {
		RGBA::new(0.0, 0.0, 0.0, 1.0)
	} else {
		RGBA::transparent()
	}
}

/// Per-frame host-writable storage buffer so CPU updates never clobber in-flight GPU reads.
fn per_frame_storage(name: &str) -> ghi::resources::buffer::Builder<'_> {
	ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
		.name(name)
		.host_access(ghi::HostAccess::Write)
		.copies(ghi::Copies::PerFrame)
}

fn dispatch_region(
	command_buffer: &mut ghi::implementation::CommandBufferRecording,
	pipeline: ghi::PipelineHandle,
	descriptor_set: ghi::DescriptorSetHandle,
	push: impl bytemuck::Pod,
	region: UiPixelRegion,
) {
	let compute = command_buffer.bind_compute_pipeline(pipeline);
	compute.bind_descriptor_sets(&[descriptor_set]);
	compute.write_push_constant(0, push);
	compute.dispatch(ghi::DispatchExtent::new(region.extent, Extent::square(UI_REGION_WORKGROUP)));
}

/// Draws `count` records, from the one `push` starts at, with `pipeline`, once into every region of `scissors`.
fn draw_records<'p>(
	render_pass: &mut impl RasterizationRenderPassMode<'p>,
	pipeline: ghi::PipelineHandle,
	descriptor_set: ghi::PassDescriptorSet<'p>,
	push: UiDrawPush,
	count: u32,
	scissors: &[UiPixelRegion],
) {
	let draw = render_pass.bind_raster_pipeline(pipeline);
	draw.bind_descriptor_sets(&[descriptor_set]);
	draw.write_push_constant(0, push);
	for region in scissors {
		draw.set_scissor(region.origin, region.extent);
		draw.draw(count * UI_VERTICES_PER_PRIMITIVE, 1, 0, 0);
	}
}

/// Splits `[first, first + count)` into consecutive pipeline runs against sorted, disjoint non-still `runs`.
fn draw_runs(first: u32, count: u32, runs: &[(u32, u32, UiRun)]) -> impl Iterator<Item = (u32, u32, UiRun)> + '_ {
	let end = first + count;
	// The first range that ends past the draw's start; earlier ones lie before it.
	let mut next = runs.partition_point(|&(_, range_end, _)| range_end <= first);
	let mut cursor = first;
	std::iter::from_fn(move || {
		if cursor >= end {
			return None;
		}
		let run = match runs.get(next) {
			Some(&(range_first, range_end, run)) if range_first <= cursor => {
				next += 1;
				(cursor, range_end.min(end) - cursor, run)
			}
			Some(&(range_first, ..)) => (cursor, range_first.min(end) - cursor, UiRun::Still),
			None => (cursor, end - cursor, UiRun::Still),
		};
		cursor += run.1;
		Some(run)
	})
}

/// Records a separable Gaussian blur: a horizontal filter stage through `x_set`, then a vertical one through `y_set`.
fn separable_blur(
	command_buffer: &mut ghi::implementation::CommandBufferRecording,
	filter_pipeline: ghi::PipelineHandle,
	[x_set, y_set]: [ghi::DescriptorSetHandle; 2],
	kernel: UiBlurKernel,
	regions: UiBlurPathRegions,
) {
	for (set, direction, region) in [(x_set, [1.0, 0.0], regions.horizontal), (y_set, [0.0, 1.0], regions.vertical)] {
		dispatch_region(command_buffer, filter_pipeline, set, kernel.push(direction, region), region);
	}
}

/// Records one backdrop- or shadow-blur step and returns its blur window origin for subsequent draws.
#[allow(clippy::too_many_arguments)]
fn record_blur_step(
	command_buffer: &mut ghi::implementation::CommandBufferRecording,
	blur: &UiBlurDispatch,
	extent: Extent,
	blur_extent: Extent,
	blur_backdrop: ghi::BaseImageHandle,
	descriptor_set: ghi::DescriptorSetHandle,
	blur_resolve_descriptor_set: ghi::DescriptorSetHandle,
	blur_sets: [ghi::DescriptorSetHandle; UI_BLUR_STAGES.len()],
	pipelines: ResolvedPipelines,
) -> [u32; 2] {
	// Blur images are windowed to this blur's footprint (half-res at half origin).
	let window = blur_window(blur.backdrop, extent, blur_extent);
	let half_window = window.map(|origin| origin / UI_BLUR_HALF_DOWNSCALE);
	command_buffer.region(
		|label| match blur.source {
			UiBlurSource::Backdrop => label.write_str("UI Backdrop Blur"),
			UiBlurSource::Shape { .. } => label.write_str("UI Shadow Blur"),
		},
		|command_buffer| {
			match blur.source {
				// The blur samples the scene under the UI drawn so far, resolved for its footprint only.
				UiBlurSource::Backdrop => dispatch_region(
					command_buffer,
					pipelines.composite,
					blur_resolve_descriptor_set,
					UiCompositePush {
						origin: blur.backdrop.origin,
						extent: blur.backdrop.push_extent(),
						target: window,
					},
					blur.backdrop,
				),
				// A shadow blurs its caster alone: the footprint is cleared and the caster drawn in white.
				UiBlurSource::Shape { first, count } => {
					// The caster lands where the images hold it, so its draws start at the window.
					let caster_push = |first: u32| UiDrawPush {
						viewport: viewport_size(blur_extent),
						first,
						padding: 0,
						target_origin: window.map(|origin| origin as f32),
						blur_origin: [0.0; 2],
					};
					let scissor = blur.backdrop.relative_to(window);
					let attachments = [ghi::AttachmentInformation::color(
						blur_backdrop,
						ghi::Layouts::RenderTarget,
						ghi::LoadOp::Load,
						ghi::StoreOp::Store,
					)];
					let mut pass = command_buffer.render_pass(blur_extent, &attachments);
					let descriptor_set = pass.use_set(descriptor_set);
					let render_pass = pass.begin();
					draw_records(render_pass, pipelines.clear, descriptor_set, caster_push(0), 1, &[scissor]);
					draw_records(render_pass, pipelines.still, descriptor_set, caster_push(first), count, &[scissor]);
					render_pass.end_render_pass();
				}
			}

			if blur_uses_full_resolution(blur.resolution_mix) {
				separable_blur(
					command_buffer,
					pipelines.blur_filter,
					[blur_sets[UI_BLUR_FULL_X], blur_sets[UI_BLUR_FULL_Y]],
					blur.full_kernel,
					blur.full_regions.relative_to(window),
				);
			}
			if blur_uses_half_resolution(blur.resolution_mix) {
				let downsample = blur.half_regions.downsample.relative_to(half_window);
				dispatch_region(
					command_buffer,
					pipelines.blur_downsample,
					blur_sets[UI_BLUR_HALF_DOWNSAMPLE],
					UiRegionPush::from(downsample),
					downsample,
				);
				separable_blur(
					command_buffer,
					pipelines.blur_filter,
					[blur_sets[UI_BLUR_HALF_X], blur_sets[UI_BLUR_HALF_Y]],
					blur.half_kernel,
					blur.half_regions.filter.relative_to(half_window),
				);
			}
		},
	);
	window
}

/// Presents the UI layer (`Over` blends `painted` in place, `Layer` is a no-op, `Composite` dispatches compute).
fn record_present(
	command_buffer: &mut ghi::implementation::CommandBufferRecording,
	presentation: Presentation,
	present_set: Option<ghi::DescriptorSetHandle>,
	pipeline: ghi::PipelineHandle,
	extent: Extent,
	painted: Option<UiPixelRegion>,
) {
	match presentation {
		Presentation::Over { main, .. } => {
			let Some(descriptor_set) = present_set else {
				return;
			};
			// The layer is transparent outside what the UI paints, so only those pixels are blended.
			let Some(painted) = painted else {
				return;
			};
			// The blend stage reads and writes `main` where it lies, so the scene is neither copied nor written anew.
			let attachments = [ghi::AttachmentInformation::color(
				main,
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Load,
				ghi::StoreOp::Store,
			)];
			let mut pass = command_buffer.render_pass(extent, &attachments);
			let descriptor_set = pass.use_set(descriptor_set);
			let render_pass = pass.begin();
			let draw = render_pass.bind_screen_pipeline(pipeline);
			draw.bind_descriptor_sets(&[descriptor_set]);
			draw.set_scissor(painted.origin, painted.extent);
			draw.draw_screen();
			render_pass.end_render_pass();
		}
		Presentation::Layer => {}
		Presentation::Composite { .. } => {
			let Some(descriptor_set) = present_set else {
				return;
			};
			let full = UiPixelRegion::full(extent);
			dispatch_region(
				command_buffer,
				pipeline,
				descriptor_set,
				UiCompositePush {
					origin: full.origin,
					extent: full.push_extent(),
					target: [0, 0],
				},
				full,
			);
		}
	}
}

/// Shared [`RenderFeature`] adopting published UI renders once for all sinks' [`UiRenderPass`]es (register via [`crate::rendering::Renderer::add_render_pass`]).
pub struct UiOverlay {
	name: &'static str,
	/// The fonts every sink's pass draws text with, the first being the default.
	fonts: Vec<(&'static str, std::sync::Arc<[u8]>)>,
	/// Incremented whenever [`Self::set_fonts`] updates `fonts`, so each sink's pass resets its text system once.
	font_revision: u64,
	listener: crate::core::messaging::listener::DefaultListener<crate::core::factory::CreateMessage<engine::Render>>,
	adopted: AdoptedRender,
	motion_blur: Option<crate::rendering::render_passes::camera_effects::motion_blur::MotionBlur>,
	/// The application's UI material loader, which every sink's pass reads the materials elements paint with from.
	materials: crate::ui::material::UiMaterials,
}

impl UiOverlay {
	/// Creates an overlay receiving renders from `listener` with `fonts`, `materials` ([`UiRenderPass::new`]), and optional `motion_blur`.
	pub fn new(
		name: &'static str,
		fonts: crate::ui::Fonts<'_>,
		listener: crate::core::messaging::listener::DefaultListener<crate::core::factory::CreateMessage<engine::Render>>,
		materials: crate::ui::material::UiMaterials,
		motion_blur: Option<crate::rendering::render_passes::camera_effects::motion_blur::MotionBlur>,
	) -> Self {
		Self {
			name,
			fonts: fonts.to_vec(),
			font_revision: 0,
			listener,
			adopted: AdoptedRender::default(),
			motion_blur,
			materials,
		}
	}

	/// Replaces the fonts every sink's [`UiRenderPass`] draws text with, triggering a glyph rebuild on the next frame.
	pub fn set_fonts(&mut self, fonts: crate::ui::Fonts<'_>) {
		self.fonts = fonts.to_vec();
		self.font_revision = self.font_revision.wrapping_add(1);
	}

	/// Adopts only the newest queued render (dropping older ones to return buffers to the UI engine) and reports whether it changed.
	pub(crate) fn adopt(&mut self) -> bool {
		let mut newest = None;
		while let Some(message) = crate::core::messaging::listener::Listener::read(&mut self.listener) {
			newest = Some(message.into_data());
		}
		newest.is_some_and(|render| self.adopted.adopt(&render))
	}

	/// Returns the render every sink draws.
	pub(crate) fn adopted(&self) -> &AdoptedRender {
		&self.adopted
	}

	/// Resolves motion-blur settings for `sink`, if motion blur is enabled on this overlay.
	fn motion_blur_settings(
		&self,
		sink: &Sink,
	) -> Option<crate::rendering::render_passes::camera_effects::motion_blur::MotionBlurPassSettings> {
		self.motion_blur.as_ref().map(|motion_blur| motion_blur.settings(sink.motion()))
	}
}

impl RenderFeature for UiOverlay {
	type Pass = UiRenderPass;

	fn name(&self) -> &'static str {
		self.name
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> UiRenderPass {
		let mut pass = UiRenderPass::new(builder, self.name, &self.fonts, self.materials.clone());
		pass.font_revision = self.font_revision;
		pass
	}

	fn draws_over(&self) -> bool {
		true
	}

	fn update(&mut self) {
		self.adopt();
		if let Some(motion_blur) = &mut self.motion_blur {
			motion_blur.drain();
		}
	}

	fn needs_frame(&mut self) -> bool {
		// Each pass compares its layer with the adopted render, which answers for the overlay.
		self.adopt();
		false
	}
}

impl RenderPass<UiOverlay> for UiRenderPass {
	/// Reports UI scene coverage for VRS (none when `Presentation::Layer`).
	fn hints(&self, feature: &UiOverlay) -> PassHints {
		PassHints {
			coverage: match self.presentation {
				Presentation::Over { .. } | Presentation::Composite { .. } => feature.adopted().coverage(),
				Presentation::Layer => crate::rendering::ScreenCoverage::default(),
			},
			..PassHints::default()
		}
	}

	fn prepare<'a>(
		&mut self,
		feature: &mut UiOverlay,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		self.sync_fonts(&feature.fonts, feature.font_revision);
		self.update(feature.adopted());
		let motion_blur = feature.motion_blur_settings(sink);
		self.prepare_ui(frame, sink, motion_blur, frame_allocator)
	}

	fn build<'a>(
		&'a mut self,
		feature: &'a UiOverlay,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<crate::rendering::render_pass::RenderPassBuild<'a>> {
		self.sync_fonts(&feature.fonts, feature.font_revision);
		let adopted = feature.adopted();
		let motion_blur = feature.motion_blur_settings(sink);
		let extent = sink.extent();
		let scene_changed = sink.scene_changed();
		let pipelines_ready = self.pipelines_ready();
		let geometry = &mut self.geometry;
		Some(frame_allocator.alloc(move |allocator: &bumpalo::Bump| {
			// The same steps `prepare` starts with, so a frame prepares alike whether or not this ran for it.
			adopt_render(&mut geometry.adopted, &mut geometry.caches, adopted);
			// The frame draws nothing in these cases, as `prepare_ui` decides by the same checks, and then stages itself
			// once it draws: a pipeline may finish compiling between this and the frame.
			if (geometry.adopted.data.is_empty() && geometry.layer_revision.is_none()) || !pipelines_ready {
				return;
			}
			geometry.stage(extent, scene_changed, motion_blur, allocator);
			geometry.staged = Some((extent, scene_changed));
		}))
	}

	fn bypass<'a>(
		&mut self,
		feature: &mut UiOverlay,
		_frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		// The overlay adopts while bypassed too, so the pass shows the newest UI the frame it is enabled again.
		self.sync_fonts(&feature.fonts, feature.font_revision);
		self.update(feature.adopted());
		self.bypass_ui(sink, frame_allocator)
	}

	fn needs_frame(&mut self, feature: &mut UiOverlay) -> bool {
		self.sync_fonts(&feature.fonts, feature.font_revision);
		self.update(feature.adopted());
		self.layer_lags()
	}

	fn scene_dirty(&mut self, feature: &mut UiOverlay) -> crate::rendering::render_pass::SceneDirty {
		self.sync_fonts(&feature.fonts, feature.font_revision);
		self.update(feature.adopted());
		if self.layer_lags() {
			crate::rendering::render_pass::SceneDirty::Shallow
		} else {
			crate::rendering::render_pass::SceneDirty::None
		}
	}
}

impl UiRenderPass {
	/// Bypass path: no-op for `Over`/`Composite` (renderer forwards `main`), blanks `Layer` once.
	pub(crate) fn bypass_ui<'a>(&mut self, sink: &Sink, frame_allocator: &'a bumpalo::Bump) -> Option<RenderPassReturn<'a>> {
		match self.presentation {
			Presentation::Over { .. } | Presentation::Composite { .. } => None,
			Presentation::Layer => {
				let extent = sink.extent();
				if self.geometry.layer_revision.is_none() && self.geometry.layer_extent == Some(extent) {
					return None;
				}
				self.geometry.layer_revision = None;
				self.geometry.layer_extent = Some(extent);
				let layer = self.layer;
				Some(crate::rendering::render_pass::allocate_render_command(
					frame_allocator,
					move |command_buffer| {
						// A pass with no draws is the attachment's own clear.
						let attachments = [ghi::AttachmentInformation::color(
							layer,
							ghi::Layouts::RenderTarget,
							ghi::LoadOp::Clear(ghi::ClearValue::Color(layer_clear_color(true))),
							ghi::StoreOp::Store,
						)];
						command_buffer.render_pass(extent, &attachments).begin().end_render_pass();
					},
				))
			}
		}
	}

	/// Reports whether the layer lags the adopted UI, so a frame would show something the last one did not.
	pub(crate) fn layer_lags(&mut self) -> bool {
		// A material the layer left out redraws it once it can draw.
		if self.material_waiting {
			self.poll_materials();
			if self.materials_settled() {
				// The prepared frame left the materials out, so it is built again, and the whole layer redrawn.
				self.material_waiting = false;
				self.geometry.layer_revision = None;
				self.geometry.prepared = None;
			}
		}
		// Lagging until drawn, unless an empty UI has never drawn anything.
		self.geometry.layer_revision != self.geometry.adopted.revision
			&& !(self.geometry.adopted.data.is_empty() && self.geometry.layer_revision.is_none())
	}

	/// Prepares GPU commands drawing the adopted UI with optional `motion_blur`.
	// Keep ordered UI step recording in one function so clears, blur barriers, and painter order cannot diverge.
	#[allow(clippy::too_many_lines)]
	pub(crate) fn prepare_ui<'a>(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		motion_blur: Option<crate::rendering::render_passes::camera_effects::motion_blur::MotionBlurPassSettings>,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		// The extent the renderer already staged this frame for, beside the scene; see [`RenderPass::build`].
		let staged = self.geometry.staged.take();
		if self.geometry.adopted.data.is_empty() && self.geometry.layer_revision.is_none() {
			// Nothing was ever drawn into the layer, so the scene, or black without one, is the complete output.
			return self.bypass_ui(sink, frame_allocator);
		}
		let pipelines = self.resolve_pipelines()?;
		if !self.ensure_sets(frame) {
			return None;
		}
		let extent = sink.extent();
		let scene_changed = sink.scene_changed();

		if staged != Some((extent, scene_changed)) {
			self.geometry.stage(extent, scene_changed, motion_blur, frame_allocator);
		}
		if std::mem::take(&mut self.geometry.built_pending) {
			self.apply_geometry(frame, extent, frame_allocator);
		}
		if !self.geometry.damage.is_empty() {
			// Only damaged frames draw primitives, so only they need their copies current.
			self.upload_frame_copies(frame);
		}
		let presentation = self.presentation;
		let present_pipeline = match presentation {
			Presentation::Over { pipeline, .. } => self.pipeline_manager.pipeline(pipeline)?,
			_ => pipelines.composite,
		};
		let sets = self.sets.as_ref()?;
		let present_set = sets.present_set;
		// Where the layer is the frame it starts opaque, so later passes read finished pixels with no composite.
		let layer_is_frame = matches!(presentation, Presentation::Layer);
		let clear_color = layer_clear_color(layer_is_frame);
		let layer_clear = self.layer_clear;
		let name = self.name;
		let painted = self.painted_region(extent);
		if self.geometry.damage.is_empty() {
			// Layer is already current; skip presentation if standalone or empty overlay.
			if layer_is_frame || (painted.is_none() && matches!(presentation, Presentation::Over { .. })) {
				return None;
			}
			return Some(crate::rendering::render_pass::allocate_render_command(
				frame_allocator,
				move |command_buffer| record_present(command_buffer, presentation, present_set, present_pipeline, extent, painted),
			));
		}
		let prepared = self
			.geometry
			.prepared
			.as_ref()
			.expect("UI prepared frame must exist after a rebuild. The most likely cause is a rebuild that returned early.");

		let descriptor_set = sets.descriptor_set;
		let blur_sets = sets.blur_sets;
		let blur_resolve_descriptor_set = sets.blur_resolve_descriptor_set;
		let blur_extent = self.blur_extent;
		let layer = self.layer;
		let blur_backdrop = self.blur_images[UI_BLUR_BACKDROP];
		let steps: &'a [UiStep] = frame_allocator.alloc_slice_copy(&prepared.steps);
		let runs: &'a [(u32, u32, UiRun)] = frame_allocator.alloc_slice_copy(&prepared.runs);
		// A material's pipeline stays published once it was, so one the rebuild placed is still there.
		let material_pipelines: &'a [Option<ghi::PipelineHandle>] = frame_allocator.alloc_slice_fill_iter(
			prepared
				.material_pipelines
				.iter()
				.map(|pipeline| self.pipeline_manager.pipeline(*pipeline)),
		);
		// A rebuild staged the texels its images need; they land before any draw samples them.
		let uploads = self.uploads.take_copies(frame_allocator);
		let damage: &'a [UiPixelRegion] = frame_allocator.alloc_slice_copy(&self.geometry.damage);
		// The extent stays set once the pass drew, where the revision clears again to redraw the whole layer.
		if self.geometry.layer_extent.is_none() {
			tracing::info!(pass = name, "UI first drawn");
		}
		// The recorded command brings the layer up to the adopted revision at this extent.
		self.geometry.layer_revision = self.geometry.adopted.revision;
		self.geometry.layer_extent = Some(extent);

		Some(crate::rendering::render_pass::allocate_render_command(
			frame_allocator,
			move |command_buffer| {
				command_buffer.copy_buffer_to_images(uploads);
				command_buffer.region(
					|label| label.write_str(name),
					|command_buffer| {
						let push = |first: u32, blur_origin: [u32; 2]| UiDrawPush {
							viewport: viewport_size(extent),
							first,
							padding: 0,
							target_origin: [0.0; 2],
							blur_origin: blur_origin.map(|origin| origin as f32),
						};
						// Where the blur images held the last blur, which the draws after it sample.
						let mut blur_origin = [0, 0];
						// Full-viewport damage uses hardware attachment clear instead of a clear quad.
						let redraws_everything = damage == [UiPixelRegion::full(extent)];

						for (index, step) in steps.iter().enumerate() {
							let (first, count) = match step {
								UiStep::Draw { first, count } => (*first, *count),
								UiStep::Blur(blur) => {
									blur_origin = record_blur_step(
										command_buffer,
										blur,
										extent,
										blur_extent,
										blur_backdrop,
										descriptor_set,
										blur_resolve_descriptor_set,
										blur_sets,
										pipelines,
									);
									continue;
								}
							};

							// Separate pass per draw so intervening compute blurs read the layer; first pass clears damage.
							let clears = index == 0;
							if !clears && count == 0 {
								continue;
							}
							let attachments = [ghi::AttachmentInformation::color(
								layer,
								ghi::Layouts::RenderTarget,
								if clears && redraws_everything {
									ghi::LoadOp::Clear(ghi::ClearValue::Color(clear_color))
								} else {
									ghi::LoadOp::Load
								},
								ghi::StoreOp::Store,
							)];
							let mut pass = command_buffer.render_pass(extent, &attachments);
							let pass_descriptor_set = pass.use_set(descriptor_set);
							let render_pass = pass.begin();
							if clears && !redraws_everything {
								draw_records(
									render_pass,
									pipelines.clear,
									pass_descriptor_set,
									push(layer_clear, blur_origin),
									1,
									damage,
								);
							}
							// Painter order holds across the switches: still, moving, and material runs alternate in record order.
							for (run_first, run_count, run) in draw_runs(first, count, runs) {
								let run_pipeline = match run {
									UiRun::Still => pipelines.still,
									UiRun::Moving => pipelines.moving,
									UiRun::Material(slot) => match material_pipelines[slot as usize] {
										Some(material_pipeline) => material_pipeline,
										None => continue,
									},
								};
								draw_records(
									render_pass,
									run_pipeline,
									pass_descriptor_set,
									push(run_first, blur_origin),
									run_count,
									damage,
								);
							}
							render_pass.end_render_pass();
						}
					},
				);
				// The layer goes over the scene only after every damaged region has been redrawn.
				record_present(command_buffer, presentation, present_set, present_pipeline, extent, painted);
			},
		))
	}
}

#[cfg(test)]
mod tests;
