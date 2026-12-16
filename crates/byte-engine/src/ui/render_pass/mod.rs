#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use ghi::{
	submission::command_buffer::{
		BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, BoundRasterizationPipelineMode as _,
		CommandBufferRecording as _, CommonCommandBufferMode as _, RasterizationRenderPassMode,
	},
	context::{Context as _, ContextCreate as _},
	submission::frame::Frame as _,
};
use utils::{Extent, RGBA, hash::HashMap};

use super::{
	geometry::Geometry,
	layout::{ClipMask, engine},
	style::{Color, EdgeFeather, LayerKind, SHADOW_EXTENT_SIGMAS, Shadow},
	geometry::transform::Rotation,
};
use crate::{
	core::Entity,
	rendering::{
		SetLayout, Sink,
		render_pass::{RenderFeature, RenderPass, RenderPassBuilder, RenderPassReturn},
		shaders::set_layout::ENGINE_MODULES,
		warn_once,
	},
	ui::{
		components::{
			container::{Sector, Trapezoid},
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
mod text;
mod uploads;


#[cfg(all(test, feature = "ui-render-bench"))]
mod benchmarks;

use cache::*;
use blur::*;
use damage::*;
use data::*;
pub(crate) use data::UiPixelRegion;
use snapshot::update_from_render;
use fill::*;
use geometry::*;
use slug::*;
use text::*;
use uploads::*;

use crate::ui::components::image::ImageSource;

/// The text renderer every [`UiRenderPass`] uses. Set it to [`UiTextMode::Atlas`] to draw CPU-rasterized glyphs instead.
const UI_TEXT_MODE: UiTextMode = UiTextMode::Slug;

/// The `UiTextMode` enum names the UI's two interchangeable text renderers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiTextMode {
	/// The GPU computes glyph coverage per pixel from outline curves. See [`slug`].
	Slug,
	/// The CPU rasterizes glyphs per pixel size into one coverage atlas that quads sample. See [`text`].
	// Kept on purpose as the selectable fallback renderer; only `UI_TEXT_MODE` constructs it, so it looks dead while Slug is selected.
	#[allow(dead_code)]
	Atlas,
}

/// The `UiText` enum owns the glyph data and GPU resources of the active text renderer.
///
/// Both renderers emit glyph primitives for the same ubershader, so the rest of the pass only
/// differs in which variant prepares the frame.
enum UiText {
	Slug {
		glyphs: UiGlyphCurves,
		curve_buffer: ghi::BufferHandle<[[f32; 4]; UI_SLUG_CURVE_CAPACITY]>,
		band_buffer: ghi::BufferHandle<[u32; UI_SLUG_BAND_CAPACITY]>,
	},
	Atlas {
		atlas: UiGlyphAtlas,
		image: ghi::BaseImageHandle,
	},
}

impl UiText {
	/// Identifies the current glyph packing; a prepared frame built against an older one is stale.
	fn generation(&self) -> u64 {
		match self {
			Self::Slug { glyphs, .. } => glyphs.generation(),
			Self::Atlas { atlas, .. } => atlas.generation(),
		}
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

/// Stages of the backdrop blur chain as (descriptor set name, source image, output image), indexing [`UI_BLUR_IMAGES`].
///
/// The full resolution path filters the backdrop along x, then y. The half resolution path downsamples it first.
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

/// The `UiRenderPass` struct draws the UI into a persistent layer and composites the scene under it.
///
/// Every UI primitive is one record in a storage buffer that a single ubershader draws without
/// vertex or index buffers. A frame is one draw per damaged region, plus one more for each
/// backdrop blur, because a blur reads the layer drawn below it.
pub struct UiRenderPass {
	/// The pass's name, which its state, GPU counter, and render targets go by.
	name: &'static str,
	caches: UiGeometryCaches,
	masks: UiMaskTable,
	paints: UiPaintTable,
	pipeline_manager: crate::rendering::PipelineManagerClient,
	pipeline: crate::rendering::PipelineRef,
	/// The ubershader with blending disabled: a scissored quad is the hardware clear for one damaged region.
	clear_pipeline: crate::rendering::PipelineRef,
	/// The ubershader for moving primitives, which averages them over the shutter. Still primitives never pay
	/// for its loop.
	moving_pipeline: crate::rendering::PipelineRef,
	/// The application's UI material loader, which every UI pass shares.
	materials: crate::ui::material::UiMaterials,
	/// What the pass knows of each material an element painted with, by asset ID.
	material_states: HashMap<String, UiMaterialState>,
	/// The prepared frame's material parameter entries, which material records index through their paint's `axis.z`.
	material_parameters: Vec<[f32; 4]>,
	material_parameter_buffer: ghi::BufferHandle<[[f32; 4]; MAX_UI_MATERIAL_PARAMETERS]>,
	/// Whether the prepared frame left out a material that wasn't read or compiled yet. The layer is redrawn once
	/// every such material can draw.
	material_waiting: bool,
	reported_material_capacity: bool,
	/// One copy per frame in flight, so a rebuild never rewrites records an earlier frame still draws.
	primitive_buffer: ghi::BufferHandle<[UiPrimitive; MAX_UI_PRIMITIVES]>,
	mask_buffer: ghi::BufferHandle<[UiClipMaskEntry; MAX_UI_MASKS]>,
	paint_buffer: ghi::BufferHandle<[UiPaintEntry; MAX_UI_PAINTS]>,
	/// The prepared frame's primitive records, kept so each frame's buffer copy can receive them on its own frame.
	/// Rebuilds write into this storage directly.
	primitives: Vec<UiPrimitive>,
	/// Which frame sequences' copies of the primitive and mask buffers hold the prepared frame's records.
	primitive_copies_current: [bool; ghi::MAX_FRAMES_IN_FLIGHT],
	/// The layout of [`Self::descriptor_set`], which names the ubershader's bindings when frames rebind them.
	layout: SetLayout,
	descriptor_set: ghi::DescriptorSetHandle,
	image_sampler: ghi::SamplerHandle,
	image_textures: HashMap<u64, UiImageTexture>,
	/// Owned image textures no slot uses, kept for the next bitmap, since GHI images are never destroyed.
	spare_image_textures: Vec<ghi::BaseImageHandle>,
	/// Carries the texels of UI images and the glyph atlas into their images.
	uploads: UiUploadStaging,
	text: UiText,
	paths: UiPathCurves,
	path_curve_buffer: ghi::BufferHandle<[[f32; 4]; UI_SLUG_CURVE_CAPACITY]>,
	path_band_buffer: ghi::BufferHandle<[u32; UI_SLUG_BAND_CAPACITY]>,
	blur_downsample_pipeline: crate::rendering::PipelineRef,
	blur_filter_pipeline: crate::rendering::PipelineRef,
	/// The blur chain's images, indexed like [`UI_BLUR_IMAGES`].
	blur_images: [ghi::BaseImageHandle; UI_BLUR_IMAGES.len()],
	/// One descriptor set per blur stage, indexed like [`UI_BLUR_STAGES`].
	blur_sets: [ghi::DescriptorSetHandle; UI_BLUR_STAGES.len()],
	/// Whether the ubershader's blur bindings hold the blur outputs, which exist once a blur sizes them.
	blur_textures_bound: bool,
	/// Persistent premultiplied UI layer; only damaged regions are cleared and redrawn.
	layer: ghi::BaseImageHandle,
	/// Scene under layer for one region: a blur's backdrop, or the frame output of a [`Presentation::Composite`].
	composite_pipeline: crate::rendering::PipelineRef,
	blur_resolve_descriptor_set: ghi::DescriptorSetHandle,
	/// How the layer reaches the sink's frame.
	presentation: Presentation,
	/// The record whose quad clears a damaged region of the layer: the transparent first record, or an opaque one
	/// after the frame's records when the layer is the frame.
	layer_clear: u32,
	/// Whether a scene lies under the UI, so every visible backdrop blur must follow it each frame.
	follows_scene: bool,
	/// The full-resolution extent of the blur images, from [`blur_image_extent`]; the half-resolution ones hold
	/// half of it.
	blur_extent: Extent,
	/// This sink's copy of the adopted UI, so each sink draws it on its own schedule.
	adopted: AdoptedRender,
	/// Revision and extent whose pixels the layer currently holds.
	layer_revision: Option<engine::RenderRevision>,
	layer_extent: Option<Extent>,
	damage: Vec<UiPixelRegion>,
	prepared: Option<UiPreparedFrame>,
	reported_capacity_limit: bool,
	reported_dropped_glyphs: bool,
	reported_image_limit: bool,
	reported_dropped_paths: bool,
	text_system: TextSystem,
}

impl Entity for UiRenderPass {}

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

/// The `Presentation` enum is how a sink's frame receives the UI layer, chosen once from where the pass sits in the
/// sink's graph. Only the last way writes a second full-screen image, so the pass takes it only when it must.
#[derive(Clone, Copy)]
enum Presentation {
	/// The layer is blended onto `main` where it lies, an image or the sink's final target, every frame, by one draw
	/// limited to the pixels the UI paints.
	Over {
		pipeline: crate::rendering::PipelineRef,
		descriptor_set: ghi::DescriptorSetHandle,
		main: ghi::ImageOrSwapchain,
	},
	/// The sink has no scene, so the layer is `main`: it is cleared to opaque black, and later passes read it directly.
	Layer,
	/// A compute pass writes the scene under the layer into a replacement `main`. A pass whose `main` is in no format
	/// it can blend onto presents this way, and so does the terminal pass of a sink without a `main`, over black.
	Composite { descriptor_set: ghi::DescriptorSetHandle },
}

/// The `AdoptedRender` struct keeps a published UI render in drawable form, so sinks can draw it without holding the
/// render itself.
///
/// A [`engine::Render`] shares the UI engine's buffers, and the engine only rewrites them in place while no clone is
/// alive. Convert each published render once with [`Self::adopt`] and drop it. Then pass this to every sink's
/// [`UiRenderPass::update`], including sinks created after the render was published.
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
	/// What the adopted render covers of the scene under it, in layout units; see [`engine::Render::opaque`] and
	/// [`engine::Render::blurred`].
	opaque: engine::CoverageRects,
	blurred: engine::CoverageRects,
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
			opaque: self.opaque.clone(),
			blurred: self.blurred.clone(),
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
		self.opaque.clone_from(&source.opaque);
		self.blurred.clone_from(&source.blurred);
	}
}

impl AdoptedRender {
	/// Converts `render` into drawable form and returns `true`, or returns `false` when its revision is already adopted.
	///
	/// Next, drop `render` and give this to [`UiRenderPass::update`].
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
		self.opaque.clear();
		self.opaque.extend_from_slice(render.opaque());
		self.blurred.clear();
		self.blurred.extend_from_slice(render.blurred());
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

	/// Returns the pixels of an `extent`-sized target that the adopted UI paints fully opaque, so a scene drawn under
	/// it can skip shading them.
	///
	/// The target is any image the UI is scaled onto as it is drawn, such as a sink's scene at its render extent.
	/// Rectangles round inward to whole pixels, so every pixel returned is fully covered; see
	/// [Render output](/docs/reference/gui#render-output).
	#[cfg_attr(not(test), expect(dead_code, reason = "The scene's shading-rate target reads it, which lands separately."))]
	pub(crate) fn opaque_pixels(&self, extent: Extent) -> impl Iterator<Item = UiPixelRegion> + '_ {
		let [sx, sy] = pixel_scale(extent, self.data.layout_size);
		self.opaque
			.iter()
			.filter_map(move |rect| UiPixelRegion::inside_bounds(scaled_bounds(*rect, sx, sy), extent))
	}

	/// Returns the pixels of an `extent`-sized target where the scene under the adopted UI only shows through a
	/// backdrop blur, so it can be shaded coarsely there.
	///
	/// Rectangles round outward to whole pixels; see [`Self::opaque_pixels`] for the target.
	#[cfg_attr(not(test), expect(dead_code, reason = "The scene's shading-rate target reads it, which lands separately."))]
	pub(crate) fn blurred_pixels(&self, extent: Extent) -> impl Iterator<Item = UiPixelRegion> + '_ {
		let [sx, sy] = pixel_scale(extent, self.data.layout_size);
		self.blurred
			.iter()
			.filter_map(move |rect| UiPixelRegion::from_bounds(scaled_bounds(*rect, sx, sy), 0.0, extent))
	}
}

impl UiRenderPass {
	/// Requests shared shader resources before sink-local images and descriptors are needed.
	pub(crate) fn request_pipelines(
		pipeline_manager: &crate::rendering::PipelineManagerClient,
	) -> [crate::rendering::PipelineRef; 8] {
		let pipeline = pipeline_manager.request_pipeline("byte_engine/rendering/ui/ui.pipeline");
		let clear_pipeline = pipeline_manager.request_pipeline("byte_engine/rendering/ui/layer-clear.pipeline");
		let moving_pipeline = pipeline_manager.request_pipeline("byte_engine/rendering/ui/ui-moving.pipeline");
		let blur_downsample_pipeline =
			pipeline_manager.request_pipeline("byte_engine/rendering/ui/backdrop-blur-downsample.pipeline");
		let blur_filter_pipeline = pipeline_manager.request_pipeline("byte_engine/rendering/ui/backdrop-blur-filter.pipeline");
		let composite_pipeline = pipeline_manager.request_pipeline("byte_engine/rendering/ui/composite.pipeline");
		// Sinks are created after this request, so whether one has a scene under the UI is not known yet.
		let layer_composite_pipeline = pipeline_manager.request_pipeline("byte_engine/rendering/ui/layer-composite.pipeline");
		let layer_over_pipeline = pipeline_manager.request_pipeline(LAYER_OVER_PIPELINE);
		[
			pipeline,
			clear_pipeline,
			moving_pipeline,
			blur_downsample_pipeline,
			blur_filter_pipeline,
			composite_pipeline,
			layer_composite_pipeline,
			layer_over_pipeline,
		]
	}

	/// Creates a UI pass and all GPU resources used to draw layout primitives.
	// Keep the UI pipeline and fixed buffer setup together because every handle is required by frame preparation.
	#[allow(clippy::too_many_lines)]
	///
	/// `name` names the pass and its render targets, so several UI passes can draw over one another, each its own
	/// layer: `render.pass.<name>` enables or bypasses it, the inspector reports its GPU time under it, and its
	/// output and persistent layer are the targets `<name>` and `<name> layer`. `fonts` are the fonts to draw text
	/// with, the first being the default, or empty for a system font. They must match the fonts the UI
	/// [`crate::ui::Engine`] measured with; see [`crate::ui::Fonts`]. `materials` is the application's UI material
	/// loader, which reads the materials elements paint with on the loading thread.
	pub fn new(
		render_pass_builder: &mut RenderPassBuilder<'_>,
		name: &'static str,
		fonts: crate::ui::Fonts<'_>,
		materials: crate::ui::material::UiMaterials,
	) -> Self {
		// Where the pass can blend onto `main`, it draws over it where it lies, and its blurs read it there. After the
		// sink's terminal pass that `main` is the final target.
		let over = render_pass_builder.draw_over_main(&[MAIN_ATTACHMENT_FORMAT]);
		// A sink without a scene pipeline has no `main`; the UI then composites over black.
		let scene: Option<ghi::ImageOrSwapchain> = match over {
			Some(main) => Some(main.into()),
			None => render_pass_builder.try_read_from("main").map(Into::into),
		};
		// The layer outlives frames: damaged regions are redrawn into it and the scene is composited under it every frame.
		// Only draws write it and the composite only reads it, so it takes no storage usage and Metal keeps it compressed.
		// The name outlives the builder, which keeps it for the alias below; a sink builds its pass once.
		let layer_name: &'static str = format!("{name} layer").leak();
		// A layer presented on its own clears to opaque black. Every composited layer clears to transparent black.
		let layer_is_frame = scene.is_none() && !render_pass_builder.is_terminal();
		let clear_color = if layer_is_frame { RGBA::new(0.0, 0.0, 0.0, 1.0) } else { RGBA::transparent() };
		let main_attachment = render_pass_builder.create_persistent_render_target(
			ghi::resources::image::Builder::new(MAIN_ATTACHMENT_FORMAT, ghi::Uses::RenderTarget | ghi::Uses::Image)
				.name(layer_name)
				.optimized_clear_value(ghi::ClearValue::Color(clear_color)),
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
		let image_sampler = context.build_sampler(ghi::resources::sampler::Builder::new());
		// Every texture binding of the ubershader needs a texture, so unused ones share this one.
		let unused_texture: ghi::BaseImageHandle = context
			.build_image(
				ghi::resources::image::Builder::new(ghi::Formats::RGBA8UNORM, ghi::Uses::Image | ghi::Uses::TransferDestination)
					.name("UI Unused Texture")
					.extent(Extent::square(1)),
			)
			.into();
		let layout = SetLayout::from_layer(UI_LAYER, ENGINE_MODULES);
		let descriptor_set = layout.create_set(context, "UI");
		context.write(&[
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("primitives"), primitive_buffer.into()),
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("masks"), mask_buffer.into()),
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("paints"), paint_buffer.into()),
			ghi::DescriptorWrite::buffer(
				descriptor_set,
				layout.slot("material_parameters"),
				material_parameter_buffer.into(),
			),
			ghi::DescriptorWrite::combined_image_sampler(
				descriptor_set,
				layout.slot("full_blurred_texture"),
				unused_texture,
				image_sampler,
				ghi::Layouts::Read,
			),
			ghi::DescriptorWrite::combined_image_sampler(
				descriptor_set,
				layout.slot("half_blurred_texture"),
				unused_texture,
				image_sampler,
				ghi::Layouts::Read,
			),
		]);
		for slot in 0..UI_TEXTURE_SLOTS {
			context.write(&[ghi::DescriptorWrite::combined_image_sampler_array(
				descriptor_set,
				layout.slot("textures"),
				unused_texture,
				image_sampler,
				ghi::Layouts::Read,
				slot,
			)]);
		}
		let text = match UI_TEXT_MODE {
			UiTextMode::Slug => {
				let curve_buffer = context.build_buffer(per_frame_storage("UI Glyph Curves"));
				let band_buffer = context.build_buffer(per_frame_storage("UI Glyph Bands"));
				context.write(&[
					ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("glyph_curves"), curve_buffer.into()),
					ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("glyph_bands"), band_buffer.into()),
				]);
				UiText::Slug {
					glyphs: UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY),
					curve_buffer,
					band_buffer,
				}
			}
			UiTextMode::Atlas => {
				let atlas = UiGlyphAtlas::new(UI_GLYPH_ATLAS_INITIAL_SIZE);
				// Linear coverage sampling preserves fractional translation and residual bucket scaling.
				let image: ghi::BaseImageHandle = context
					.build_image(
						ghi::resources::image::Builder::new(UI_GLYPH_ATLAS_FORMAT, ghi::Uses::Image | ghi::Uses::TransferDestination)
							.name("UI Glyph Atlas")
							.extent(atlas.extent()),
					)
					.into();
				let sampler = context.build_sampler(
					ghi::resources::sampler::Builder::new()
						.filtering_mode(ghi::FilteringModes::Linear)
						.mip_map_mode(ghi::FilteringModes::Closest)
						.addressing_mode(ghi::SamplerAddressingModes::Clamp),
				);
				context.write(&[
					ghi::DescriptorWrite::combined_image_sampler_array(
						descriptor_set,
						layout.slot("textures"),
						image,
						sampler,
						ghi::Layouts::Read,
						UI_ATLAS_TEXTURE_SLOT,
					),
					// No atlas glyph reads outline data, but the shader's bindings still need a buffer.
					ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("glyph_curves"), mask_buffer.into()),
					ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("glyph_bands"), mask_buffer.into()),
				]);
				UiText::Atlas { atlas, image }
			}
		};
		let path_curve_buffer = context.build_buffer(per_frame_storage("UI Path Curves"));
		let path_band_buffer = context.build_buffer(per_frame_storage("UI Path Bands"));
		context.write(&[
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("path_curves"), path_curve_buffer.into()),
			ghi::DescriptorWrite::buffer(descriptor_set, layout.slot("path_bands"), path_band_buffer.into()),
		]);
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
		// On platforms with tile functions, a direct-to-drawable swapchain is created without `Uses::Storage` and
		// cannot be bound into compute descriptor sets. Fall back to layer-only blur resolution while keeping
		// `Presentation::Over` blending directly onto the swapchain render target.
		let scene_image = match scene {
			Some(ghi::ImageOrSwapchain::Swapchain(_)) if context.supports_tile_functions() => None,
			other => other,
		};
		// Without a scene the composites place the layer over black, so their sets have no scene binding.
		let (composite_layer, composite_pipeline) = match scene_image {
			Some(_) => (UI_COMPOSITE_LAYER, scene_composite_pipeline),
			None => (UI_LAYER_COMPOSITE_LAYER, layer_composite_pipeline),
		};
		let composite_layout = SetLayout::from_layer(composite_layer, ENGINE_MODULES);
		let blur_resolve_descriptor_set = composite_layout.create_set(context, "UI Backdrop Resolve");
		// Every composite set reads the same scene and layer; the sets differ only in the image they write.
		let write_composite_set =
			|context: &mut ghi::implementation::Context, set: ghi::DescriptorSetHandle, result: ghi::ImageOrSwapchain| {
				context.write(&[
					ghi::DescriptorWrite::image(
						set,
						composite_layout.slot("layer"),
						main_attachment_image,
						ghi::Layouts::General,
					),
					match result {
						ghi::ImageOrSwapchain::Image(image) => {
							ghi::DescriptorWrite::image(set, composite_layout.slot("result"), image, ghi::Layouts::General)
						}
						ghi::ImageOrSwapchain::Swapchain(swapchain) => {
							ghi::DescriptorWrite::swapchain(set, composite_layout.slot("result"), swapchain)
						}
					},
				]);
				match scene_image {
					Some(ghi::ImageOrSwapchain::Image(scene)) => context.write(&[ghi::DescriptorWrite::image(
						set,
						composite_layout.slot("scene"),
						scene,
						ghi::Layouts::General,
					)]),
					// A blur over the final target resolves its backdrop from the window's own image.
					Some(ghi::ImageOrSwapchain::Swapchain(scene)) => {
						context.write(&[ghi::DescriptorWrite::swapchain(set, composite_layout.slot("scene"), scene)]);
					}
					None => {}
				}
			};
		write_composite_set(context, blur_resolve_descriptor_set, blur_images[UI_BLUR_BACKDROP].into());
		// A scene-linear `main` holds too few bits for the UI's colors, and its format isn't a blend pipeline's, so over
		// one the pass composites into a new image in the layer's format. So does the terminal pass of a sink with no
		// `main`, which must replace `main` to receive the sink's final target.
		let presentation = match (over, scene_image) {
			(Some(main), _) => {
				// The final target has the swapchain's format, which the same blend is built for.
				let layer_over_pipeline = if main.format() == MAIN_ATTACHMENT_FORMAT {
					layer_over_pipeline
				} else {
					pipeline_manager.request_pipeline_for_target(LAYER_OVER_PIPELINE, main.format())
				};
				let main = main.into();
				let context = render_pass_builder.context();
				let over_layout = SetLayout::from_layer(UI_LAYER_OVER_LAYER, ENGINE_MODULES);
				let descriptor_set = over_layout.create_set(context, "UI Layer Over");
				context.write(&[ghi::DescriptorWrite::combined_image_sampler(
					descriptor_set,
					over_layout.slot("layer"),
					main_attachment_image,
					image_sampler,
					ghi::Layouts::Read,
				)]);
				Presentation::Over {
					pipeline: layer_over_pipeline,
					descriptor_set,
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
						ghi::resources::image::Builder::new(MAIN_ATTACHMENT_FORMAT, ghi::Uses::Storage | ghi::Uses::Image).name(name),
					)
					.into();
				let context = render_pass_builder.context();
				let descriptor_set = composite_layout.create_set(context, "UI Composite");
				write_composite_set(context, descriptor_set, output);
				Presentation::Composite { descriptor_set }
			}
		};
		let context = render_pass_builder.context();
		let blur_layout = SetLayout::from_layer(UI_BLUR_LAYER, ENGINE_MODULES);
		let blur_sets = UI_BLUR_STAGES.map(|(name, source, output)| {
			let set = blur_layout.create_set(context, name);
			context.write(&[
				ghi::DescriptorWrite::combined_image_sampler(
					set,
					blur_layout.slot("source_texture"),
					blur_images[source],
					image_sampler,
					ghi::Layouts::Read,
				),
				ghi::DescriptorWrite::image(
					set,
					blur_layout.slot("result_texture"),
					blur_images[output],
					ghi::Layouts::General,
				),
			]);
			set
		});
		Self {
			name,
			caches: UiGeometryCaches::default(),
			masks: UiMaskTable::default(),
			paints: UiPaintTable::default(),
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
			primitives: Vec::new(),
			primitive_copies_current: [false; ghi::MAX_FRAMES_IN_FLIGHT],
			layout,
			descriptor_set,
			image_sampler,
			image_textures: HashMap::default(),
			spare_image_textures: Vec::new(),
			paths: UiPathCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY),
			path_curve_buffer,
			path_band_buffer,
			text,
			blur_downsample_pipeline,
			blur_filter_pipeline,
			blur_images,
			blur_sets,
			blur_textures_bound: false,
			layer: main_attachment_image,
			composite_pipeline,
			blur_resolve_descriptor_set,
			presentation,
			layer_clear: 0,
			follows_scene: scene_image.is_some(),
			blur_extent: Extent::square(0),
			adopted: AdoptedRender::default(),
			layer_revision: None,
			layer_extent: None,
			damage: Vec::new(),
			prepared: None,
			reported_capacity_limit: false,
			reported_dropped_glyphs: false,
			reported_image_limit: false,
			reported_dropped_paths: false,
			text_system: TextSystem::with_fonts(fonts),
			uploads,
		}
	}

	/// Makes an image resident and returns the element of the ubershader's texture array it is bound to, and the
	/// owned image its texels must be copied into, when they changed.
	///
	/// A GPU image is bound where it is and never copied into. Returns `None` when every element holds an image the
	/// UI still shows.
	fn ensure_image_texture(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		source: usize,
	) -> Option<(u32, Option<ghi::BaseImageHandle>)> {
		let image = &self.adopted.data.images[source];
		let (image_id, version, extent) = (image.image_id, image.version, (image.source_width, image.source_height));
		let external = match &image.source {
			ImageSource::Gpu(handle) => Some(ghi::BaseImageHandle::from(*handle)),
			ImageSource::Pixels(_) => None,
		};

		// The slot the image is bound to, and the binding it had: none for an image that just took a slot.
		let (slot, bound) = match self.image_textures.get(&image_id) {
			Some(texture) => (texture.slot, Some(texture.binding)),
			None => {
				let free = (UI_FIRST_IMAGE_TEXTURE_SLOT..UI_TEXTURE_SLOTS)
					.find(|slot| self.image_textures.values().all(|texture| texture.slot != *slot));
				let slot = match free {
					Some(slot) => slot,
					None => {
						// Every element is taken. An image the UI no longer shows hands over its element, and its
						// owned texture waits for the next bitmap.
						let shown = &self.adopted.data.images;
						let stale = self
							.image_textures
							.keys()
							.copied()
							.find(|id| shown.iter().all(|image| image.image_id != *id))?;
						let texture = self.image_textures.remove(&stale)?;
						if let UiImageBinding::Owned(owned) = texture.binding {
							self.spare_image_textures.push(owned);
						}
						texture.slot
					}
				};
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
						ghi::resources::image::Builder::new(ghi::Formats::RGBA8UNORM, ghi::Uses::Image | ghi::Uses::TransferDestination)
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
			frame.write(&[ghi::DescriptorWrite::combined_image_sampler_array(
				self.descriptor_set,
				self.layout.slot("textures"),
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

	/// Stages the glyph atlas regions and the image texels that changed, for the copies this frame records before
	/// its draws.
	///
	/// `images` pairs each image to copy with the index of its source in the adopted draw list.
	fn stage_uploads(&mut self, frame: &mut ghi::implementation::Frame, images: &[(ghi::BaseImageHandle, usize)]) {
		let sources = &self.adopted.data.images;
		let image_region = |source: usize| ghi::resources::image::Region {
			offset: [0, 0],
			size: [sources[source].source_width, sources[source].source_height],
		};
		let atlas = match &mut self.text {
			UiText::Atlas { atlas, image } => Some((atlas, *image)),
			UiText::Slug { .. } => None,
		};
		let size = atlas.as_ref().map_or(0, |(atlas, _)| atlas.upload_size())
			+ images
				.iter()
				.map(|&(_, source)| region_layout(ghi::Formats::RGBA8UNORM, image_region(source)).padded_size)
				.sum::<usize>();
		if size == 0 {
			return;
		}
		let mut writer = self.uploads.begin(frame, size);
		if let Some((atlas, image)) = atlas {
			atlas.drain_pending(|region, pixels, stride| writer.copy(image, UI_GLYPH_ATLAS_FORMAT, region, pixels, stride));
		}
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

	/// Takes the adopted UI for drawing; every sink can take the same [`AdoptedRender`].
	///
	/// Adopted renders carry a revision; taking the same revision again leaves the
	/// prepared frame valid, so unchanged UI never rebuilds geometry. Revisions
	/// are unique only within one [`engine::Engine`], so feed a render pass from a single engine.
	pub fn update(&mut self, adopted: &AdoptedRender) {
		if self.adopted.revision == adopted.revision {
			return;
		}
		if self.adopted.surface_revision != adopted.surface_revision {
			self.caches.retain_surfaces(&adopted.surface_ids);
			if let UiText::Atlas { atlas, .. } = &mut self.text {
				atlas.retain_surfaces(&adopted.surface_ids);
			}
		}
		self.adopted.clone_from(adopted);
	}

	/// Returns the pixels of a sink of `extent` that hold everything the adopted render paints, with the margin damage
	/// takes for antialiasing and glyph padding, or `None` when it paints nothing.
	fn painted_region(&self, extent: Extent) -> Option<UiPixelRegion> {
		let rect = self.adopted.painted?;
		let [sx, sy] = pixel_scale(extent, self.adopted.data.layout_size);
		UiPixelRegion::from_bounds(scaled_bounds(rect, sx, sy), UI_DAMAGE_MARGIN_PIXELS, extent)
	}

	/// Computes this frame's pixel damage: engine damage when the layer holds its base revision, else everything.
	///
	/// Over a scene, visible backdrop blurs are always damaged because they sample the scene rendered this frame.
	/// Without one, a blur is damaged only when other damage reaches the pixels it reads.
	fn frame_damage(&mut self, extent: Extent) {
		self.damage.clear();
		let relative = self.layer_revision.is_some()
			&& self.layer_revision == self.adopted.damage_base
			&& self.layer_extent == Some(extent);
		if relative {
			pixel_damage(
				&self.adopted.damage_rects,
				self.adopted.data.layout_size,
				extent,
				&mut self.damage,
			);
		} else if self.layer_revision != self.adopted.revision || self.layer_extent != Some(extent) {
			self.damage.push(UiPixelRegion::full(extent));
		}
		// GPU images first, since a blur over one reads the picture it changes.
		gpu_image_footprints(&self.adopted.data, extent, &mut self.damage);
		blur_footprints(&self.adopted.data, extent, self.follows_scene, &mut self.damage);
		merge_damage(&mut self.damage, extent);
	}

	/// Rebuilds primitives, uploads, and glyph residency for the adopted draw list at `extent`.
	// Keep every upload in one rebuild so the prepared frame always describes what the GPU buffers hold.
	#[allow(clippy::too_many_lines)]
	fn rebuild_prepared_frame(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		extent: Extent,
		motion_blur: Option<crate::rendering::render_passes::camera_effects::motion_blur::MotionBlurPassSettings>,
		frame_allocator: &bumpalo::Bump,
	) {
		let damage = Some(self.damage.as_slice());
		assert!(
			self.adopted.data.texts.is_empty() || (extent.width() > 0 && extent.height() > 0),
			"UI text geometry requires a non-zero viewport extent. The most likely cause is that text rendering ran before swapchain extent validation."
		);
		self.masks.clear();
		self.paints.clear();
		let blur = match motion_blur {
			Some(settings) => UiMotionBlur::new(settings, self.adopted.data.motion_interval),
			None => UiMotionBlur::OFF,
		};
		self.masks.set_motions(&self.adopted.data.motions, blur);
		// Each renderer packs its own glyph data; both produce primitives for the same shader.
		let text = match &mut self.text {
			_ if self.adopted.data.texts.is_empty() => None,
			// The outline buffers are mirrored into each frame's copy by `upload_frame_copies`.
			UiText::Slug { glyphs, .. } => Some(build_ui_slug_geometry(
				&self.adopted.data,
				extent,
				&mut self.text_system,
				glyphs,
				&mut self.masks,
				frame_allocator,
				damage,
			)),
			UiText::Atlas { atlas, image } => {
				let geometry = atlas.build_text_geometry(
					&self.adopted.data,
					extent,
					&mut self.text_system,
					&mut self.masks,
					frame_allocator,
					damage,
				);
				atlas.sync_extent(frame, *image);
				Some(geometry)
			}
		};
		let paths = if self.adopted.data.paths.is_empty() {
			None
		} else {
			Some(build_ui_path_geometry(
				&self.adopted.data,
				extent,
				&mut self.paths,
				&mut self.masks,
				&mut self.paints,
				frame_allocator,
				damage,
			))
		};
		let mut primitives = build_ui_primitives(
			&self.adopted.data,
			extent,
			frame_allocator,
			std::mem::take(&mut self.primitives),
			Some(&mut self.caches),
			&mut self.masks,
			&mut self.paints,
			text.as_ref(),
			paths.as_ref(),
			damage,
		);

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
		let material_pipelines = self.place_materials(&mut primitives, extent);

		warn_once(&mut self.reported_capacity_limit, primitives.truncated, || {
			format!(
				"UI primitive capacity exceeded; some elements were not drawn, or lost their clip or gradient. The most likely cause is that the UI needs more than {MAX_UI_PRIMITIVES} rectangles, glyphs, images, and curve pieces, more than {MAX_UI_MASKS} clip masks, or more than {MAX_UI_PAINTS} gradients in a single frame. Draw fewer elements at once, for example by virtualizing long lists."
			)
		});
		warn_once(&mut self.reported_dropped_glyphs, primitives.dropped_glyphs > 0, || {
			format!(
				"UI glyph capacity exceeded; {} glyphs were not drawn. The most likely cause is that one frame uses more distinct glyphs than the glyph atlas or the glyph curve buffers can hold.",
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
		self.primitives = primitives.primitives;
		self.primitive_copies_current = [false; ghi::MAX_FRAMES_IN_FLIGHT];

		// Which resolution paths this frame's blurs filter through, and the largest backdrop the images must hold. A
		// blur between the two quality ranges uses both paths.
		let (uses_full, uses_half, needed) =
			primitives
				.steps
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
		if uses_full || uses_half {
			// The images hold one blur at a time, so they grow to the largest backdrop, not to the viewport. Only the
			// paths a frame uses grow; one no blur has used keeps its earlier size, which the ubershader never samples.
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
				frame.write(&[
					ghi::DescriptorWrite::combined_image_sampler(
						self.descriptor_set,
						self.layout.slot("full_blurred_texture"),
						self.blur_images[UI_BLUR_FULL_OUTPUT],
						self.image_sampler,
						ghi::Layouts::Read,
					),
					ghi::DescriptorWrite::combined_image_sampler(
						self.descriptor_set,
						self.layout.slot("half_blurred_texture"),
						self.blur_images[UI_BLUR_HALF_OUTPUT],
						self.image_sampler,
						ghi::Layouts::Read,
					),
				]);
				self.blur_textures_bound = true;
			}
		}

		// The previous frame is replaced below; retain its step, damage, and run allocations across rebuilds.
		let (mut steps, mut damage, mut runs) = self
			.prepared
			.take()
			.map(|prepared| (prepared.steps, prepared.damage, prepared.runs))
			.unwrap_or_default();
		steps.clear();
		steps.extend_from_slice(&primitives.steps);
		damage.clone_from(&self.damage);
		// Moving elements and material fills draw with their own pipelines, so the records they own are listed as runs.
		// A material fill draws still, so it never joins a moving run.
		runs.clear();
		for &(index, slot) in &material_pipelines.records {
			match runs.last_mut() {
				Some((_, end, UiRun::Material(last))) if *end == index && *last == slot => *end = index + 1,
				_ => runs.push((index, index + 1, UiRun::Material(slot))),
			}
		}
		if self.masks.has_motion() {
			let mut materials = material_pipelines.records.iter().map(|&(index, _)| index).peekable();
			for (index, primitive) in self.primitives.iter().enumerate() {
				let index = index as u32;
				if materials.next_if_eq(&index).is_some() || !self.masks.moves(primitive.mask()) {
					continue;
				}
				match runs.last_mut() {
					Some((_, end, UiRun::Moving)) if *end == index => *end = index + 1,
					_ => runs.push((index, index + 1, UiRun::Moving)),
				}
			}
			// The two lists are each in record order and never overlap, so ordering by start interleaves them.
			runs.sort_unstable_by_key(|&(first, ..)| first);
		}

		// A layer that is the frame clears its damage to opaque black. The first record stays transparent, because a
		// shadow's caster clears its footprint with it, so the opaque quad follows the frame's records, past every
		// draw. A frame with no room left for it falls back to the transparent one.
		self.layer_clear = 0;
		if matches!(self.presentation, Presentation::Layer) && self.primitives.len() < MAX_UI_PRIMITIVES {
			self.layer_clear = self.primitives.len() as u32;
			self.primitives.push(UiPrimitive {
				color: [0.0, 0.0, 0.0, 1.0],
				..clear_primitive(extent)
			});
		}

		self.prepared = Some(UiPreparedFrame {
			revision: self.adopted.revision,
			extent,
			glyph_generation: self.text.generation(),
			path_generation: self.paths.generation(),
			damage,
			steps,
			runs,
			material_pipelines: material_pipelines.pipelines,
		});
	}

	/// Writes each material fill's element scale and parameter entries into its record, and returns the pipelines the
	/// material fills draw with and which record draws with which.
	///
	/// A material that isn't read or compiled yet, or can't be drawn, leaves its records empty, so they rasterize
	/// nothing; the first waits for the frame that redraws the layer once it can draw.
	fn place_materials(&mut self, primitives: &mut UiPrimitives<'_>, extent: Extent) -> UiMaterialPlacement {
		self.material_parameters.clear();
		let mut placement = UiMaterialPlacement::default();
		if primitives.materials.is_empty() {
			return placement;
		}
		self.poll_materials();
		let pixels_per_unit = pixel_scale(extent, self.adopted.data.layout_size);
		let mut over_capacity = false;
		for &(record, fill) in primitives.materials.iter() {
			let fill = &self.adopted.data.materials[fill as usize];
			let primitive = &mut primitives.primitives[record as usize];
			let state = self.material_states.entry(fill.material.id.to_string()).or_insert_with(|| {
				self.materials.request(&fill.material.id);
				UiMaterialState::Reading
			});
			let (layout, pipeline) = match state {
				UiMaterialState::Ready { layout, pipeline } if self.pipeline_manager.pipeline(*pipeline).is_some() => {
					(&*layout, *pipeline)
				}
				UiMaterialState::Failed => {
					primitive.bounds = [0.0; 4];
					continue;
				}
				// Read but not compiled, or a compile that failed and logged why; only a pending one is waited on.
				UiMaterialState::Ready { pipeline, .. } => {
					self.material_waiting |=
						matches!(self.pipeline_manager.get(*pipeline), crate::rendering::PipelineState::Pending);
					primitive.bounds = [0.0; 4];
					continue;
				}
				UiMaterialState::Reading => {
					self.material_waiting = true;
					primitive.bounds = [0.0; 4];
					continue;
				}
			};
			let first = self.material_parameters.len();
			if first + layout.entries.len() > MAX_UI_MATERIAL_PARAMETERS {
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
			// A material fill has no gradient, so its paint entry carries its placement instead.
			let paint = self.paints.push(UiPaintEntry {
				axis: [
					pixels_per_unit[0] * fill.scale[0],
					pixels_per_unit[1] * fill.scale[1],
					first as f32,
					0.0,
				],
				..UiPaintEntry::default()
			});
			if paint == 0 {
				self.material_parameters.truncate(first);
				over_capacity = true;
				primitive.bounds = [0.0; 4];
				continue;
			}
			primitive.set_paint(paint);
			let slot = match placement.pipelines.iter().position(|placed| *placed == pipeline) {
				Some(slot) => slot,
				None => {
					placement.pipelines.push(pipeline);
					placement.pipelines.len() - 1
				}
			};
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
						.request_pipeline_with_fragment(crate::ui::material::UI_MATERIAL_PIPELINE, &layout.shader),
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

	/// Brings this frame's copies of the primitive, clip mask, and outline buffers up to the prepared frame.
	///
	/// Every frame in flight reads its own copies, so the CPU only writes the copies of the frame it prepares,
	/// never ones an earlier frame may still read. Copies that already hold the data are left as they are.
	fn upload_frame_copies(&mut self, frame: &mut ghi::implementation::Frame) {
		if let UiText::Slug {
			glyphs,
			curve_buffer,
			band_buffer,
		} = &mut self.text
		{
			glyphs.upload(frame, *curve_buffer, *band_buffer);
		}
		self.paths.upload(frame, self.path_curve_buffer, self.path_band_buffer);

		let sequence = frame.key().sequence_index() as usize;
		if self.primitive_copies_current[sequence] {
			return;
		}
		frame.map(self.primitive_buffer)[..self.primitives.len()].copy_from_slice(&self.primitives);
		let masks = self.masks.entries();
		frame.map(self.mask_buffer)[..masks.len()].copy_from_slice(masks);
		// Entry zero is never read, so a frame without gradients or materials copies nothing.
		let paints = self.paints.entries();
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

/// Records one compute dispatch that covers `region` with `push` as its push constant.
///
/// The composite, backdrop resolve, and blur shaders share one workgroup size, [`UI_REGION_WORKGROUP`].
/// A storage buffer the CPU rewrites while earlier frames may still read it, so every frame in flight gets a copy.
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
fn draw_records(
	render_pass: &mut impl RasterizationRenderPassMode,
	pipeline: ghi::PipelineHandle,
	descriptor_set: ghi::DescriptorSetHandle,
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

/// Splits the draw of `count` records from `first` into consecutive runs by the pipeline they draw with, as
/// `(first, count, run)`, in record order. `runs` lists the records that don't draw with the still ubershader as
/// sorted, disjoint `[first, end)` ranges; every record between them is still.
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

/// Records how the frame receives the layer: one blended triangle onto `main`, nothing when the layer is the frame,
/// or the compute composite into the replacement `main`. `pipeline` is the resolved pipeline of that way, and
/// `painted` the pixels the layer holds anything in, which the blend is limited to; `None` blends nothing.
fn record_present(
	command_buffer: &mut ghi::implementation::CommandBufferRecording,
	presentation: Presentation,
	pipeline: ghi::PipelineHandle,
	extent: Extent,
	painted: Option<UiPixelRegion>,
) {
	match presentation {
		Presentation::Over {
			descriptor_set, main, ..
		} => {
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
			let render_pass = command_buffer.start_render_pass(extent, &attachments);
			let draw = render_pass.bind_raster_pipeline(pipeline);
			draw.bind_descriptor_sets(&[descriptor_set]);
			draw.set_scissor(painted.origin, painted.extent);
			draw.draw(3, 1, 0, 0);
			render_pass.end_render_pass();
		}
		Presentation::Layer => {}
		Presentation::Composite { descriptor_set } => {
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

/// The `UiOverlay` struct is a UI drawn over every sink its registration reaches: it adopts each render the UI engine
/// publishes once, and every sink's [`UiRenderPass`] draws the adopted render on its own schedule, including sinks
/// created after it was published.
///
/// Register it with [`crate::rendering::Renderer::add_render_pass`], or with
/// `crate::application::graphics::GraphicsApplication::setup_ui_render_pass`. Give it motion blur settings through
/// [`Self::new`].
pub struct UiOverlay {
	name: &'static str,
	/// The fonts every sink's pass draws text with, the first being the default.
	fonts: Vec<(&'static str, std::sync::Arc<[u8]>)>,
	listener: crate::core::messaging::listener::DefaultListener<crate::core::factory::CreateMessage<engine::Render>>,
	adopted: AdoptedRender,
	motion_blur: Option<crate::rendering::render_passes::camera_effects::motion_blur::MotionBlur>,
	/// The application's UI material loader, which every sink's pass reads the materials elements paint with from.
	materials: crate::ui::material::UiMaterials,
}

impl UiOverlay {
	/// Creates the overlay named `name` that draws the renders `listener` receives with `fonts` and the materials
	/// `materials` reads; see [`UiRenderPass::new`] for what the name, the fonts, and the materials mean. It blurs
	/// moving elements with the settings `motion_blur` holds, which the overlay drains once a frame, or draws them
	/// still with `None`.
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
			listener,
			adopted: AdoptedRender::default(),
			motion_blur,
			materials,
		}
	}

	/// Adopts the newest published render and reports whether it differs from the one adopted before.
	///
	/// Only the newest pending render is drawn, so older ones are dropped without converting them. A republished
	/// unchanged render keeps its revision, so no sink rebuilds its draw list for it. Each render drops here, which hands
	/// the UI engine its buffers back.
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
}

impl RenderFeature for UiOverlay {
	type Pass = UiRenderPass;

	fn name(&self) -> &'static str {
		self.name
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> UiRenderPass {
		UiRenderPass::new(builder, self.name, &self.fonts, self.materials.clone())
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
	fn prepare<'a>(
		&mut self,
		feature: &mut UiOverlay,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		self.update(feature.adopted());
		let motion_blur = feature
			.motion_blur
			.as_ref()
			.map(|motion_blur| motion_blur.settings(sink.motion()));
		self.prepare_ui(frame, sink, motion_blur, frame_allocator)
	}

	fn bypass<'a>(
		&mut self,
		feature: &mut UiOverlay,
		_frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		// The overlay adopts while bypassed too, so the pass shows the newest UI the frame it is enabled again.
		self.update(feature.adopted());
		self.bypass_ui(sink, frame_allocator)
	}

	fn needs_frame(&mut self, feature: &mut UiOverlay) -> bool {
		self.update(feature.adopted());
		self.layer_lags()
	}
}

impl UiRenderPass {
	/// Prepares a frame that shows no UI, for a bypassed pass or one that never drew.
	///
	/// A pass that blends onto `main` records nothing. A pass whose layer is the frame blanks the layer once and
	/// forgets what it held, so the next enabled frame redraws all of it. A pass that replaces `main` records nothing
	/// either, and the renderer forwards the scene into its output, or clears the output without one.
	pub(crate) fn bypass_ui<'a>(&mut self, sink: &Sink, frame_allocator: &'a bumpalo::Bump) -> Option<RenderPassReturn<'a>> {
		match self.presentation {
			Presentation::Over { .. } | Presentation::Composite { .. } => None,
			Presentation::Layer => {
				let extent = sink.extent();
				if self.layer_revision.is_none() && self.layer_extent == Some(extent) {
					return None;
				}
				self.layer_revision = None;
				self.layer_extent = Some(extent);
				let layer = self.layer;
				Some(crate::rendering::render_pass::allocate_render_command(
					frame_allocator,
					move |command_buffer| {
						// A pass with no draws is the attachment's own clear.
						let attachments = [ghi::AttachmentInformation::color(
							layer,
							ghi::Layouts::RenderTarget,
							ghi::LoadOp::Clear(ghi::ClearValue::Color(RGBA::new(0.0, 0.0, 0.0, 1.0))),
							ghi::StoreOp::Store,
						)];
						command_buffer.start_render_pass(extent, &attachments).end_render_pass();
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
				self.layer_revision = None;
				self.prepared = None;
			}
		}
		// The layer lags the adopted render until a recorded frame brings it up to date. An empty UI that never
		// drew anything has nothing to show.
		self.layer_revision != self.adopted.revision && !(self.adopted.data.is_empty() && self.layer_revision.is_none())
	}

	/// Prepares the frame that draws the adopted UI over the sink's `main`, blurring moving elements with
	/// `motion_blur`, as the [UI reference](/docs/reference/gui#motion-blur) specifies, or drawing them still with `None`.
	// Keep ordered UI step recording in one function so clears, blur barriers, and painter order cannot diverge.
	#[allow(clippy::too_many_lines)]
	pub(crate) fn prepare_ui<'a>(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		motion_blur: Option<crate::rendering::render_passes::camera_effects::motion_blur::MotionBlurPassSettings>,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		if self.adopted.data.is_empty() && self.layer_revision.is_none() {
			// Nothing was ever drawn into the layer, so the scene, or black without one, is the complete output.
			return self.bypass_ui(sink, frame_allocator);
		}
		let pipeline = self.pipeline_manager.pipeline(self.pipeline)?;
		let moving_pipeline = self.pipeline_manager.pipeline(self.moving_pipeline)?;
		let clear_pipeline = self.pipeline_manager.pipeline(self.clear_pipeline)?;
		let blur_downsample_pipeline = self.pipeline_manager.pipeline(self.blur_downsample_pipeline)?;
		let blur_filter_pipeline = self.pipeline_manager.pipeline(self.blur_filter_pipeline)?;
		let composite_pipeline = self.pipeline_manager.pipeline(self.composite_pipeline)?;
		let extent = sink.extent();

		self.frame_damage(extent);
		let glyph_generation = self.text.generation();
		let path_generation = self.paths.generation();
		if !self.damage.is_empty()
			&& !self.prepared.as_ref().is_some_and(|prepared| {
				prepared.matches(self.adopted.revision, extent, glyph_generation, path_generation, &self.damage)
			}) {
			self.rebuild_prepared_frame(frame, extent, motion_blur, frame_allocator);
		}
		if !self.damage.is_empty() {
			// Only damaged frames draw primitives, so only they need their copies current.
			self.upload_frame_copies(frame);
		}
		let presentation = self.presentation;
		let present_pipeline = match presentation {
			Presentation::Over { pipeline, .. } => self.pipeline_manager.pipeline(pipeline)?,
			_ => composite_pipeline,
		};
		// Where the layer is the frame it starts opaque, so later passes read finished pixels with no composite.
		let layer_is_frame = matches!(presentation, Presentation::Layer);
		let clear_color = if layer_is_frame {
			RGBA::new(0.0, 0.0, 0.0, 1.0)
		} else {
			RGBA::transparent()
		};
		let layer_clear = self.layer_clear;
		let name = self.name;
		let painted = self.painted_region(extent);
		if self.damage.is_empty() {
			// The layer already shows this revision; only the scene underneath may have changed, and a layer that is
			// the frame has none.
			if layer_is_frame || (painted.is_none() && matches!(presentation, Presentation::Over { .. })) {
				return None;
			}
			return Some(crate::rendering::render_pass::allocate_render_command(
				frame_allocator,
				move |command_buffer| record_present(command_buffer, presentation, present_pipeline, extent, painted),
			));
		}
		let prepared = self
			.prepared
			.as_ref()
			.expect("UI prepared frame must exist after a rebuild. The most likely cause is a rebuild that returned early.");

		let descriptor_set = self.descriptor_set;
		let blur_sets = self.blur_sets;
		let blur_resolve_descriptor_set = self.blur_resolve_descriptor_set;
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
		let damage: &'a [UiPixelRegion] = frame_allocator.alloc_slice_copy(&self.damage);
		// The recorded command brings the layer up to the adopted revision at this extent.
		self.layer_revision = self.adopted.revision;
		self.layer_extent = Some(extent);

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
						// Damaged pixels start transparent; everything intersecting them is redrawn in painter order.
						// Damage that covers the viewport is the attachment's own clear, which also skips loading the layer.
						let redraws_everything = damage == [UiPixelRegion::full(extent)];

						for (index, step) in steps.iter().enumerate() {
							let (first, count) = match step {
								UiStep::Draw { first, count } => (*first, *count),
								UiStep::Blur(blur) => {
									command_buffer.region(
										|label| match blur.source {
											UiBlurSource::Backdrop => label.write_str("UI Backdrop Blur"),
											UiBlurSource::Shape { .. } => label.write_str("UI Shadow Blur"),
										},
										|command_buffer| {
											// The images hold this blur alone, starting at its window; the half
											// lattice starts at half of it.
											let window = blur_window(blur.backdrop, extent, blur_extent);
											let half_window = window.map(|origin| origin / UI_BLUR_HALF_DOWNSCALE);
											blur_origin = window;
											match blur.source {
												// The blur samples the scene under the UI drawn so far, resolved for its footprint only.
												UiBlurSource::Backdrop => dispatch_region(
													command_buffer,
													composite_pipeline,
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
													let render_pass =
														command_buffer.start_render_pass(blur_extent, &attachments);
													let set = descriptor_set;
													draw_records(
														render_pass,
														clear_pipeline,
														set,
														caster_push(0),
														1,
														&[scissor],
													);
													draw_records(
														render_pass,
														pipeline,
														set,
														caster_push(first),
														count,
														&[scissor],
													);
													render_pass.end_render_pass();
												}
											}

											if blur_uses_full_resolution(blur.resolution_mix) {
												separable_blur(
													command_buffer,
													blur_filter_pipeline,
													[blur_sets[UI_BLUR_FULL_X], blur_sets[UI_BLUR_FULL_Y]],
													blur.full_kernel,
													blur.full_regions.relative_to(window),
												);
											}
											if blur_uses_half_resolution(blur.resolution_mix) {
												let downsample = blur.half_regions.downsample.relative_to(half_window);
												dispatch_region(
													command_buffer,
													blur_downsample_pipeline,
													blur_sets[UI_BLUR_HALF_DOWNSAMPLE],
													UiRegionPush::from(downsample),
													downsample,
												);
												separable_blur(
													command_buffer,
													blur_filter_pipeline,
													[blur_sets[UI_BLUR_HALF_X], blur_sets[UI_BLUR_HALF_Y]],
													blur.half_kernel,
													blur.half_regions.filter.relative_to(half_window),
												);
											}
										},
									);
									continue;
								}
							};

							// Each draw is its own pass because the blur before it reads the layer from compute.
							// The first one always runs, since it clears the damage.
							let clears = index == 0;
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
							let render_pass = command_buffer.start_render_pass(extent, &attachments);
							if clears && !redraws_everything {
								let push = push(layer_clear, blur_origin);
								draw_records(render_pass, clear_pipeline, descriptor_set, push, 1, damage);
							}
							// Painter order holds across the switches: still, moving, and material runs alternate in record order.
							for (run_first, run_count, run) in draw_runs(first, count, runs) {
								let run_pipeline = match run {
									UiRun::Still => pipeline,
									UiRun::Moving => moving_pipeline,
									UiRun::Material(slot) => match material_pipelines[slot as usize] {
										Some(material_pipeline) => material_pipeline,
										None => continue,
									},
								};
								let push = push(run_first, blur_origin);
								draw_records(render_pass, run_pipeline, descriptor_set, push, run_count, damage);
							}
							render_pass.end_render_pass();
						}
					},
				);
				// The layer goes over the scene only after every damaged region has been redrawn.
				record_present(command_buffer, presentation, present_pipeline, extent, painted);
			},
		))
	}
}

#[cfg(test)]
mod tests;
