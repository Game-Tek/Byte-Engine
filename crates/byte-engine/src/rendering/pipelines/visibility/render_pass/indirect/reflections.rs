//! Screen-space reflections, traced by material evaluation itself.
//!
//! A visibility buffer has no surface normal or roughness before material evaluation, so a separate pass could not
//! aim the rays. Instead, each material-evaluation invocation traces one mirror ray through this frame's linear depth
//! pyramid and reads the light at the hit from the previous frame's lit image, using the previous frame's depth to find
//! the pixel that saw the hit. Past the screen's edge the depth and light repeat mirrored, so a ray that leaves the
//! screen fades into a mirrored copy instead of ending at the border. Rays that miss, and rough surfaces, keep the
//! prefiltered environment. Transparent surfaces trace too, so glass and water reflect the opaque scene behind the
//! camera's view.
//!
//! A ray whose reflection cone is wider than a pixel at its hit reads the light blurred to that width from the
//! reflection light pyramid, which this module builds from the previous frame's lit image before material evaluation.
//!
//! This module owns the per-sink inputs those rays read.

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::frame::Frame as _;
use utils::Extent;

use super::super::min_depth_pyramid::{depth_unprojection, mip_count, mip_inverse_extents};
use super::super::{ComputeStage, Pipelines, SinkHistory};
use crate::configuration::{Accepts, Read, Setting};
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::pipelines::visibility::layout::shader_data::ReflectionShaderParameters;
use crate::rendering::{PipelineManagerClient, SetBinder};

/// The reflection light pyramid's mips: half the lit image's size down to one sixty-fourth, light levels 1 through 6.
const LIGHT_PYRAMID_MIP_COUNT: u32 = 6;

/// The smallest side the pyramid's first mip may have: each mip halves it, and the last one must keep a texel.
const MIN_LIGHT_PYRAMID_SIDE: u32 = 1 << (LIGHT_PYRAMID_MIP_COUNT - 1);

/// The workgroup the pyramid's passes dispatch, as their `.bead` files declare it.
const LIGHT_PYRAMID_WORKGROUP: Extent = Extent::square(8);

/// The `ReflectionSettings` struct holds the runtime controls of screen-space reflection rays, which the visibility
/// pipeline manager applies to every sink.
///
/// Next, pass them to [`ScreenSpaceReflections::prepare`] each frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReflectionSettings {
	/// The most depth reads a ray takes. A ray that needs more misses and keeps the environment's reflection.
	pub(crate) max_steps: u32,
	/// The roughness from which a pixel traces no ray and reflects only the environment. Reflections fade out over the
	/// 0.2 of roughness below it.
	pub(crate) max_roughness: f32,
}

impl Default for ReflectionSettings {
	/// 32 reads. A mirror ray climbs the min depth pyramid through open space and descends to mip zero again to hit, so
	/// 16 reads cut long reflections short, such as Quarry's water's and Sponza's gold trim's. On an M4 at
	/// 3840 × 2036, 32 reads found 3.5 times the mirror hits of 16 in Sponza, for 0.66 to 0.81 ms more in Sponza and
	/// 2.2 ms more in Quarry's water; see `reports/Reflection reach 4K.md`.
	///
	/// Roughness 0.5: on the same M4, tracing up to 0.7 cost 1.4 ms more in Sponza and 2.9 ms more in Quarry's
	/// material evaluation than 0.4, for little visible change on rough rock; see
	/// `reports/Cone-traced reflections 4K.md`.
	fn default() -> Self {
		Self {
			max_steps: 32,
			max_roughness: 0.5,
		}
	}
}

impl ReflectionSettings {
	/// The runtime settings, named inside the `render.reflections.` port.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		Setting {
			name: "max-steps",
			accepts: Accepts::Whole { min: 1, max: 64, step: 1 },
			value: |settings| Read::Whole(settings.max_steps),
			apply: |settings, read| {
				Ok(Self {
					max_steps: read.whole(),
					..settings
				})
			},
		},
		Setting {
			name: "max-roughness",
			accepts: Accepts::Number { min: 0.0 },
			value: |settings| Read::Number(f64::from(settings.max_roughness)),
			apply: |settings, read| {
				let max_roughness = read.number() as f32;
				if max_roughness > 1.0 {
					return Err(format!(
						"The reflection roughness limit {max_roughness} is above 1. The most likely cause is a smoothness or a percentage given for a roughness. Set `render.reflections.max-roughness` from 0 through 1; 1 lets every surface trace."
					));
				}
				Ok(Self {
					max_roughness,
					..settings
				})
			},
		},
	];
}

/// The `ScreenSpaceReflections` struct keeps the per-sink data material evaluation's reflection rays read.
///
/// Create it with the material-evaluation descriptor set, then call [`Self::prepare`] every frame before material
/// evaluation records.
pub(in super::super) struct ScreenSpaceReflections {
	parameters: ghi::BufferHandle<ReflectionShaderParameters>,
	/// The previous frame's light, blurred into mips of half the lit image's size and below.
	light_pyramid: ghi::ImageHandle,
	/// The set the first mip is built from the lit image through, then one per later mip.
	light_pyramid_sets: [ghi::DescriptorSetHandle; LIGHT_PYRAMID_MIP_COUNT as usize],
	/// The first mip's pipeline, then the later mips'.
	pipelines: Pipelines<2>,
}

impl ScreenSpaceReflections {
	/// Binds the depth pyramid, the previous frame's copies of `lit` and `depth`, the reflection light pyramid, and the
	/// per-frame parameters into the material evaluation set `evaluation`, and requests the pyramid's pipelines.
	///
	/// `min_depth_pyramid` comes from [`super::super::min_depth_pyramid::MinDepthPyramidPass`]. Create `lit` and `depth` with
	/// [`crate::rendering::RenderPassBuilder::create_history_render_target`].
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: &PipelineManagerClient,
		evaluation: SetBinder<'_>,
		min_depth_pyramid: ghi::ImageHandle,
		lit: ghi::ImageHandle,
		depth: ghi::ImageHandle,
	) -> Self {
		let parameters = context.build_buffer(super::super::frame_buffer("Reflection Parameters"));
		// The initial allocation keeps every declared mip valid before the first sink resize.
		let light_pyramid = context.build_image(
			ghi::resources::image::Builder::new(crate::rendering::SCENE_COLOR_FORMAT, ghi::Uses::Storage | ghi::Uses::Image)
				.name("Reflection Light Pyramid")
				.extent(Extent::square(MIN_LIGHT_PYRAMID_SIDE))
				.mip_levels(LIGHT_PYRAMID_MIP_COUNT)
				.copies(ghi::Copies::PerFrame),
		);
		// The first mip filters the previous frame's light; every later one the mip above it.
		let light_pyramid_sets = std::array::from_fn(|mip| {
			if mip == 0 {
				set_layouts::create_set(
					context,
					set_layouts::REFLECTION_LIGHT_PYRAMID,
					"Reflection Light Pyramid Descriptor Set",
					|set| [set.texture_with_frame("source_light", lit, -1), set.image_mip("level", light_pyramid, 0)],
				)
			} else {
				set_layouts::create_set(
					context,
					set_layouts::REFLECTION_LIGHT_PYRAMID_LEVEL,
					"Reflection Light Pyramid Level Descriptor Set",
					|set| {
						[
							set.image_mip("source_level", light_pyramid, mip as u32 - 1),
							set.image_mip("level", light_pyramid, mip as u32),
						]
					},
				)
			}
		});
		// The layout fixes every image's sampler: `reflection_texel` reads the texel under a coordinate and mirrors the
		// image past the screen's edge.
		context.write(&[
			evaluation.buffer("reflection_parameters", parameters),
			evaluation.texture("depth_pyramid", min_depth_pyramid),
			evaluation.texture_with_frame("previous_lit", lit, -1),
			evaluation.texture_with_frame("previous_depth", depth, -1),
			evaluation.texture("previous_lit_pyramid", light_pyramid),
		]);

		Self {
			parameters,
			light_pyramid,
			light_pyramid_sets,
			pipelines: Pipelines::request(
				pipeline_manager,
				["reflection-light-pyramid", "reflection-light-pyramid-level"],
			),
		}
	}

	/// Returns the reflection light pyramid's compiled pipelines, or `None` while one is still compiling, which holds
	/// the frame back.
	pub(in super::super) fn pipelines(&self, pipeline_manager: &PipelineManagerClient) -> Option<[ghi::PipelineHandle; 2]> {
		self.pipelines.resolve(pipeline_manager)
	}

	/// Uploads this frame's reprojection into the previous frame's lit image and depth, the texel scales of the
	/// depth pyramid of a sink of `sink_extent`, and the rays' `settings`, and returns the passes that build the
	/// reflection light pyramid with `pipelines`, from [`Self::pipelines`], in recording order. Record them before
	/// material evaluation.
	///
	/// `history` describes the previous frame's images, or is `None` when they do not hold this sink's data. Without
	/// it every ray misses, material evaluation keeps the environment, and no pyramid is built.
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink_extent: Extent,
		history: Option<SinkHistory>,
		settings: ReflectionSettings,
		[first_pipeline, level_pipeline]: [ghi::PipelineHandle; 2],
	) -> Option<[ComputeStage; LIGHT_PYRAMID_MIP_COUNT as usize]> {
		// Graphics APIs reject an image with more mips than its largest side can halve into, so a sink a few pixels
		// wide gets a padded pyramid; nothing it shows is large enough to read the padding.
		let half_extent = sink_extent.scaled_down(2);
		let pyramid_extent = Extent::rectangle(
			half_extent.width().max(MIN_LIGHT_PYRAMID_SIDE),
			half_extent.height().max(MIN_LIGHT_PYRAMID_SIDE),
		);
		frame.resize_image(self.light_pyramid.into(), pyramid_extent);
		*frame.map(self.parameters) = history
			.map(|history| {
				let (numerator, denominator_offset) = depth_unprojection(&history.view);
				ReflectionShaderParameters {
					world_to_previous_clip: history.view.view_projection().into(),
					previous_exposure: history.exposure,
					history_valid: 1,
					previous_depth_unproject_numerator: numerator,
					previous_depth_unproject_denominator_offset: denominator_offset,
					pyramid_inverse_extents: mip_inverse_extents(sink_extent),
					max_steps: settings.max_steps,
					max_roughness: settings.max_roughness,
					last_pyramid_level: mip_count(sink_extent) - 1,
					padding: 0,
				}
			})
			.unwrap_or_default();
		history?;
		Some(std::array::from_fn(|mip| ComputeStage {
			label: if mip == 0 {
				"Reflection Light Pyramid"
			} else {
				"Reflection Light Pyramid Level"
			},
			pipeline: if mip == 0 { first_pipeline } else { level_pipeline },
			descriptor_sets: [self.light_pyramid_sets[mip]],
			extent: pyramid_extent.mip(mip as u32),
			workgroup: LIGHT_PYRAMID_WORKGROUP,
		}))
	}
}
