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
//! This module owns the per-sink inputs those rays read.

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::frame::Frame as _;

use super::super::SinkHistory;
use super::super::min_depth_pyramid::{depth_unprojection, mip_inverse_extents};
use crate::rendering::SetBinder;
use crate::rendering::pipelines::visibility::layout::shader_data::ReflectionShaderParameters;

/// The `ScreenSpaceReflections` struct keeps the per-sink data material evaluation's reflection rays read.
///
/// Create it with the material-evaluation descriptor set, then call [`Self::prepare`] every frame before material
/// evaluation records.
pub(in super::super) struct ScreenSpaceReflections {
	parameters: ghi::BufferHandle<ReflectionShaderParameters>,
}

impl ScreenSpaceReflections {
	/// Binds the depth pyramid, the previous frame's copies of `lit` and `depth`, and the per-frame parameters into
	/// the material evaluation set `evaluation`.
	///
	/// `min_depth_pyramid` comes from [`super::super::min_depth_pyramid::MinDepthPyramidPass`]. Create `lit` and `depth` with
	/// [`crate::rendering::RenderPassBuilder::create_history_render_target`].
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		evaluation: SetBinder<'_>,
		min_depth_pyramid: ghi::ImageHandle,
		lit: ghi::ImageHandle,
		depth: ghi::ImageHandle,
	) -> Self {
		let parameters = context.build_buffer(super::super::frame_buffer("Reflection Parameters"));
		// The layout fixes every image's sampler: `reflection_texel` reads the texel under a coordinate and mirrors the
		// image past the screen's edge.
		context.write(&[
			evaluation.buffer("reflection_parameters", parameters),
			evaluation.texture("depth_pyramid", min_depth_pyramid),
			evaluation.texture_with_frame("previous_lit", lit, -1),
			evaluation.texture_with_frame("previous_depth", depth, -1),
		]);

		Self { parameters }
	}

	/// Uploads this frame's reprojection into the previous frame's lit image and depth, and the texel scales of the
	/// depth pyramid of a sink of `sink_extent`.
	///
	/// `history` describes the previous frame's images, or is `None` when they do not hold this sink's data. Without
	/// it every ray misses, and material evaluation keeps the environment.
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink_extent: utils::Extent,
		history: Option<SinkHistory>,
	) {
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
				}
			})
			.unwrap_or_default();
	}
}
