//! The opaque scene's light behind blended surfaces, copied before the transparent phase draws over it.
//!
//! Blended materials read the scene behind them at any screen position, for refraction and depth tints. The
//! transparent dispatch writes `Lit` at its own pixel while other threads would read it at theirs, so [`BackdropPass`]
//! copies the light into an image of its own first, which material evaluation reads through its `backdrop_color`
//! binding. The copy is half the sink's size: refraction blurs what it bends, so a quarter of the texels serves it, and
//! each texel is the mean of the four pixels it covers. The depth needs no copy: `Depth` holds the opaque layer all frame, so material evaluation binds it as
//! `backdrop_depth` itself.

use ghi::context::Context as _;
use ghi::pod::Mat4x3f;
use utils::Extent;

use super::Pipelines;
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, SetBinder};

/// Extra viewport fraction copied around the projected bounds of backdrop-reading transparent instances so refracted
/// `scenecolor` lookups stay inside the copied rectangle, plus one half-resolution texel for the bilinear footprint.
const BACKDROP_REFRACTION_PADDING: f32 = 0.05;

/// The twelve edges of an axis-aligned box indexed by its eight corners (`bit 0 = x`, `bit 1 = y`, `bit 2 = z`).
const BOX_EDGES: [(usize, usize); 12] = [
	(0, 1),
	(2, 3),
	(4, 5),
	(6, 7),
	(0, 2),
	(1, 3),
	(4, 6),
	(5, 7),
	(0, 4),
	(1, 5),
	(2, 6),
	(3, 7),
];

/// Creates one sink's half-resolution backdrop image, which holds the opaque scene's light, already multiplied by
/// exposure, in the scene color format. Next, give it to [`BackdropPass::new`] in the sink's [`super::SinkTargets`].
pub(crate) fn create_backdrop_target(
	render_pass_builder: &mut crate::rendering::render_pass::RenderPassBuilder<'_>,
) -> ghi::BaseImageHandle {
	render_pass_builder
		.create_scaled_render_target(
			ghi::resources::image::Builder::new(crate::rendering::SCENE_COLOR_FORMAT, ghi::Uses::Storage | ghi::Uses::Image)
				.name("Backdrop Color"),
			2,
		)
		.into()
}

/// The `BackdropInstance` struct holds one active transparent instance's world placement and object-space AABB for
/// clipping [`BackdropPass`] to the screen region that reads the backdrop.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BackdropInstance {
	pub(crate) model: Mat4x3f,
	pub(crate) bounds_min: [f32; 3],
	pub(crate) bounds_max: [f32; 3],
	/// True for skinned or displaced instances whose vertices can move past the rest AABB.
	pub(crate) unbounded: bool,
}

/// Returns the half-resolution texel rectangle `(origin, extent)` covering all backdrop-reading `instances` visible in
/// `view`, padded by [`BACKDROP_REFRACTION_PADDING`] and one bilinear texel, or `None` when none intersects the
/// frustum.
pub(crate) fn backdrop_rect(
	instances: impl IntoIterator<Item = BackdropInstance>,
	view: &crate::rendering::View,
	extent: Extent,
) -> Option<([u32; 2], Extent)> {
	use maths_rs::{Vec3f, Vec4f};

	let half = extent.scaled_down(2);
	let half_width = half.width();
	let half_height = half.height();
	if half_width == 0 || half_height == 0 {
		return None;
	}
	let view_matrix = view.view();
	let projection = view.projection();
	let near = view.near();
	let far = view.far();
	let width = half_width as f32;
	let height = half_height as f32;

	let mut union_min_x = half_width;
	let mut union_min_y = half_height;
	let mut union_max_x = 0u32;
	let mut union_max_y = 0u32;

	for instance in instances {
		if instance.unbounded {
			return Some(([0, 0], half));
		}
		let [x_axis, y_axis, z_axis, translation] = <[[f32; 3]; 4]>::from(instance.model).map(|[x, y, z]| Vec3f::new(x, y, z));
		let xs = [instance.bounds_min[0], instance.bounds_max[0]];
		let ys = [instance.bounds_min[1], instance.bounds_max[1]];
		let zs = [instance.bounds_min[2], instance.bounds_max[2]];

		let mut corners = [Vec3f::new(0.0, 0.0, 0.0); 8];
		let mut all_before_near = true;
		let mut all_beyond_far = true;
		for corner_index in 0..8 {
			let world = x_axis * xs[corner_index & 1]
				+ y_axis * ys[(corner_index >> 1) & 1]
				+ z_axis * zs[(corner_index >> 2) & 1]
				+ translation;
			let view_point = view_matrix * Vec4f::new(world.x, world.y, world.z, 1.0);
			corners[corner_index] = Vec3f::new(view_point.x, view_point.y, view_point.z);
			all_before_near &= view_point.z <= near;
			all_beyond_far &= view_point.z >= far;
		}
		if all_before_near || all_beyond_far {
			continue;
		}

		let mut min_ndc_x = f32::INFINITY;
		let mut max_ndc_x = f32::NEG_INFINITY;
		let mut min_ndc_y = f32::INFINITY;
		let mut max_ndc_y = f32::NEG_INFINITY;
		let mut project = |point: Vec3f| {
			let clip = projection * Vec4f::new(point.x, point.y, point.z, 1.0);
			if clip.w > 0.0 {
				let ndc_x = clip.x / clip.w;
				let ndc_y = clip.y / clip.w;
				min_ndc_x = min_ndc_x.min(ndc_x);
				max_ndc_x = max_ndc_x.max(ndc_x);
				min_ndc_y = min_ndc_y.min(ndc_y);
				max_ndc_y = max_ndc_y.max(ndc_y);
			}
		};

		for corner in corners {
			if corner.z >= near {
				project(corner);
			}
		}
		// Clip box edges that straddle the near plane so large horizontal planes extending under the camera keep tight
		// vertical bounds instead of falling back to fullscreen.
		for (a, b) in BOX_EDGES {
			let va = corners[a];
			let vb = corners[b];
			if (va.z < near) != (vb.z < near) {
				let t = (near - va.z) / (vb.z - va.z);
				project(va + (vb - va) * t);
			}
		}
		if !(min_ndc_x <= max_ndc_x && min_ndc_y <= max_ndc_y) {
			continue;
		}

		let px0 = ((min_ndc_x * 0.5 + 0.5) * width).floor().clamp(0.0, width) as u32;
		let px1 = ((max_ndc_x * 0.5 + 0.5) * width).ceil().clamp(0.0, width) as u32;
		// Top of image is ndc_y = +1, bottom is ndc_y = -1.
		let py0 = ((0.5 - max_ndc_y * 0.5) * height).floor().clamp(0.0, height) as u32;
		let py1 = ((0.5 - min_ndc_y * 0.5) * height).ceil().clamp(0.0, height) as u32;
		if px0 < px1 && py0 < py1 {
			union_min_x = union_min_x.min(px0);
			union_min_y = union_min_y.min(py0);
			union_max_x = union_max_x.max(px1);
			union_max_y = union_max_y.max(py1);
			if union_min_x == 0 && union_min_y == 0 && union_max_x == half_width && union_max_y == half_height {
				return Some(([0, 0], half));
			}
		}
	}

	if union_min_x >= union_max_x || union_min_y >= union_max_y {
		return None;
	}

	let pad_x = (width * BACKDROP_REFRACTION_PADDING).ceil() as u32 + 1;
	let pad_y = (height * BACKDROP_REFRACTION_PADDING).ceil() as u32 + 1;
	let min_x = union_min_x.saturating_sub(pad_x);
	let min_y = union_min_y.saturating_sub(pad_y);
	let max_x = union_max_x.saturating_add(pad_x).min(half_width);
	let max_y = union_max_y.saturating_add(pad_y).min(half_height);

	Some(([min_x, min_y], Extent::rectangle(max_x - min_x, max_y - min_y)))
}

/// One clipped half-resolution backdrop copy dispatch ready to record.
#[derive(Clone, Copy)]
pub(super) struct BackdropStage {
	pipeline: ghi::PipelineHandle,
	descriptor_set: ghi::DescriptorSetHandle,
	origin: [u32; 2],
	extent: Extent,
}

impl BackdropStage {
	/// Records the clipped backdrop copy dispatch into `c`.
	pub(super) fn record(&self, c: &mut ghi::implementation::CommandBufferRecording) {
		use ghi::submission::command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _,
		};

		c.start_region(|label| label.write_str("Backdrop"));
		let bound = c.bind_compute_pipeline(self.pipeline);
		bound.bind_descriptor_sets(&[self.descriptor_set]);
		bound.write_push_constant(0, [self.origin[0], self.origin[1], self.extent.width(), self.extent.height()]);
		bound.dispatch(ghi::DispatchExtent::new(self.extent, Extent::new(8, 8, 1)));
		c.end_region();
	}
}

/// The `BackdropPass` struct copies one sink's opaque light for the blended materials that read the scene behind
/// them.
///
/// Create it with the sink's targets, then call [`Self::pipeline`] and [`Self::prepare`] in each frame whose
/// transparent phase reads the backdrop, and record the stage after the scene background and before the transparent
/// visibility draw.
pub(super) struct BackdropPass {
	descriptor_set: ghi::DescriptorSetHandle,
	pipelines: Pipelines<1>,
}

impl BackdropPass {
	/// Binds `lit`, this frame's light, as the source and `color` as the copy, and `color` as the material evaluation
	/// set's `backdrop_color`. The layer fixes the sampler that filters the source.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		evaluation: SetBinder<'_>,
		lit: ghi::ImageHandle,
		color: ghi::BaseImageHandle,
	) -> Self {
		let descriptor_set = layouts.create_set(context, set_layouts::BACKDROP, "Backdrop Descriptor Set", |set| {
			[set.texture("source_lit", lit), set.image("color", color)]
		});
		// The layer fixes the sampler, which filters the light.
		context.write(&[evaluation.texture("backdrop_color", color)]);

		Self {
			descriptor_set,
			pipelines: Pipelines::request(pipeline_manager, ["backdrop"]),
		}
	}

	/// Returns the compiled backdrop pipeline, or `None` while it is still compiling.
	pub(super) fn pipeline(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<ghi::PipelineHandle> {
		let [pipeline] = self.pipelines.resolve(pipelines)?;
		Some(pipeline)
	}

	/// Returns the clipped copy stage for `rect`, one thread per texel of the half-resolution region.
	pub(super) fn prepare(&self, pipeline: ghi::PipelineHandle, rect: ([u32; 2], Extent)) -> BackdropStage {
		let (origin, extent) = rect;
		BackdropStage {
			pipeline,
			descriptor_set: self.descriptor_set,
			origin,
			extent,
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn test_view() -> crate::rendering::View {
		crate::rendering::View::new_perspective(
			math::Degrees::new(90.0),
			1.0,
			0.1,
			200.0,
			math::Point::new(0.0, 10.0, 0.0),
			math::UnitVector::z_axis(),
		)
	}

	fn instance(bounds_min: [f32; 3], bounds_max: [f32; 3]) -> BackdropInstance {
		let identity: Mat4x3f = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]].into();
		BackdropInstance {
			model: identity,
			bounds_min,
			bounds_max,
			unbounded: false,
		}
	}

	#[test]
	fn backdrop_rect_culls_offscreen_and_clips_horizontal_water_plane() {
		let view = test_view();
		let extent = Extent::rectangle(1000, 1000);
		let half = extent.scaled_down(2);

		assert_eq!(backdrop_rect([], &view, extent), None);
		// Behind camera (z < 0).
		assert_eq!(
			backdrop_rect([instance([-5.0, 0.0, -20.0], [5.0, 2.0, -5.0])], &view, extent),
			None
		);
		// Beyond far plane (z > 200).
		assert_eq!(
			backdrop_rect([instance([-5.0, 0.0, 210.0], [5.0, 2.0, 250.0])], &view, extent),
			None
		);
		// Large flat water plane at y = 0 extending behind the camera's near plane (z in -50..100).
		// Must stay below the horizon (y = 10 -> half_height / 2 = 250) minus refraction padding.
		let (origin, rect) = backdrop_rect([instance([-100.0, 0.0, -50.0], [100.0, 0.0, 100.0])], &view, extent)
			.expect("water plane below camera should be visible");
		assert_eq!(origin[0], 0);
		assert_eq!(rect.width(), half.width());
		// Horizon is at py = 250; at z = 100, y = -10 -> ndc_y = -0.1 -> py = 275; minus 26 px padding = ~249.
		// Upper sky (py < 200) must be completely skipped.
		assert!(origin[1] > 200, "expected sky to be skipped, got origin_y = {}", origin[1]);
		assert_eq!(origin[1] + rect.height(), half.height());

		// Unbounded (skinned/displaced) instance falls back to full half-resolution extent.
		let mut skinned = instance([-1.0, 0.0, 10.0], [1.0, 1.0, 12.0]);
		skinned.unbounded = true;
		assert_eq!(backdrop_rect([skinned], &view, extent), Some(([0, 0], half)));
	}
}
