//! Deferred material evaluation: the opaque phase's surface shaders and the lighting shader in one render pass, over a
//! G-buffer that never leaves it. See [`super::super::materials::features::MaterialEvaluationMode::Deferred`].

use ghi::context::ContextCreate as _;
use ghi::submission::frame::Frame as _;

#[cfg(doc)]
use super::super::layout::set_layouts;
use crate::rendering::SetLayout;
use crate::rendering::render_pass::RenderPassBuilder;

/// The G-buffer attachments, in the order the surface shaders' outputs and the `GBuffer` layer's attachment indices
/// take them, as the rendering reference's deferred G-buffer lists them, with their names in the layer.
const GBUFFER: [(&str, &str, ghi::Formats); GBUFFER_ATTACHMENTS] = [
	("G-Buffer Albedo", "surface_albedo", ghi::Formats::RGBA8sRGB),
	("G-Buffer Normal", "surface_normal", ghi::Formats::U32),
	("G-Buffer Emission", "surface_emission", ghi::Formats::RGBu11u11u10),
	("G-Buffer Geometry", "surface_geometry", ghi::Formats::U32),
	("G-Buffer Indirect", "surface_indirect", ghi::Formats::U32),
	("G-Buffer Scattering", "surface_scattering", ghi::Formats::RGBA8UNORM),
];

/// The number of G-buffer attachments.
pub(crate) const GBUFFER_ATTACHMENTS: usize = 6;

/// The raster pipeline the lighting shader draws with, as the bake names it; the loader gives it the lighting shader as
/// the fragment.
pub(crate) const LIGHTING_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-lighting.pipeline";

/// The additive raster pipeline the local-lights shader draws with, after [`LIGHTING_PIPELINE`] when local lights exist.
pub(crate) const LIGHTING_LOCAL_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-lighting-local.pipeline";

/// The raster pipeline the surface shaders draw with; the loader gives each one its surface shader as the fragment.
pub(crate) const SURFACE_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-surface.pipeline";

/// The raster pipeline that writes the background's motion, named as [`super::Pipelines::request`] takes it. Its
/// depth test passes only where no surface was drawn, the pixels every other draw of the pass skips.
const BACKGROUND_PIPELINES: [&str; 1] = ["deferred-background"];

/// The attachment index of `Lit` in the deferred render pass, right after the G-buffer attachments.
const LIT_ATTACHMENT: usize = GBUFFER_ATTACHMENTS;

/// The attachment index of the transient local-lights diffuse target in the deferred render pass.
const LOCAL_DIFFUSE_ATTACHMENT: usize = GBUFFER_ATTACHMENTS + 1;

/// The `DeferredTargets` struct holds the transient images created for one sink's deferred render pass: the G-buffer
/// attachments written by surface shaders and the local-diffuse attachment written by the local-lights pass.
#[derive(Clone, Copy)]
pub(crate) struct DeferredTargets {
	pub(crate) gbuffer: [ghi::BaseImageHandle; GBUFFER_ATTACHMENTS],
	pub(crate) local_diffuse: ghi::BaseImageHandle,
}

/// Creates a sink's deferred transient attachments: the G-buffer and the local-lights diffuse target, which the
/// deferred render pass alone uses.
pub(crate) fn create_gbuffer_targets(render_pass_builder: &mut RenderPassBuilder<'_>) -> DeferredTargets {
	let gbuffer = GBUFFER.map(|(name, _, format)| {
		render_pass_builder
			.create_transient_render_target(ghi::resources::image::Builder::new(format, ghi::Uses::empty()).name(name))
			.into()
	});
	let local_diffuse = render_pass_builder
		.create_transient_render_target(
			ghi::resources::image::Builder::new(crate::rendering::SCENE_COLOR_FORMAT, ghi::Uses::empty())
				.name("Deferred Local Diffuse"),
		)
		.into();
	DeferredTargets { gbuffer, local_diffuse }
}

/// The `DeferredEvaluation` struct holds what a sink's deferred render pass draws with besides material evaluation's
/// own sets and pipelines: its G-buffer, transient local-diffuse target, and the set the lighting shaders read them
/// and the scene's depth through.
///
/// [`super::materials::MaterialEvaluationPass`] records the pass in the opaque phase of a deferred bake.
pub(super) struct DeferredEvaluation {
	targets: DeferredTargets,
	lit: ghi::BaseImageHandle,
	depth: ghi::BaseImageHandle,
	point_sampler: ghi::SamplerHandle,
	/// Absent until the lighting shaders, which alone take the set's layer, compiled.
	gbuffer_descriptor_set: Option<ghi::DescriptorSetHandle>,
	/// The pipeline that writes the background's motion; see [`BACKGROUND_PIPELINES`].
	background: super::Pipelines<1>,
}

/// The `DeferredHandles` struct copies the GPU handles [`DeferredEvaluation`] needs during command recording.
#[derive(Clone, Copy)]
pub(super) struct DeferredHandles {
	targets: DeferredTargets,
	lit: ghi::BaseImageHandle,
	depth: ghi::BaseImageHandle,
	gbuffer_descriptor_set: ghi::DescriptorSetHandle,
}

impl DeferredEvaluation {
	/// Keeps `targets`, from [`create_gbuffer_targets`], `lit` as the color attachment for deferred lighting, and `depth`,
	/// the scene's reverse-Z depth. Next, call [`Self::create_set`] once the lighting shaders compiled.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
		targets: DeferredTargets,
		lit: ghi::ImageHandle,
		depth: ghi::ImageHandle,
	) -> Self {
		let point_sampler = context.build_sampler(super::point_sampler());
		Self {
			targets,
			lit: lit.into(),
			depth: depth.into(),
			point_sampler,
			gbuffer_descriptor_set: None,
			background: super::Pipelines::request(pipeline_manager, BACKGROUND_PIPELINES),
		}
	}

	/// Creates the G-buffer's set from `layout`, the compiled lighting shaders' layout of [`set_layouts::GBUFFER`], unless
	/// the sink has one.
	pub(super) fn create_set(&mut self, frame: &mut ghi::implementation::Frame, layout: &SetLayout) {
		if self.gbuffer_descriptor_set.is_some() {
			return;
		}
		let descriptor_set = layout.create_set(frame, "G-Buffer Descriptor Set");
		let set = layout.binder(descriptor_set);
		for (attachment, (_, name, _)) in self.targets.gbuffer.into_iter().zip(GBUFFER) {
			frame.write(&[set.image(name, attachment)]);
		}
		frame.write(&[
			set.image("local_diffuse", self.targets.local_diffuse),
			set.sampled("visibility_depth", self.depth, self.point_sampler),
		]);
		self.gbuffer_descriptor_set = Some(descriptor_set);
	}

	/// Returns the compiled pipeline that writes the background's motion, or `None` while it is still compiling.
	pub(super) fn background_pipeline(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<ghi::PipelineHandle> {
		self.background.resolve(pipelines).map(|[pipeline]| pipeline)
	}

	/// Returns a `Copy` snapshot of the handles needed while recording commands, or `None` before [`Self::create_set`].
	pub(super) fn handles(&self) -> Option<DeferredHandles> {
		Some(DeferredHandles {
			targets: self.targets,
			lit: self.lit,
			depth: self.depth,
			gbuffer_descriptor_set: self.gbuffer_descriptor_set?,
		})
	}
}

impl DeferredHandles {
	/// Records the deferred render pass over `extent`: attaches the transient G-buffer, `Lit` as color attachment 6
	/// (cleared to zero so sky pixels need no shader write), the transient local-diffuse target as color attachment 7
	/// (cleared to zero so frames or pixels without local lights contribute zero), and the scene's reverse-Z depth
	/// buffer read-only so hardware Early-Z (`depth_compare = NotEqual` against `z = 0.0`) rejects all sky pixels
	/// across every surface draw and both lighting draws. When `local_lighting` is present, it runs first under its
	/// screen-space scissor rect, writing local specular into `Lit` and local diffuse into attachment 7; the primary
	/// `lighting_pipeline` then reads attachment 7 into `diffuse` (feeding subsurface scattering and SSGI race-free)
	/// and additively blends into `Lit`. `background`, in a frame that writes motion, draws last and runs only at sky
	/// pixels.
	pub(super) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		extent: utils::Extent,
		surfaces: impl IntoIterator<Item = ghi::PipelineHandle>,
		lighting_pipeline: ghi::PipelineHandle,
		local_lighting: Option<(ghi::PipelineHandle, ([u32; 2], utils::Extent))>,
		background: Option<ghi::PipelineHandle>,
		descriptor_sets: [ghi::DescriptorSetHandle; 4],
		push_constant: super::super::layout::shader_data::MaterialEvaluationPushConstant,
	) {
		use ghi::submission::command_buffer::{
			BoundPipelineLayoutMode as _, BoundRasterizationPipelineMode as _, CommandBufferRecording as _,
			RasterizationRenderPassMode as _,
		};

		let mut attachments = [ghi::AttachmentInformation::depth(
			self.depth,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Load,
			ghi::StoreOp::Discard,
		)
		.format(ghi::Formats::Depth32)
		.read_only(); GBUFFER_ATTACHMENTS + 3];
		for index in 0..GBUFFER_ATTACHMENTS {
			attachments[index] = ghi::AttachmentInformation::color(
				self.targets.gbuffer[index],
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Discard,
				ghi::StoreOp::Discard,
			)
			.format(GBUFFER[index].2);
		}
		attachments[LIT_ATTACHMENT] = ghi::AttachmentInformation::color(
			self.lit,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Clear(ghi::ClearValue::Color(utils::RGBA::black())),
			ghi::StoreOp::Store,
		)
		.format(crate::rendering::SCENE_COLOR_FORMAT);
		attachments[LOCAL_DIFFUSE_ATTACHMENT] = ghi::AttachmentInformation::color(
			self.targets.local_diffuse,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Clear(ghi::ClearValue::Color(utils::RGBA::black())),
			ghi::StoreOp::Discard,
		)
		.format(crate::rendering::SCENE_COLOR_FORMAT);
		let render_pass = c.start_render_pass(extent, &attachments);
		for pipeline in surfaces {
			let bound = render_pass.bind_raster_pipeline(pipeline);
			bound.bind_descriptor_sets(&descriptor_sets);
			bound.write_push_constant(0, push_constant);
			bound.draw(3, 1, 0, 0);
		}
		render_pass.read_attachments(&[0, 1, 2, 3, 4, 5]);
		let [scene, visibility, evaluation, shadows] = descriptor_sets;
		let lighting_sets = [scene, visibility, evaluation, shadows, self.gbuffer_descriptor_set];
		if let Some((local_pipeline, (origin, scissor_extent))) = local_lighting {
			render_pass.set_scissor(origin, scissor_extent);
			let bound = render_pass.bind_raster_pipeline(local_pipeline);
			bound.bind_descriptor_sets(&lighting_sets);
			bound.write_push_constant(0, push_constant);
			bound.draw(3, 1, 0, 0);
			render_pass.set_scissor([0, 0], extent);
			render_pass.read_attachments(&[LOCAL_DIFFUSE_ATTACHMENT as u8]);
		}
		let bound = render_pass.bind_raster_pipeline(lighting_pipeline);
		bound.bind_descriptor_sets(&lighting_sets);
		bound.write_push_constant(0, push_constant);
		bound.draw(3, 1, 0, 0);
		if let Some(background) = background {
			let bound = render_pass.bind_raster_pipeline(background);
			bound.bind_descriptor_sets(&descriptor_sets);
			bound.write_push_constant(0, push_constant);
			bound.draw(3, 1, 0, 0);
		}
		render_pass.end_render_pass();
	}
}

/// Projects a view-space sphere's cross-section onto one NDC axis (`x` or `y`), returning conservative `[min, max]`
/// normalized device coordinates. Returns `[-1.0, 1.0]` whenever the sphere touches or crosses `near` or encloses the
/// eye.
fn sphere_axis_ndc_bounds(c_axis: f32, c_z: f32, radius: f32, near: f32, proj_scale: f32) -> [f32; 2] {
	if c_z - radius <= near {
		return [-1.0, 1.0];
	}
	let len_sq = c_axis * c_axis + c_z * c_z;
	let r_sq = radius * radius;
	if len_sq <= r_sq {
		return [-1.0, 1.0];
	}
	let t = (len_sq - r_sq).sqrt();
	let min_x = t * c_axis - radius * c_z;
	let min_z = t * c_z + radius * c_axis;
	let max_x = t * c_axis + radius * c_z;
	let max_z = t * c_z - radius * c_axis;
	let min_ndc = if min_z > 0.0 { (min_x / min_z) * proj_scale } else { -1.0 };
	let max_ndc = if max_z > 0.0 { (max_x / max_z) * proj_scale } else { 1.0 };
	[min_ndc, max_ndc]
}

/// Returns the tightest screen-space pixel scissor rectangle covering all local lights in `local_lights` that
/// intersect `view`'s frustum at `exposure`, or `None` when no local light can reach any pixel of `extent`.
///
/// Uses the same reach and narrow-cone bounding-sphere rules as `light-clusters.besl` so the hardware scissor never
/// clips a pixel that the clustered light shader would shade.
pub(crate) fn local_lights_scissor(
	local_lights: &[super::super::layout::shader_data::LightData],
	view: &crate::rendering::View,
	extent: utils::Extent,
	exposure: f32,
) -> Option<([u32; 2], utils::Extent)> {
	use maths_rs::{Vec3f, Vec4f};

	if local_lights.is_empty() || extent.width() == 0 || extent.height() == 0 {
		return None;
	}
	let reach_scale = exposure.max(0.0).sqrt();
	if reach_scale <= 0.0 || !reach_scale.is_finite() {
		return None;
	}
	let view_matrix = view.view();
	let projection = view.projection();
	let proj_x = projection[0];
	let proj_y = projection[5];
	let near = view.near();
	let far = view.far();
	let width = extent.width() as f32;
	let height = extent.height() as f32;

	let mut union_min_x = extent.width();
	let mut union_min_y = extent.height();
	let mut union_max_x = 0u32;
	let mut union_max_y = 0u32;

	for light in local_lights {
		let mut radius = light.reach * reach_scale;
		if radius <= 0.0 || !radius.is_finite() {
			continue;
		}
		let mut center = Vec3f::new(light.position.x, light.position.y, light.position.z);
		// Narrow cones fit in the sphere through the apex and cap rim, matching `light-clusters.besl`.
		if light.light_type() == super::super::layout::shader_data::LightData::CONE {
			let outer_cosine = light.cone_cosines[1];
			let squared_cosine = outer_cosine * outer_cosine;
			if outer_cosine > 0.0 && squared_cosine > 0.5 {
				radius /= 2.0 * squared_cosine;
				center += Vec3f::new(light.direction.x, light.direction.y, light.direction.z) * radius;
			}
		}
		let view_center = view_matrix * Vec4f::new(center.x, center.y, center.z, 1.0);
		if view_center.z + radius <= near || view_center.z - radius >= far {
			continue;
		}
		let [min_ndc_x, max_ndc_x] = sphere_axis_ndc_bounds(view_center.x, view_center.z, radius, near, proj_x);
		let [min_ndc_y, max_ndc_y] = sphere_axis_ndc_bounds(view_center.y, view_center.z, radius, near, proj_y);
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
			if union_min_x == 0 && union_min_y == 0 && union_max_x == extent.width() && union_max_y == extent.height() {
				break;
			}
		}
	}

	(union_min_x < union_max_x && union_min_y < union_max_y).then(|| {
		(
			[union_min_x, union_min_y],
			utils::Extent::rectangle(union_max_x - union_min_x, union_max_y - union_min_y),
		)
	})
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::rendering::pipelines::visibility::layout::shader_data::LightData;

	fn test_view() -> crate::rendering::View {
		crate::rendering::View::new_perspective(
			math::Degrees::new(90.0),
			1.0,
			0.1,
			100.0,
			math::Point::origin(),
			math::UnitVector::z_axis(),
		)
	}

	fn point_light(position: [f32; 3], reach: f32) -> LightData {
		LightData {
			position: ghi::pod::Vec3f::new(position[0], position[1], position[2]),
			flags: LightData::pack_flags(LightData::POINT, 0, false, 0),
			reach,
			..LightData::default()
		}
	}

	#[test]
	fn local_lights_scissor_culls_offscreen_and_bounds_visible_spheres() {
		let view = test_view();
		let extent = utils::Extent::rectangle(1000, 1000);

		assert_eq!(local_lights_scissor(&[], &view, extent, 1.0), None);
		// Behind the camera.
		assert_eq!(
			local_lights_scissor(&[point_light([0.0, 0.0, -5.0], 2.0)], &view, extent, 1.0),
			None
		);
		// Far off to the right of a 90-degree frustum (at z = 10, right edge is x = 10).
		assert_eq!(
			local_lights_scissor(&[point_light([25.0, 0.0, 10.0], 2.0)], &view, extent, 1.0),
			None
		);
		// Centered small sphere at z = 10, radius = 2 projects to ~[-0.204, 0.204] in NDC (~[397..603] px).
		let (origin, scissor) = local_lights_scissor(&[point_light([0.0, 0.0, 10.0], 2.0)], &view, extent, 1.0)
			.expect("centered visible light should produce a scissor rect");
		assert!(origin[0] > 350 && origin[0] < 410, "origin x = {}", origin[0]);
		assert!(origin[1] > 350 && origin[1] < 410, "origin y = {}", origin[1]);
		assert!(scissor.width() > 190 && scissor.width() < 230, "width = {}", scissor.width());
		assert!(scissor.height() > 190 && scissor.height() < 230, "height = {}", scissor.height());
		// Camera inside the light's sphere covers the full extent.
		assert_eq!(
			local_lights_scissor(&[point_light([0.0, 0.0, 0.5], 5.0)], &view, extent, 1.0),
			Some(([0, 0], extent))
		);
	}
}
