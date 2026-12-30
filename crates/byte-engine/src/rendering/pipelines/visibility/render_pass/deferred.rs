//! Deferred material evaluation: the opaque phase's surface shaders and the lighting shader in one render pass, over a
//! G-buffer that never leaves it. See [`super::super::materials::features::MaterialEvaluationMode::Deferred`].

use ghi::context::ContextCreate as _;
use ghi::submission::frame::Frame as _;

#[cfg(doc)]
use super::super::layout::set_layouts;
use crate::rendering::SetLayout;
use crate::rendering::render_pass::RenderPassBuilder;

/// The core G-buffer attachments present in every deferred frame (locations 0..5).
const GBUFFER_CORE: [(&str, &str, ghi::Formats); GBUFFER_CORE_ATTACHMENTS] = [
	("G-Buffer Albedo", "surface_albedo", ghi::Formats::RGBA8sRGB),
	("G-Buffer Normal", "surface_normal", ghi::Formats::U32),
	("G-Buffer Emission", "surface_emission", ghi::Formats::RGBu11u11u10),
	("G-Buffer Geometry", "surface_geometry", ghi::Formats::U32),
	("G-Buffer Scattering", "surface_scattering", ghi::Formats::RGBA8UNORM),
];

/// Optional G-buffer attachment (location 7) holding SSGI base normals or lightmap irradiance; omitted under Surfel/Probe GI.
const GBUFFER_INDIRECT: (&str, &str, ghi::Formats) = ("G-Buffer Indirect", "surface_indirect", ghi::Formats::U32);

/// Core G-buffer attachment count (always attached).
pub(crate) const GBUFFER_CORE_ATTACHMENTS: usize = 5;

/// The raster pipeline the lighting shader draws with, as the bake names it; the loader gives it the lighting shader as
/// the fragment.
pub(crate) const LIGHTING_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-lighting.pipeline";

/// The 7-color-attachment compact lighting pipeline (omitting `surface_indirect`) for Surfel/Probe GI frames.
pub(crate) const LIGHTING_COMPACT_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-lighting-compact.pipeline";

/// The additive raster pipeline the local-lights shader draws with, after [`LIGHTING_PIPELINE`] when local lights exist.
pub(crate) const LIGHTING_LOCAL_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-lighting-local.pipeline";

/// The 7-color-attachment compact local-lights pipeline (omitting `surface_indirect`).
pub(crate) const LIGHTING_LOCAL_COMPACT_PIPELINE: &str =
	"byte_engine/rendering/visibility/deferred-lighting-local-compact.pipeline";

/// The screen pipeline the surface shaders draw with; the loader gives each one its surface shader.
pub(crate) const SURFACE_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-surface.pipeline";

/// The 7-color-attachment compact surface pipeline (omitting `surface_indirect`).
pub(crate) const SURFACE_COMPACT_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-surface-compact.pipeline";

/// The screen pipelines that write the background's storage images (full 8-color, then compact 7-color).
const BACKGROUND_PIPELINES: [&str; 2] = ["deferred-background", "deferred-background-compact"];

/// The attachment index of `Lit` in the deferred render pass, right after the 5 core G-buffer attachments.
pub(crate) const LIT_ATTACHMENT: usize = GBUFFER_CORE_ATTACHMENTS;

/// The attachment index of the transient local-lights diffuse target in the deferred render pass.
pub(crate) const LOCAL_DIFFUSE_ATTACHMENT: usize = GBUFFER_CORE_ATTACHMENTS + 1;

/// The optional attachment index of `surface_indirect` (attached only when SSGI or Baked GI is active).
pub(crate) const INDIRECT_ATTACHMENT: usize = GBUFFER_CORE_ATTACHMENTS + 2;

/// The `DeferredTargets` struct holds the transient images created for one sink's deferred render pass: the core
/// G-buffer attachments, the local-diffuse attachment, and the optional `surface_indirect` attachment.
#[derive(Clone, Copy)]
pub(crate) struct DeferredTargets {
	pub(crate) gbuffer: [ghi::BaseImageHandle; GBUFFER_CORE_ATTACHMENTS],
	pub(crate) local_diffuse: ghi::BaseImageHandle,
	pub(crate) indirect: ghi::BaseImageHandle,
}

/// Creates a sink's deferred transient attachments: the G-buffer and the local-lights diffuse target, which the
/// deferred render pass alone uses.
pub(crate) fn create_gbuffer_targets(render_pass_builder: &mut RenderPassBuilder<'_>) -> DeferredTargets {
	let gbuffer = GBUFFER_CORE.map(|(name, _, format)| {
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
	let indirect = render_pass_builder
		.create_transient_render_target(
			ghi::resources::image::Builder::new(GBUFFER_INDIRECT.2, ghi::Uses::empty()).name(GBUFFER_INDIRECT.0),
		)
		.into();
	DeferredTargets {
		gbuffer,
		local_diffuse,
		indirect,
	}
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
	/// The pipelines that write the background's storage images (full, compact); see [`BACKGROUND_PIPELINES`].
	background: super::Pipelines<2>,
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
		for (attachment, (_, name, _)) in self.targets.gbuffer.into_iter().zip(GBUFFER_CORE) {
			frame.write(&[set.image(name, attachment)]);
		}
		if layout.interface().binding(GBUFFER_INDIRECT.1).is_some() {
			frame.write(&[set.image(GBUFFER_INDIRECT.1, self.targets.indirect)]);
		}
		frame.write(&[
			set.image("local_diffuse", self.targets.local_diffuse),
			set.sampled("visibility_depth", self.depth, self.point_sampler),
		]);
		self.gbuffer_descriptor_set = Some(descriptor_set);
	}

	/// Returns the compiled pipeline that writes the background's storage images (`use_indirect` selects 8-color vs 7-color),
	/// or `None` while it is still compiling.
	pub(super) fn background_pipeline(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
		use_indirect: bool,
	) -> Option<ghi::PipelineHandle> {
		self.background
			.resolve(pipelines)
			.map(|[full, compact]| if use_indirect { full } else { compact })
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

/// Shades the pixels that pass `pipeline`'s depth test.
fn shade<'p>(
	render_pass: &mut impl ghi::submission::command_buffer::RasterizationRenderPassMode<'p>,
	pipeline: ghi::PipelineHandle,
	descriptor_sets: &[ghi::PassDescriptorSet<'p>],
	push_constant: super::super::layout::shader_data::MaterialEvaluationPushConstant,
) {
	use ghi::submission::command_buffer::{BoundPassPipelineLayoutMode as _, BoundScreenPipelineMode as _};

	let bound = render_pass.bind_screen_pipeline(pipeline);
	bound.bind_descriptor_sets(descriptor_sets);
	bound.write_push_constant(0, push_constant);
	bound.draw_screen();
}

impl DeferredHandles {
	/// Records the deferred render pass over `extent`: attaches the transient G-buffer, `Lit` as color attachment 6
	/// (cleared to zero so sky pixels need no shader write), the transient local-diffuse target as color attachment 7
	/// (cleared to zero so frames or pixels without local lights contribute zero), and the scene's reverse-Z depth
	/// buffer read-only so hardware Early-Z (`depth_compare = NotEqual` against `z = 0.0`) rejects all sky pixels
	/// across every surface draw and both lighting draws. When `local_lighting` is present, it runs first under its
	/// screen-space scissor rect, writing local specular into `Lit` and local diffuse into attachment 7; the primary
	/// `lighting_pipeline` then reads attachment 7 into `diffuse` (feeding subsurface scattering and SSGI race-free)
	/// and additively blends into `Lit`. `background` draws last and runs only at sky pixels, whose storage images
	/// no other draw writes.
	pub(super) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		extent: utils::Extent,
		use_indirect: bool,
		surfaces: impl IntoIterator<Item = ghi::PipelineHandle>,
		lighting_pipeline: ghi::PipelineHandle,
		local_lighting: Option<(ghi::PipelineHandle, ([u32; 2], utils::Extent))>,
		background: ghi::PipelineHandle,
		descriptor_sets: [ghi::DescriptorSetHandle; 4],
		push_constant: super::super::layout::shader_data::MaterialEvaluationPushConstant,
	) {
		use ghi::submission::command_buffer::{CommandBufferRecording as _, RasterizationRenderPassMode as _};

		let depth = ghi::AttachmentInformation::depth(
			self.depth,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Load,
			ghi::StoreOp::Discard,
		)
		.format(ghi::Formats::Depth32)
		.read_only();
		let mut attachments = [depth; GBUFFER_CORE_ATTACHMENTS + 4];
		for index in 0..GBUFFER_CORE_ATTACHMENTS {
			attachments[index] = ghi::AttachmentInformation::color(
				self.targets.gbuffer[index],
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Discard,
				ghi::StoreOp::Discard,
			)
			.format(GBUFFER_CORE[index].2);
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
		// Omit `surface_indirect` (attachment 7) under Surfel GI / Probe GI / GI off to trim tile imageblock memory.
		let attachment_slice = if use_indirect {
			attachments[INDIRECT_ATTACHMENT] = ghi::AttachmentInformation::color(
				self.targets.indirect,
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Discard,
				ghi::StoreOp::Discard,
			)
			.format(GBUFFER_INDIRECT.2);
			attachments[INDIRECT_ATTACHMENT + 1] = depth;
			&attachments[..INDIRECT_ATTACHMENT + 2]
		} else {
			attachments[LOCAL_DIFFUSE_ATTACHMENT + 1] = depth;
			&attachments[..LOCAL_DIFFUSE_ATTACHMENT + 2]
		};
		let mut pass = c.render_pass(extent, attachment_slice);
		let descriptor_sets = pass.use_sets(descriptor_sets);
		let gbuffer_set = pass.use_set(self.gbuffer_descriptor_set);
		let render_pass = pass.begin();
		for pipeline in surfaces {
			shade(render_pass, pipeline, &descriptor_sets, push_constant);
		}
		if use_indirect {
			render_pass.read_attachments(&[0, 1, 2, 3, 4, INDIRECT_ATTACHMENT as u8]);
		} else {
			render_pass.read_attachments(&[0, 1, 2, 3, 4]);
		}
		let [scene, visibility, evaluation, shadows] = descriptor_sets;
		let lighting_sets = [scene, visibility, evaluation, shadows, gbuffer_set];
		if let Some((local_pipeline, (origin, scissor_extent))) = local_lighting {
			render_pass.set_scissor(origin, scissor_extent);
			shade(render_pass, local_pipeline, &lighting_sets, push_constant);
			render_pass.set_scissor([0, 0], extent);
			render_pass.read_attachments(&[LOCAL_DIFFUSE_ATTACHMENT as u8]);
		}
		shade(render_pass, lighting_pipeline, &lighting_sets, push_constant);
		shade(render_pass, background, &descriptor_sets, push_constant);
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
		assert!(
			scissor.height() > 190 && scissor.height() < 230,
			"height = {}",
			scissor.height()
		);
		// Camera inside the light's sphere covers the full extent.
		assert_eq!(
			local_lights_scissor(&[point_light([0.0, 0.0, 0.5], 5.0)], &view, extent, 1.0),
			Some(([0, 0], extent))
		);
	}
}
