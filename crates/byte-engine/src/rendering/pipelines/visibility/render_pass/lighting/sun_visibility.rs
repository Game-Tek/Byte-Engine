//! Sun visibility: each shadowed sun's filtered shadow-map visibility times its screen-space contact shadow, resolved
//! once per opaque pixel into one full-resolution image, with sun slot `s` in channel `s`.
//!
//! Opaque material evaluation multiplies each sun by its channel of one fetch of [`SUN_VISIBILITY_TARGET`]. Resolving the shadow map
//! in a pass of its own keeps its many fetches out of the material shader, where they hide their latency poorly, and
//! lets the GPU overlap them with the other screen-space passes. Transparent surfaces lie in front of the opaque depth
//! the pass resolves, so the material shader still resolves the map for them itself.
//!
//! The contact shadow fills the gaps the shadow map cannot resolve where objects touch, such as under a foot on a
//! floor. The trace runs after the resolve and reads its shadow-map visibility, so a pixel in umbra marches nothing.
//! Every other pixel marches a short ray toward the sun through the depth buffer and multiplies how much of it stays
//! clear into the shadow-map visibility. The trace runs per pixel, not per block of pixels, so the changes camera jitter
//! makes in detail finer than a pixel stay a pixel wide, where temporal antialiasing averages them.

use ghi::context::ContextCreate as _;
use ghi::pod::Vec3f;
use ghi::submission::frame::Frame as _;
use maths_rs::Vec4f;
use utils::Extent;

use super::super::super::layout::MAX_DIRECTIONAL_SHADOW_COUNT;
use super::super::super::shadows::shadow_selection::SunShadow;
use super::super::VirtualShadowMaps;
use super::super::min_depth_pyramid::screen_view_data;
use super::super::{ComputeStage, Pipelines};
use super::shadows::ShadowMaps;
use crate::configuration::Setting;
use crate::rendering::field_setting;
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::pipelines::visibility::materials::features::CONTACT_SHADOW_PIPELINES;
use crate::rendering::shaders::lookup_textures::blue_noise_slice;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, Sink};

/// The `ContactShadowSettings` struct defines the runtime controls for the contact-shadow trace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ContactShadowSettings {
	/// Whether the trace runs. Without it, the sun's shadow comes from the shadow map alone.
	pub(crate) enabled: bool,
	/// The world-space reach of each ray toward the sun. Occluders further away are left to the shadow map.
	pub(crate) max_distance: f32,
}

impl Default for ContactShadowSettings {
	fn default() -> Self {
		Self {
			enabled: true,
			max_distance: 0.1,
		}
	}
}

impl ContactShadowSettings {
	/// The runtime settings, named inside the `render.contact-shadows.` port.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		field_setting!("enabled", bool, enabled),
		field_setting!("distance", f32 >= 0.0, max_distance),
	];
}

/// The render-graph name of the full-resolution result: per sun slot, one where that sun reaches the pixel, falling
/// toward zero where its shadow map or visible geometry blocks it. Material evaluation reads it for every shadowed sun.
pub(crate) const SUN_VISIBILITY_TARGET: &str = "Sun Visibility";
/// The render-graph name of the shadow-map visibility the resolve writes when contact shadows are on, which the
/// contact-shadow trace reads. Capture it to see the shadow map without contact shadows.
pub(crate) const CONTACT_SHADOW_TRACE_TARGET: &str = "Contact Shadow Trace";

/// The `SunVisibilityTargets` struct holds the image between the resolve and the contact-shadow trace and the final
/// result, so the visibility pass can hand them to [`SunVisibilityPass::new`] and bind the result in material evaluation.
#[derive(Clone, Copy)]
pub(crate) struct SunVisibilityTargets {
	/// The shadow-map visibility the trace reads, named [`CONTACT_SHADOW_TRACE_TARGET`]. Unused without contact shadows.
	pub(crate) trace: ghi::BaseImageHandle,
	/// The result material evaluation reads, named [`SUN_VISIBILITY_TARGET`].
	pub(crate) visibility: ghi::BaseImageHandle,
}

/// Creates the sun visibility render targets for the sink that `render_pass_builder` sets up, with one channel per
/// sun slot of the `shadowed_suns` the bake shadows.
///
/// They are render targets so the renderer sizes them with the sink and they can be captured by name for debugging.
/// Next, pass them to the visibility render pass, which hands them to [`SunVisibilityPass::new`].
pub(crate) fn create_sun_visibility_targets(
	render_pass_builder: &mut crate::rendering::render_pass::RenderPassBuilder<'_>,
	shadowed_suns: usize,
) -> SunVisibilityTargets {
	// One channel per sun slot, so every shadowed sun resolves in one dispatch that shares its tile loads. Slots the bake
	// never shadows get no channel: material evaluation reads this image at every opaque pixel, and at 4K a single sun's
	// four-channel texels cost 0.42 ms of the lighting draw on the Sponza hall view (2026-11-29).
	let format = match shadowed_suns {
		0 | 1 => ghi::Formats::R8UNORM,
		2 => ghi::Formats::RG8UNORM,
		_ => ghi::Formats::RGBA8UNORM,
	};
	let mut target = |name| {
		render_pass_builder
			.create_render_target(ghi::resources::image::Builder::new(format, ghi::Uses::Storage | ghi::Uses::Image).name(name))
			.into()
	};
	SunVisibilityTargets {
		trace: target(CONTACT_SHADOW_TRACE_TARGET),
		visibility: target(SUN_VISIBILITY_TARGET),
	}
}

/// The `SunVisibilityShaderParameters` struct carries what both stages need from the CPU each frame: every sun's
/// direction and the contact rays' reach for the trace, and every sun's size and the camera's full-resolution pixel
/// rays for the resolve.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SunVisibilityShaderParameters {
	/// Per sun slot, the view-space unit direction from a surface toward the sun in xyz and the tangent of the sun's
	/// angular radius, which sizes its penumbrae, in w.
	pub(crate) suns: [[f32; 4]; MAX_DIRECTIONAL_SHADOW_COUNT],
	/// The camera's full-resolution pixel-to-ray scale in xy and offset in zw.
	pub(crate) pixel_to_ray: [f32; 4],
	pub(crate) max_distance: f32,
	/// How many sun slots hold a shadowed sun.
	pub(crate) sun_count: u32,
	/// Nonzero when the contact-shadow trace runs this frame. Neither shader reads it.
	pub(crate) contact_shadows: u32,
	/// Nonzero when the sun samples its virtual shadow map instead of cascades.
	pub(crate) virtual_shadows: u32,
	/// Turn reversed device depth `d` into view depth as `numerator / (d + offset)`.
	pub(crate) depth_unproject_numerator: f32,
	pub(crate) depth_unproject_denominator_offset: f32,
	/// Offsets the trace's march noise and the resolve's filter dither; see [`blue_noise_slice`].
	pub(crate) noise_slice: u32,
	/// Nonzero when a sun slot after the first holds a shadowed sun. The bake removes every block that reads it from a
	/// project that shadows one sun.
	pub(crate) later_suns: u32,
	/// The slot of the sink's camera in the scene's views, which turns the resolve's view-space positions into world
	/// space.
	pub(crate) camera_view: u32,
	/// Nonzero when no active opaque material is translucent or subsurface, enabling `N·L <= 0` back-face early-out.
	pub(crate) backface_early_out: u32,
	/// Nonzero when any sun resolves through directional cascades (`!virtual_shadows || sun_count > 1`). Stripped by the
	/// bake for single-sun virtual shadow map projects so the resolve keeps zero register spills.
	pub(crate) cascade_shadows: u32,
	/// Rounds the struct up to the 16-byte size the shader's layout gives it.
	pub(crate) _padding: u32,
}

/// Returns the view-space unit direction, under the world-to-view matrix `view`, from a surface toward a directional
/// light whose light travels along `light_direction` in world space.
pub(crate) fn view_space_direction_to_light(view: math::Matrix, light_direction: math::UnitVector) -> Vec3f {
	let light_direction = light_direction.into_maths();
	let direction = view * Vec4f::new(-light_direction.x, -light_direction.y, -light_direction.z, 0.0);
	Vec3f::new(direction.x, direction.y, direction.z)
}

/// The `SunVisibilityPass` struct resolves the sun's shadow for every opaque pixel, so material evaluation reads one
/// value instead of filtering the shadow map and the contact shadows itself.
///
/// It runs after [`super::super::min_depth_pyramid::MinDepthPyramidPass`] and the shadow maps, and before opaque material
/// evaluation, which multiplies the sun's light by [`SUN_VISIBILITY_TARGET`]. Create its targets with
/// [`create_sun_visibility_targets`].
pub(in super::super) struct SunVisibilityPass {
	/// The contact-shadow trace, absent when contact shadows are left out.
	trace: Option<ContactShadowTrace>,
	/// Resolve sets when contact shadows are off: writes directly to `targets.visibility`.
	resolve_to_visibility_sets: [ghi::DescriptorSetHandle; 4],
	/// Resolve sets when contact shadows are on: writes shadow-map visibility to `targets.trace` so `contact-shadows` can
	/// skip umbra pixels before marching.
	resolve_to_trace_sets: [ghi::DescriptorSetHandle; 4],
	/// The cascades' set, which material evaluation also takes, to filter the sun's shadow at blended surfaces.
	pub(in super::super) directional_shadows_descriptor_set: ghi::DescriptorSetHandle,
	virtual_shadows: bool,
	resolve_pipelines: Pipelines<1>,
	parameters: ghi::BufferHandle<SunVisibilityShaderParameters>,
}

/// The `ContactShadowTrace` struct is what the contact-shadow trace draws with, which a project can leave out.
struct ContactShadowTrace {
	/// Reads `targets.trace` (shadow-map visibility) and `depth`, writes `targets.visibility`.
	descriptor_set: ghi::DescriptorSetHandle,
	pipelines: Pipelines<1>,
}

impl SunVisibilityPass {
	/// Returns the compiled sun visibility resolve pipeline, or `None` while it is still compiling.
	pub(in super::super) fn resolve_pipeline(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<ghi::PipelineHandle> {
		let [pipeline] = self.resolve_pipelines.resolve(pipelines)?;
		Some(pipeline)
	}

	/// Returns the contact shadow trace pipeline: `Some(None)` when contact shadows are off or were not built, and
	/// `None` while it is still compiling, which holds the frame back. A disabled pass neither records nor waits.
	pub(in super::super) fn contact_shadow_pipeline(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
		enabled: bool,
	) -> Option<Option<ghi::PipelineHandle>> {
		super::super::optional_pipelines(self.trace.as_ref().filter(|_| enabled), |trace| {
			trace.pipelines.resolve(pipelines)
		})
		.map(|pipeline| pipeline.map(|[pipeline]| pipeline))
	}

	/// Wires the depth images, the shadow maps, and the targets, and requests the trace and resolve pipelines.
	///
	/// `base_descriptor_set` is the sink's base visibility set, whose views the resolve reads the cascades from. The trace
	/// marches the opaque layer's `depth`, which the resolve also reads, and from which it rebuilds each receiver's
	/// surface. `shadow_maps` holds the sun's cascades and their depth pyramid. Without `contact_shadows`, the trace
	/// pipeline is not requested.
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		base_descriptor_set: ghi::DescriptorSetHandle,
		depth: ghi::BaseImageHandle,
		shadow_maps: &ShadowMaps,
		virtual_shadow_maps: &VirtualShadowMaps,
		targets: SunVisibilityTargets,
		contact_shadows: bool,
	) -> Self {
		let parameters = context.build_buffer(super::super::frame_buffer("Sun Visibility Parameters"));
		let point_sampler = context.build_sampler(super::super::point_sampler());
		// Point sampling keeps a shadow edge from bleeding one texel onto the lit surface beside it.
		let shadow_sampler = context.build_sampler(super::super::border_sampler());
		// A project without contact shadows leaves out the only shader that takes the trace's layer.
		let trace = contact_shadows.then(|| ContactShadowTrace {
			descriptor_set: layouts.create_set(
				context,
				set_layouts::CONTACT_SHADOWS,
				"Contact Shadow Trace Descriptor Set",
				|set| {
					[
						set.buffer("contact_shadow_parameters", parameters),
						set.image("contact_shadow_output", targets.visibility),
						set.sampled("contact_shadow_depth", depth, point_sampler),
						set.sampled("sun_visibility_input", targets.trace, point_sampler),
					]
				},
			),
			pipelines: Pipelines::request(pipeline_manager, CONTACT_SHADOW_PIPELINES),
		});
		let mut build_resolve_set = |output| {
			layouts.create_set(context, set_layouts::SUN_VISIBILITY, "Sun Visibility Descriptor Set", |set| {
				[
					set.sampled("visibility_depth", depth, point_sampler),
					set.image("sun_visibility_output", output),
					set.buffer("sun_visibility_parameters", parameters),
				]
			})
		};
		let resolve_to_visibility_set = build_resolve_set(targets.visibility);
		let resolve_to_trace_set = build_resolve_set(targets.trace);
		let directional_shadows_descriptor_set = layouts.create_set(
			context,
			set_layouts::DIRECTIONAL_SHADOWS,
			"Directional Shadows Descriptor Set",
			|set| {
				[
					set.sampled("directional_shadow_map", shadow_maps.directional, shadow_sampler),
					// The layer fixes the minimum pyramid's reducing sampler.
					set.texture(
						"directional_shadow_min_depth_pyramid",
						shadow_maps.directional_min_depth_pyramid,
					),
					// The maximum pyramid, with the point sampler, for the blocker search's gathers.
					set.sampled(
						"directional_shadow_max_depth_pyramid",
						shadow_maps.directional_max_depth_pyramid,
						point_sampler,
					),
					// Blended surfaces read the suns the resolve reads, from the same buffer.
					set.buffer("sun_parameters", parameters),
					// The maximum pyramid again; the layer fixes its reducing sampler for the coarse lit proof.
					set.texture(
						"directional_shadow_max_depth_pyramid_reduced",
						shadow_maps.directional_max_depth_pyramid,
					),
				]
			},
		);

		Self {
			trace,
			resolve_to_visibility_sets: [
				base_descriptor_set,
				resolve_to_visibility_set,
				virtual_shadow_maps.sampling_descriptor_set,
				directional_shadows_descriptor_set,
			],
			resolve_to_trace_sets: [
				base_descriptor_set,
				resolve_to_trace_set,
				virtual_shadow_maps.sampling_descriptor_set,
				directional_shadows_descriptor_set,
			],
			directional_shadows_descriptor_set,
			virtual_shadows: virtual_shadow_maps.enabled(),
			resolve_pipelines: Pipelines::request(pipeline_manager, ["sun-visibility"]),
			parameters,
		}
	}

	/// Uploads this frame's sun and camera constants, and returns the trace and resolve recording, or `None` without a
	/// shadowed sun, because material evaluation reads the result only for shadowed suns.
	///
	/// `camera_view` is the slot of `sink`'s camera in the scene's views. `suns` are the shadowed suns by sun slot. `trace` is the contact-shadow trace pipeline, or `None` to resolve the
	/// shadow map alone, and `settings` sets the contact rays' reach.
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		camera_view: usize,
		suns: &[SunShadow],
		settings: ContactShadowSettings,
		backface_early_out: bool,
		trace: Option<ghi::PipelineHandle>,
		resolve: ghi::PipelineHandle,
	) -> Option<SunVisibilityStages> {
		let extent = sink.extent();
		let screen = screen_view_data(sink, extent);
		let mut parameters = SunVisibilityShaderParameters {
			pixel_to_ray: [
				screen.pixel_to_ray_mul[0],
				screen.pixel_to_ray_mul[1],
				screen.pixel_to_ray_add[0],
				screen.pixel_to_ray_add[1],
			],
			max_distance: settings.max_distance,
			sun_count: suns.len() as u32,
			contact_shadows: u32::from(trace.is_some()),
			virtual_shadows: u32::from(self.virtual_shadows),
			depth_unproject_numerator: screen.depth_unproject_numerator,
			depth_unproject_denominator_offset: screen.depth_unproject_denominator_offset,
			noise_slice: blue_noise_slice(sink, frame.key().frame_index()),
			later_suns: u32::from(suns.len() > 1),
			camera_view: camera_view as u32,
			backface_early_out: u32::from(backface_early_out),
			cascade_shadows: u32::from(!self.virtual_shadows || suns.len() > 1),
			..Default::default()
		};
		for (entry, sun) in parameters.suns.iter_mut().zip(suns) {
			let [x, y, z] = <[f32; 3]>::from(view_space_direction_to_light(sink.view().view(), sun.direction));
			*entry = [x, y, z, sun.angular_radius_tangent];
		}
		// Blended surfaces read the sun count in every frame, so the upload comes before the frame without a shadowed sun
		// leaves.
		*frame.map(self.parameters) = parameters;
		if suns.is_empty() {
			return None;
		}
		Some(SunVisibilityStages {
			resolve: ComputeStage {
				label: "Sun Visibility Resolve",
				pipeline: resolve,
				descriptor_sets: if trace.is_some() {
					self.resolve_to_trace_sets
				} else {
					self.resolve_to_visibility_sets
				},
				// One thread resolves a 2x2 pixel quad (8x8 workgroup covers 16x16 pixels).
				extent: Extent::new(extent.width().div_ceil(2), extent.height().div_ceil(2), 1),
				workgroup: Extent::new(8, 8, 1),
			},
			trace: trace.zip(self.trace.as_ref()).map(|(pipeline, trace)| ComputeStage {
				label: "Contact Shadow Trace",
				pipeline,
				descriptor_sets: [trace.descriptor_set],
				extent,
				workgroup: Extent::new(8, 8, 1),
			}),
		})
	}
}

/// The `SunVisibilityStages` struct holds one frame's two sun visibility dispatches, so the visibility pass can record
/// the resolve with the other screen-space passes' first stages and the trace, which reads it, with their second
/// stages.
#[derive(Clone, Copy)]
pub(in super::super) struct SunVisibilityStages {
	/// The contact-shadow trace, absent when contact shadows are off; it reads the depth and the resolve's output.
	pub(in super::super) trace: Option<ComputeStage<1>>,
	/// The full-resolution resolve; it reads the depth, the shadow maps, and their pyramids.
	pub(in super::super) resolve: ComputeStage<4>,
}

#[cfg(test)]
mod tests {
	use math::{Degrees, Point, UnitVector};

	use super::*;
	use crate::rendering::View;

	#[test]
	fn a_sun_shining_straight_down_lies_above_every_surface_in_view_space() {
		let view = View::new_perspective(
			Degrees::new(60.0),
			1.0,
			0.1,
			100.0,
			Point::new(0.0, 1.0, -5.0),
			UnitVector::z_axis(),
		);
		let straight_down = math::Vector::new(0.0, -1.0, 0.0).normalized().expect("unit direction");

		let direction = view_space_direction_to_light(view.view(), straight_down);

		for (actual, expected) in <[f32; 3]>::from(direction).into_iter().zip([0.0, 1.0, 0.0]) {
			assert!((actual - expected).abs() < 0.0001, "{direction:?}");
		}
	}
}
