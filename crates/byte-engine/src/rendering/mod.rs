//! Rendering orchestration, scene pipelines, and composable post-processing.
//!
//! [`renderer::Renderer`] owns GHI resources and executes [`RenderPass`] values
//! for each [`Sink`]. Applications normally configure it through the setup
//! functions in [`crate::application::graphics`]. Implement
//! [`pipeline_manager::PipelineManager`] for scene rendering strategies and
//! [`RenderPass`] for sink-local post-processing.
//!
//! Use [`pipelines::simple`] for debugging or prototypes. The
//! [`pipelines::visibility`] pipeline is the primary material and lighting path.
//!
//! Follow [Light a scene](/docs/use/lighting)
//! to create and submit scene lights with lux, candela, lumens, or nits.

use ::utils::Extent;
use math::direction_from_orientation;

pub mod common_shader_generator;

mod environment;
mod fog;
mod lightmap;
pub mod lightmaps;
pub(crate) mod lookup_textures;

/// Retained wireframe geometry for renderer and gameplay diagnostics.
pub mod debug;
pub mod device;

pub mod lights;
pub mod loading;
pub mod particles;
pub mod render_image;
pub mod scene;
pub mod window;
pub mod xr_display;

/// Camera state used to derive scene views.
pub mod camera;
pub mod mesh;

pub mod renderable;

mod material_parameter;
mod pipeline_compilation;
pub mod pipeline_manager;
mod pose;
mod resource;
pub mod screen_query;
pub mod set_layout;

pub mod renderer;

pub mod debug_views;
pub mod render_pass;
pub mod render_passes;
pub mod resource_loading;
pub mod shown_transforms;

#[cfg(test)]
pub(crate) mod shader_vm_test;

pub mod pipelines;

/// Per-output render target state passed to render passes.
pub mod sink;
pub mod sun;
/// Projection and view matrix construction for cameras and lights.
pub mod view;

pub mod csm;

pub use camera::{Camera, CameraUpdate};
pub use debug::{DebugDepthMode, DebugMesh, DebugMeshRenderPass, DebugSceneManager, DebugShape};
pub use debug_views::{DebugViewCatalog, DebugViews, ShownDebugViews};
pub use device::GraphicsDevice;
pub use environment::Environment;
pub use fog::{ExponentialHeightFog, FogLayer};
pub use lightmap::Lightmap;
pub use lights::{
	ConeLight, ConeLightUpdate, DirectionalLight, DirectionalLightUpdate, IesProfile, Light, LightClasses, LightColor,
	LocalEmission, PhotometricError, PhotometricIntensity, PointLight, PointLightUpdate,
};
pub(crate) use material_parameter::MaterialParameterTarget;
pub use material_parameter::SetMaterialParameter;
pub use particles::ParticleEmitter;
pub use pipeline_compilation::{PipelineManagerClient, PipelineManagerServer, PipelineRef, PipelineState};
pub use pipeline_manager::PipelineManager;
pub use pipelines::{SimplePipelineManager, VisibilityPipelineManager};
pub use pose::UpdatePose;
pub use render_image::{RenderImage, RenderImageReady, SetRenderImageExtent};
pub use render_pass::{
	EnvironmentMaps, MainRenderTarget, PassHints, ReadFromResult, RenderFeature, RenderFeatureId, RenderPass,
	RenderPassBuilder, RenderPassReturn, RenderPassState, RenderToResult, SceneBackground, SceneBackgroundFrame, SinkScope,
};
pub use renderable::{mesh::RenderableMesh, terrain::RenderableTerrain};
pub use renderer::{RenderTargets, Renderer, TargetId, TargetSet};
pub use resource::{Query, Resource};
pub use scene::SceneId;
pub use screen_query::{ScreenSceneHit, ScreenSceneQuery};
pub use set_layout::{SetBinder, SetLayout};
pub use shown_transforms::ShownTransforms;
pub use sink::Sink;
pub use sun::Sun;
pub use view::View;
pub use window::{CloseWindow, Features, Pointer, SetWindowCamera, SetWindowFeatures, SetWindowPointer, Window};
pub use xr_display::{SetXrCamera, XrDisplay};

use crate::space::{Orientable, Positionable};

/// Scene rendering stays linear and HDR until the final tone-mapping pass.
///
/// Scene color carries no coverage: the scene background is drawn before transparent surfaces blend over it. HDR
/// effect intermediates share the format. Its 6 bit mantissa is too coarse for display-referred [0, 1] values, so
/// tone mappers write [`DISPLAY_COLOR_FORMAT`] instead.
pub(crate) const SCENE_COLOR_FORMAT: ghi::Formats = ghi::Formats::RGBu11u11u10;

/// Display-referred color written by tone mapping and grading.
pub(crate) const DISPLAY_COLOR_FORMAT: ghi::Formats = ghi::Formats::RGBA16F;

/// Warns when a condition first holds, and again only after a frame where it did not.
///
/// Keep one `reported` flag per condition and call this every frame, so a lasting problem logs once instead of
/// every frame.
pub(crate) fn warn_once(reported: &mut bool, exceeded: bool, message: impl FnOnce() -> String) {
	if exceeded && !*reported {
		log::warn!("{}", message());
	}
	*reported = exceeded;
}

/// The `PendingUpdates` type holds validated configuration updates, each with its event, that wait for the pass they
/// name to register; see [`apply_pending_updates`].
pub(crate) type PendingUpdates<T> = std::collections::VecDeque<(crate::configuration::ConfigurationEventId, T)>;

/// Reads the updates queued on `configuration` into `pending` through `parse`, which rejects the malformed ones, then
/// tries every pending update once with `apply` and returns whether any applied.
///
/// `apply` returns the value the event is set to, `None` while the pass it names has not registered yet, which keeps
/// the update pending, or the reason it was refused.
pub(crate) fn apply_pending_updates<T>(
	configuration: &crate::configuration::ConfigurationPort,
	pending: &mut PendingUpdates<T>,
	parse: impl Fn(&crate::configuration::ConfigurationUpdate) -> Result<T, String>,
	mut apply: impl FnMut(&T) -> Result<Option<crate::configuration::ConfigurationValue>, String>,
) -> bool {
	while let Some(update) = configuration.read() {
		match parse(&update) {
			Ok(parsed) => pending.push_back((update.id(), parsed)),
			Err(reason) => configuration.not_set(update.id(), reason),
		}
	}
	let mut applied = false;
	for _ in 0..pending.len() {
		let (event, update) = pending.pop_front().expect("Each pending update is tried once.");
		match apply(&update) {
			Ok(Some(value)) => {
				applied = true;
				configuration.set(event, value);
			}
			Ok(None) => pending.push_back((event, update)),
			Err(reason) => configuration.not_set(event, reason),
		}
	}
	applied
}

/// Builds the [`View`] the renderer draws one XR display view with: the camera's transform `po` places the tracking
/// space in the world, and `pose` places the view in the tracking space and bounds its frustum.
///
/// The camera's near and far planes apply; its field of view doesn't. See [Views](/docs/reference/xr#views).
pub fn make_xr_view_from_camera<T: Positionable + Orientable>(camera: &Camera, po: &T, pose: &ghi::xr::ViewPose) -> View {
	let rig = po.orientation();
	let [x, y, z] = pose.position;
	let position = po.position() + rig.rotate_vector(math::Vector::new(x, y, z));
	let orientation = math::Orientation::try_from_maths(pose.orientation).unwrap_or_default();
	View::new_asymmetric(
		[pose.tan_left, pose.tan_right, pose.tan_up, pose.tan_down],
		camera.near(),
		camera.far(),
		position,
		rig.compose(orientation),
	)
}

/// Builds the perspective [`View`] the renderer draws a camera with, placed and turned by `po`, for a render target
/// of `extent`.
///
/// Tools that work in screen space, such as an editor gizmo, build the same view from the camera, its transform, and
/// the window's size, then map points with [`View::project`] and [`View::ray`].
pub fn make_perspective_view_from_camera<T: Positionable + Orientable>(camera: &Camera, po: &T, extent: Extent) -> View {
	let fov_y = camera.vertical_fov();
	debug_assert!(
		extent.width() > 0 && extent.height() > 0,
		"Perspective extent is empty. The most likely cause is building a camera view before the render target is sized."
	);
	debug_assert!(
		fov_y.is_finite() && fov_y > math::Degrees::new(0.0) && fov_y < math::Degrees::new(180.0),
		"Camera field of view is invalid. The most likely cause is an unset, non-finite, or out-of-range perspective angle."
	);
	View::new_perspective(
		fov_y,
		extent.aspect_ratio(),
		camera.near(),
		camera.far(),
		po.position(),
		direction_from_orientation(po.orientation()),
	)
}
