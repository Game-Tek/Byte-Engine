//! Rendering orchestration, scene pipelines, and composable post-processing.
//!
//! [`renderer::Renderer`] owns GHI resources and executes [`RenderPass`] values
//! for each [`Sink`]. Applications normally configure it through the setup
//! functions in `crate::application::graphics`. Implement
//! [`pipelines::pipeline_manager::PipelineManager`] for scene rendering strategies and
//! [`RenderPass`] for sink-local post-processing.
//!
//! Use [`pipelines::simple`] for debugging or prototypes. The
//! [`pipelines::visibility`] pipeline is the primary material and lighting path.
//!
//! Follow [Light a scene](/docs/use/lighting)
//! to create and submit scene lights with lux, candela, lumens, or nits.

use ::utils::Extent;
use math::direction_from_orientation;

pub mod lighting;

/// Retained wireframe geometry for renderer and gameplay diagnostics.
pub mod debug;
pub mod decal;
pub mod device;
pub mod fields;
pub(crate) mod baking;
pub(crate) mod impostors;
pub(crate) mod proxies;

pub mod particles;
pub mod resources;
pub mod scene;

pub mod mesh;

// What passes build from published pipelines, rebuilt with them.

pub mod renderer;

pub mod render_pass;
pub mod render_passes;
pub mod shaders;

pub mod pipelines;
pub mod targets;

pub use debug::debug_views::{DebugViewCatalog, DebugViews, ShownDebugViews};
pub use debug::{
	DebugDepthMode, DebugMesh, DebugMeshRenderPass, DebugSceneManager, DebugShape, HelperOverlayState, HelperSettings,
	SelectionBounds,
};
pub use decal::{Decal, DecalUpdate};
pub use device::GraphicsDevice;
pub use fields::{Fields, SetVectorFieldTexels, VectorField};
pub use lighting::environment::Environment;
pub use lighting::fog::{ExponentialHeightFog, FogLayer};
pub use lighting::lightmap::Lightmap;
pub use lighting::lights::{
	ConeLight, ConeLightUpdate, DirectionalLight, DirectionalLightUpdate, Emissive, IesProfile, Light, LightClasses,
	LightColor, LocalEmission, PhotometricError, PhotometricIntensity, PointLight, PointLightUpdate,
};
pub use lighting::sun::Sun;
pub use particles::ParticleEmitter;
pub use pipelines::pipeline_compilation::{PipelineManagerClient, PipelineManagerServer, PipelineRef, PipelineState};
pub use pipelines::pipeline_manager::PipelineManager;
pub use pipelines::{SimplePipelineManager, VisibilityPipelineManager};
pub use render_pass::{
	EnvironmentMaps, MainRenderTarget, PassHints, ReadFromResult, RenderFeature, RenderFeatureId, RenderPass,
	RenderPassBuilder, RenderPassReturn, RenderPassState, RenderToResult, SceneBackground, SceneBackgroundFrame, SinkScope,
};
pub use renderer::Renderer;
pub use resources::resource::{Query, Resource};
pub use scene::SceneId;
pub use scene::pose::UpdatePose;
pub use scene::ready_query::{DrawReady, DrawReadyQuery};
pub use scene::renderable::{mesh::{MeshUpdate, RenderableMesh}, terrain::RenderableTerrain};
pub use scene::shown_transforms::ShownTransforms;
pub(crate) use shaders::material_parameter::MaterialParameterTarget;
pub use shaders::material_parameter::SetMaterialParameter;
pub use shaders::set_layout::{Layer, SetBinder, SetLayout, SetLayouts};
pub use targets::camera::{AutoExposure, Camera, CameraUpdate, DetailLevel};
pub use targets::render_image::{RenderImage, RenderImageReady, SetRenderImageExtent};
pub use targets::render_targets::{Placement, RenderTargets, TargetId, TargetSet};
pub use targets::screen_query::{ScreenSceneHit, ScreenSceneQuery};
pub use targets::sink::{MAX_COVERAGE_REGIONS, MotionBlurReach, ScreenCoverage, Sink};
pub use targets::view::View;
pub use targets::window::{CloseWindow, Features, Pointer, SetWindowCamera, SetWindowAccessibility, SetWindowFeatures, SetWindowPointer, Window};
pub use targets::xr_display::{SetXrCamera, XrDisplay};

use crate::simulation::space::{Orientable, Positionable};

/// The mask of the entities [`Renderer::mark_entities`] marks, at the output extent and without jitter, drawn whole even
/// where the scene hides them. Red is how much of the pixel they cover, antialiased, and green is how much of that the
/// scene shows. Blue is 1 in the 8×8 pixel blocks they touch, so a reader can skip the rest. Read it only while
/// entities are marked; otherwise it holds no image.
pub const MARKED_TARGET: &str = "Marked";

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

/// The `Configured` struct holds one system's runtime settings with the configuration port that changes them, so
/// render features and pipeline managers declare and drain every port the same way.
pub(crate) struct Configured<S: 'static> {
	port: crate::configuration::ConfigurationPort,
	table: &'static [crate::configuration::Setting<S>],
	settings: S,
}

impl<S: Copy> Configured<S> {
	/// Declares `settings`, as `table` names them, on `port`. Next, call [`Self::drain`] each frame.
	pub(crate) fn new(
		port: crate::configuration::ConfigurationPort,
		table: &'static [crate::configuration::Setting<S>],
		settings: S,
	) -> Self {
		port.declare(table.iter().map(|setting| setting.parameter(settings)));
		Self { port, table, settings }
	}

	/// Applies the updates the port received since the last drain and returns whether any setting was applied.
	pub(crate) fn drain(&mut self) -> bool {
		self.port.drain(&mut self.settings, self.table)
	}

	/// Applies the updates the port received since the last drain, then `constrain`, which keeps what the pipeline
	/// cannot run turned off whatever the runtime asked for. Returns whether any setting was applied.
	pub(crate) fn drain_constrained(&mut self, constrain: impl FnOnce(S) -> S) -> bool {
		let changed = self.drain();
		self.settings = constrain(self.settings);
		changed
	}

	/// The settings in effect since the last drain.
	pub(crate) fn settings(&self) -> S {
		self.settings
	}
}

impl<S> crate::configuration::Setting<S> {
	/// Defines a setting with an explicit [`Accepts`](crate::configuration::Accepts) rule.
	pub(crate) const fn new(
		name: &'static str,
		accepts: crate::configuration::Accepts,
		value: fn(S) -> crate::configuration::Read,
		apply: fn(S, crate::configuration::Read) -> Result<S, String>,
	) -> Self {
		Self {
			name,
			accepts,
			apply,
			value,
		}
	}

	/// Defines a boolean setting.
	pub(crate) const fn bool(
		name: &'static str,
		value: fn(S) -> crate::configuration::Read,
		apply: fn(S, crate::configuration::Read) -> Result<S, String>,
	) -> Self {
		Self::new(name, crate::configuration::Accepts::Bool, value, apply)
	}

	/// Defines a numeric setting with minimum bound `min`.
	pub(crate) const fn number(
		name: &'static str,
		min: f64,
		value: fn(S) -> crate::configuration::Read,
		apply: fn(S, crate::configuration::Read) -> Result<S, String>,
	) -> Self {
		Self::new(name, crate::configuration::Accepts::Number { min }, value, apply)
	}

	/// Defines a whole-number setting in `min..=max` with increment `step`.
	pub(crate) const fn whole(
		name: &'static str,
		min: u32,
		max: u32,
		step: u32,
		value: fn(S) -> crate::configuration::Read,
		apply: fn(S, crate::configuration::Read) -> Result<S, String>,
	) -> Self {
		Self::new(name, crate::configuration::Accepts::Whole { min, max, step }, value, apply)
	}

	/// Defines an enumerated choice setting from `words`.
	pub(crate) const fn choice(
		name: &'static str,
		words: &'static [&'static str],
		value: fn(S) -> crate::configuration::Read,
		apply: fn(S, crate::configuration::Read) -> Result<S, String>,
	) -> Self {
		Self::new(name, crate::configuration::Accepts::Choice { words }, value, apply)
	}
}

/// Builds a [`Setting`](crate::configuration::Setting) that reads and writes one plain field on the enclosing settings struct.
macro_rules! field_setting {
	($name:literal, bool, $field:ident) => {
		$crate::configuration::Setting::bool(
			$name,
			|s| $crate::configuration::Read::Bool(s.$field),
			|mut s, r| {
				s.$field = r.bool();
				Ok(s)
			},
		)
	};
	($name:literal, f32 >= $min:expr, $field:ident) => {
		$crate::configuration::Setting::number(
			$name,
			$min,
			|s| $crate::configuration::Read::Number(f64::from(s.$field)),
			|mut s, r| {
				s.$field = r.number() as f32;
				Ok(s)
			},
		)
	};
	($name:literal, u32 $min:expr, $max:expr, $step:expr, $field:ident) => {
		$crate::configuration::Setting::whole(
			$name,
			$min,
			$max,
			$step,
			|s| $crate::configuration::Read::Whole(s.$field),
			|mut s, r| {
				s.$field = r.whole();
				Ok(s)
			},
		)
	};
}

pub(crate) use field_setting;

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
pub fn make_xr_view_from_camera<T: Positionable + Orientable>(
	camera: &Camera,
	po: &T,
	pose: &ghi::platform::xr::ViewPose,
) -> View {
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
