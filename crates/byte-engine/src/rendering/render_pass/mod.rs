//! Composable sink-local post-scene stages ([`RenderFeature`] + [`RenderPass`]).
//! Build resources via [`RenderPassBuilder`] and replace color via [`RenderPassBuilder::create_main_render_target`] so graph position stays hidden.

// Copies one image into another, so the `main` chain flows past a pass that records nothing this frame.
pub(crate) mod bypass;
pub mod pixel_steps;
pub mod schedule;
pub mod simple_compute;
pub mod simple_tile;

pub use schedule::{ComputePassFunction, FrameSchedule, WorkToken};

use ghi::context::{Context as _, ContextCreate as _};
use smallvec::SmallVec;

use crate::rendering::{
	Sink,
	debug::debug_views::{DebugViewSettings, DebugViews, MAX_VIEWS_PER_PASS},
	render_pass::bypass::ImageBypassPass,
	targets::render_targets::{Placement, RenderTargets, TargetScale},
};

pub trait RenderPassFunction = Fn(&mut ghi::implementation::CommandBufferRecording);

/// One-shot GPU commands queued during pass or scene-pipeline setup and guaranteed to record at the start of the
/// next frame's command buffer before any scene pipeline or render pass runs.
#[derive(Default)]
pub struct PendingCommands {
	commands: Vec<Box<dyn FnOnce(&mut ghi::implementation::CommandBufferRecording)>>,
}

impl PendingCommands {
	/// Queues `command` to record on the next frame's command buffer before any scene or render pass.
	pub fn record(&mut self, command: impl FnOnce(&mut ghi::implementation::CommandBufferRecording) + 'static) {
		self.commands.push(Box::new(command));
	}

	/// Reports whether any setup commands are queued.
	pub(crate) fn is_empty(&self) -> bool {
		self.commands.is_empty()
	}

	/// Drains and records all queued commands onto `recording` in submission order.
	pub(crate) fn drain_into(&mut self, recording: &mut ghi::implementation::CommandBufferRecording) {
		for command in self.commands.drain(..) {
			command(recording);
		}
	}

	/// Submits and waits on all queued commands immediately; for offline tools without a frame loop.
	pub(crate) fn flush(&mut self, context: &mut ghi::implementation::Context, queue: ghi::QueueHandle) {
		if !self.commands.is_empty() {
			context.record(queue, Some("Pending Commands"), |recording| self.drain_into(recording));
		}
	}
}

/// Returns the name and format a render target registers under, which its image builder carries.
fn target_identity<'a>(builder: &ghi::resources::image::Builder<'a>) -> (&'a str, ghi::Formats, ghi::Uses) {
	let name = builder.get_name().expect(
		"Render target name is missing. The most likely cause is that the image builder was not given a name before creating the target.",
	);
	(name, builder.get_format(), builder.get_uses())
}

/// A frame-allocated command that records one render pass.
pub type RenderPassReturn<'a> = &'a (dyn RenderPassFunction + Send + Sync + 'a);

/// The part of a pass's frame preparation that needs no frame, which [`RenderPass::build`] returns. The renderer
/// calls it once, with an allocator for what the work allocates, on a thread other than the one that prepares frames.
pub type RenderPassBuild<'a> = &'a mut (dyn FnMut(&bumpalo::Bump) + Send + 'a);

/// Allocates a prepared render command in the application frame allocator.
pub fn allocate_render_command<'a>(
	frame_allocator: &'a bumpalo::Bump,
	command: impl RenderPassFunction + Send + Sync + 'a,
) -> RenderPassReturn<'a> {
	frame_allocator.alloc(command)
}

/// Cross-sink shared state for a registered [`RenderPass`] or [`pixel_steps::PixelStep`].
/// Owned by the renderer, built per sink via [`Self::create_pass`], and lent on every pass call.
pub trait RenderFeature: Sized + 'static {
	/// The pass every sink the registration reaches gets, a [`RenderPass`] or a [`pixel_steps::PixelStep`].
	type Pass;

	/// Returns the stable name that `render.pass.<name>` enables or bypasses and the inspector reports under.
	fn name(&self) -> &'static str;

	/// Builds the pass of the sink whose graph `builder` builds, when the sink joins the render graph.
	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> Self::Pass;

	/// Whether passes draw over `main` via [`RenderPassBuilder::draw_over_main`] instead of replacing it, letting trailing overlays draw directly onto the final target.
	fn draws_over(&self) -> bool {
		false
	}

	/// Updates shared state once per frame before any sink prepares so all sinks see identical settings.
	fn update(&mut self) {}

	/// Updates shared state with the frame's resolved entity transforms once per frame before any sink prepares.
	///
	/// Report a move that changes what the passes draw from [`Self::take_scene_dirty`], or a scene at rest keeps showing
	/// its last image.
	fn update_with_transforms(&mut self, _transforms: &crate::rendering::ShownTransforms) {
		self.update();
	}

	/// Whether shared state changed since the last presented frame; adopt pending inputs here before [`RenderPass::needs_frame`].
	fn needs_frame(&mut self) -> bool {
		false
	}

	/// Reports whether shared state changed in a way that invalidates cached scene frames since the last check,
	/// clearing any pending dirty state.
	fn take_scene_dirty(&mut self) -> SceneDirty {
		SceneDirty::None
	}
}

/// Per-sink post-scene stage owning its targets and history, built via [`RenderPassBuilder`] in [`RenderFeature::create_pass`] and recording in [`Self::prepare`].
pub trait RenderPass<F> {
	/// Prepares frame commands while enabled; return `None` when idle so the renderer forwards `main` automatically.
	fn prepare<'a>(
		&mut self,
		feature: &mut F,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>>;

	/// Returns the part of this frame's preparation that needs no frame, for the renderer to run on another thread
	/// while the scene prepares, or `None` when the pass has none. Allocate the work in `frame_allocator`.
	///
	/// The renderer calls it only while the pass is enabled, and calls [`Self::prepare`] after the work ran, in the
	/// same frame and with a sink of the same extent. `prepare` must leave the frame as it would without the work,
	/// because the renderer may also skip it. `feature` is shared, since the work of every sink's pass borrows it at once.
	fn build<'a>(
		&'a mut self,
		_feature: &'a F,
		_sink: &Sink,
		_frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassBuild<'a>> {
		None
	}

	/// Maintenance work while bypassed (e.g. draining messages); `main` is forwarded automatically on `None` like [`Self::prepare`].
	fn bypass<'a>(
		&mut self,
		_feature: &mut F,
		_frame: &mut ghi::implementation::Frame,
		_sink: &Sink,
		_frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		None
	}

	/// Whether this pass has unpresented changes or animations for on-demand rendering.
	fn needs_frame(&mut self, _feature: &mut F) -> bool {
		false
	}

	/// Reports whether this pass's output changed for its sink, invalidating cached scene frames.
	fn scene_dirty(&mut self, _feature: &mut F) -> SceneDirty {
		SceneDirty::None
	}

	/// Per-frame [`PassHints`] requested by this pass.
	fn hints(&self, _feature: &F) -> PassHints {
		PassHints::default()
	}
}

/// Per-frame hints from an enabled pass, read before scene prep and re-checked for [`Self::writes_main_stand_in`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassHints {
	/// Enables per-frame sub-pixel jitter via [`Sink::with_jitter`] while [`Sink::view`] stays unjittered (for temporal passes).
	pub jitters_view: bool,
	/// Scene render-scale fraction (`< 1` only for the upscaler using [`RenderPassBuilder::create_output_main_render_target`]); separates [`Sink::render_extent`] from [`Sink::output_extent`].
	pub render_scale: f32,
	/// Redirects this pass's `main` replacement to its [`RenderPassBuilder::create_main_stand_in`] image this frame.
	pub writes_main_stand_in: bool,
	/// Lens blur diameter bounds in output pixels for [`Sink::with_lens_blur`] so VRS never coarsens past the blur.
	pub lens_blur: Option<[f32; 2]>,
	/// Motion-blur smear reach for [`Sink::with_motion_blur`](crate::rendering::Sink::with_motion_blur).
	pub motion_blur: Option<crate::rendering::MotionBlurReach>,
	/// Opaque or backdrop-blurred overlay regions for [`Sink::with_coverage`](crate::rendering::Sink::with_coverage).
	pub coverage: crate::rendering::ScreenCoverage,
	/// Metered exposure overriding [`Sink::exposure_scale`](crate::rendering::Sink::exposure_scale) when [`Sink::auto_exposure`](crate::rendering::Sink::auto_exposure) is on (last pass wins).
	pub metered_exposure: Option<f32>,
}

impl Default for PassHints {
	fn default() -> Self {
		Self {
			jitters_view: false,
			render_scale: 1.0,
			writes_main_stand_in: false,
			lens_blur: None,
			motion_blur: None,
			coverage: crate::rendering::ScreenCoverage::default(),
			metered_exposure: None,
		}
	}
}

/// The `SceneDirty` enum classifies how scene or pre-overlay pass state changed for automatic static scene caching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum SceneDirty {
	/// Nothing changed; a converged cached frame can be restored directly.
	#[default]
	None,
	/// A read-only query or non-temporal pre-overlay pass (such as the gizmo, debug wireframes, or a pre-overlay HUD)
	/// changed while the underlying 3D scene stayed still. Re-render this frame and refresh the cache immediately if
	/// the scene had already settled.
	Shallow,
	/// Scene geometry, transforms, camera, lighting, time, resources, or temporal/shader settings changed. Reset
	/// convergence and render full frames until settled again.
	Full,
}

/// Selects [`RenderPass::prepare`] or [`RenderPass::bypass`] for a registration's passes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RenderPassState {
	#[default]
	Enabled,
	Bypassed,
}

impl RenderPassState {
	/// Returns the startup-parameter value representing this render-pass state.
	pub(crate) fn as_parameter_value(self) -> &'static str {
		match self {
			Self::Enabled => "enabled",
			Self::Bypassed => "bypassed",
		}
	}
}

/// Which sinks receive a registration's passes so window-only overlays stay out of offscreen render images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SinkScope {
	/// Every window with a camera and every render image.
	All,
	/// Every window with a camera, and no render image.
	Windows,
	/// One camera-less window created with this handle (e.g. a dedicated tool window).
	Window(crate::core::handle::Handle),
}

/// Typed handle to a registered feature `F` for `crate::rendering::Renderer::render_feature_mut`.
pub struct RenderFeatureId<F> {
	pub(crate) index: usize,
	feature: std::marker::PhantomData<fn() -> F>,
}

impl<F> RenderFeatureId<F> {
	/// Names the registration at `index` of the renderer's registrations.
	pub(crate) fn new(index: usize) -> Self {
		Self {
			index,
			feature: std::marker::PhantomData,
		}
	}
}

impl<F> Clone for RenderFeatureId<F> {
	fn clone(&self) -> Self {
		*self
	}
}

impl<F> Copy for RenderFeatureId<F> {}

impl<F> std::fmt::Debug for RenderFeatureId<F> {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter.debug_tuple("RenderFeatureId").field(&self.index).finish()
	}
}

/// Type-erased registration interface so the renderer stores heterogeneous features in one list.
pub(crate) trait InstalledFeature {
	/// Drops what the registration built for `sink`, which no frame renders again.
	fn remove_sink(&mut self, sink: usize);
	/// Brings the feature up to date for the frame; see [`RenderFeature::update_with_transforms`].
	fn update(&mut self, transforms: &crate::rendering::ShownTransforms);
	/// Asks the feature and then every pass whether they need a frame, so each adopts its inputs.
	fn needs_frame(&mut self) -> bool;
	/// Reports and clears shared feature dirty state for static scene caching.
	fn take_scene_dirty(&mut self) -> SceneDirty;
	/// Returns the feature for `crate::rendering::Renderer::render_feature_mut` to downcast.
	fn feature_mut(&mut self) -> &mut dyn std::any::Any;
}

/// The `InstalledPasses` trait lets the renderer reach each sink's [`RenderPass`] of a registration by the sink's index.
pub(crate) trait InstalledPasses: InstalledFeature {
	/// Builds the pass of `sink` through `builder`.
	fn create_pass(&mut self, sink: usize, builder: &mut RenderPassBuilder);
	/// Reports whether the registration's passes are overlays; see [`RenderFeature::draws_over`].
	fn draws_over(&self) -> bool;
	/// Reports whether the pass of `sink` changed in a way that invalidates cached scene frames.
	fn pass_scene_dirty(&mut self, sink: usize) -> SceneDirty;
	/// Prepares the pass of `sink` on the path `state` selects.
	fn prepare<'a>(
		&mut self,
		state: RenderPassState,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>>;
	/// Returns what the pass of `sink` asks of the sink's frame; see [`RenderPass::hints`].
	fn hints(&self, sink: usize) -> PassHints;
	/// Adds the frame-free work of every pass whose sink `sink_of` returns to `builds`; see [`RenderPass::build`].
	fn build<'a>(
		&'a mut self,
		sink_of: &dyn Fn(usize) -> Option<Sink>,
		frame_allocator: &'a bumpalo::Bump,
		builds: &mut SmallVec<[RenderPassBuild<'a>; 8]>,
	);
}

/// Prepares `pass` on the path `state` selects: [`RenderPass::prepare`] or [`RenderPass::bypass`].
fn prepare_in<'a, F, P: RenderPass<F>>(
	pass: &mut P,
	state: RenderPassState,
	feature: &mut F,
	frame: &mut ghi::implementation::Frame,
	sink: &Sink,
	frame_allocator: &'a bumpalo::Bump,
) -> Option<RenderPassReturn<'a>> {
	match state {
		RenderPassState::Enabled => pass.prepare(feature, frame, sink, frame_allocator),
		RenderPassState::Bypassed => pass.bypass(feature, frame, sink, frame_allocator),
	}
}

/// The `Installed` struct is one registration as the renderer keeps it: the feature and each sink's pass, by sink.
pub(crate) struct Installed<F: RenderFeature> {
	feature: F,
	passes: SmallVec<[(usize, F::Pass); 4]>,
}

impl<F: RenderFeature> Installed<F> {
	/// Wraps `feature`, which has built no pass yet.
	pub(crate) fn new(feature: F) -> Self {
		Self {
			feature,
			passes: SmallVec::new(),
		}
	}

	/// Lets the feature adopt what changed since the last tick, before any of its passes prepare.
	pub(super) fn update_feature(&mut self, transforms: &crate::rendering::ShownTransforms) {
		self.feature.update_with_transforms(transforms);
	}

	/// Whether the feature itself needs a frame, whatever its passes answer.
	pub(super) fn feature_needs_frame(&mut self) -> bool {
		self.feature.needs_frame()
	}

	/// Reports and clears shared feature dirty state for static scene caching.
	pub(super) fn take_feature_scene_dirty(&mut self) -> SceneDirty {
		self.feature.take_scene_dirty()
	}

	/// Returns the feature for the application to change, as the renderer hands it out by type.
	pub(super) fn feature_any(&mut self) -> &mut dyn std::any::Any {
		&mut self.feature
	}

	/// Builds the pass of `sink` through `builder`.
	pub(crate) fn create(&mut self, sink: usize, builder: &mut RenderPassBuilder) {
		let pass = self.feature.create_pass(builder);
		self.passes.push((sink, pass));
	}

	/// Drops the pass of `sink`.
	pub(crate) fn remove(&mut self, sink: usize) {
		self.passes.retain(|(of, _)| *of != sink);
	}

	/// Returns the pass of `sink`, or `None` when the registration does not reach the sink or the sink was removed.
	pub(crate) fn pass(&self, sink: usize) -> Option<&F::Pass> {
		self.passes.iter().find_map(|(of, pass)| (*of == sink).then_some(pass))
	}

	/// Returns the feature and the pass of `sink` together, so the pass can borrow the feature.
	pub(super) fn pass_mut(&mut self, sink: usize) -> Option<(&mut F, &mut F::Pass)> {
		let pass = self.passes.iter_mut().find_map(|(of, pass)| (*of == sink).then_some(pass))?;
		Some((&mut self.feature, pass))
	}
}

impl<F: RenderFeature> InstalledFeature for Installed<F>
where
	F::Pass: RenderPass<F>,
{
	fn remove_sink(&mut self, sink: usize) {
		self.remove(sink);
	}

	fn update(&mut self, transforms: &crate::rendering::ShownTransforms) {
		self.update_feature(transforms);
	}

	fn needs_frame(&mut self) -> bool {
		// Every pass answers, even after one already did, so each adopts its inputs this tick.
		let feature_needs = self.feature_needs_frame();
		self.passes
			.iter_mut()
			.fold(feature_needs, |needs, (_, pass)| pass.needs_frame(&mut self.feature) | needs)
	}

	fn take_scene_dirty(&mut self) -> SceneDirty {
		self.take_feature_scene_dirty()
	}

	fn feature_mut(&mut self) -> &mut dyn std::any::Any {
		self.feature_any()
	}
}

impl<F: RenderFeature> InstalledPasses for Installed<F>
where
	F::Pass: RenderPass<F>,
{
	fn create_pass(&mut self, sink: usize, builder: &mut RenderPassBuilder) {
		self.create(sink, builder);
	}

	fn draws_over(&self) -> bool {
		self.feature.draws_over()
	}

	fn pass_scene_dirty(&mut self, sink: usize) -> SceneDirty {
		self.pass_mut(sink)
			.map_or(SceneDirty::None, |(feature, pass)| pass.scene_dirty(feature))
	}

	fn prepare<'a>(
		&mut self,
		state: RenderPassState,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let (feature, pass) = self.pass_mut(sink.index())?;
		prepare_in(pass, state, feature, frame, sink, frame_allocator)
	}

	fn hints(&self, sink: usize) -> PassHints {
		self.pass(sink)
			.map_or_else(PassHints::default, |pass| pass.hints(&self.feature))
	}

	fn build<'a>(
		&'a mut self,
		sink_of: &dyn Fn(usize) -> Option<Sink>,
		frame_allocator: &'a bumpalo::Bump,
		builds: &mut SmallVec<[RenderPassBuild<'a>; 8]>,
	) {
		let feature = &self.feature;
		for (sink, pass) in &mut self.passes {
			if let Some(sink) = sink_of(*sink) {
				builds.extend(pass.build(feature, &sink, frame_allocator));
			}
		}
	}
}

/// Scene background [`RenderFeature`] recorded between opaque and transparent draws, optionally generating scene IBL.
/// Built per scene pipeline via [`RenderPassBuilder::create_scene_background`] (using [`RenderPassBuilder::scene_background_targets`]) and once per scene via [`Self::create_environment`].
pub trait SceneBackground: RenderFeature<Pass: RenderPass<Self>> {
	/// The pass that fills one scene's [`EnvironmentMaps`]; [`NoEnvironment`] for a background that lights nothing.
	type Environment: RenderPass<Self>;

	/// Builds a scene's dynamic [`EnvironmentMaps`] pass (irradiance/π + 8-level specular, scaled by [`Self::environment_intensity`]), or `None`.
	fn create_environment(&mut self, _builder: &mut RenderPassBuilder) -> Option<(Self::Environment, EnvironmentMaps)> {
		None
	}

	/// Scale factor applied when reading [`Self::create_environment`] maps so daylight radiances fit in half-float.
	fn environment_intensity(&self, _environment: &Self::Environment) -> f32 {
		1.0
	}
}

/// Uninhabited [`SceneBackground::Environment`] for backgrounds that generate no IBL.
pub enum NoEnvironment {}

impl<F> RenderPass<F> for NoEnvironment {
	fn prepare<'a>(
		&mut self,
		_feature: &mut F,
		_frame: &mut ghi::implementation::Frame,
		_sink: &Sink,
		_frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		match *self {}
	}
}

/// Scene pipeline color/depth targets lent directly to a scene background (owned by the scene node, not [`RenderPassBuilder::read_from`]/[`RenderPassBuilder::render_to`]).
#[derive(Clone, Copy)]
pub struct SceneBackgroundTargets {
	/// The scene color, an `RGBu11u11u10` render target drawn over wherever `depth` is at infinity.
	pub color: ghi::BaseImageHandle,
	/// The scene's `Depth32` reverse-Z depth, where `0` means no surface.
	pub depth: ghi::BaseImageHandle,
}

/// Generated IBL cubemaps bound when no [`crate::rendering::Environment`] is selected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvironmentMaps {
	/// The cube of irradiance over π.
	pub irradiance: ghi::BaseImageHandle,
	/// The cube of radiance prefiltered for roughness `level / 7` over eight levels.
	pub specular: ghi::BaseImageHandle,
	/// The physical scale factor readers multiply into samples from both cubes.
	pub intensity: f32,
}

/// Per-frame handle lending a scene pipeline its background and environment passes.
/// Prepare only after bail-out checks so one-time LUT work is never dropped; record environment before readers and background between opaque and transparent.
pub struct SceneBackgroundFrame<'f> {
	background: Option<&'f mut dyn InstalledBackground>,
	state: RenderPassState,
	/// The scene pipeline the backgrounds belong to.
	manager: usize,
	scene: crate::rendering::SceneId,
}

impl<'f> SceneBackgroundFrame<'f> {
	/// Lends `background`, in `state`, to the scene pipeline `manager` of `scene`.
	pub(crate) fn new(
		background: Option<&'f mut dyn InstalledBackground>,
		state: RenderPassState,
		manager: usize,
		scene: crate::rendering::SceneId,
	) -> Self {
		Self {
			background,
			state,
			manager,
			scene,
		}
	}

	/// Returns a frame with no scene background, for a scene pipeline driven without a renderer, such as in tests.
	pub fn none() -> Self {
		Self::new(None, RenderPassState::Enabled, 0, crate::rendering::SceneId::WORLD)
	}

	/// Prepares `sink`'s background command, or `None` if unused or idle.
	pub fn prepare_background<'a>(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		self.background
			.as_mut()?
			.prepare_background(self.state, self.manager, frame, sink, frame_allocator)
	}

	/// Prepares the scene's environment update using its first `sink`, or `None` if current or unused.
	pub fn prepare_environment<'a>(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		self.background
			.as_mut()?
			.prepare_environment(self.state, self.scene, frame, sink, frame_allocator)
	}

	/// Returns generated environment maps once a frame has filled them (prevents reading uninitialized memory).
	pub fn environment_maps(&self) -> Option<EnvironmentMaps> {
		self.background.as_ref()?.environment_maps(self.scene)
	}
}

/// Type-erased [`SceneBackground`] with its per-sink passes and per-scene environments.
pub(crate) trait InstalledBackground: InstalledFeature {
	/// Builds the background of `sink` for the scene pipeline `manager` with that pipeline's `builder`.
	fn create_pass(&mut self, manager: usize, sink: usize, builder: &mut RenderPassBuilder);
	/// Builds the environment of `scene`, unless it has one.
	fn create_environment(&mut self, scene: crate::rendering::SceneId, builder: &mut RenderPassBuilder);
	/// Prepares the background of `sink` for the scene pipeline `manager` on the path `state` selects.
	fn prepare_background<'a>(
		&mut self,
		state: RenderPassState,
		manager: usize,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>>;
	/// Prepares the environment of `scene` with its first sink `sink` on the path `state` selects.
	fn prepare_environment<'a>(
		&mut self,
		state: RenderPassState,
		scene: crate::rendering::SceneId,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>>;
	/// Returns the maps of the environment of `scene` once a frame recorded their first fill.
	fn environment_maps(&self, scene: crate::rendering::SceneId) -> Option<EnvironmentMaps>;
}

/// One scene's generated environment pass, cubemaps, and first-fill flag.
struct SceneEnvironment<P> {
	scene: crate::rendering::SceneId,
	pass: P,
	maps: EnvironmentMaps,
	/// Guards against binding the cubemaps before their first fill.
	filled: bool,
}

/// Concrete [`InstalledBackground`] storing the feature, per-sink passes, and per-scene environments.
pub(crate) struct InstalledSceneBackground<B: SceneBackground> {
	feature: B,
	passes: SmallVec<[(usize, usize, B::Pass); 4]>,
	environments: SmallVec<[SceneEnvironment<B::Environment>; 2]>,
}

impl<B: SceneBackground> InstalledSceneBackground<B> {
	/// Wraps `feature`, which has built nothing yet.
	pub(crate) fn new(feature: B) -> Self {
		Self {
			feature,
			passes: SmallVec::new(),
			environments: SmallVec::new(),
		}
	}
}

impl<B: SceneBackground> InstalledFeature for InstalledSceneBackground<B> {
	fn remove_sink(&mut self, sink: usize) {
		self.passes.retain(|(_, of, _)| *of != sink);
	}

	fn update(&mut self, transforms: &crate::rendering::ShownTransforms) {
		self.feature.update_with_transforms(transforms);
	}

	fn needs_frame(&mut self) -> bool {
		// Every pass answers, even after one already did, so each adopts its inputs this tick.
		let mut needs = self.feature.needs_frame();
		for (_, _, pass) in &mut self.passes {
			needs |= pass.needs_frame(&mut self.feature);
		}
		for environment in &mut self.environments {
			needs |= environment.pass.needs_frame(&mut self.feature);
		}
		needs
	}

	fn take_scene_dirty(&mut self) -> SceneDirty {
		let mut dirty = self.feature.take_scene_dirty();
		for (_, _, pass) in &mut self.passes {
			dirty = dirty.max(pass.scene_dirty(&mut self.feature));
		}
		for environment in &mut self.environments {
			dirty = dirty.max(environment.pass.scene_dirty(&mut self.feature));
		}
		dirty
	}

	fn feature_mut(&mut self) -> &mut dyn std::any::Any {
		&mut self.feature
	}
}

impl<B: SceneBackground> InstalledBackground for InstalledSceneBackground<B> {
	fn create_pass(&mut self, manager: usize, sink: usize, builder: &mut RenderPassBuilder) {
		let pass = self.feature.create_pass(builder);
		self.passes.push((manager, sink, pass));
	}

	fn create_environment(&mut self, scene: crate::rendering::SceneId, builder: &mut RenderPassBuilder) {
		if self.environments.iter().any(|environment| environment.scene == scene) {
			return;
		}
		if let Some((pass, maps)) = self.feature.create_environment(builder) {
			self.environments.push(SceneEnvironment {
				scene,
				pass,
				maps,
				filled: false,
			});
		}
	}

	fn prepare_background<'a>(
		&mut self,
		state: RenderPassState,
		manager: usize,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let pass = self
			.passes
			.iter_mut()
			.find_map(|(of_manager, of_sink, pass)| (*of_manager == manager && *of_sink == sink.index()).then_some(pass))?;
		prepare_in(pass, state, &mut self.feature, frame, sink, frame_allocator)
	}

	fn prepare_environment<'a>(
		&mut self,
		state: RenderPassState,
		scene: crate::rendering::SceneId,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let environment = self.environments.iter_mut().find(|environment| environment.scene == scene)?;
		let command = prepare_in(&mut environment.pass, state, &mut self.feature, frame, sink, frame_allocator);
		environment.filled |= command.is_some();
		command
	}

	fn environment_maps(&self, scene: crate::rendering::SceneId) -> Option<EnvironmentMaps> {
		// Readers bind the maps once a frame filled them, so nothing reads them before they hold light.
		self.environments
			.iter()
			.find(|environment| environment.scene == scene && environment.filled)
			.map(|environment| EnvironmentMaps {
				intensity: self.feature.environment_intensity(&environment.pass),
				..environment.maps
			})
	}
}

/// Node position relative to the sink's terminal pass, determining how `main` is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MainPlace {
	/// Before the terminal pass: a replacement for `main` is a new image.
	Before,
	/// The terminal pass: its replacement for `main` is the sink's final target.
	Terminal,
	/// After the terminal pass: `main` is the sink's final target, which the node draws over.
	Over,
}

/// Declares a [`RenderPass`]'s targets and dependencies via [`Self::create_render_target`], [`Self::render_to`], [`Self::read_from`], and [`Self::create_main_render_target`].
pub struct RenderPassBuilder<'a> {
	context: &'a mut ghi::implementation::Context,
	/// One-shot setup commands guaranteed to record before the next frame's passes run.
	pending_commands: &'a mut PendingCommands,
	sink_id: usize,
	/// Where the sink's graph ends: the window's swapchain or the render image, which the terminal pass writes.
	final_target: MainRenderTarget,
	/// The step of the sink's frame this builder's pass records as.
	node: crate::rendering::targets::render_targets::RenderNode,
	place: MainPlace,
	final_output_written: bool,
	/// Every render-target image this pass reads or writes, by index, so the renderer knows when each one is used.
	accesses: Vec<(usize, ghi::AccessPolicies)>,
	external_writable_targets: Vec<(String, ghi::ImageOrSwapchain)>,
	images: &'a mut RenderTargets,
	pipeline_manager: crate::rendering::PipelineManagerClient,
	/// The targets a scene pipeline asked the scene background to fill; see [`Self::create_scene_background`].
	scene_background: Option<SceneBackgroundTargets>,
	/// Fallback copy forwarding `main` when the pass is idle and aliasing is unavailable.
	main_copy: Option<ImageBypassPass>,
	/// Every stage counter this node created, with the name the renderer reports it under.
	gpu_counters: Vec<(String, ghi::CounterHandle)>,
	/// Whether the build has debug views and how large each sink's pool is.
	debug_view_settings: DebugViewSettings,
	/// The views this node declared, for the renderer to register.
	debug_views: Option<&'static [&'static str]>,
}

impl<'a> RenderPassBuilder<'a> {
	/// Creates a builder for `node`; `place` determines whether `main` resolves to `final_target`.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn new(
		context: &'a mut ghi::implementation::Context,
		pending_commands: &'a mut PendingCommands,
		images: &'a mut RenderTargets,
		sink_id: usize,
		final_target: MainRenderTarget,
		pipeline_manager: crate::rendering::PipelineManagerClient,
		node: crate::rendering::targets::render_targets::RenderNode,
		place: MainPlace,
		debug_view_settings: DebugViewSettings,
	) -> Self {
		RenderPassBuilder {
			context,
			pending_commands,
			sink_id,
			final_target,
			node,
			place,
			final_output_written: false,
			accesses: Vec::new(),
			external_writable_targets: Vec::new(),
			images,
			pipeline_manager,
			scene_background: None,
			main_copy: None,
			gpu_counters: Vec::new(),
			debug_view_settings,
			debug_views: None,
		}
	}

	/// Declares up to [`MAX_VIEWS_PER_PASS`] debug views (`render.debug.view.<pass>.<view>`) and returns their target pool.
	/// Panics on duplicate calls, > [`MAX_VIEWS_PER_PASS`] views, or empty/dotted names; returns disabled views if stripped.
	pub fn debug_views(&mut self, views: &'static [&'static str]) -> DebugViews {
		assert!(
			self.debug_views.is_none(),
			"Debug views were declared twice. The most likely cause is that a pass called `RenderPassBuilder::debug_views` more than once."
		);
		assert!(
			views.len() <= MAX_VIEWS_PER_PASS,
			"Too many debug views ({}). The most likely cause is a pass that declares more than {MAX_VIEWS_PER_PASS} views, which is all a `u32` packs.",
			views.len()
		);
		assert!(
			views.iter().all(|view| !view.is_empty() && !view.contains('.')),
			"Debug view name is invalid ({views:?}). The most likely cause is an empty name or one with a dot, which separates the pass name in `render.debug.view.<pass>.<view>`."
		);
		self.debug_views = Some(views);
		if !self.debug_view_settings.enabled {
			return DebugViews::disabled();
		}
		DebugViews::new(&self.debug_view_pool(ghi::AccessPolicies::WRITE))
	}

	/// Returns or lazily creates the sink's debug target pool and records `access` on every slot.
	pub(crate) fn debug_view_pool(&mut self, access: ghi::AccessPolicies) -> SmallVec<[ghi::BaseImageHandle; 15]> {
		let context = &mut *self.context;
		let pool = self
			.images
			.debug_pool(self.sink_id, self.debug_view_settings.pool_size, |builder| {
				context.build_image(builder).into()
			});
		pool.into_iter()
			.map(|(index, image)| {
				self.accesses.push((index, access));
				image
			})
			.collect()
	}

	/// Hands the renderer the views this builder's pass declared, so it can register them under the pass's name.
	pub(crate) fn take_debug_views(&mut self) -> Option<&'static [&'static str]> {
		self.debug_views.take()
	}

	/// Creates a nested `stage.<name>` GPU counter; wrap with [`ghi::submission::command_buffer::CommonCommandBufferMode::counter`] only on frames the stage records.
	pub fn create_gpu_counter(&mut self, name: &str) -> ghi::CounterHandle {
		let counter = self.context.create_counter(Some(name), ghi::CounterKind::Timing);
		self.gpu_counters.push((name.to_string(), counter));
		counter
	}

	/// Hands the renderer every stage counter created through this builder so it can publish their times.
	pub(crate) fn take_gpu_counters(&mut self) -> Vec<(String, ghi::CounterHandle)> {
		std::mem::take(&mut self.gpu_counters)
	}

	/// Requests a scene background over `targets`, later prepared via [`SceneBackgroundFrame::prepare_background`].
	pub fn create_scene_background(&mut self, targets: SceneBackgroundTargets) {
		self.scene_background = Some(targets);
	}

	/// Returns the targets for a [`SceneBackground`] pass; panics if [`Self::create_scene_background`] was not called.
	pub fn scene_background_targets(&self) -> SceneBackgroundTargets {
		self.scene_background.expect(
			"Scene background targets are missing. The most likely cause is a scene background pass built by a builder whose scene pipeline did not call `RenderPassBuilder::create_scene_background`.",
		)
	}

	/// Reports whether the scene pipeline asked for a scene background.
	pub(crate) fn asks_for_scene_background(&self) -> bool {
		self.scene_background.is_some()
	}

	/// Takes the fallback `main` forwarding copy (`None` when aliasing handles idle frames or no incoming `main` exists).
	pub(crate) fn take_main_copy(&mut self) -> Option<ImageBypassPass> {
		self.main_copy.take()
	}

	pub fn alias(&mut self, orig: &'a str, alias: &'a str) {
		self.images.alias(self.sink_id, orig, alias);
	}

	pub fn format_of(&self, name: &str) -> ghi::Formats {
		self.images.image(self.target_index(name)).1
	}

	/// Returns the index of the sink's render target named `name`.
	fn target_index(&self, name: &str) -> usize {
		assert!(
			self.place != MainPlace::Over || name != "main",
			"Render target `main` is the final target of sink {}, which has no image to look up. The most likely cause is a feature that answers `RenderFeature::draws_over` and then reads or replaces `main` by name. Take `main` from `RenderPassBuilder::draw_over_main`.",
			self.sink_id
		);
		self.images.get_image_index(name, self.sink_id).unwrap_or_else(|| {
			panic!(
				"Render target image '{name}' does not exist for sink {}. The most likely cause is that a render pass was added before the pipeline that creates this target.",
				self.sink_id
			)
		})
	}

	/// Returns an existing image for writing by this render pass.
	pub fn render_to(&mut self, name: &'a str) -> RenderToResult {
		let image_index = self.target_index(name);
		self.accesses.push((image_index, ghi::AccessPolicies::WRITE));
		let (image, format) = self.images.image(image_index);

		RenderToResult { image, format }
	}

	/// Returns an existing target for writing, or `None` if no earlier pass created it.
	pub fn try_render_to(&mut self, name: &'a str) -> Option<RenderToResult> {
		self.images.get_image_index(name, self.sink_id)?;
		Some(self.render_to(name))
	}

	/// Creates a transferable render-target image and returns it for writing by this render pass.
	pub fn create_render_target(&mut self, builder: ghi::resources::image::Builder<'a>) -> RenderToResult {
		self.create_scaled_render_target(builder, 1)
	}

	/// Creates an aliased render target sized to `extent / resolution_divisor` (valid only within one frame; use [`Self::create_persistent_render_target`] across frames).
	pub fn create_scaled_render_target(
		&mut self,
		builder: ghi::resources::image::Builder<'a>,
		resolution_divisor: u32,
	) -> RenderToResult {
		let group = self.images.group(self.sink_id, self.context);
		// The renderer clears a target whose first pass records nothing, so it never reads another target's memory.
		let builder = builder
			.group(group)
			.additional_uses(ghi::Uses::Clear | ghi::Uses::TransferSource);
		let (name, format, uses) = target_identity(&builder);
		let image = self.context.build_image(builder);
		self.register_render_target(
			name,
			format,
			uses,
			image.into(),
			TargetScale::divided(resolution_divisor),
			Placement::Member,
		)
	}

	/// Creates an aliased render target with one texel per `tile`x`tile` pixels (ceiling-rounded); see [`Self::create_scaled_render_target`].
	pub fn create_tiled_render_target(&mut self, builder: ghi::resources::image::Builder<'a>, tile: u32) -> RenderToResult {
		let group = self.images.group(self.sink_id, self.context);
		let builder = builder
			.group(group)
			.additional_uses(ghi::Uses::Clear | ghi::Uses::TransferSource);
		let (name, format, uses) = target_identity(&builder);
		let image = self.context.build_image(builder);
		self.register_render_target(name, format, uses, image.into(), TargetScale::tiles(tile), Placement::Member)
	}

	/// Creates an unaliased full-resolution render target that retains its contents across frames (unlike [`Self::create_render_target`]).
	pub fn create_persistent_render_target(&mut self, builder: ghi::resources::image::Builder<'_>) -> RenderToResult {
		let builder = builder.additional_uses(ghi::Uses::TransferSource);
		let (name, format, uses) = target_identity(&builder);
		let image = self.context.build_image(builder);
		self.register_render_target(name, format, uses, image.into(), TargetScale::FULL, Placement::Persistent)
	}

	/// Creates a target of the marked entities' mask, which has the output extent and takes memory only while
	/// [`Renderer::mark_entities`](crate::rendering::Renderer::mark_entities) marks any.
	pub(crate) fn create_marked_target(&mut self, builder: ghi::resources::image::Builder<'_>) -> RenderToResult {
		let name = target_identity(&builder).0.to_string();
		let target = self.create_persistent_render_target(builder);
		let index = self
			.images
			.get_image_index(&name, self.sink_id)
			.expect("The target was just created.");
		self.images.follow_marks(index);
		target
	}

	/// Creates a [`ghi::Uses::Transient`] pass-local target (no backing memory on tile GPUs, not capturable).
	pub fn create_transient_render_target(&mut self, builder: ghi::resources::image::Builder<'_>) -> RenderToResult {
		let builder = builder.additional_uses(ghi::Uses::RenderTarget | ghi::Uses::InputAttachment | ghi::Uses::Transient);
		let (name, format, uses) = target_identity(&builder);
		let image = self.context.build_image(builder);
		// Persistent placement skips aliasing and auto-clears, matching transient pass-local semantics.
		self.register_render_target(name, format, uses, image.into(), TargetScale::FULL, Placement::Persistent)
	}

	/// Registers `image` as a render target named `name` that this pass writes.
	fn register_render_target(
		&mut self,
		name: &str,
		format: ghi::Formats,
		uses: ghi::Uses,
		image: ghi::BaseImageHandle,
		scale: TargetScale,
		placement: Placement,
	) -> RenderToResult {
		let image_index = self
			.images
			.insert(name.to_string(), self.sink_id, image, format, uses, scale, placement);
		self.accesses.push((image_index, ghi::AccessPolicies::WRITE));

		RenderToResult { image, format }
	}

	/// Creates a per-frame unaliased target at `extent / resolution_divisor` so next frame reads `-1` via [`ghi::DescriptorWrite::combined_image_sampler`] + [`ghi::DescriptorWrite::with_frame_offset`] (invalid on first frame/resize).
	pub fn create_history_target(
		&mut self,
		builder: ghi::resources::image::Builder<'a>,
		resolution_divisor: u32,
	) -> ghi::ImageHandle {
		let builder = builder
			.additional_uses(ghi::Uses::Clear | ghi::Uses::TransferSource)
			.copies(ghi::Copies::PerFrame);
		let (name, format, uses) = target_identity(&builder);
		let image = self.context.build_image(builder);
		self.register_render_target(
			name,
			format,
			uses,
			image.into(),
			TargetScale::divided(resolution_divisor),
			Placement::PerFrame(image),
		);
		image
	}

	/// Replaces `main` with the sink's final target if terminal, or an aliased image (with [`simple_tile::output_uses`] + [`ghi::Uses::Image`]); idle frames forward `main` automatically.
	/// Use [`MainRenderTarget::format`] for pipelines and bind via [`simple_tile::Output::new`] or [`simple_compute::Resource::image`].
	pub fn create_main_render_target(&mut self, builder: ghi::resources::image::Builder<'a>) -> MainRenderTarget {
		self.replace_main(builder)
	}

	/// Replaces `main` at [`Sink::output_extent`] for the upscaling pass ([`PassHints::render_scale`]); switches subsequent targets from [`Sink::render_extent`] and panics if called twice.
	pub fn create_output_main_render_target(&mut self, builder: ghi::resources::image::Builder<'a>) -> MainRenderTarget {
		self.images.begin_output(self.sink_id);
		self.replace_main(builder)
	}

	/// Creates an aliased stand-in for `main` with extra `uses` (e.g. [`ghi::Uses::Storage`]) for frames setting [`PassHints::writes_main_stand_in`], or `None` if terminal/unsupported.
	pub fn create_main_stand_in(&mut self, name: &'a str, uses: ghi::Uses) -> Option<ghi::BaseImageHandle> {
		if self.place != MainPlace::Before || !self.context.supports_image_aliases() {
			return None;
		}
		let main = self.target_index("main");
		// The stand-in is the replacement's twin with more uses, so every reader of the replacement can read it.
		let builder = ghi::resources::image::Builder::new(self.images.image(main).1, self.images.uses(main) | uses).name(name);
		let stand_in = self.create_render_target(builder).image;
		let index = self.target_index(name);
		self.images.stand_in(main, index, self.node).then_some(stand_in)
	}

	/// Replaces `main` with `builder`'s image or the final target when terminal; see [`Self::create_main_render_target`].
	fn replace_main(&mut self, builder: ghi::resources::image::Builder<'a>) -> MainRenderTarget {
		let name = builder.get_name().expect(
			"Main render target name is missing. The most likely cause is that the image builder was not given a name before replacing `main`.",
		);
		// Resolve the incoming `main` before the replacement takes its name.
		let source_index = self.images.get_image_index("main", self.sink_id);
		let source = self.try_read_from("main");
		let mut forwards = false;
		let main = if self.place == MainPlace::Terminal {
			self.final_output_written = true;
			let target = self.final_target;
			self.external_writable_targets.push((name.to_string(), target.target));
			self.external_writable_targets.push(("main".to_string(), target.target));
			target
		} else {
			// Add tile output, sampling, and render-target uses so bypass copies, readers, and in-place overlays work.
			let uses = simple_tile::output_uses(&*self.context) | ghi::Uses::Image | ghi::Uses::RenderTarget;
			let output = self.create_render_target(builder.additional_uses(uses));
			// Alias incoming `main` on idle frames when the device and target formats allow it.
			if let (Some(source), Some(replacement)) = (source_index, self.images.get_image_index(name, self.sink_id)) {
				forwards = self.context.supports_image_aliases() && self.images.forward_main(replacement, source, self.node);
			}
			self.alias(name, "main");
			MainRenderTarget {
				target: output.image.into(),
				format: output.format,
			}
		};
		// Where it can't be, the renderer copies the incoming `main` into the replacement instead.
		self.main_copy = source
			.filter(|_| !forwards)
			.map(|source| ImageBypassPass::forwarding(&self.pipeline_manager, source, main));
		main
	}

	pub fn read_from(&mut self, name: &'a str) -> ReadFromResult {
		let index = self.target_index(name);
		self.accesses.push((index, ghi::AccessPolicies::READ));

		ReadFromResult {
			image: self.images.image(index).0,
		}
	}

	/// Returns `name`'s target id so scene pipelines can skip writing targets no enabled pass reads via [`Sink::reads`].
	pub fn target_id(&self, name: &str) -> crate::rendering::TargetId {
		self.images.id(self.target_index(name))
	}

	/// Targets read by this pass, forwarded to scene pipelines via [`Sink::with_read_targets`] while enabled.
	pub(crate) fn read_targets(&self) -> crate::rendering::TargetSet {
		let mut targets = crate::rendering::TargetSet::default();
		for (index, _) in self
			.accesses
			.iter()
			.filter(|(_, access)| access.intersects(ghi::AccessPolicies::READ))
		{
			targets.insert(self.images.id(*index));
		}
		targets
	}

	/// Returns `name` for reading, or `None` if no earlier pass created it.
	pub fn try_read_from(&mut self, name: &'a str) -> Option<ReadFromResult> {
		self.images.get_image_index(name, self.sink_id)?;
		Some(self.read_from(name))
	}

	/// Returns `main` to draw over in place (final target when [`RenderFeature::draws_over`] is post-terminal, or intermediate if in `formats`), else `None` to fall back to [`Self::create_main_render_target`].
	pub fn draw_over_main(&mut self, formats: &[ghi::Formats]) -> Option<MainRenderTarget> {
		match self.place {
			MainPlace::Terminal => None,
			MainPlace::Over => {
				let target = self.final_target;
				self.external_writable_targets.push(("main".to_string(), target.target));
				Some(target)
			}
			MainPlace::Before => {
				let index = self.images.get_image_index("main", self.sink_id)?;
				let (image, format) = self.images.image(index);
				if !formats.contains(&format) {
					return None;
				}
				self.accesses
					.push((index, ghi::AccessPolicies::READ | ghi::AccessPolicies::WRITE));
				Some(MainRenderTarget {
					target: image.into(),
					format,
				})
			}
		}
	}

	/// Queues a one-shot GPU command guaranteed to record before the next frame's passes run.
	pub fn record_once(&mut self, command: impl FnOnce(&mut ghi::implementation::CommandBufferRecording) + 'static) {
		self.pending_commands.record(command);
	}

	/// Borrows the graphics context and the pending one-shot command queue together.
	pub fn context_and_pending(&mut self) -> (&mut ghi::implementation::Context, &mut PendingCommands) {
		(self.context, self.pending_commands)
	}

	pub fn context(&mut self) -> &'_ mut ghi::implementation::Context {
		self.context
	}

	/// Creates a per-frame host-writable storage buffer updated via [`ghi::submission::frame::Frame::map`].
	pub fn create_parameters<T: bytemuck::Pod>(&mut self, name: &str) -> ghi::BufferHandle<T> {
		self.context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name(name)
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame),
		)
	}

	/// Compiles compute pipeline `pipeline_id` for binding via [`simple_compute::Pipeline::bind`].
	pub fn compute_pipeline(&self, label: &'static str, pipeline_id: &str) -> simple_compute::Pipeline {
		simple_compute::Pipeline::compile(&self.pipeline_manager, label, pipeline_id)
	}

	/// Compiles tile pipeline `pipeline_id` for `outputs`, bound via [`simple_tile::Pipeline::bind`].
	pub fn tile_pipeline(
		&self,
		label: impl Into<std::borrow::Cow<'static, str>>,
		pipeline_id: &str,
		outputs: &[ghi::Formats],
	) -> simple_tile::Pipeline {
		simple_tile::Pipeline::compile(&self.pipeline_manager, label, pipeline_id, outputs)
	}

	/// Creates a tile copy from `source` to `destination` for idle-pass forwarding or presentation.
	pub(crate) fn bypass_copy(
		&self,
		source: impl Into<ghi::BaseImageHandle>,
		destination: MainRenderTarget,
	) -> ImageBypassPass {
		ImageBypassPass::forwarding(&self.pipeline_manager, source, destination)
	}

	/// Returns a client for requesting pipelines shared by renderer dependants.
	pub fn pipeline_manager(&self) -> &crate::rendering::PipelineManagerClient {
		&self.pipeline_manager
	}

	/// Whether this pass is terminal and must use [`Self::create_main_render_target`] rather than [`Self::render_to`].
	pub(crate) fn is_terminal(&self) -> bool {
		self.place == MainPlace::Terminal
	}

	/// Reports whether this builder gave its pass the sink's final target.
	pub(crate) fn writes_final_output(&self) -> bool {
		self.final_output_written
	}

	/// Records the images this builder's pass uses as one node of the sink's frame.
	pub(crate) fn record_node(&mut self) {
		self.images
			.record_node(self.sink_id, self.node, self.accesses.iter().map(|(index, _)| *index));
	}

	/// Snapshots every current name and alias that resolves to a target written by this pass.
	pub(crate) fn writable_targets(&self) -> Vec<(String, ghi::ImageOrSwapchain)> {
		let written = self
			.accesses
			.iter()
			.filter(|(_, access)| access.intersects(ghi::AccessPolicies::WRITE))
			.map(|(index, _)| *index)
			.collect::<SmallVec<[usize; 8]>>();
		self.images
			.names_for_images(self.sink_id, &written)
			.into_iter()
			.map(|(name, image)| (name, image.into()))
			.chain(self.external_writable_targets.iter().cloned())
			.collect()
	}
}

#[derive(Clone, Copy)]
pub struct ReadFromResult {
	image: ghi::BaseImageHandle,
}

impl From<ReadFromResult> for ghi::BaseImageHandle {
	fn from(value: ReadFromResult) -> Self {
		value.image
	}
}

impl From<ReadFromResult> for ghi::ImageOrSwapchain {
	fn from(value: ReadFromResult) -> Self {
		Self::Image(value.image)
	}
}

#[derive(Clone, Copy)]
pub struct RenderToResult {
	image: ghi::BaseImageHandle,
	format: ghi::Formats,
}

impl From<RenderToResult> for ghi::BaseImageHandle {
	fn from(value: RenderToResult) -> Self {
		value.image
	}
}

impl From<RenderToResult> for ghi::ImageOrSwapchain {
	fn from(value: RenderToResult) -> Self {
		Self::Image(value.image)
	}
}

impl From<RenderToResult> for ghi::resources::pipelines::raster::AttachmentDescriptor {
	fn from(val: RenderToResult) -> Self {
		ghi::resources::pipelines::raster::AttachmentDescriptor::new(val.format)
	}
}

/// Abstracts whether a `main` replacement is an intermediate image or the final target; pass to [`simple_compute::Resource::image`] or raster attachments.
#[derive(Clone, Copy)]
pub struct MainRenderTarget {
	target: ghi::ImageOrSwapchain,
	format: ghi::Formats,
}

impl MainRenderTarget {
	/// Names `target`, which holds images of `format`, as a sink's final target.
	pub(crate) fn new(target: ghi::ImageOrSwapchain, format: ghi::Formats) -> Self {
		Self { target, format }
	}

	/// Returns the format of the image or swapchain behind the target.
	pub fn format(&self) -> ghi::Formats {
		self.format
	}
}

impl From<MainRenderTarget> for ghi::ImageOrSwapchain {
	fn from(value: MainRenderTarget) -> Self {
		value.target
	}
}

impl From<MainRenderTarget> for ghi::resources::pipelines::raster::AttachmentDescriptor {
	fn from(value: MainRenderTarget) -> Self {
		ghi::resources::pipelines::raster::AttachmentDescriptor::new(value.format)
	}
}
