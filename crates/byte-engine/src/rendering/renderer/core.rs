//! Frame orchestration and ownership of graphics hardware resources.
//!
//! Applications register windows, pipeline managers, and post-scene
//! [`crate::rendering::RenderFeature`] values with [`Renderer`]. The graphics
//! application owns frame timing and calls the renderer in lifecycle order.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

/// The `Registration` struct is one feature the application registered, with the pass state every pass it builds
/// shares. Its index in the renderer's list is its [`RenderFeatureId`].
struct Registration {
	/// The feature's name, which `render.pass.<name>` sets the state by.
	name: &'static str,
	state: RenderPassState,
	/// Which sinks get a pass; a scene background reaches every sink whose scene pipeline asks for it.
	scope: SinkScope,
	kind: RegistrationKind,
}

/// The `RegistrationKind` enum is what a registration builds for each sink.
enum RegistrationKind {
	/// A pass that records its own commands.
	Pass(Box<dyn InstalledPasses>),
	/// A pixel step, which the renderer records alone or fused with the steps registered next to it.
	Step {
		/// The step's own `tile` pipeline, which fusions name it by.
		pipeline: &'static str,
		steps: Box<dyn InstalledSteps>,
	},
	/// The scene background, which scene pipelines record; see [`Renderer::set_scene_background`].
	Background(Box<dyn InstalledBackground>),
}

impl Registration {
	/// Reports whether the registration records after the scene pipelines of every sink in its scope, so it takes part
	/// in the plan every sink with a camera follows.
	fn is_post_scene(&self) -> bool {
		match self.kind {
			RegistrationKind::Pass(_) => matches!(self.scope, SinkScope::All | SinkScope::Windows),
			RegistrationKind::Step { .. } => true,
			RegistrationKind::Background(_) => false,
		}
	}

	/// Returns what the registration installed, which the renderer updates, asks for frames, and drops sinks from the
	/// same way whatever its kind.
	fn installed(&mut self) -> &mut dyn InstalledFeature {
		match &mut self.kind {
			RegistrationKind::Pass(passes) => &mut **passes,
			RegistrationKind::Step { steps, .. } => &mut **steps,
			RegistrationKind::Background(background) => &mut **background,
		}
	}

	/// Returns the installed passes, which only a pass registration has.
	fn passes(&mut self) -> &mut dyn InstalledPasses {
		match &mut self.kind {
			RegistrationKind::Pass(passes) => &mut **passes,
			RegistrationKind::Step { .. } | RegistrationKind::Background(_) => {
				unreachable!("Only pass registrations build passes.")
			}
		}
	}

	/// Returns the installed steps, which only a step registration has.
	fn steps(&mut self) -> &mut dyn InstalledSteps {
		match &mut self.kind {
			RegistrationKind::Step { steps, .. } => &mut **steps,
			RegistrationKind::Pass(_) | RegistrationKind::Background(_) => {
				unreachable!("Only step registrations build steps.")
			}
		}
	}

	/// Returns the installed scene background, which only the background registration has.
	fn background(&mut self) -> &mut dyn InstalledBackground {
		match &mut self.kind {
			RegistrationKind::Background(background) => &mut **background,
			RegistrationKind::Pass(_) | RegistrationKind::Step { .. } => {
				unreachable!("Only the background registration builds backgrounds.")
			}
		}
	}
}

/// Returns where each post-scene node of a sink stands relative to its terminal node, in order. `overlays` says, for
/// each node, whether it draws over `main` instead of replacing it, and `scene_main` whether a scene pipeline of the
/// sink wrote a `main`.
///
/// The last node that replaces `main` is terminal, and the overlays after it draw over the final target. With no such
/// node, overlays draw over the copy of the scene's `main`. A sink with neither has no `main` for an overlay to draw
/// over, so its last node is terminal and starts the picture itself.
fn main_places(overlays: &[bool], scene_main: bool) -> SmallVec<[MainPlace; 16]> {
	let replacers = overlays.iter().rposition(|overlay| !overlay).map_or(0, |last| last + 1);
	if replacers == 0 && !scene_main {
		let last = overlays.len().saturating_sub(1);
		return (0..overlays.len())
			.map(|node| {
				if node == last {
					MainPlace::Terminal
				} else {
					MainPlace::Before
				}
			})
			.collect();
	}
	(0..overlays.len())
		.map(|node| match (node + 1).cmp(&replacers) {
			std::cmp::Ordering::Less => MainPlace::Before,
			std::cmp::Ordering::Equal => MainPlace::Terminal,
			std::cmp::Ordering::Greater => MainPlace::Over,
		})
		.collect()
}

/// Returns a registration of the feature named `name`, enabled, that builds `kind` for the sinks `scope` names.
fn registration(name: &'static str, scope: SinkScope, kind: RegistrationKind) -> Registration {
	Registration {
		name,
		state: RenderPassState::Enabled,
		scope,
		kind,
	}
}

/// Returns every registration's name with its state, for the configuration that sets them by name.
fn registration_states(registrations: &mut [Registration]) -> impl Iterator<Item = (&'static str, &mut RenderPassState)> {
	registrations
		.iter_mut()
		.map(|registration| (registration.name, &mut registration.state))
}

/// The `FusionCatalog` enum tracks the fusions the renderer groups pixel steps with, read once when the graph closes.
enum FusionCatalog {
	/// Not read yet. The first window starts reading it.
	Unread,
	/// Read on a thread of its own, which sends the fusions when done.
	Loading(std::sync::mpsc::Receiver<Vec<Fusion>>),
	/// The passes every sink records, grouped with the fusions read.
	Planned(Vec<Planned>),
}
type SinkId = usize;
/// Identifies one node of a sink's graph that a post-scene registration built, by its index in the renderer's list.
type PassNodeId = usize;
type PipelineManagerId = usize;

/// The `SinkCamera` struct keeps the camera a scene sink shows, and the camera its last frame showed, which tells the
/// renderer whether the sink's next frame continues its temporal history.
struct SinkCamera {
	sink: SinkId,
	/// The camera the sink's next frame shows; a `SetWindowCamera` message changes it.
	camera: Handle,
	/// The camera the sink's last frame showed, or `None` when the sink skipped its last frame or hasn't shown one.
	last_shown: Option<Handle>,
}

/// How one sink takes part in the frame being prepared.
#[derive(Clone, Copy)]
enum SinkFrame {
	/// The frame renders into this acquired swapchain image and presents it, from this pose when it's an XR view's.
	Acquired(
		ghi::PresentKey,
		Extent,
		ghi::SwapchainHandle,
		Option<ghi::platform::xr::ViewPose>,
	),
	/// No part of the window can be seen, so the frame skips it without acquiring, unless a screenshot captures it.
	Hidden,
	/// The window had no usable swapchain image, so the frame skips it.
	Unusable,
	/// The sink was removed, so no frame renders it again.
	Removed,
	/// The sink renders into this render image at this extent, which needs no acquisition and presents nothing.
	Image(Extent, ghi::ImageHandle),
}

/// The `SceneLighting` struct keeps the sun and fog of one scene, which every sink of the scene carries to its passes.
#[derive(Default)]
struct SceneLighting {
	/// The scene's newest directional light; see [`Renderer::create_directional_light`].
	sun_light: Option<(Handle, DirectionalLight)>,
	/// The scene's newest fog; see [`Renderer::create_fog`].
	fog: Option<ExponentialHeightFog>,
}

/// The `SinkTarget` enum names where one sink's graph ends, so windows and render images share every other part of a
/// sink: its scene, its passes, and its render targets.
enum SinkTarget {
	Window {
		/// The scene the window shows, which is always the world.
		scene: SceneId,
		/// The native window, which the renderer's [`ghi::platform::window::App`] owns.
		window: ghi::platform::window::WindowId,
		swapchain: ghi::SwapchainHandle,
		/// Whether the latest acquisition warned that the window cannot render.
		warned: bool,
		/// The handle the application created the window with.
		handle: Handle,
		/// The features the application gave the window.
		features: window::Features,
	},
	Image {
		/// The handle the application created the render image with.
		handle: Handle,
		/// The scene the render image shows.
		scene: SceneId,
		image: ghi::ImageHandle,
		/// The extent the image renders at, in pixels.
		extent: Extent,
	},
	/// One view of the XR display, such as one eye. Every view of the display shares its handle.
	XrView {
		/// The handle the application created the XR display with.
		handle: Handle,
		/// The scene the display shows, which is always the world.
		scene: SceneId,
		swapchain: ghi::SwapchainHandle,
	},
}

impl SinkTarget {
	/// The handle the application created the window or render image with.
	fn handle(&self) -> Handle {
		match self {
			SinkTarget::Window { handle, .. } | SinkTarget::Image { handle, .. } | SinkTarget::XrView { handle, .. } => *handle,
		}
	}

	/// The scene the sink shows.
	fn scene(&self) -> SceneId {
		match self {
			SinkTarget::Window { scene, .. } | SinkTarget::Image { scene, .. } | SinkTarget::XrView { scene, .. } => *scene,
		}
	}
}

/// The scene sink `sink_id` of `sinks` shows. A removed sink shows nothing, so it sorts with the world.
fn scene_of(sinks: &[Option<SinkTarget>], sink_id: SinkId) -> SceneId {
	sinks[sink_id].as_ref().map_or(SceneId::WORLD, SinkTarget::scene)
}

/// The `NodeWork` enum is what one post-scene node of a sink records.
enum NodeWork {
	/// The sink's pass of the pass registration at this index.
	Pass(usize),
	/// A run of pixel steps, which records the steps' registrations as one tile pass.
	Run(PixelRun),
}

impl NodeWork {
	/// Returns the name the work reports under: its registration's, or its run's.
	fn name(&self, registrations: &[Registration]) -> &'static str {
		match self {
			Self::Pass(index) => registrations[*index].name,
			Self::Run(run) => run.name(),
		}
	}
}

/// The `PassNode` struct keeps one post-scene node of a sink's graph with what the renderer needs to record and capture
/// it.
struct PassNode {
	work: NodeWork,
	sink: SinkId,
	/// The step of the sink's frame the node records as: [`RenderNode::Over`] for an overlay that draws over the
	/// sink's final target, which records after the node or copy that fills that target.
	node: RenderNode,
	/// Every name and alias the node wrote when it was built, so screenshots can find its outputs.
	writable_targets: Vec<(String, ghi::ImageOrSwapchain)>,
	/// The copy that forwards `main` into the node's replacement in a frame the node records nothing. It is `None`
	/// when the node replaced no `main`, and when its replacement is placed as the incoming `main`'s image instead; see
	/// [`RenderTargets::forward_main`].
	main_copy: Option<ImageBypassPass>,
	/// The GPU counter around the node's commands and the metric its time is reported under.
	counter: Option<GpuCounter>,
	/// The targets the node reads, which scene pipelines write for the sink while the node is enabled.
	reads: crate::rendering::TargetSet,
	/// The registry index of the debug views the node declared, which its sink carries while it prepares.
	debug_views: Option<usize>,
	/// Whether the node is the sink's upscaling pass or comes after it, so it renders at the sink's output extent; see
	/// [`Sink::at_output`].
	at_output: bool,
}

impl PassNode {
	/// Returns the state that decides whether the node applies its effect: its registration's, or, for a run, enabled
	/// while any of its steps is.
	fn state(&self, registrations: &[Registration]) -> RenderPassState {
		match &self.work {
			NodeWork::Pass(index) => registrations[*index].state,
			NodeWork::Run(run)
				if run
					.steps()
					.iter()
					.any(|step| registrations[*step].state == RenderPassState::Enabled) =>
			{
				RenderPassState::Enabled
			}
			NodeWork::Run(_) => RenderPassState::Bypassed,
		}
	}

	/// Returns what the node's pass asks of its sink's frame while it is enabled, and nothing while it is bypassed or
	/// is a run of pixel steps, so a bypassed upscaler's `main` is copied between targets of one extent; see
	/// [`RenderPass::hints`].
	fn hints(&self, registrations: &[Registration]) -> PassHints {
		match &self.work {
			NodeWork::Pass(index) if registrations[*index].state == RenderPassState::Enabled => {
				let RegistrationKind::Pass(passes) = &registrations[*index].kind else {
					unreachable!("Pass nodes are built from pass registrations.")
				};
				passes.hints(self.sink)
			}
			NodeWork::Pass(_) | NodeWork::Run(_) => PassHints::default(),
		}
	}

	/// Prepares the node's command and, when the node records nothing and its replacement for `main` can't be the
	/// incoming `main`'s image, the copy that forwards `main` into the replacement.
	fn prepare<'a>(
		&mut self,
		registrations: &mut [Registration],
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> [Option<RenderPassReturn<'a>>; 2] {
		let command = match &mut self.work {
			NodeWork::Pass(index) => {
				let registration = &mut registrations[*index];
				let state = registration.state;
				registration.passes().prepare(state, frame, sink, frame_allocator)
			}
			NodeWork::Run(run) => {
				// Every step prepares, so a skipped one still drains its inputs; only enabled, active steps apply.
				let mut mask = 0;
				for (bit, step) in run.steps().iter().enumerate() {
					let registration = &mut registrations[*step];
					let state = registration.state;
					if registration.steps().prepare(frame, sink) && state == RenderPassState::Enabled {
						mask |= 1 << bit;
					}
				}
				run.prepare(mask, frame, sink, frame_allocator)
			}
		};
		// A node that records nothing leaves `main` unchanged, whatever the reason: bypassed, nothing to apply, or a
		// pipeline that isn't ready.
		let forward = match command {
			Some(_) => None,
			None => self
				.main_copy
				.as_mut()
				.and_then(|copy| copy.prepare(frame, sink, frame_allocator)),
		};
		[command, forward]
	}
}

/// The `SinkTail` enum is one node a sink records after its post-scene passes.
enum SinkTail {
	/// The copy of the scene's `main` into the final target of a sink whose passes have no terminal one.
	Presentation(ImageBypassPass),
	/// The pass that tiles the sink's shown debug views over its presented image, when the build has debug views.
	DebugView(DebugViewPresentPass),
}

/// A GPU timing counter paired with the metric the renderer publishes its durations to.
type GpuCounter = (ghi::CounterHandle, MetricId);

/// Returns the point of the unit disc a sink's view samples the lens from on frame `index`.
///
/// Consecutive frames walk Roberts' R2 sequence, which covers the disc evenly from any starting frame, so an average
/// that restarts mid-sequence converges as fast as one from frame 0. The square root spreads the points evenly over
/// the disc's area.
fn lens_sample(index: u64) -> [f32; 2] {
	// The R2 sequence's steps are one over the plastic number and its square.
	let u = (0.5 + index as f64 * 0.754_877_666_246_692_7).fract();
	let v = (0.5 + index as f64 * 0.569_840_290_998_053_2).fract();
	let radius = u.sqrt();
	let (sine, cosine) = (std::f64::consts::TAU * v).sin_cos();
	[(radius * cosine) as f32, (radius * sine) as f32]
}

/// Returns the sub-pixel offset, in pixels, a jittered sink's view moves by on frame `index`; see
/// [`Sink::with_jitter`].
///
/// Consecutive frames walk the first ⌈8 / `render_scale`²⌉ points of the Halton (2, 3) sequence, skipping its point
/// 0, which sits on a corner, and centered on the render pixel. Eight points cover the pixel evenly well within the
/// frames a temporal blend weighs; a render pixel smaller than an output pixel needs as many points per output pixel,
/// which is FSR's published rule.
fn jitter_offset(index: u64, render_scale: f32) -> [f32; 2] {
	let phases = (8.0 / (render_scale * render_scale)).ceil() as u64;
	let point = index % phases + 1;
	[radical_inverse(point, 2) - 0.5, radical_inverse(point, 3) - 0.5]
}

/// Returns `index` with its digits in `base` mirrored around the radix point, the `index`th point of the van der
/// Corput sequence in that base.
fn radical_inverse(mut index: u64, base: u64) -> f32 {
	let (mut result, mut scale) = (0.0, 1.0 / base as f32);
	while index > 0 {
		result += (index % base) as f32 * scale;
		index /= base;
		scale /= base as f32;
	}
	result
}

/// The [`Renderer`] struct owns graphics queues, render targets, scene pipelines,
/// and per-sink render passes.
///
/// `crate::application::graphics::GraphicsApplication::new` creates the renderer, connects its resource manager,
/// and starts its pipeline compilation servers. Prefer the setup helpers in `crate::application::graphics` to
/// compose it. For custom composition, add a [`PipelineManager`] and sink-local [`RenderPass`] values, then register
/// windows and cameras.
pub struct Renderer {
	/// The monotonically increasing identity of the next graphics submission frame.
	started_frame_count: u64,

	/// The frame index the acquisitions belong to and, per window adopted so far, how the window takes part in it.
	acquisitions: (u64, SmallVec<[SinkFrame; 16]>),
	/// The minimum time between presented frames applied to every window; `None` presents on every refresh.
	present_interval: Option<std::time::Duration>,
	/// Whether no one watches the windows: they open in the background and render whether or not they can be seen.
	unattended: bool,
	/// The player's motion preference, which every sink carries to its passes; see [`Self::set_motion`].
	motion: crate::accessibility::MotionPreference,
	/// The swapchain image count requested for every window; `None` keeps the backend default.
	swapchain_images: Option<u8>,
	/// The camera every scene sink shows.
	sink_cameras: SmallVec<[SinkCamera; 16]>,
	/// Cameras and their stable handles. Each one is placed at its handle's shown transform.
	cameras: SmallVec<[(Handle, Camera); 16]>,
	/// The sun and fog of every scene, by [`SceneId`]; the world's comes first.
	scenes: SmallVec<[SceneLighting; 4]>,
	/// The transforms every frame shows, sampled after each simulation step and resolved before each frame.
	shown_transforms: ShownTransforms,

	render_targets: RenderTargets,
	resource_updates: Option<resource_management::resource::ResourceUpdateListener>,

	/// Every sink's post-scene nodes, in the order each sink records them. A node's index is its [`PassNodeId`].
	pass_nodes: SmallVec<[PassNode; 64]>,
	/// Every registered feature, in registration order, which is the order every sink records the post-scene ones. A
	/// registration's index is its [`RenderFeatureId`]. Passes registered for one window build on the first frame that
	/// finds their window open.
	registrations: SmallVec<[Registration; 16]>,
	/// The sinks of windows without a camera whose own passes are built, which closes their graphs.
	window_graphs: SmallVec<[SinkId; 16]>,
	/// The fusions runs of pixel steps use, and the passes they group the registrations into.
	fusions: FusionCatalog,
	/// Whether runs of pixel steps use fusions; `render.fusion`.
	fusion_enabled: bool,
	/// Where the fusion catalog is read from; `None` until [`Self::set_resource_manager`], which leaves every step on its
	/// own.
	resource_manager: Option<EntityHandle<ResourceManager>>,
	/// The registration of the scene background, when the application set one; see [`Self::set_scene_background`].
	scene_background: Option<usize>,
	/// The nodes every sink records after its post-scene passes.
	sink_tails: SmallVec<[(SinkId, SinkTail); 16]>,
	pending_sink_initializations: SmallVec<[SinkId; 16]>,
	configuration: ConfigurationPort,
	pending_configuration: PendingUpdates<(String, RenderPassState)>,
	/// Which debug views exist and which pool slot each shown one holds; see [`crate::rendering::debug::debug_views`].
	debug_views: DebugViewRegistry,
	/// The registry index of the debug views each scene pipeline declared, by the pipeline's id.
	scene_debug_views: SmallVec<[Option<usize>; 16]>,
	debug_view_settings: DebugViewSettings,
	/// The port `render.debug.view.<pass>.<view>` arrives on.
	debug_view_configuration: ConfigurationPort,
	pending_debug_view_configuration: PendingUpdates<PendingDebugView>,

	/// Every scene pipeline with the scene it draws. A manager's index is its [`PipelineManagerId`].
	pipeline_managers: SmallVec<[(SceneId, Box<dyn PipelineManager>); 16]>,
	pipeline_compilation_client: crate::rendering::PipelineManagerClient,
	pipeline_compilation_manager: crate::rendering::pipelines::pipeline_compilation::PipelineManager,

	/// The GHI queue where graphics commands are submitted. The main rendering operations occur on this queue.
	graphics_queue_handle: ghi::QueueHandle,

	render_command_buffer: ghi::CommandBufferHandle,
	render_finished_synchronizer: ghi::SynchronizerHandle,
	defer_first_frame_sink_setup: bool,
	/// Whether renderer state changed in a way that the last presented frame does not show.
	redraw_requested: bool,

	/// Where the renderer reports the GPU time of completed frames.
	metrics: Arc<Metrics>,
	/// The counter around every command of a frame, reported as `frame`.
	frame_counter: Option<GpuCounter>,
	/// The counter around each pipeline manager's scene commands on each sink, reported as `scene.<manager>`.
	scene_counters: SmallVec<[(PipelineManagerId, SinkId, GpuCounter); 16]>,
	/// The counters scene pipelines and render passes created around their own stages, reported as `stage.<name>`.
	stage_counters: SmallVec<[GpuCounter; 32]>,

	/// Where the compiled pipeline cache is saved when the renderer drops. `None` leaves caching to the GPU driver.
	pipeline_cache_path: Option<std::path::PathBuf>,

	/// The GHI context where all rendering resources and operations are performed. Only the render thread uses it.
	/// This field drops after renderer subsystems so they finish pending GPU work before their resources are destroyed.
	context: ghi::implementation::Context,

	/// Where each sink's graph ends, a window or a render image, by sink. A removed sink leaves `None`, so the other
	/// sinks keep their ids. Declared after `context`, because destroying a swapchain's surface may still talk to its
	/// window.
	sinks: SmallVec<[Option<SinkTarget>; 16]>,
	/// The sink of the first window opened, the main window, which stays its sink after it closes.
	main_window: Option<SinkId>,
	/// The windowing connection that pumps every window's events. Declared after `sinks` so they drop first.
	app: Option<ghi::platform::window::App>,
}

impl Drop for Renderer {
	/// Saves the pipelines this run compiled, so the next run creates them from the cache.
	fn drop(&mut self) {
		let Some(path) = &self.pipeline_cache_path else {
			return;
		};
		if let Err(error) = self.context.pipeline_cache_data(|data| save_pipeline_cache(path, data)) {
			log::warn!(
				"Failed to save the pipeline cache at {}: {error}. The most likely cause is that the directory does not exist or is not writable. The next run will compile its pipelines again.",
				path.display()
			);
		}
	}
}

/// Brings the pipeline cache file up to date with one write of only the bytes it lacks, or with no disk access when
/// nothing was compiled.
///
/// The cache is an append-only log, so new pipelines are appended to the file that was loaded. A file the device
/// kept nothing of is overwritten. A write that is interrupted only costs the pipelines it was writing: loading
/// keeps the records before the cut and the next save replaces the file.
fn save_pipeline_cache(path: &std::path::Path, data: ghi::resources::pipelines::CacheData) -> std::io::Result<()> {
	use std::io::Write as _;

	if data.added.is_empty() {
		return Ok(());
	}
	// The cache directory is created by its first writer.
	if let Some(directory) = path.parent() {
		std::fs::create_dir_all(directory)?;
	}
	let mut options = std::fs::OpenOptions::new();
	if data.loaded.is_empty() {
		options.write(true).create(true).truncate(true);
	} else {
		options.append(true);
	}
	options.open(path)?.write_all(data.added)
}

impl Renderer {
	/// Creates a renderer that records and presents on `device`'s graphics queue, and returns it with the pipeline
	/// compilation servers that compile its pipelines. Run each server with [`PipelineManagerServer::run`] on a thread
	/// that owns it.
	///
	/// `render_pass_configuration` is the port render-pass states arrive on, each named by its pass, and
	/// `debug_view_configuration` the port `render.debug.view.<pass>.<view>` arrives on, with `debug_views` the catalog
	/// the renderer publishes the declared views to for the inspector.
	///
	/// # Parameters
	/// Read from `parameters`, the `render` subtree of the application's:
	/// - `startup.defer-sink-setup`: Presents the first window frame before constructing sink render pipelines.
	///   Defaults to false.
	/// - `debug.targets`: How many debug targets each sink's pool holds, from 1 to 15, which is how many debug views
	///   can be shown at once. Defaults to 4.
	/// - `debug-views.enabled`: Whether this build can show debug views; see
	///   `crate::rendering::pipelines::visibility::VisibilityFeatures`. Defaults to on in debug builds only.
	/// - `pipeline-compilation.threads`: Sets how many threads compile pipelines. Defaults to half the
	///   available cores, between one and four.
	/// - `swapchain.images`: Sets how many swapchain images each window requests. Backends clamp it to what
	///   they support (Metal takes 2 or 3). Defaults to the backend's choice for the presentation mode.
	/// - `pipeline-cache.path`: Keeps compiled pipelines in this file, so later runs create them without
	///   compiling shaders. The file is read here, before any pipeline is created. When the renderer drops, the
	///   pipelines compiled since are appended to it, and a run that compiled none does not touch it. Create `device` with the same parameters, because the device decides whether it keeps a cache.
	///   Defaults to none, which leaves pipeline caching to the GPU driver.
	///
	/// GPU times of every frame, scene pipeline, post-scene pass, and the stages those create with
	/// [`RenderPassBuilder::create_gpu_counter`] are reported to `metrics` once each frame completes, under `frame`,
	/// `scene.<manager>`, `pass.<name>`, and `stage.<name>`, with `@<sink>` appended for sinks after the first.
	/// They report only when `device` was created with `ghi.features.counters` on, which is the default on debug
	/// builds only; see [`GraphicsDevice::new`](crate::rendering::GraphicsDevice::new).
	///
	/// With `unattended`, the renderer serves runs no one watches, such as an agent debugging the application: windows
	/// open in the background ([`ghi::platform::window::Features::BACKGROUND`]) and present without waiting for a display
	/// refresh, and every window renders each frame whether or not it can be seen. The caller paces frames, as the
	/// `unattended` application parameter does in `crate::application::graphics::GraphicsApplication`.
	///
	/// Next, add a scene pipeline with [`Self::add_pipeline_manager`].
	pub fn new(
		device: &crate::rendering::GraphicsDevice,
		world: &MessageScope,
		parameters: impl Parameters + Copy,
		render_pass_configuration: ConfigurationPort,
		debug_view_configuration: ConfigurationPort,
		debug_views: Arc<DebugViewCatalog>,
		metrics: Arc<Metrics>,
		unattended: bool,
	) -> (Self, Vec<PipelineManagerServer>) {
		let debug_view_settings = DebugViewSettings::from_parameters(parameters);
		let defer_first_frame_sink_setup = parameters
			.get_parameter("startup.defer-sink-setup")
			.map(|parameter| parameter.as_bool_simple())
			.unwrap_or(false);
		let fusion_enabled = parameters
			.get_parameter("fusion")
			.map(|parameter| parameter.as_bool_simple())
			.unwrap_or(true);
		let swapchain_images = parameters
			.get_parameter("swapchain.images")
			.and_then(|parameter| parameter.parse::<u8>().ok())
			.filter(|count| *count > 0);

		let mut context = device.create_context();
		context.set_frames_in_flight(2);

		let pipeline_cache_path = parameters
			.get_parameter("pipeline-cache.path")
			.map(|parameter| std::path::PathBuf::from(parameter.value()));
		// The compilation servers below share the device's cache, so it is loaded before they can create pipelines.
		if let Some(path) = &pipeline_cache_path {
			match std::fs::read(path) {
				// The device keeps the file's bytes as the cache itself, so they are read once and never copied.
				Ok(data) => context.load_pipeline_cache(data),
				// The first run has no cache yet.
				Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
				Err(error) => log::warn!(
					"Failed to read the pipeline cache at {}: {error}. The most likely cause is that the file is not readable by this user. Pipelines will be compiled from their shaders.",
					path.display()
				),
			}
		}
		let pipeline_compilation_server_count = parameters
			.get_parameter("pipeline-compilation.threads")
			.and_then(|parameter| parameter.parse::<usize>().ok())
			.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |count| (count.get() / 2).clamp(1, 4)));
		let (pipeline_compilation_client, pipeline_compilation_manager, pipeline_compilation_servers) =
			crate::rendering::pipelines::pipeline_compilation::PipelineManager::new(
				&mut context,
				pipeline_compilation_server_count,
			);

		let graphics_queue_handle = device.graphics_queue();

		let render_command_buffer = context.queue(graphics_queue_handle).create_command_buffer(Some("Render"));
		let render_finished_synchronizer = context.create_synchronizer(Some("Render Finisished"), true);
		let frame_counter = metrics
			.register(MetricKind::Gpu, "frame")
			.map(|metric| (context.create_counter(Some("Frame"), ghi::CounterKind::Timing), metric));

		let renderer = Renderer {
			context,

			started_frame_count: 0,

			sinks: SmallVec::with_capacity(16),
			main_window: None,
			app: None,
			acquisitions: (0, SmallVec::with_capacity(16)),
			present_interval: None,
			unattended,
			motion: crate::accessibility::MotionPreference::Full,
			swapchain_images,
			sink_cameras: SmallVec::with_capacity(16),
			cameras: SmallVec::with_capacity(16),
			scenes: smallvec::smallvec![SceneLighting::default()],
			shown_transforms: ShownTransforms::new(world),

			render_targets: RenderTargets::new(),
			resource_updates: None,

			pass_nodes: SmallVec::with_capacity(64),
			registrations: SmallVec::with_capacity(16),
			window_graphs: SmallVec::new(),
			fusions: FusionCatalog::Unread,
			fusion_enabled,
			resource_manager: None,
			scene_background: None,
			sink_tails: SmallVec::with_capacity(16),
			pending_sink_initializations: SmallVec::with_capacity(16),
			configuration: render_pass_configuration,
			pending_configuration: VecDeque::new(),
			debug_views: DebugViewRegistry::new(debug_view_settings, debug_views),
			scene_debug_views: SmallVec::new(),
			debug_view_settings,
			debug_view_configuration,
			pending_debug_view_configuration: VecDeque::new(),

			pipeline_managers: SmallVec::with_capacity(8),
			pipeline_compilation_client,
			pipeline_compilation_manager,

			graphics_queue_handle,

			render_command_buffer,
			render_finished_synchronizer,
			defer_first_frame_sink_setup,
			redraw_requested: true,

			metrics,
			frame_counter,
			scene_counters: SmallVec::new(),
			stage_counters: SmallVec::new(),

			pipeline_cache_path,
		};
		(renderer, pipeline_compilation_servers)
	}

	/// Creates the counter that times one node of `sink` and registers the metric it reports to, named by
	/// [`gpu_metric_name`].
	fn create_gpu_counter(&mut self, kind: &str, name: &str, sink_id: SinkId) -> Option<GpuCounter> {
		let metric_name = gpu_metric_name(kind, name, sink_id);
		let metric = self.metrics.register(MetricKind::Gpu, &metric_name)?;
		Some((
			self.context.create_counter(Some(&metric_name), ghi::CounterKind::Timing),
			metric,
		))
	}

	/// Registers a `stage.<name>` metric for every counter a node of `sink` created through its builder, as
	/// [`RenderPassBuilder::take_gpu_counters`] hands them over, so [`Self::publish_gpu_metrics`] reports their times.
	/// A counter past the metric capacity keeps measuring unreported.
	fn adopt_stage_counters(&mut self, counters: Vec<(String, ghi::CounterHandle)>, sink_id: SinkId) {
		for (name, counter) in counters {
			if let Some(metric) = self
				.metrics
				.register(MetricKind::Gpu, &gpu_metric_name("stage", &name, sink_id))
			{
				self.stage_counters.push((counter, metric));
			}
		}
	}

	/// Registers the debug views a node declared, as [`RenderPassBuilder::take_debug_views`] hands them over, under
	/// `name`, the pass or manager name `render.debug.view.<name>.<view>` selects them by, and returns the index the
	/// node's shown views are read by.
	fn register_debug_views(&mut self, name: &str, views: Option<&'static [&'static str]>) -> Option<usize> {
		let index = self.debug_views.register(name, views?);
		self.debug_view_configuration.declare(self.debug_views.parameters());
		Some(index)
	}

	/// Reports the GPU time every counter measured in `frame`, now that the frame completed.
	fn publish_gpu_metrics(&self, frame: u64) {
		let counters = self
			.frame_counter
			.iter()
			.chain(self.scene_counters.iter().map(|(_, _, counter)| counter))
			.chain(self.stage_counters.iter())
			.chain(self.pass_nodes.iter().filter_map(|node| node.counter.as_ref()));
		for (counter, metric) in counters {
			if let Some(duration) = self.context.counter_duration(*counter) {
				self.metrics.set_gpu(frame, *metric, duration);
			}
		}
		self.metrics.complete_frame(frame);
	}

	/// Connects the renderer to the resource manager it finds fusions in and whose development rebakes rebuild its
	/// pipelines.
	///
	/// When the first window opens, the renderer reads the fusions in the resource store from it. In debug builds it
	/// also listens for replaced resources and recompiles the pipelines built from them. Call it in any order relative
	/// to adding pipeline managers and render passes. `crate::application::graphics::GraphicsApplication::new` calls
	/// it for you.
	///
	/// Returns the proof that the renderer recompiles pipelines whose resources a rebake replaces. Pass it to each
	/// [`PipelineManagerServer::run`], so the servers compile from stored resources while fresh ones bake.
	pub fn set_resource_manager(
		&mut self,
		resource_manager: &EntityHandle<ResourceManager>,
	) -> resource_management::resource::Refreshes {
		self.resource_manager = Some(resource_manager.clone());
		let resource_updates = resource_manager.resource_updates();
		let refreshes = resource_updates.refreshes();
		self.resource_updates = Some(resource_updates);
		refreshes
	}

	/// Registers a scene pipeline manager with the renderer.
	///
	/// The renderer calls [`PipelineManager::prepare`] once per frame before it
	/// records scene commands. A manager should drain resident loader events there
	/// before it builds draws.
	///
	/// Next, add post-scene passes with
	/// [`Self::add_render_pass`] or create a window with
	/// [`Self::create_window`].
	pub fn add_pipeline_manager(&mut self, scene: SceneId, mut pipeline_manager: impl PipelineManager + 'static) {
		assert!(
			scene.index() < self.scenes.len(),
			"Scene pipeline names an unknown scene. The most likely cause is a scene id from another renderer. Install scene pipelines for `SceneId::WORLD` or a scene `Renderer::create_scene` returned."
		);
		let pipeline_manager_id = self.pipeline_managers.len();
		// Sinks of the scene that already exist get the manager's state now; deferred sinks get it when they
		// initialize.
		let sinks: SmallVec<[SinkId; 16]> = self
			.sink_cameras
			.iter()
			.map(|shown| shown.sink)
			.filter(|sink_id| !self.pending_sink_initializations.contains(sink_id) && scene_of(&self.sinks, *sink_id) == scene)
			.collect();
		for sink_id in sinks {
			self.create_manager_sink(&mut pipeline_manager, pipeline_manager_id, sink_id);
		}

		self.pipeline_managers.push((scene, Box::new(pipeline_manager)));
	}

	/// Adds a scene with no scene pipelines, sun, or fog, and returns its id.
	///
	/// Next, install its scene pipelines with [`Self::add_pipeline_manager`] and show it with
	/// [`Self::create_render_image`].
	pub fn create_scene(&mut self, scope: &MessageScope) -> SceneId {
		self.shown_transforms.follow(scope);
		self.scenes.push(SceneLighting::default());
		SceneId::new(self.scenes.len() - 1)
	}

	/// Starts the builder for one node of a sink's graph; `place` says where the node stands relative to the sink's
	/// terminal pass.
	fn sink_builder(&mut self, sink_id: SinkId, node: RenderNode, place: MainPlace) -> RenderPassBuilder<'_> {
		let final_target = self.final_target(sink_id);
		RenderPassBuilder::new(
			&mut self.context,
			self.graphics_queue_handle,
			&mut self.render_targets,
			sink_id,
			final_target,
			self.pipeline_compilation_client.clone(),
			node,
			place,
			self.debug_view_settings,
		)
	}

	/// Lets one scene pipeline manager create its persistent state for a sink and records the targets it uses.
	///
	/// The scene background builds its pass for the sink with the manager's builder when the manager asks for one, and
	/// its environment for the sink's scene when the scene has none yet, so their targets and counters belong to the
	/// manager's node.
	fn create_manager_sink(
		&mut self,
		pipeline_manager: &mut dyn PipelineManager,
		pipeline_manager_id: PipelineManagerId,
		sink_id: SinkId,
	) {
		let scene = scene_of(&self.sinks, sink_id);
		let background = self.scene_background;
		// The registrations step aside while the builder borrows `self`.
		let mut registrations = std::mem::take(&mut self.registrations);
		let mut builder = self.sink_builder(sink_id, RenderNode::Scene(pipeline_manager_id), MainPlace::Before);
		pipeline_manager.create_sink(sink_id, &mut builder);
		if let Some(background) = background.map(|index| registrations[index].background()) {
			if builder.asks_for_scene_background() {
				background.create_pass(pipeline_manager_id, sink_id, &mut builder);
			}
			background.create_environment(scene, &mut builder);
		}
		builder.record_node();
		let stage_counters = builder.take_gpu_counters();
		let debug_views = builder.take_debug_views();
		self.registrations = registrations;
		if let Some(index) = self.register_debug_views(pipeline_manager.name(), debug_views) {
			if self.scene_debug_views.len() <= pipeline_manager_id {
				self.scene_debug_views.resize(pipeline_manager_id + 1, None);
			}
			self.scene_debug_views[pipeline_manager_id] = Some(index);
		}
		self.adopt_stage_counters(stage_counters, sink_id);
		if let Some(counter) = self.create_gpu_counter("scene", pipeline_manager.name(), sink_id) {
			self.scene_counters.push((pipeline_manager_id, sink_id, counter));
		}
	}

	fn initialize_scene_sink(&mut self, sink_id: SinkId) {
		// Every manager builds through `self`, so the list steps aside while they do.
		let scene = scene_of(&self.sinks, sink_id);
		let mut pipeline_managers = std::mem::take(&mut self.pipeline_managers);
		for (pipeline_manager_id, (manager_scene, pipeline_manager)) in pipeline_managers.iter_mut().enumerate() {
			if *manager_scene == scene {
				self.create_manager_sink(&mut **pipeline_manager, pipeline_manager_id, sink_id);
			}
		}
		self.pipeline_managers = pipeline_managers;

		self.add_post_scene_render_passes_for_sink(sink_id);
	}

	/// Returns the player's motion preference, as [`Self::set_motion`] last set it.
	pub fn motion(&self) -> crate::accessibility::MotionPreference {
		self.motion
	}

	/// Sets the player's motion preference, which every sink carries to its passes from the next frame on, so passes
	/// that draw motion, such as motion blur, draw none while it is reduced.
	pub fn set_motion(&mut self, motion: crate::accessibility::MotionPreference) {
		if self.motion != motion {
			self.motion = motion;
			self.redraw_requested = true;
		}
	}

	/// Asks for a new frame when the application changed something the renderer cannot observe itself.
	///
	/// This only matters with the `render-on-demand` application parameter: scene pipelines do not report their
	/// changes, so call this after moving cameras or scene objects. UI renders and window events request frames
	/// on their own.
	pub fn request_redraw(&mut self) {
		self.redraw_requested = true;
	}

	/// Reports whether the next frame would show something the last presented frame does not.
	///
	/// Render passes adopt their pending inputs while answering, so call this after the tick published them.
	pub(crate) fn needs_frame(&mut self) -> bool {
		let mut needs_frame =
			self.redraw_requested || !self.pending_sink_initializations.is_empty() || self.unbuilt_window_graph().is_some();
		// Ask every registration so each adopts its inputs this tick, even when an earlier one already answered.
		for registration in &mut self.registrations {
			needs_frame |= registration.installed().needs_frame();
		}
		needs_frame
	}

	/// Samples the transforms published by the simulation step that ended at `time.elapsed()` and lasted `time.delta()`.
	pub(crate) fn step(&mut self, time: crate::simulation::time::Time) {
		self.shown_transforms.step(time);
	}

	/// Returns the shown transforms resolved for the latest frame, or adopted for the current tick.
	pub(crate) fn shown_transforms(&self) -> &ShownTransforms {
		&self.shown_transforms
	}

	/// Adopts transforms published outside a step and starts scene resource requests before window setup or frame
	/// preparation borrows the context.
	pub(crate) fn update(&mut self) {
		self.shown_transforms.adopt();
		for (_, pipeline_manager) in &mut self.pipeline_managers {
			pipeline_manager.update(&self.shown_transforms);
		}
	}

	/// Returns whether any window holds an acquired swapchain image for the current frame.
	///
	/// When this is `false` after [`Self::acquire_swapchain_images`], nothing blocked on the presentation engine
	/// and the caller must pace the tick itself. Windows that cannot be seen hold no image.
	pub(crate) fn presents_this_frame(&self) -> bool {
		self.frame_acquired(self.started_frame_count)
	}

	/// Returns whether any window held an acquired swapchain image in `frame`, the current or the last submitted one.
	///
	/// A frame that acquired nothing rendered no sink, so its pass and scene counters measured nothing.
	pub(crate) fn frame_acquired(&self, frame: u64) -> bool {
		self.acquisitions.0 == frame
			&& self
				.acquisitions
				.1
				.iter()
				.any(|sink_frame| matches!(sink_frame, SinkFrame::Acquired(..)))
	}

	/// Prepares a frame by invoking the configured render passes.
	///
	/// The renderer skips every window that has no usable swapchain image, such as a zero-sized one, and every
	/// window that cannot be seen and no screenshot captures. It returns the frame that
	/// every screenshot readback comes from, and one readback result per request
	/// in request order. `frame_interval` is the time since the previous frame; every sink carries it to the
	/// passes that simulate exposure over time.
	// Keep the frame transaction contiguous so recording, presentation, and screenshot transfers stay ordered.
	// Swapchain acquisition happens before this call (see `acquire_swapchain_images`) so the tick can pace on it, or
	// on the drawable wait at submission where the backend defers it.
	#[allow(clippy::excessive_nesting, clippy::too_many_lines)]
	pub(crate) fn prepare(
		&'_ mut self,
		display_time: crate::simulation::time::MediaTime,
		frame_allocator: &bumpalo::Bump,
		alley: &mut crate::core::execution::alley::Alley,
		screenshot_requests: &[(usize, &ScreenshotCapture)],
		time: crate::simulation::time::MediaTime,
		frame_interval: crate::simulation::time::MediaTime,
	) -> (u64, Vec<Result<ghi::TextureReadback, RendererScreenshotError>>) {
		let _span = debug_span!(
			"Renderer::prepare",
			frame = self.started_frame_count,
			sinks = self.sinks.len()
		)
		.entered();

		self.shown_transforms.resolve(display_time);

		let Some(_) = self.sinks.iter().flatten().next() else {
			log::debug!("No window or render image is open. Skipping rendering!");
			let screenshots = screenshot_requests
				.iter()
				.map(|_| Err(RendererScreenshotError::SinkNotFound))
				.collect();
			return (self.started_frame_count, screenshots);
		};
		// Acquire here when nothing was hoisted to the start of the tick, for windows adopted since, and for hidden
		// windows a screenshot captures.
		self.acquire_swapchain_images(|sink| screenshot_requests.iter().any(|(captured, _)| *captured == sink));
		self.redraw_requested = false;

		// Sinks wait for the fusion catalog, and deferred sinks also for the first frame to be presented.
		if (self.started_frame_count > 0 || !self.defer_first_frame_sink_setup)
			&& !self.pending_sink_initializations.is_empty()
			&& self.fusions_planned()
		{
			for sink_id in std::mem::take(&mut self.pending_sink_initializations) {
				self.initialize_scene_sink(sink_id);
			}
		}
		self.build_window_graphs();
		// Queued render-pass configuration applies after passes exist and before they prepare frame work.
		let configuration = &self.configuration;
		let pending_configuration = &mut self.pending_configuration;
		let registrations = &mut self.registrations;
		apply_render_pass_configuration(configuration, pending_configuration, |name, state| {
			set_render_pass_state(registration_states(registrations), name, state)
		});
		if apply_debug_view_configuration(
			&self.debug_view_configuration,
			&mut self.pending_debug_view_configuration,
			&mut self.debug_views,
		) {
			self.redraw_requested = true;
		}
		// Slots a view holds get the sink extent this frame; the rest stay tiny.
		let debug_slots_taken = self.debug_views.taken();

		// Resolve names outside command recording so the hot path only compares pass IDs and transfers handles.
		let screenshot_captures = screenshot_requests
			.iter()
			.map(|(sink, capture)| self.resolve_screenshot_capture(*sink, capture))
			.collect::<Vec<_>>();

		let mut queue = self.context.queue(self.graphics_queue_handle);
		let frame = ghi::submission::queue::FrameRequest::new_in(
			self.started_frame_count,
			self.render_finished_synchronizer,
			&frame_allocator,
		);

		self.started_frame_count += 1;

		let swapchains = &self.acquisitions.1;
		let submitted_frame = self.started_frame_count - 1;
		// A capture that failed to resolve keeps its error; the others get a transfer where their point records.
		let mut screenshot_transfers = screenshot_captures
			.iter()
			.map(|capture| capture.err().map(Err))
			.collect::<Vec<_>>();
		let scene_counters = &self.scene_counters;
		let frame_counter = self.frame_counter;
		let transforms = &self.shown_transforms;
		let mut completed_frame = None;

		{
			let _span = debug_span!("Renderer::queue_execute").entered();
			queue.execute(Some(frame), &[], self.render_finished_synchronizer, |execution| {
				completed_frame = execution.completed_frame();
				if let Some(resource_updates) = &self.resource_updates {
					while let Some(update) = resource_updates.read() {
						self.pipeline_compilation_client.resource_updated(update.id());
					}
				}
				self.pipeline_compilation_manager.publish(execution.frame().expect(
					"Frame is required to publish compiled pipelines. The most likely cause is that Renderer::prepare called Queue::execute without a frame request.",
				));

				let prepare_frame_work = debug_span!("Renderer::prepare_frame_work").entered();
				let frame = execution.frame().expect(
					"Frame is required to prepare renderer frame work. The most likely cause is that Renderer::render called Queue::execute without a frame request.",
				);
				let mut sinks: SmallVec<[Sink; 16]> = SmallVec::new();

				// Every feature brings its shared state up to date before any of its passes answers or prepares, so a
				// setting such as the render scale reaches this frame's sinks.
				for registration in &mut self.registrations {
					registration.installed().update();
				}

				{
					let _span = debug_span!("Renderer::build_sinks", cameras = self.cameras.len()).entered();
					for SinkCamera {
						sink: sink_id,
						camera: camera_handle,
						last_shown,
					} in self.sink_cameras.iter_mut()
					{
						// A frame continues the sink's history only after a frame of the same camera, and only while that
						// camera moved rather than jumped: a placement, such as a sequence seek's, is a cut too.
						let history_continues = *last_shown == Some(*camera_handle) && !transforms.placed(*camera_handle);
						// A sink that skips this frame has no history to continue in its next one.
						*last_shown = None;
						let (pose, extent) = match swapchains[*sink_id] {
							SinkFrame::Acquired(_, extent, _, pose) => (pose, extent),
							SinkFrame::Image(extent, _) => (None, extent),
							_ => continue,
						};
						let Some((_, camera)) = self.cameras.iter().find(|(handle, _)| handle == camera_handle) else {
							continue;
						};
						*last_shown = Some(*camera_handle);

						let shown = |handle: Handle| transforms.get(handle).cloned().unwrap_or_default();
						// An XR view renders from the pose its image was acquired for, with the camera as the tracking space.
						let view = match pose {
							Some(pose) => crate::rendering::make_xr_view_from_camera(camera, &shown(*camera_handle), &pose),
							None => make_perspective_view_from_camera(camera, &shown(*camera_handle), extent),
						};
						let scene = scene_of(&self.sinks, *sink_id);
						let lighting = &self.scenes[scene.index()];
						let sink = Sink::new(view, extent, *sink_id)
							.with_camera(*camera_handle)
							.with_history(history_continues)
							.with_scene(scene)
							.with_exposure_scale(camera.exposure_scale())
							.with_auto_exposure(camera.auto_exposure())
							.with_detail_level(camera.detail_level())
							.with_lens(camera.f_number(), camera.focus_distance(), camera.sensor_height())
							.with_frame_interval(frame_interval)
							.with_motion(self.motion)
							.with_sun(lighting.sun_light.as_ref().map(|(handle, light)| Sun::new(light, &shown(*handle))))
							.with_fog(lighting.fog);
						let registrations = &self.registrations;
						let mut samples_lens = false;
						let mut jitters_view = false;
						// The narrowest bounds of every pass that blurs by the lens, so shading never coarsens past any of them.
						let mut lens_blur: Option<[f32; 2]> = None;
						// The weakest smear of every pass that blurs by motion, for the same reason.
						let mut motion_blur: Option<crate::rendering::MotionBlurReach> = None;
						// Every overlay hides its share of the scene, in pass order while the rectangles fit.
						let mut coverage = crate::rendering::ScreenCoverage::default();
						// Scene pipelines write only the targets an enabled pass reads.
						let mut read_targets = crate::rendering::TargetSet::default();
						// The scene renders at the scale the enabled upscaling pass asks for; any other pass asks for 1.
						let mut render_scale = 1.0f32;
						// A pass that meters the scene replaces the exposure of a camera that adapts; the last one in
						// graph order wins.
						let mut metered_exposure: Option<f32> = None;
						for node in self.pass_nodes.iter().filter(|node| node.sink == *sink_id) {
							let hints = node.hints(registrations);
							samples_lens |= hints.samples_lens;
							jitters_view |= hints.jitters_view;
							if let Some([other_low, other_high]) = hints.lens_blur {
								lens_blur = Some(match lens_blur {
									Some([low, high]) => [low.min(other_low), high.min(other_high)],
									None => [other_low, other_high],
								});
							}
							if let Some(other) = hints.motion_blur {
								motion_blur = Some(match motion_blur {
									Some(reach) => crate::rendering::MotionBlurReach {
										shutter: reach.shutter.min(other.shutter),
										max_radius: reach.max_radius.min(other.max_radius),
									},
									None => other,
								});
							}
							coverage.extend(&hints.coverage);
							render_scale = render_scale.min(hints.render_scale);
							metered_exposure = hints.metered_exposure.or(metered_exposure);
							if node.state(registrations) == RenderPassState::Enabled {
								read_targets = read_targets.union(node.reads);
							}
						}
						// A camera that keeps its own exposure ignores a meter's last reading, so turning adaptation off
						// takes effect in the same frame.
						let exposure_scale = metered_exposure
							.filter(|_| camera.auto_exposure().is_some())
							.unwrap_or(camera.exposure_scale());
						let sink = sink
							.with_exposure_scale(exposure_scale)
							.with_read_targets(read_targets)
							.with_lens_blur(lens_blur)
							.with_motion_blur(motion_blur)
							.with_coverage(coverage)
							.with_render_scale(render_scale);
						let sink = if samples_lens {
							sink.with_lens_sample(lens_sample(self.started_frame_count))
						} else {
							sink
						};
						let jitter = jitters_view.then(|| jitter_offset(self.started_frame_count, render_scale));
						sinks.push(sink.with_jitter(jitter.unwrap_or_default()));
					}
					// A window with its own graph shows no scene, so its sink has no camera and an identity view.
					for sink_id in &self.window_graphs {
						let SinkFrame::Acquired(_present_key, extent, _swapchain, _) = swapchains[*sink_id] else {
							continue;
						};
						sinks.push(
							Sink::new(View::identity(), extent, *sink_id)
								.with_frame_interval(frame_interval)
								.with_motion(self.motion),
						);
					}
				}
				// Each scene's sinks lie next to each other, in creation order, so every scene pipeline takes the run of
				// its own scene, whose first sink leads its frame-wide work.
				sinks.sort_by_key(|sink| scene_of(&self.sinks, sink.index()).index());

				{
					let _span = debug_span!("Renderer::resize_render_targets", sinks = sinks.len()).entered();
					for sink in &sinks {
						// A render image follows its sink's extent like the sink's own targets do.
						if let SinkFrame::Image(_, image) = swapchains[sink.index()] {
							frame.resize_image(image.into(), sink.output_extent());
						}
						// Targets before the upscaling pass follow the render extent, and the rest the output extent.
						let extents = SinkExtents {
							render: sink.render_extent(),
							output: sink.output_extent(),
						};
						// Resize the sink's images to their extent, divided for reduced-resolution targets.
						for (image, extent) in self.render_targets.get_images_for_sink(sink.index(), extents, debug_slots_taken) {
							frame.resize_image(image, extent);
						}
					}
				}

				// Each manager's sinks, the run of its scene, and its commands, indexed by manager, with the sink every
				// command records for.
				type ManagerCommands<'a> = (std::ops::Range<usize>, SmallVec<[(SinkId, RenderPassReturn<'a>); 16]>);
				let pipeline_manager_commands: SmallVec<[ManagerCommands<'_>; 16]> = {
					let _span = debug_span!("Renderer::prepare_pipeline_managers").entered();
					let registrations = &mut self.registrations;
					let background = self.scene_background;
					let (debug_view_registry, scene_debug_views) = (&self.debug_views, &self.scene_debug_views);
					let sinks = &mut sinks;
					self.pipeline_managers
						.iter_mut()
						.enumerate()
						.map(|(pipeline_manager_id, (scene, pipeline_manager))| {
							let start = sinks.partition_point(|sink| scene_of(&self.sinks, sink.index()).index() < scene.index());
							let end = sinks.partition_point(|sink| scene_of(&self.sinks, sink.index()).index() <= scene.index());
							// The scene background is lent to the manager, which prepares it where it chooses.
							let (installed, state) = match background {
								Some(index) => {
									let registration = &mut registrations[index];
									let state = registration.state;
									(Some(registration.background()), state)
								}
								None => (None, RenderPassState::Enabled),
							};
							let mut scene_background = SceneBackgroundFrame::new(installed, state, pipeline_manager_id, *scene);
							// The manager's sinks carry the debug views it declared, in place, since each pass node sets its own.
							let shown = debug_view_registry.shown(scene_debug_views.get(pipeline_manager_id).copied().flatten());
							for sink in &mut sinks[start..end] {
								*sink = sink.with_debug_views(shown);
							}
							let commands = pipeline_manager.prepare(
								frame,
								&sinks[start..end],
								frame_allocator,
								transforms,
								alley,
								time,
								&mut scene_background,
							);
							(start..end, commands)
						})
						.collect()
				};

				// A list of render pass commands with their pass and sink indices and the counter that times them.
				let render_pass_commands: SmallVec<
					[([Option<RenderPassReturn>; 2], PassNodeId, SinkId, Option<GpuCounter>); 64],
				> = {
					let _span = debug_span!("Renderer::prepare_render_passes").entered();
					let registrations = &mut self.registrations;
					let debug_view_registry = &self.debug_views;
					self.pass_nodes
						.iter_mut()
						.enumerate()
						.filter_map(|(node_id, node)| {
							let sink = sinks.iter().find(|sink| sink.index() == node.sink)?;
							let sink = if node.at_output { sink.at_output() } else { *sink }
								.with_debug_views(debug_view_registry.shown(node.debug_views));
							let counter = node.counter;
							Some((
								node.prepare(registrations, frame, &sink, frame_allocator),
								node_id,
								sink.index(),
								counter,
							))
						})
						.collect()
				};

				// The render targets each node uses first, per sink, so recording can give them new contents.
				let mut first_uses = SmallVec::<[(SinkId, FirstUse); 64]>::new();
				{
					let _span = debug_span!("Renderer::place_render_targets", sinks = sinks.len()).entered();
					for sink in &sinks {
						let extents = SinkExtents {
							render: sink.render_extent(),
							output: sink.output_extent(),
						};
						// The nodes that prepared no command leave `main` as it is, so their replacements for it are
						// placed as the `main` before them. This is why placement waits for every pass to prepare.
						let idle = render_pass_commands
							.iter()
							.filter(|(commands, _, of, _)| *of == sink.index() && commands.iter().all(Option::is_none))
							.map(|(_, node, ..)| self.pass_nodes[*node].node)
							.collect::<SmallVec<[RenderNode; 16]>>();
						// Targets whose uses do not overlap share memory, placed again only when an extent, a use, or
						// the idle nodes change.
						// A node that wrote through its stand-in for `main` has its replacement placed as the stand-in.
						let standing_in = self
							.pass_nodes
							.iter()
							.filter(|node| node.sink == sink.index() && node.hints(&self.registrations).writes_main_stand_in)
							.map(|node| node.node)
							.collect::<SmallVec<[RenderNode; 2]>>();
						if let Some(plan) = self.render_targets.plan(sink.index(), extents, &idle, &standing_in) {
							frame.place_image_group(plan.group, &plan.members);
							first_uses.extend(plan.first_uses.into_iter().map(|first_use| (sink.index(), first_use)));
						}
					}
				}

				// The tiling of the shown debug views records only while a view is shown.
				let tail_commands: SmallVec<[(Option<RenderPassReturn>, SinkId, RenderNode); 16]> = self
					.sink_tails
					.iter_mut()
					.filter_map(|(sink_id, tail)| {
						let sink = sinks.iter().find(|sink| sink.index() == *sink_id)?;
						Some(match tail {
							SinkTail::Presentation(copy) => {
								(copy.prepare(frame, sink, frame_allocator), *sink_id, RenderNode::Presentation)
							}
							SinkTail::DebugView(_) if debug_slots_taken == 0 => return None,
							SinkTail::DebugView(present) => (
								present.prepare(frame, sink, frame_allocator, debug_slots_taken),
								*sink_id,
								RenderNode::DebugView,
							),
						})
					})
					.collect();

				let present_keys = swapchains
					.iter()
					.filter_map(|sink_frame| match sink_frame {
						SinkFrame::Acquired(present_key, ..) => Some(*present_key),
						SinkFrame::Hidden | SinkFrame::Unusable | SinkFrame::Removed | SinkFrame::Image(..) => None,
					})
					.collect::<SmallVec<[ghi::PresentKey; 16]>>();
				drop(prepare_frame_work);

				execution.record_with_present_keys(self.render_command_buffer, &present_keys, |command_buffer_recording| {
					let _span = debug_span!("Renderer::record_commands", sinks = sinks.len()).entered();
					if let Some((counter, _)) = frame_counter {
						command_buffer_recording.start_counter(counter);
					}
					{
						let _span = debug_span!("Renderer::record_pipeline_manager_commands").entered();
						for (pipeline_manager_id, (scene_sinks, commands)) in pipeline_manager_commands.iter().enumerate() {
							for sink in &sinks[scene_sinks.clone()] {
								let command = commands
									.iter()
									.find_map(|(sink_id, command)| (*sink_id == sink.index()).then_some(*command));
								let node = RenderNode::Scene(pipeline_manager_id);
								let counter = scene_counters.iter().find_map(|(manager, sink_id, counter)| {
									(*manager == pipeline_manager_id && *sink_id == sink.index()).then_some(counter.0)
								});
								record_node(command_buffer_recording, &first_uses, sink.index(), node, &[command], counter);
							}
						}
					}

					let at = CapturePoint::AfterScene;
					record_captures(command_buffer_recording, &screenshot_captures, &mut screenshot_transfers, at);

					{
						let _span = debug_span!("Renderer::record_render_pass_commands").entered();
						// Render images finish before any window records its passes, so a window's pass that reads one
						// reads this frame's picture.
						let in_phase = |sink: SinkId, images: bool| matches!(swapchains[sink], SinkFrame::Image(..)) == images;
						// Overlays that draw over a sink's final target record after the node or copy that fills it.
						for (images, over) in [(true, false), (true, true), (false, false), (false, true)] {
							for (commands, render_pass_id, sink, counter) in render_pass_commands
								.iter()
								.filter(|(_, node, sink, _)| in_phase(*sink, images) && self.pass_nodes[*node].node.is_over() == over)
							{
								let node = self.pass_nodes[*render_pass_id].node;
								let counter = counter.as_ref().map(|(counter, _)| *counter);
								record_node(command_buffer_recording, &first_uses, *sink, node, commands, counter);
								let at = CapturePoint::AfterPass(*render_pass_id);
								record_captures(command_buffer_recording, &screenshot_captures, &mut screenshot_transfers, at);
							}
							// The presentation copy fills the final target before the overlays; the debug views tile over
							// everything.
							let tails = tail_commands
								.iter()
								.filter(|(_, sink, node)| in_phase(*sink, images) && (*node == RenderNode::DebugView) == over);
							for (command, sink, node) in tails {
								record_node(command_buffer_recording, &first_uses, *sink, *node, &[*command], None);
							}
						}
					}

					// Final captures remain after every pass; duplicate requests receive independent transfer handles.
					let at = CapturePoint::Final;
					record_captures(command_buffer_recording, &screenshot_captures, &mut screenshot_transfers, at);
					if let Some((counter, _)) = frame_counter {
						command_buffer_recording.end_counter(counter);
					}
				});

				present_keys
			});
		}
		if let Some(completed_frame) = completed_frame {
			self.publish_gpu_metrics(completed_frame.frame_index());
		}

		if screenshot_transfers.iter().any(|transfer| matches!(transfer, Some(Ok(_)))) {
			self.context.wait_for_synchronizer(self.render_finished_synchronizer);
		}

		let screenshots = screenshot_transfers
			.into_iter()
			.map(|transfer| {
				let handle = transfer.unwrap_or(Err(RendererScreenshotError::SinkUnavailable))?;
				self.context.get_image_data(handle).map_err(RendererScreenshotError::Transfer)
			})
			.collect();
		(submitted_frame, screenshots)
	}

	/// Resolves a screenshot destination against immutable sink-local pass metadata.
	fn resolve_screenshot_capture(
		&self,
		sink: usize,
		capture: &ScreenshotCapture,
	) -> Result<ResolvedScreenshotCapture, RendererScreenshotError> {
		if self.sinks.get(sink).is_none_or(Option::is_none) {
			return Err(RendererScreenshotError::SinkNotFound);
		}
		let resolved = |at, target| ResolvedScreenshotCapture {
			at,
			target,
			previous_frame: false,
		};
		let (pass, target) = match capture {
			ScreenshotCapture::FinalSwapchain => {
				// The frame's acquisitions are decided before captures resolve.
				let target = match self.acquisitions.1[sink] {
					SinkFrame::Acquired(_, _, swapchain, _) => ghi::ImageOrSwapchain::Swapchain(swapchain),
					SinkFrame::Image(_, image) => image.into(),
					SinkFrame::Hidden | SinkFrame::Unusable | SinkFrame::Removed => {
						return Err(RendererScreenshotError::SinkUnavailable);
					}
				};
				return Ok(resolved(CapturePoint::Final, target));
			}
			ScreenshotCapture::SceneTarget { target } => {
				// A target the scene does not use gets its contents later, after its memory served other targets.
				let image = self
					.render_targets
					.get(target, sink)
					.filter(|_| self.render_targets.holds_scene_output(target, sink))
					.map(|(image, _)| image)
					.ok_or(RendererScreenshotError::TargetNotWritten)?;
				return Ok(resolved(CapturePoint::AfterScene, image.into()));
			}
			ScreenshotCapture::PreviousSceneTarget { target } => {
				return match self.render_targets.history(target, sink) {
					// No pass writes the previous frame's copy, so any point in the frame reads the same data.
					Some(image) => Ok(ResolvedScreenshotCapture {
						previous_frame: true,
						..resolved(CapturePoint::AfterScene, image.into())
					}),
					None if self.render_targets.get(target, sink).is_some() => Err(RendererScreenshotError::TargetHasNoHistory),
					None => Err(RendererScreenshotError::TargetNotWritten),
				};
			}
			ScreenshotCapture::AfterPass { pass, target } => (pass, target),
		};
		let mut matches = self
			.pass_nodes
			.iter()
			.enumerate()
			.filter(|(_, node)| node.sink == sink && node.work.name(&self.registrations) == pass);
		let Some((pass_id, render_pass)) = matches.next() else {
			return Err(RendererScreenshotError::PassNotFound);
		};
		if matches.next().is_some() {
			return Err(RendererScreenshotError::PassAmbiguous);
		}
		let target = render_pass
			.writable_targets
			.iter()
			.rev()
			.find_map(|(name, image)| (name == target).then_some(*image))
			.ok_or(RendererScreenshotError::TargetNotWritten)?;
		Ok(resolved(CapturePoint::AfterPass(pass_id), target))
	}

	/// Returns the queue frames record on, where setup work records its one-time uploads.
	pub fn graphics_queue(&self) -> ghi::QueueHandle {
		self.graphics_queue_handle
	}

	/// Borrows the render thread's GHI context for setup work that must run before the first frame.
	pub fn context_mut(&mut self) -> &mut ghi::implementation::Context {
		&mut self.context
	}

	/// Returns a client for requesting renderer-owned asynchronous pipelines.
	pub fn pipeline_manager_client(&self) -> crate::rendering::PipelineManagerClient {
		self.pipeline_compilation_client.clone()
	}

	/// Closes the window created with `handle`: destroys its swapchain, closes its native window, and stops rendering
	/// its sink. Other windows keep their sinks. Removing a window that isn't open does nothing.
	///
	/// The GPU waits for the frames in flight first. The sink's passes drop, and its render targets stay allocated until
	/// the renderer drops.
	pub fn remove_window(&mut self, handle: Handle) {
		let Some(sink_id) = self.sink_of(handle) else {
			return;
		};
		let Some(SinkTarget::Window { window, swapchain, .. }) =
			self.sinks[sink_id].take_if(|target| matches!(target, SinkTarget::Window { .. }))
		else {
			return;
		};
		self.forget_sink(sink_id);
		// The swapchain goes before its window, since destroying its surface may still talk to the window.
		self.context.destroy_swapchain(swapchain);
		if let Some(app) = &mut self.app {
			app.destroy_window(window);
		}
	}

	/// Stops rendering the render image created with `handle`. Removing a render image that isn't open does nothing.
	///
	/// The sink's passes drop, and the image and the sink's render targets stay allocated until the renderer drops.
	pub fn remove_render_image(&mut self, handle: Handle) {
		if let Some(sink_id) = self.sink_of(handle)
			&& self.sinks[sink_id]
				.take_if(|target| matches!(target, SinkTarget::Image { .. }))
				.is_some()
		{
			self.forget_sink(sink_id);
		}
	}

	/// Resizes the render image created with `handle` to `extent` pixels from the next frame on.
	///
	/// A handle that names no open render image is logged and left out.
	pub fn set_render_image_extent(&mut self, handle: Handle, extent: Extent) {
		let sink_id = self.sink_of(handle);
		let Some(SinkTarget::Image { extent: current, .. }) = sink_id.and_then(|sink_id| self.sinks[sink_id].as_mut()) else {
			log::warn!(
				"The render image was not resized. The most likely cause is a handle that names no open render image, or one the renderer hasn't opened yet. Send the change after the renderer answered with `RenderImageReady`."
			);
			return;
		};
		*current = extent;
		// A frame this tick already decided renders at the new extent too.
		if let Some(SinkFrame::Image(decided, _)) = sink_id.and_then(|sink_id| self.acquisitions.1.get_mut(sink_id)) {
			*decided = extent;
		}
		self.redraw_requested = true;
	}

	/// Forgets every reference to the sink `sink_id`, whose target was taken out, so no frame
	/// renders it again.
	fn forget_sink(&mut self, sink_id: SinkId) {
		// A sink decided at the start of this tick must not be rendered or presented.
		if let Some(sink_frame) = self.acquisitions.1.get_mut(sink_id) {
			*sink_frame = SinkFrame::Removed;
		}
		self.sink_cameras.retain(|shown| shown.sink != sink_id);
		self.window_graphs.retain(|sink| *sink != sink_id);
		self.pending_sink_initializations.retain(|sink| *sink != sink_id);
		// Every feature drops what it built for the sink, and the window's own registrations reach nothing now.
		for registration in &mut self.registrations {
			registration.installed().remove_sink(sink_id);
		}
		self.redraw_requested = true;
	}

	/// The handle of the open window whose native window is `id`, which window events name.
	pub fn window_handle(&self, id: ghi::platform::window::WindowId) -> Option<Handle> {
		self.open_windows()
			.find_map(|(_, window, handle)| (window == id).then_some(handle))
	}

	/// The native window id of the open window created with `handle`, which its window events carry.
	pub fn window_id(&self, handle: Handle) -> Option<ghi::platform::window::WindowId> {
		self.open_windows()
			.find_map(|(_, window, open)| (open == handle).then_some(window))
	}

	/// The handle of the main window: the first one opened, while it's open.
	pub fn main_window(&self) -> Option<Handle> {
		self.sinks.get(self.main_window?)?.as_ref().map(SinkTarget::handle)
	}

	/// The sink of the open window or render image created with `handle`.
	fn sink_of(&self, handle: Handle) -> Option<SinkId> {
		self.sinks
			.iter()
			.position(|target| target.as_ref().is_some_and(|target| target.handle() == handle))
	}

	/// Whether any window is open.
	pub(crate) fn has_windows(&self) -> bool {
		self.open_windows().next().is_some()
	}

	/// Every open window with its sink.
	fn open_windows(&self) -> impl Iterator<Item = (SinkId, ghi::platform::window::WindowId, Handle)> {
		self.sinks
			.iter()
			.enumerate()
			.filter_map(|(sink_id, target)| match target.as_ref()? {
				SinkTarget::Window { window, handle, .. } => Some((sink_id, *window, *handle)),
				SinkTarget::Image { .. } | SinkTarget::XrView { .. } => None,
			})
	}

	/// The final target of the open sink `sink_id`, which its terminal pass writes: its window's or XR view's swapchain,
	/// or its render image.
	fn final_target(&self, sink_id: SinkId) -> MainRenderTarget {
		match self.sinks[sink_id].as_ref().expect("Only open sinks build passes.") {
			SinkTarget::Window { swapchain, .. } | SinkTarget::XrView { swapchain, .. } => {
				MainRenderTarget::new(ghi::ImageOrSwapchain::Swapchain(*swapchain), self.context.swapchain_format())
			}
			SinkTarget::Image { image, .. } => MainRenderTarget::new((*image).into(), self.context.swapchain_format()),
		}
	}

	/// Creates the swapchain and sink state for a window created with `handle`.
	///
	/// Next, create a camera with [`Self::create_camera`] and associate it with the
	/// sink through the application or world integration. Change its features later with
	/// [`Self::set_window_features`].
	pub fn create_window(&mut self, handle: Handle, window: Window) {
		let requested_features = window.features();
		let name = window.name();
		let extent = window.extent();
		let camera = window.camera();

		let mut features = ghi::platform::window::Features::empty();
		features.set(
			ghi::platform::window::Features::DECORATIONS,
			window.features().contains(window::Features::DECORATIONS),
		);
		features.set(
			ghi::platform::window::Features::CAPTURE_CURSOR,
			window.features().contains(window::Features::CAPTURE_CURSOR),
		);
		// An unseen window has no display refresh to wait for, so it presents immediately and the loop paces frames.
		// Beside an XR display, a window mirrors it: the display paces the loop, and a window that waited for its own
		// refresh would hold back every frame the display shows.
		let presentation_mode = if self.unattended {
			features |= ghi::platform::window::Features::BACKGROUND;
			ghi::PresentationModes::Inmediate
		} else if self.context.xr_display().is_some() {
			ghi::PresentationModes::Inmediate
		} else {
			ghi::PresentationModes::FIFO
		};

		// Connect on first use so headless renderers never touch the windowing system.
		let app = match &mut self.app {
			Some(app) => Ok(app),
			app => ghi::platform::window::App::new("main_window").map(|connected| app.insert(connected)),
		};
		let window = app.and_then(|app| {
			let window = app.create_window(name, extent, features)?;
			// The window may open at another size than asked, such as on a display of another scale.
			let handles = app.os_handles(window).ok_or("the window closed as it opened")?;
			Ok((window, handles, app.extent(window).unwrap_or(extent)))
		});

		match window {
			Ok((window, handles, window_extent)) => {
				// Tile passes write the swapchain as a render attachment on platforms with tile functions, so only
				// debug views (which tile through compute) or compute-backed tile platforms need `Storage`.
				let mut swapchain_uses = ghi::Uses::RenderTarget | ghi::Uses::TransferSource;
				if !self.context.supports_tile_functions() || self.debug_view_settings.enabled {
					swapchain_uses |= ghi::Uses::Storage;
				}
				let swapchain_handle = self.context.bind(
					ghi::context::SwapchainTarget::Window {
						handles: &handles,
						presentation_mode,
						desired_image_count: self.swapchain_images,
						fallback_extent: window_extent,
					},
					swapchain_uses,
				);
				if self.present_interval.is_some() {
					self.context.set_present_interval(swapchain_handle, self.present_interval);
				}

				let sink_id = self.sinks.len();
				self.sinks.push(Some(SinkTarget::Window {
					scene: SceneId::WORLD,
					window,
					swapchain: swapchain_handle,
					warned: false,
					handle,
					features: requested_features,
				}));
				self.main_window.get_or_insert(sink_id);
				if let Some(camera) = camera {
					self.open_scene_sink(sink_id, *camera);
				} else {
					// A window without a camera still closes the render graph.
					self.redraw_requested = true;
					self.start_fusion_catalog();
				}
			}
			Err(msg) => {
				log::error!(
					"Failed to create GHI window: {msg}. The most likely cause is missing platform graphics support or an incomplete environment setup. See {}.",
					crate::online_docs_url("use/setup/environment")
				);
			}
		}
	}

	/// Creates the image and sink state for a render image created with `handle`, and returns the image the sink's
	/// graph ends in.
	///
	/// The image has the swapchain format, so the passes that end a sink's graph write either alike, and is as large as
	/// the render image's extent. Every frame draws it before any
	/// window, so a window's pass can read it in the same frame. Next, show the returned image, resize it with
	/// [`Self::set_render_image_extent`], and stop it with [`Self::remove_render_image`].
	pub fn create_render_image(&mut self, handle: Handle, render_image: RenderImage) -> ghi::ImageHandle {
		let extent = render_image.extent();
		// The same uses as a window's swapchain, so every terminal pass writes either alike, and `Image` so a window's
		// pass can sample the picture.
		let image = self.context.build_image(
			ghi::resources::image::Builder::new(
				self.context.swapchain_format(),
				ghi::Uses::RenderTarget | ghi::Uses::Storage | ghi::Uses::TransferSource | ghi::Uses::Image,
			)
			.name("Render image")
			.extent(extent),
		);
		let scene = render_image.scene();
		assert!(
			scene.index() < self.scenes.len(),
			"Render image names an unknown scene. The most likely cause is a scene id from another application. Show `SceneId::WORLD` or a scene `GraphicsApplication::create_scene` returned."
		);
		let sink_id = self.sinks.len();
		self.sinks.push(Some(SinkTarget::Image {
			handle,
			scene,
			image,
			extent,
		}));
		self.open_scene_sink(sink_id, render_image.camera());
		image
	}

	/// Opens the XR display the device shows, one sink per view, each showing the world from `display`'s camera, and
	/// returns the controls its devices may report, so their input triggers can be registered.
	///
	/// Returns `None` and logs why when the device has no XR display or one is already open. Next, change its camera
	/// with [`Self::set_xr_camera`], and close it with [`Self::remove_xr_display`]; the graphics application drains its
	/// events every tick. See [XR displays](/docs/reference/xr#xr-displays).
	pub fn create_xr_display(&mut self, handle: Handle, display: XrDisplay) -> Option<&[ghi::platform::xr::Control]> {
		if self
			.sinks
			.iter()
			.flatten()
			.any(|target| matches!(target, SinkTarget::XrView { .. }))
		{
			log::warn!(
				"The XR display was not opened. The most likely cause is that one is already open. Change the open display's camera with `SetXrCamera` instead."
			);
			return None;
		}
		let Some(xr_display) = self.context.xr_display() else {
			log::warn!(
				"The XR display was not opened. The most likely cause is that the device has no XR runtime or headset. Set `render.ghi.features.xr` to `true`, start the runtime, and connect the headset."
			);
			return None;
		};
		for view in 0..xr_display.views.len() {
			let swapchain = self.context.bind(
				ghi::context::SwapchainTarget::XrView(view),
				ghi::Uses::RenderTarget | ghi::Uses::Storage | ghi::Uses::TransferSource,
			);
			let sink_id = self.sinks.len();
			self.sinks.push(Some(SinkTarget::XrView {
				handle,
				scene: SceneId::WORLD,
				swapchain,
			}));
			self.open_scene_sink(sink_id, display.camera());
		}
		Some(self.context.xr_controls())
	}

	/// Makes every view of the XR display created with `handle` follow `camera` from the next frame on.
	///
	/// A handle that names no open XR display is logged and left out.
	pub fn set_xr_camera(&mut self, handle: Handle, camera: Handle) {
		let views = self
			.sinks
			.iter()
			.enumerate()
			.filter(|(_, target)| matches!(target, Some(SinkTarget::XrView { handle: view, .. }) if *view == handle))
			.map(|(sink_id, _)| sink_id)
			.collect::<SmallVec<[SinkId; 2]>>();
		if views.is_empty() {
			log::warn!(
				"The XR display's camera was not changed. The most likely cause is a handle that names no open XR display. Send the change after the tick that created the display."
			);
			return;
		}
		for shown in &mut self.sink_cameras {
			if views.contains(&shown.sink) {
				shown.camera = camera;
			}
		}
		self.redraw_requested = true;
	}

	/// Stops rendering the XR display created with `handle`, destroying its view swapchains. Does nothing for any other
	/// handle.
	pub fn remove_xr_display(&mut self, handle: Handle) {
		for sink_id in 0..self.sinks.len() {
			let taken = self.sinks[sink_id]
				.take_if(|target| matches!(target, SinkTarget::XrView { handle: view, .. } if *view == handle));
			if let Some(SinkTarget::XrView { swapchain, .. }) = taken {
				self.context.destroy_swapchain(swapchain);
				self.forget_sink(sink_id);
			}
		}
	}

	/// Appends what the XR display did since the last call to `events`, sampled for the frame acquired last; see
	/// [`ghi::context::Context::poll_xr`]. Call it after [`Self::acquire_swapchain_images`].
	pub(crate) fn poll_xr(&mut self, events: &mut Vec<ghi::platform::xr::Event>) {
		self.context.poll_xr(events);
	}

	/// Sets an output of the XR display, such as `LeftHand.Vibration`; see [`ghi::context::Context::set_xr_output`].
	pub(crate) fn set_xr_output(&mut self, output: &str, value: ghi::platform::xr::ControlValue) -> bool {
		self.context.set_xr_output(output, value)
	}

	/// Shows `camera`'s scene on the new sink `sink_id` and closes the render graph, which the first sink does.
	fn open_scene_sink(&mut self, sink_id: SinkId, camera: Handle) {
		self.redraw_requested = true;
		// The first sink closes the render graph, so the fusions its steps group with can be read.
		self.start_fusion_catalog();
		self.sink_cameras.push(SinkCamera {
			sink: sink_id,
			camera,
			last_shown: None,
		});
		if (self.defer_first_frame_sink_setup && self.started_frame_count == 0) || !self.fusions_planned() {
			// The native window and swapchain can be presented before scene pipelines are created; this keeps
			// first-paint latency independent of shader and PSO warmup.
			self.pending_sink_initializations.push(sink_id);
		} else {
			self.initialize_scene_sink(sink_id);
		}
	}

	pub fn create_camera(&mut self, handle: Handle, camera: Camera) {
		if let Some((_, existing_camera)) = self
			.cameras
			.iter_mut()
			.find(|(existing_handle, _)| *existing_handle == handle)
		{
			*existing_camera = camera;
		} else {
			self.cameras.push((handle, camera));
		}
		self.redraw_requested = true;
	}

	/// Makes `light` the sun of `scene`, replacing the previous one: the newest directional light is the sun.
	///
	/// Every sink of the scene then carries it to its passes through [`Sink::sun`], placed with the transform each
	/// frame shows, so a window's sky and fog see the sun however late the window's passes were built.
	pub fn create_directional_light(&mut self, scene: SceneId, handle: Handle, light: DirectionalLight) {
		self.scenes[scene.index()].sun_light = Some((handle, light));
		self.redraw_requested = true;
	}

	/// Makes `fog` the fog of `scene`, replacing the previous one: the newest fog is the one shown.
	///
	/// Every sink of the scene then carries it to its passes through [`Sink::fog`], so a window's fog pass sees it
	/// however late the window's passes were built.
	pub fn create_fog(&mut self, scene: SceneId, fog: ExponentialHeightFog) {
		self.scenes[scene.index()].fog = Some(fog);
		self.redraw_requested = true;
	}
}
/// Names the GPU metric one counter reports to: `<kind>.<name>`, with `@<sink>` appended on every sink after the
/// first so one name stays one column while the usual single-sink application reads plain names.
fn gpu_metric_name(kind: &str, name: &str, sink_id: SinkId) -> String {
	if sink_id == 0 {
		format!("{kind}.{name}")
	} else {
		format!("{kind}.{name}@{sink_id}")
	}
}

/// Records one node's commands after giving the render targets it uses first new contents.
///
/// A node that records commands writes its targets itself, so they are only discarded. A node that records nothing,
/// for example while its pipeline compiles, leaves them cleared, so later nodes never read another target's memory.
/// `counter`, when the node has one, measures the GPU time of its commands.
fn record_node(
	recording: &mut ghi::implementation::CommandBufferRecording,
	first_uses: &[(SinkId, FirstUse)],
	sink: SinkId,
	node: RenderNode,
	commands: &[Option<RenderPassReturn>],
	counter: Option<ghi::CounterHandle>,
) {
	let first_uses = first_uses
		.iter()
		.filter(|(first_use_sink, first_use)| *first_use_sink == sink && first_use.node == node)
		.map(|(_, first_use)| first_use);
	if commands.iter().any(Option::is_some) {
		let images = first_uses.map(|first_use| first_use.image).collect::<SmallVec<[_; 8]>>();
		if !images.is_empty() {
			recording.discard_images(&images);
		}
	} else {
		let clears = first_uses
			.filter_map(|first_use| Some((first_use.image, first_use.clear?)))
			.collect::<SmallVec<[_; 8]>>();
		if !clears.is_empty() {
			recording.clear_images(&clears);
		}
	}
	// The counter times only the node's own commands, not the discards and clears above, and only when it records.
	let record = |recording: &mut ghi::implementation::CommandBufferRecording| {
		for command in commands.iter().flatten() {
			command(recording);
		}
	};
	match counter.filter(|_| commands.iter().any(Option::is_some)) {
		Some(counter) => recording.counter(counter, record),
		None => record(recording),
	}
}

/// The `CapturePoint` enum is the point of a frame where a screenshot reads its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CapturePoint {
	/// After every scene pipeline has recorded and before any post-scene pass.
	AfterScene,
	/// After the post-scene node at this index.
	AfterPass(PassNodeId),
	/// After everything the frame records.
	Final,
}

/// The `ResolvedScreenshotCapture` struct is a screenshot request resolved before recording, so recording only compares
/// capture points and transfers handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResolvedScreenshotCapture {
	at: CapturePoint,
	target: ghi::ImageOrSwapchain,
	/// Whether the capture reads the copy of a history target that the previous frame wrote.
	previous_frame: bool,
}

/// Records the transfer of every capture of `captures` that reads at `at` into its slot of `transfers`.
fn record_captures(
	recording: &mut ghi::implementation::CommandBufferRecording,
	captures: &[Result<ResolvedScreenshotCapture, RendererScreenshotError>],
	transfers: &mut [Option<Result<ghi::TextureCopyHandle, RendererScreenshotError>>],
	at: CapturePoint,
) {
	for (capture, transfer) in captures.iter().zip(transfers) {
		let Some(capture) = capture.as_ref().ok().filter(|capture| capture.at == at) else {
			continue;
		};
		let copy = match capture.target {
			ghi::ImageOrSwapchain::Image(image) if capture.previous_frame => recording.transfer_texture_with_frame(image, -1),
			target => recording.transfer_texture(target),
		};
		*transfer = Some(copy.map_err(RendererScreenshotError::Transfer));
	}
}

/// The `ScreenshotCapture` enum identifies where a screenshot is transferred from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ScreenshotCapture {
	FinalSwapchain,
	AfterPass {
		pass: String,
		target: String,
	},
	/// A named render-graph target of a scene pipeline, such as an intermediate lighting buffer.
	///
	/// The renderer reads it after every scene pipeline has recorded its work for the frame, before post-processing.
	SceneTarget {
		target: String,
	},
	/// The copy of a history target that the previous frame wrote, which is what this frame's passes read as history.
	///
	/// Only targets created with
	/// [`create_history_target`](crate::rendering::render_pass::RenderPassBuilder::create_history_target), such as
	/// `Lit` and `Depth`, keep one. The copy holds no usable data on a sink's first frame or right after a resize.
	PreviousSceneTarget {
		target: String,
	},
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RendererScreenshotError {
	SinkNotFound,
	SinkUnavailable,
	PassNotFound,
	PassAmbiguous,
	TargetNotWritten,
	TargetHasNoHistory,
	Transfer(ghi::TextureTransferError),
}

use std::{collections::VecDeque, sync::Arc};

use ghi::{
	context::{Context as _, ContextCreate as _},
	submission::command_buffer::{CommandBufferRecording, CommonCommandBufferMode as _},
	submission::frame::Frame as _,
	submission::queue::{Queue as _, QueueExecution as _},
};
use resource_management::parameters::Parameters;
use resource_management::resource::resource_manager::ResourceManager;
use smallvec::SmallVec;
use tracing::debug_span;
use utils::{Box, Extent};

use super::configuration::{apply_render_pass_configuration, declare_render_passes, set_render_pass_state};
use crate::rendering::targets::render_targets::{FirstUse, RenderNode, RenderTargets, SinkExtents};
use crate::rendering::{
	PendingUpdates,
	debug::debug_views::{
		DebugViewCatalog, DebugViewRegistry, DebugViewSettings, PendingDebugView, apply_debug_view_configuration,
	},
	render_passes::debug_view::DebugViewPresentPass,
};
use crate::rendering::{
	render_pass::bypass::ImageBypassPass,
	render_pass::{
		Installed, InstalledBackground, InstalledFeature, InstalledPasses, InstalledSceneBackground, MainPlace,
		MainRenderTarget, PassHints, RenderFeature, RenderFeatureId, RenderPass, RenderPassBuilder, RenderPassState,
		SceneBackground, SceneBackgroundFrame, SinkScope,
		pixel_steps::{Fusion, InstalledStep, InstalledSteps, PixelRun, PixelStep, Planned, load_fusions, plan},
	},
};
use crate::{
	configuration::ConfigurationPort,
	core::metrics::{MetricId, MetricKind, Metrics},
	core::{EntityHandle, handle::Handle, messaging::message_bus::MessageScope},
	rendering::{
		Camera, DirectionalLight, ExponentialHeightFog, PipelineManagerServer, RenderImage, SceneId, ShownTransforms, Sink,
		Sun, View, XrDisplay, make_perspective_view_from_camera,
		pipelines::pipeline_manager::PipelineManager,
		render_pass::RenderPassReturn,
		targets::window::{self, Window},
	},
};

mod graph;
#[cfg(test)]
mod tests;
mod windows;
