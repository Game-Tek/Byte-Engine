//! Frame orchestration and GPU resource ownership for [`Renderer`].
//! Applications own frame timing and register windows, pipeline managers, and [`crate::rendering::RenderFeature`]s.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

/// Registered feature and its shared pass state; index is its [`RenderFeatureId`].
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
	/// Whether this registration runs post-scene and joins camera-sink plans.
	fn is_post_scene(&self) -> bool {
		match self.kind {
			RegistrationKind::Pass(_) => matches!(self.scope, SinkScope::All | SinkScope::Windows),
			RegistrationKind::Step { .. } => true,
			RegistrationKind::Background(_) => false,
		}
	}

	/// Uniform access to the installed feature for update, frame-need, and sink removal.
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

/// Classifies each post-scene node relative to the terminal `main` replacer so overlays after it draw directly onto the
/// final target (or fall back to making the last node terminal when no replacer or scene `main` exists).
fn main_places(overlays: &[bool], scene_main: bool) -> SmallVec<[MainPlace; 16]> {
	let replacers = overlays.iter().rposition(|overlay| !overlay).map_or(0, |last| last + 1);
	let terminal = if replacers == 0 && !scene_main {
		overlays.len()
	} else {
		replacers
	};
	(0..overlays.len())
		.map(|node| match (node + 1).cmp(&terminal) {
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

/// Whether a sink renders a scene from a camera or owns a camera-less window pass graph.
enum SinkMode {
	/// A sink that renders a scene from a camera.
	Scene {
		/// The camera the sink's next frame shows; a `SetWindowCamera` or `SetXrCamera` message changes it.
		camera: Handle,
		/// The camera the sink's last frame showed, or `None` when the sink skipped its last frame or hasn't shown one.
		last_shown: Option<Handle>,
		/// The view and pixel extent the sink last rendered with.
		last_view: Option<(View, Extent)>,
		/// Whether scene pipelines and post-scene passes have not yet been built for this sink.
		pending_init: bool,
		/// Automatic static 3D scene cache, lazily allocated once this sink's scene converges.
		cache: scene_cache::SceneFrameCache,
	},
	/// A window without a camera whose own passes render directly over black.
	WindowGraph {
		/// Whether the window's registered passes have been built, closing its graph.
		built: bool,
	},
}

/// All per-sink state owned by the renderer, indexed by [`SinkId`].
struct SinkEntry {
	target: SinkTarget,
	mode: SinkMode,
	/// The nodes this sink records after its post-scene passes.
	tails: SmallVec<[SinkTail; 2]>,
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

/// Where a sink's graph ends so windows, XR views, and render images share pass and target logic.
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

	/// The swapchain or render image this sink presents or writes its final output to.
	fn final_target(&self) -> ghi::ImageOrSwapchain {
		match self {
			SinkTarget::Window { swapchain, .. } | SinkTarget::XrView { swapchain, .. } => {
				ghi::ImageOrSwapchain::Swapchain(*swapchain)
			}
			SinkTarget::Image { image, .. } => (*image).into(),
		}
	}
}

/// The scene sink `sink_id` of `sinks` shows. A removed sink shows nothing, so it sorts with the world.
fn scene_of(sinks: &[Option<SinkEntry>], sink_id: SinkId) -> SceneId {
	sinks[sink_id].as_ref().map_or(SceneId::WORLD, |entry| entry.target.scene())
}

/// Where sink `sink_id` of `sinks` sorts among a frame's sinks: by the scene its camera sees, and after every scene for a
/// window with its own graph. Such a window has no camera, so no scene pipeline may take it for one, not even while
/// every window that shows the scene is covered.
fn scene_order(sinks: &[Option<SinkEntry>], sink_id: SinkId) -> usize {
	match sinks[sink_id].as_ref().map(|entry| &entry.mode) {
		Some(SinkMode::WindowGraph { .. }) => usize::MAX,
		_ => scene_of(sinks, sink_id).index(),
	}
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
	fn name<'a>(&'a self, registrations: &[Registration]) -> &'a str {
		match self {
			Self::Pass(index) => registrations[*index].name,
			Self::Run(run) => run.name(),
		}
	}
}

/// One post-scene graph node with the metadata needed to record and capture it.
struct PassNode {
	/// The terminal pass writes directly to the window or render image.
	terminal: bool,
	work: NodeWork,
	sink: SinkId,
	/// Frame step this node records as; [`RenderNode::Over`] runs after the final target is filled.
	node: RenderNode,
	/// Every name and alias the node wrote when it was built, so screenshots can find its outputs.
	writable_targets: Vec<(String, ghi::ImageOrSwapchain)>,
	/// Copies incoming `main` forward when the node is idle and [`RenderTargets::forward_main`] cannot alias it.
	main_copy: Option<ImageBypassPass>,
	/// The GPU counter around the node's commands and the metric its time is reported under.
	counter: Option<GpuCounter>,
	/// The targets the node reads, which scene pipelines write for the sink while the node is enabled.
	reads: crate::rendering::TargetSet,
	/// The registry index of the debug views the node declared, which its sink carries while it prepares.
	debug_views: Option<usize>,
	/// Whether this node is the upscaler or runs after it at output extent; see [`Sink::at_output`].
	at_output: bool,
}

impl PassNode {
	/// Returns `sink` at output extent when this node runs at or after upscaling.
	fn sink_for(&self, sink: &Sink) -> Sink {
		if self.at_output { sink.at_output() } else { *sink }
	}

	/// Effective pass state: enabled for a run if any of its steps is enabled.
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

	/// Active [`RenderPass::hints`]; bypassed nodes and pixel runs return defaults so a bypassed upscaler keeps 1:1 extent.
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

	/// Prepares the node's command and any fallback `main` forwarding copy when the node records nothing.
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
		// Idle nodes must leave `main` intact regardless of why they skipped recording.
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

/// Sub-pixel Halton (2, 3) jitter offset for [`Sink::with_jitter`], skipping point 0 (corner) and scaling phase count
/// by `ceil(8 / render_scale^2)` (FSR rule) so temporal blends cover each output pixel evenly.
fn jitter_offset(index: u64, render_scale: f32) -> [f32; 2] {
	let phases = (8.0 / (render_scale * render_scale)).ceil() as u64;
	let point = index % phases + 1;
	[radical_inverse(point, 2) - 0.5, radical_inverse(point, 3) - 0.5]
}

/// Van der Corput radical inverse of `index` in `base`.
fn radical_inverse(mut index: u64, base: u64) -> f32 {
	let (mut result, mut scale) = (0.0, 1.0 / base as f32);
	while index > 0 {
		result += (index % base) as f32 * scale;
		index /= base;
		scale /= base as f32;
	}
	result
}

/// Render-graph building state grouped apart from registrations, pipeline managers, and fusions so
/// [`RenderPassBuilder`] and post-build registration can borrow it disjointly.
struct GraphState {
	render_targets: RenderTargets,
	/// Every sink's post-scene nodes, in the order each sink records them. A node's index is its [`PassNodeId`].
	pass_nodes: SmallVec<[PassNode; 64]>,
	/// Which debug views exist and which pool slot each shown one holds; see [`crate::rendering::debug::debug_views`].
	debug_views: DebugViewRegistry,
	/// The registry index of the debug views each scene pipeline declared, by the pipeline's id.
	scene_debug_views: SmallVec<[Option<usize>; 16]>,
	debug_view_settings: DebugViewSettings,
	/// The port `render.debug.view.<pass>.<view>` arrives on.
	debug_view_configuration: ConfigurationPort,
	pipeline_compilation_client: crate::rendering::PipelineManagerClient,
	/// The GHI queue where graphics commands are submitted. The main rendering operations occur on this queue.
	graphics_queue_handle: ghi::QueueHandle,
	/// The GHI queue where asynchronous compute and ray-tracing commands overlap with graphics work.
	compute_queue_handle: ghi::QueueHandle,
	/// Where the renderer reports the GPU time of completed frames.
	metrics: Arc<Metrics>,
	/// The counter around each pipeline manager's scene commands on each sink, reported as `scene.<manager>`.
	scene_counters: SmallVec<[(PipelineManagerId, SinkId, GpuCounter); 16]>,
	/// The counters scene pipelines and render passes created around their own stages, reported as `stage.<name>`.
	stage_counters: SmallVec<[GpuCounter; 32]>,
	/// One-shot GPU commands queued during pass or pipeline setup, recorded at the start of the next frame.
	pending_commands: crate::rendering::render_pass::PendingCommands,

	/// Render-thread GHI context; declared after graph subsystems so pending GPU work drains before destruction.
	context: ghi::implementation::Context,
	/// Per-sink state (`None` preserves ids on removal); declared after `context` so swapchain teardown can still query windows.
	sinks: SmallVec<[Option<SinkEntry>; 16]>,
}

impl GraphState {
	/// Whether any open scene sink is still waiting to initialize its pipelines and passes.
	fn has_pending_sinks(&self) -> bool {
		self.sinks
			.iter()
			.flatten()
			.any(|entry| matches!(entry.mode, SinkMode::Scene { pending_init: true, .. }))
	}

	/// Final target written by `sink_id`'s terminal pass (swapchain or render image).
	fn final_target(&self, sink_id: SinkId) -> MainRenderTarget {
		let target = self.sinks[sink_id]
			.as_ref()
			.expect("Only open sinks build passes.")
			.target
			.final_target();
		MainRenderTarget::new(target, self.context.swapchain_format())
	}

	/// Starts a [`RenderPassBuilder`] for one node of `sink_id` at `place` relative to its terminal pass.
	fn sink_builder(&mut self, sink_id: SinkId, node: RenderNode, place: MainPlace) -> RenderPassBuilder<'_> {
		let final_target = self.final_target(sink_id);
		RenderPassBuilder::new(
			&mut self.context,
			&mut self.pending_commands,
			&mut self.render_targets,
			sink_id,
			final_target,
			self.pipeline_compilation_client.clone(),
			node,
			place,
			self.debug_view_settings,
		)
	}

	/// Creates a timing counter for one node of `sink_id` under [`gpu_metric_name`].
	fn create_gpu_counter(&mut self, kind: &str, name: &str, sink_id: SinkId) -> Option<GpuCounter> {
		let metric_name = gpu_metric_name(kind, name, sink_id);
		let metric = self.metrics.register(MetricKind::Gpu, &metric_name)?;
		Some((
			self.context.create_counter(Some(&metric_name), ghi::CounterKind::Timing),
			metric,
		))
	}

	/// Registers `stage.<name>` metrics from [`RenderPassBuilder::take_gpu_counters`] for [`Renderer::publish_gpu_metrics`].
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

	/// Registers debug views from [`RenderPassBuilder::take_debug_views`] under `name` and returns their registry index.
	fn register_debug_views(&mut self, name: &str, views: Option<&'static [&'static str]>) -> Option<usize> {
		let index = self.debug_views.register(name, views?);
		self.debug_view_configuration.declare(self.debug_views.parameters());
		Some(index)
	}

	/// Initializes a scene pipeline's sink state and builds any requested scene background/environment into the same node.
	fn create_manager_sink(
		&mut self,
		registrations: &mut [Registration],
		scene_background: Option<usize>,
		pipeline_manager: &mut dyn PipelineManager,
		pipeline_manager_id: PipelineManagerId,
		sink_id: SinkId,
	) {
		let scene = scene_of(&self.sinks, sink_id);
		let mut builder = self.sink_builder(sink_id, RenderNode::Scene(pipeline_manager_id), MainPlace::Before);
		pipeline_manager.create_sink(sink_id, &mut builder);
		if let Some(background) = scene_background.map(|index| registrations[index].background()) {
			if builder.asks_for_scene_background() {
				background.create_pass(pipeline_manager_id, sink_id, &mut builder);
			}
			background.create_environment(scene, &mut builder);
		}
		builder.record_node();
		let stage_counters = builder.take_gpu_counters();
		let debug_views = builder.take_debug_views();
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
}

/// The `PostAcquireStart` struct captures synchronized host wall time and main-thread CPU time right before taking a
/// macOS display-link drawable so [`PostAcquireWatchdog`] can separate genuine CPU work from off-CPU stalls after
/// presentation returns.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
struct PostAcquireStart {
	/// Core Animation host time in seconds (`CACurrentMediaTime`, matching `MTLDrawable.presentedTime`).
	wall_s: f64,
	/// Main-thread on-CPU execution time in nanoseconds (`CLOCK_THREAD_CPUTIME_ID`).
	cpu_ns: u64,
}

#[cfg(target_os = "macos")]
impl PostAcquireStart {
	/// Samples host wall time and main-thread CPU time together with zero allocations and zero locks.
	fn now() -> Self {
		let (wall_s, cpu_ns) = ghi::implementation::Context::sample_host_and_thread_cpu_time();
		Self { wall_s, cpu_ns }
	}
}

/// The `PostAcquireWatchdog` struct tracks wall time against main-thread CPU time across the macOS post-acquire
/// critical section (`take_drawable` → composition recording → Metal commit → `present`).
///
/// Comparing the two metrics distinguishes CPU work from off-CPU blocking without Instruments attached:
/// - High `Renderer::post_acquire_wall` with high `Renderer::post_acquire_cpu` indicates real CPU cost in drawable
///   binding, command recording, or Metal submission.
/// - High `Renderer::post_acquire_wall` with low `Renderer::post_acquire_cpu` indicates the main thread went off-CPU
///   while holding a live drawable (OS preemption, AppKit/WindowServer IPC wait, mutex contention, or blocking I/O).
///
/// Sampling runs only outside the drawable-held work: [`PostAcquireStart::now`] runs right before `take_drawable`, and
/// [`Self::record`] runs only after `execute_frame` / `present()` returns, writing into [`Metrics::add_cpu`]'s
/// lock-free atomic accumulators for later flush at `Metrics::end_tick`.
#[cfg(target_os = "macos")]
struct PostAcquireWatchdog {
	wall_metric: Option<MetricId>,
	cpu_metric: Option<MetricId>,
}

#[cfg(target_os = "macos")]
impl PostAcquireWatchdog {
	/// Registers the wall-clock and thread-CPU metrics once during renderer construction.
	fn new(metrics: &Metrics) -> Self {
		Self {
			wall_metric: metrics.register(MetricKind::Cpu, "Renderer::post_acquire_wall"),
			cpu_metric: metrics.register(MetricKind::Cpu, "Renderer::post_acquire_cpu"),
		}
	}

	/// Computes elapsed wall and thread-CPU durations since `start` and publishes both into `metrics`'s lock-free
	/// accumulators. Call immediately after `execute_frame` (and therefore `drawable.present()`) returns.
	fn record(&self, metrics: &Metrics, start: PostAcquireStart) {
		let end = PostAcquireStart::now();
		let wall = std::time::Duration::try_from_secs_f64((end.wall_s - start.wall_s).max(0.0)).unwrap_or_default();
		if let Some(metric) = self.wall_metric {
			metrics.add_cpu(metric, wall);
		}
		if let Some(metric) = self.cpu_metric {
			metrics.add_cpu(metric, std::time::Duration::from_nanos(end.cpu_ns.saturating_sub(start.cpu_ns)));
		}
	}
}

/// Pre-filtered indices of window composition passes, tail copies/debug views, and scene-cache commands partitioned
/// before `submit_scene()` so the post-acquire composition batch iterates tiny slices with zero scanning, logging, or
/// tracing overhead.
#[cfg(target_os = "macos")]
#[derive(Default)]
struct DeferredComposition {
	before_over_passes: SmallVec<[usize; 4]>,
	before_over_tails: SmallVec<[usize; 4]>,
	cache_commands: SmallVec<[usize; 2]>,
	over_passes: SmallVec<[usize; 4]>,
	over_tails: SmallVec<[usize; 4]>,
}

/// Owns graphics queues, render targets, scene [`PipelineManager`]s, and per-sink [`RenderPass`]es.
/// Prefer `crate::application::graphics::GraphicsApplication` to compose it with compilation servers and resources.
pub struct Renderer {
	/// The monotonically increasing identity of the next graphics submission frame.
	started_frame_count: u64,

	/// The frame index the acquisitions belong to and, per window adopted so far, how the window takes part in it.
	acquisitions: (u64, SmallVec<[SinkFrame; 16]>),
	/// The minimum time between presented frames applied to every window; `None` presents on every refresh.
	present_interval: Option<std::time::Duration>,
	/// Explicit target frame interval for paced unattended runs; interactive runs use `present_interval.max(refresh_interval)`.
	target_frame_interval: Option<std::time::Duration>,
	/// Whether no one watches the windows: they open in the background and render whether or not they can be seen.
	unattended: bool,
	/// The player's motion preference, which every sink carries to its passes; see [`Self::set_motion`].
	motion: crate::accessibility::MotionPreference,
	/// The swapchain image count requested for every window; `None` keeps the backend default.
	swapchain_images: Option<u8>,
	/// Cameras and their stable handles. Each one is placed at its handle's shown transform.
	cameras: SmallVec<[(Handle, Camera); 16]>,
	/// The sun and fog of every scene, by [`SceneId`]; the world's comes first.
	scenes: SmallVec<[SceneLighting; 4]>,
	/// The transforms every frame shows, sampled after each simulation step and resolved before each frame.
	shown_transforms: ShownTransforms,

	resource_updates: Option<resource_management::resource::ResourceUpdateListener>,

	/// Registered features in post-scene recording order (index = [`RenderFeatureId`]); single-window passes build on first open frame.
	registrations: SmallVec<[Registration; 16]>,
	/// The fusions runs of pixel steps use, and the passes they group the registrations into.
	fusions: FusionCatalog,
	/// Whether runs of pixel steps use fusions; `render.fusion`.
	fusion_enabled: bool,
	/// Whether scene pipelines overlap independent compute stages on the compute queue; `render.async-compute`.
	async_compute_enabled: bool,
	/// Fusion catalog source; `None` until [`Self::set_resource_manager`] leaves each step unfused.
	resource_manager: Option<EntityHandle<ResourceManager>>,
	/// The registration of the scene background, when the application set one; see [`Self::set_scene_background`].
	scene_background: Option<usize>,
	configuration: ConfigurationPort,
	pending_configuration: PendingUpdates<(String, RenderPassState)>,
	pending_debug_view_configuration: PendingUpdates<PendingDebugView>,

	/// The application's vector fields, lent to every scene pipeline and brought up to date before any of them records.
	fields: crate::rendering::fields::Fields,
	/// What the passes' frame-free work allocates for one frame; see [`crate::rendering::RenderPass::build`]. It is
	/// apart from the application's frame allocator because a worker allocates from it while the frame prepares.
	build_allocator: bumpalo::Bump,

	/// Every scene pipeline with the scene it draws. A manager's index is its [`PipelineManagerId`].
	pipeline_managers: SmallVec<[(SceneId, Box<dyn PipelineManager>); 16]>,
	pipeline_compilation_manager: crate::rendering::pipelines::pipeline_compilation::PipelineManager,

	render_finished_synchronizer: ghi::SynchronizerHandle,
	defer_first_frame_sink_setup: bool,
	/// Whether any entity is marked, so the mask's targets hold the sinks' extents; see [`Self::mark_entities`].
	marks: bool,
	/// Whether renderer state changed in a way that the last presented frame does not show.
	redraw_requested: bool,

	/// The counter around every command of a frame, reported as `frame`.
	frame_counter: Option<GpuCounter>,

	/// Where the compiled pipeline cache is saved when the renderer drops. `None` leaves caching to the GPU driver.
	pipeline_cache_path: Option<std::path::PathBuf>,

	/// Graph state (context, render targets, passes, sinks); declared after subsystems so GPU work drains before teardown.
	graph: GraphState,
	/// The sink of the first window opened, the main window, which stays its sink after it closes.
	main_window: Option<SinkId>,
	/// The windowing connection that pumps every window's events. Declared after `graph` so sinks drop first.
	app: Option<ghi::platform::window::App>,
	#[cfg(target_os = "macos")]
	reserved_window: Option<ghi::platform::window::WindowId>,
	#[cfg(target_os = "macos")]
	last_display_target: Option<std::time::Instant>,
	#[cfg(target_os = "macos")]
	post_acquire_watchdog: PostAcquireWatchdog,
	/// Window events received between scene submission and composition belong to the next tick.
	pending_events: VecDeque<ghi::platform::window::Event>,
}

impl Drop for Renderer {
	/// Saves the pipelines this run compiled, so the next run creates them from the cache.
	fn drop(&mut self) {
		let Some(path) = &self.pipeline_cache_path else {
			return;
		};
		if let Err(error) = self.graph.context.pipeline_cache_data(|data| save_pipeline_cache(path, data)) {
			log::warn!(
				"Failed to save the pipeline cache at {}: {error}. The most likely cause is that the directory does not exist or is not writable. The next run will compile its pipelines again.",
				path.display()
			);
		}
	}
}

/// Appends newly compiled pipelines to the append-only cache file (or overwrites if nothing loaded), skipping I/O when unchanged.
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
	/// Creates a renderer on `device`'s graphics queue and returns its [`PipelineManagerServer`] threads.
	/// Reads `render` `parameters` (cache, compilation threads, swapchain, debug views), reports GPU timings to `metrics` when [`GraphicsDevice::new`](crate::rendering::GraphicsDevice::new) enables counters, and runs windows in [`ghi::platform::window::Features::BACKGROUND`] when `unattended`; next call [`Self::add_pipeline_manager`].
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
			.is_some_and(|parameter| parameter.as_bool_simple());
		let fusion_enabled = parameters
			.get_parameter("fusion")
			.is_none_or(|parameter| parameter.as_bool_simple());
		let async_compute_enabled = parameters
			.get_parameter("async-compute")
			.is_none_or(|parameter| parameter.as_bool_simple());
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
		let compute_queue_handle = device.compute_queue();
		let fields = crate::rendering::fields::Fields::new(&mut context, world, pipeline_compilation_client.clone());

		let render_finished_synchronizer = context.create_synchronizer(Some("Render Finisished"), true);
		let frame_counter = metrics
			.register(MetricKind::Gpu, "frame")
			.map(|metric| (context.create_counter(Some("Frame"), ghi::CounterKind::Timing), metric));
		#[cfg(target_os = "macos")]
		let post_acquire_watchdog = PostAcquireWatchdog::new(&metrics);

		let renderer = Renderer {
			started_frame_count: 0,

			main_window: None,
			app: None,
			#[cfg(target_os = "macos")]
			reserved_window: None,
			#[cfg(target_os = "macos")]
			last_display_target: None,
			#[cfg(target_os = "macos")]
			post_acquire_watchdog,
			pending_events: VecDeque::new(),
			acquisitions: (0, SmallVec::with_capacity(16)),
			present_interval: None,
			target_frame_interval: None,
			unattended,
			motion: crate::accessibility::MotionPreference::Full,
			swapchain_images,
			cameras: SmallVec::with_capacity(16),
			scenes: smallvec::smallvec![SceneLighting::default()],
			shown_transforms: ShownTransforms::new(world),

			resource_updates: None,

			registrations: SmallVec::with_capacity(16),
			fusions: FusionCatalog::Unread,
			fusion_enabled,
			async_compute_enabled,
			resource_manager: None,
			scene_background: None,
			configuration: render_pass_configuration,
			pending_configuration: VecDeque::new(),
			pending_debug_view_configuration: VecDeque::new(),

			fields,
			build_allocator: bumpalo::Bump::new(),
			pipeline_managers: SmallVec::with_capacity(8),
			pipeline_compilation_manager,

			render_finished_synchronizer,
			defer_first_frame_sink_setup,
			marks: false,
			redraw_requested: true,

			frame_counter,

			pipeline_cache_path,

			graph: GraphState {
				render_targets: RenderTargets::new(),
				pass_nodes: SmallVec::with_capacity(64),
				debug_views: DebugViewRegistry::new(debug_view_settings, debug_views),
				scene_debug_views: SmallVec::new(),
				debug_view_settings,
				debug_view_configuration,
				pipeline_compilation_client,
				graphics_queue_handle,
				compute_queue_handle,
				metrics,
				scene_counters: SmallVec::new(),
				stage_counters: SmallVec::new(),
				pending_commands: crate::rendering::render_pass::PendingCommands::default(),
				context,
				sinks: SmallVec::with_capacity(16),
			},
		};
		(renderer, pipeline_compilation_servers)
	}

	/// Sets an explicit target frame interval (used by unattended runs that pace themselves without a display refresh).
	pub(crate) fn set_target_frame_interval(&mut self, interval: Option<std::time::Duration>) {
		self.target_frame_interval = interval;
	}

	/// Returns the active frame time budget from the explicit target interval, presentation cap, or fastest display.
	fn frame_budget(&self) -> Option<std::time::Duration> {
		self.target_frame_interval
			.or_else(|| self.present_interval.max(self.refresh_interval()))
	}

	/// Reports the GPU time every counter measured in `frame`, now that the frame completed, and forwards GPU timings
	/// to scene pipeline managers for frame-budgeted work scheduling.
	fn publish_gpu_metrics(&mut self, frame: u64) {
		let counters = self
			.frame_counter
			.iter()
			.chain(self.graph.scene_counters.iter().map(|(_, _, counter)| counter))
			.chain(self.graph.stage_counters.iter())
			.chain(self.graph.pass_nodes.iter().filter_map(|node| node.counter.as_ref()));
		for (counter, metric) in counters {
			if let Some(duration) = self.graph.context.counter_duration(*counter) {
				self.graph.metrics.set_gpu(frame, *metric, duration);
			}
		}
		self.graph.metrics.complete_frame(frame);

		if let Some((frame_counter, _)) = self.frame_counter
			&& let Some(gpu_frame) = self.graph.context.counter_duration(frame_counter)
		{
			let frame_budget = self.frame_budget();
			let context = &self.graph.context;
			let read_counter = |counter: ghi::CounterHandle| context.counter_duration(counter);
			for (_, manager) in &mut self.pipeline_managers {
				manager.record_frame_timing(frame, gpu_frame, frame_budget, &read_counter);
			}
		}
	}

	/// Connects the resource manager for fusion loading and hot-reload recompilation; pass the returned refreshes to each
	/// [`PipelineManagerServer::run`] so servers compile stored resources without blocking on fresh bakes.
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

	/// Registers a [`PipelineManager`] for `scene` (whose [`PipelineManager::prepare`] drains loader events each frame);
	/// next add passes with [`Self::add_render_pass`] or open a window with [`Self::create_window`].
	pub fn add_pipeline_manager(&mut self, scene: SceneId, pipeline_manager: impl PipelineManager + 'static) {
		assert!(
			scene.index() < self.scenes.len(),
			"Scene pipeline names an unknown scene. The most likely cause is a scene id from another renderer. Install scene pipelines for `SceneId::WORLD` or a scene `Renderer::create_scene` returned."
		);
		// Existing sinks initialize immediately; deferred sinks do so on their first active frame.
		let sinks: SmallVec<[SinkId; 16]> = self
			.graph
			.sinks
			.iter()
			.enumerate()
			.filter_map(|(sink_id, entry)| {
				let entry = entry.as_ref()?;
				(matches!(entry.mode, SinkMode::Scene { pending_init: false, .. }) && entry.target.scene() == scene)
					.then_some(sink_id)
			})
			.collect();
		let pipeline_manager_id = self.pipeline_managers.len();
		let mut pipeline_manager = pipeline_manager;
		for sink_id in sinks {
			self.graph.create_manager_sink(
				&mut self.registrations,
				self.scene_background,
				&mut pipeline_manager,
				pipeline_manager_id,
				sink_id,
			);
		}
		self.pipeline_managers.push((scene, Box::new(pipeline_manager)));
	}

	/// Adds an empty scene; attach pipelines with [`Self::add_pipeline_manager`] and show it with [`Self::create_render_image`].
	pub fn create_scene(&mut self, scope: &MessageScope) -> SceneId {
		self.shown_transforms.follow(scope);
		self.scenes.push(SceneLighting::default());
		SceneId::new(self.scenes.len() - 1)
	}

	fn initialize_scene_sink(&mut self, sink_id: SinkId) {
		let _span = debug_span!("Renderer::initialize_scene_sink").entered();
		let scene = scene_of(&self.graph.sinks, sink_id);
		for (pipeline_manager_id, (manager_scene, pipeline_manager)) in self.pipeline_managers.iter_mut().enumerate() {
			if *manager_scene == scene {
				self.graph.create_manager_sink(
					&mut self.registrations,
					self.scene_background,
					&mut **pipeline_manager,
					pipeline_manager_id,
					sink_id,
				);
			}
		}

		self.add_post_scene_render_passes_for_sink(sink_id);
	}

	/// Returns the player's motion preference, as [`Self::set_motion`] last set it.
	pub fn motion(&self) -> crate::accessibility::MotionPreference {
		self.motion
	}

	/// Sets the motion preference carried to sinks so motion effects disable under reduced motion.
	pub fn set_motion(&mut self, motion: crate::accessibility::MotionPreference) {
		if self.motion != motion {
			self.motion = motion;
			self.redraw_requested = true;
		}
	}

	/// Requests a redraw for `render-on-demand` after scene or camera changes the renderer does not observe directly.
	pub fn request_redraw(&mut self) {
		self.redraw_requested = true;
	}

	/// Marks `entities` in place of the ones marked before, so every sink also draws them alone into the
	/// [`MARKED_TARGET`](crate::rendering::MARKED_TARGET) mask. Read that target from a pass to outline or tint them.
	///
	/// The mask costs a second draw of the marked entities and three images the size of the output. An empty list costs
	/// neither.
	pub fn mark_entities(&mut self, entities: &[Handle]) {
		self.marks = !entities.is_empty();
		for (_, pipeline_manager) in &mut self.pipeline_managers {
			pipeline_manager.mark_entities(entities);
		}
		self.redraw_requested = true;
	}

	/// Reports whether a new frame is needed; passes adopt pending inputs while answering, so call after tick publication.
	pub(crate) fn needs_frame(&mut self) -> bool {
		let mut needs_frame = self.redraw_requested
			|| self.graph.has_pending_sinks()
			|| self.unbuilt_window_graph().is_some()
			|| self.pipeline_managers.iter().any(|(_, manager)| !manager.is_ready());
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

	/// Adopts out-of-step transforms and starts scene resource requests before frame setup borrows `context`.
	pub(crate) fn update(&mut self) {
		self.shown_transforms.adopt();
		for (_, pipeline_manager) in &mut self.pipeline_managers {
			if pipeline_manager.try_build(&mut self.graph.context, &mut self.graph.pending_commands) {
				pipeline_manager.update(&self.shown_transforms);
			}
		}
	}

	/// Whether any window acquired a swapchain image this frame; `false` after [`Self::acquire_swapchain_images`] means the caller must pace.
	pub(crate) fn presents_this_frame(&self) -> bool {
		self.frame_acquired(self.started_frame_count)
	}

	/// Whether any window acquired an image in `frame`; frames that acquired nothing have no valid GPU counter samples.
	pub(crate) fn frame_acquired(&self, frame: u64) -> bool {
		self.acquisitions.0 == frame
			&& self
				.acquisitions
				.1
				.iter()
				.any(|sink_frame| matches!(sink_frame, SinkFrame::Acquired(..)))
	}

	/// Prepares, records, and submits a frame for all active sinks, returning the submitted frame index and screenshot readbacks.
	// Contiguous frame transaction keeps recording, presentation, and screenshot transfers ordered; acquisition may be hoisted.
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
			sinks = self.graph.sinks.len()
		)
		.entered();

		self.shown_transforms.resolve(display_time);

		if !self.graph.sinks.iter().any(Option::is_some) {
			log::debug!("No window or render image is open. Skipping rendering!");
			let screenshots = screenshot_requests
				.iter()
				.map(|_| Err(RendererScreenshotError::SinkNotFound))
				.collect();
			return (self.started_frame_count, screenshots);
		}
		// Catch up acquisition for unhoisted, newly adopted, or screenshot-captured hidden windows.
		self.acquire_swapchain_images(|sink| screenshot_requests.iter().any(|(captured, _)| *captured == sink));
		self.redraw_requested = false;

		// Build any pipeline manager whose layout-provider shaders published since `update`.
		for (_, pipeline_manager) in &mut self.pipeline_managers {
			if !pipeline_manager.is_ready()
				&& pipeline_manager.try_build(&mut self.graph.context, &mut self.graph.pending_commands)
			{
				pipeline_manager.update(&self.shown_transforms);
			}
		}

		// Sinks wait for the fusion catalog, and deferred sinks also for the first frame to be presented.
		if (self.started_frame_count > 0 || !self.defer_first_frame_sink_setup)
			&& self.graph.has_pending_sinks()
			&& self.fusions_planned()
		{
			let pending: SmallVec<[SinkId; 16]> = self
				.graph
				.sinks
				.iter_mut()
				.enumerate()
				.filter_map(|(sink_id, entry)| {
					let SinkMode::Scene { pending_init, .. } = &mut entry.as_mut()?.mode else {
						return None;
					};
					std::mem::replace(pending_init, false).then_some(sink_id)
				})
				.collect();
			for sink_id in pending {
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
			&self.graph.debug_view_configuration,
			&mut self.pending_debug_view_configuration,
			&mut self.graph.debug_views,
		) {
			self.redraw_requested = true;
		}
		// Slots a view holds get the sink extent this frame; the rest stay tiny.
		let debug_slots_taken = self.graph.debug_views.taken();

		// Resolve names outside command recording so the hot path only compares pass IDs and transfers handles.
		let screenshot_captures = screenshot_requests
			.iter()
			.map(|(sink, capture)| self.resolve_screenshot_capture(*sink, capture))
			.collect::<Vec<_>>();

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
		let scene_counters = &self.graph.scene_counters;
		let frame_counter = self.frame_counter;
		let transforms = &self.shown_transforms;
		let graphics_queue_handle = self.graph.graphics_queue_handle;
		let compute_queue_handle = self.graph.compute_queue_handle;
		let async_compute_enabled = self.async_compute_enabled;
		let swapchain_format = self.graph.context.swapchain_format();
		let tile_output_uses = crate::rendering::render_pass::simple_tile::output_uses(&self.graph.context);
		let mut completed_frame = None;
		#[cfg(target_os = "macos")]
		let mut post_acquire_start = None;

		{
			let _span = debug_span!("Renderer::queue_execute").entered();
			self.graph.context.execute_frame(frame, graphics_queue_handle, |plan| {
				completed_frame = plan.completed_frame();
				let mut resource_or_pipeline_changed = false;
				if let Some(resource_updates) = &self.resource_updates {
					while let Some(update) = resource_updates.read() {
						self.graph.pipeline_compilation_client.resource_updated(update.id());
						resource_or_pipeline_changed = true;
					}
				}
				resource_or_pipeline_changed |= self.pipeline_compilation_manager.publish(plan.frame());
				let pipelines_pending = self.pipeline_compilation_manager.has_pending();
				let has_pending_commands = !self.graph.pending_commands.is_empty();

				let prepare_frame_work = debug_span!("Renderer::prepare_frame_work").entered();
				let frame = plan.frame();
				let mut sinks: SmallVec<[Sink; 16]> = SmallVec::new();

				// Update shared feature state first so settings like render scale take effect this frame.
				for registration in &mut self.registrations {
					registration.installed().update(transforms);
				}

				{
					let _span = debug_span!("Renderer::build_sinks", cameras = self.cameras.len()).entered();
					for (sink_id, entry) in self.graph.sinks.iter_mut().enumerate() {
						let Some(entry) = entry.as_mut() else {
							continue;
						};
						match &mut entry.mode {
							SinkMode::Scene {
								camera: camera_handle,
								last_shown,
								last_view,
								cache,
								..
							} => {
								// History continues only for the same camera without a discontinuous placement (e.g. seek cut).
								let history_continues = *last_shown == Some(*camera_handle) && !transforms.placed(*camera_handle);
								// A sink that skips this frame has no history to continue in its next one.
								*last_shown = None;
								let (pose, extent) = match swapchains[sink_id] {
									SinkFrame::Acquired(_, extent, _, pose) => (pose, extent),
									SinkFrame::Image(extent, _) => (None, extent),
									_ => {
										cache.invalidate();
										continue;
									}
								};
								let Some((_, camera)) = self.cameras.iter().find(|(handle, _)| handle == camera_handle) else {
									cache.invalidate();
									continue;
								};
								*last_shown = Some(*camera_handle);

								let shown = |handle: Handle| transforms.get(handle).cloned().unwrap_or_default();
								// An XR view renders from the pose its image was acquired for, with the camera as the tracking space.
								let view = match pose {
									Some(pose) => crate::rendering::make_xr_view_from_camera(camera, &shown(*camera_handle), &pose),
									None => make_perspective_view_from_camera(camera, &shown(*camera_handle), extent),
								};
								*last_view = Some((view, extent));
								let scene = entry.target.scene();
								let lighting = &self.scenes[scene.index()];
								let non_camera_moved = transforms.changed().iter().any(|(handle, _)| *handle != *camera_handle);
								let sink = Sink::new(view, extent, sink_id)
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
									.with_fog(lighting.fog)
									.with_scene_motion(non_camera_moved || pose.is_some());
								sinks.push(apply_pass_node_hints(
									sink,
									sink_id,
									&self.graph.pass_nodes,
									&self.registrations,
									camera.auto_exposure().is_some(),
									self.started_frame_count,
								));
							}
							// A window with its own graph shows no scene, so its sink has no camera and an identity view.
							SinkMode::WindowGraph { built: true } => {
								let SinkFrame::Acquired(_present_key, extent, _swapchain, _) = swapchains[sink_id] else {
									continue;
								};
								sinks.push(
									Sink::new(View::identity(), extent, sink_id)
										.with_frame_interval(frame_interval)
										.with_motion(self.motion),
								);
							}
							SinkMode::WindowGraph { built: false } => {}
						}
					}
				}
				// Group sinks by scene in creation order so each scene pipeline gets a contiguous slice led by its first sink.
				sinks.sort_by_key(|sink| scene_order(&self.graph.sinks, sink.index()));

				// Bring vector fields and scene pipeline managers up to date before deciding static scene cache hits so
				// loader queues, scene edits, runtime settings, and screen queries are always drained every frame.
				let fields_command = self.fields.prepare(frame, transforms, time, frame_allocator);
				let mut scene_manager_dirty: SmallVec<[SceneDirty; 4]> = SmallVec::new();
				scene_manager_dirty.resize(self.scenes.len(), SceneDirty::None);
				for (pipeline_manager_id, (scene, pipeline_manager)) in self.pipeline_managers.iter_mut().enumerate() {
					let start = sinks.partition_point(|sink| scene_order(&self.graph.sinks, sink.index()) < scene.index());
					let end = sinks.partition_point(|sink| scene_order(&self.graph.sinks, sink.index()) <= scene.index());
					let (installed, state) = match self.scene_background {
						Some(index) => {
							let registration = &mut self.registrations[index];
							let state = registration.state;
							(Some(registration.background()), state)
						}
						None => (None, RenderPassState::Enabled),
					};
					let mut scene_background = SceneBackgroundFrame::new(installed, state, pipeline_manager_id, *scene);
					let dirty = pipeline_manager.adopt_and_check_dirty(
						frame,
						&sinks[start..end],
						transforms,
						&mut scene_background,
						&self.fields,
					);
					scene_manager_dirty[scene.index()] = scene_manager_dirty[scene.index()].max(dirty);
				}

				// Drain shared feature dirty state once per frame before inspecting per-sink pre-overlay nodes.
				let registration_dirty: SmallVec<[SceneDirty; 16]> = self
					.registrations
					.iter_mut()
					.map(|registration| registration.installed().take_scene_dirty())
					.collect();

				let global_can_cache = debug_slots_taken == 0
					&& !pipelines_pending
					&& !has_pending_commands
					&& !resource_or_pipeline_changed
					&& !self.fields.changed();
				let mut sink_cache_actions: SmallVec<[(SinkId, scene_cache::CacheAction); 16]> = SmallVec::new();
				for sink in &mut sinks {
					let sink_id = sink.index();
					let Some(entry) = self.graph.sinks[sink_id].as_mut() else {
						continue;
					};
					let SinkMode::Scene {
						pending_init, cache, ..
					} = &mut entry.mode
					else {
						sink_cache_actions.push((sink_id, scene_cache::CacheAction::RenderOnly));
						continue;
					};
					let can_cache = global_can_cache
						&& !*pending_init
						&& sink.history_continues()
						&& !matches!(entry.target, SinkTarget::XrView { .. })
						&& !matches!(swapchains[sink_id], SinkFrame::Acquired(_, _, _, Some(_)))
						&& self.graph.render_targets.get("main", sink_id).is_some()
						&& !screenshot_requests
							.iter()
							.zip(&screenshot_captures)
							.any(|((captured_sink, _), resolved)| {
								*captured_sink == sink_id && matches!(resolved, Ok(resolved) if resolved.at != CapturePoint::Final)
							})
						&& self
							.pipeline_managers
							.iter()
							.all(|(scene, manager)| *scene != sink.scene() || manager.is_ready());

					let (dirty, pre_overlay_states) = collect_pre_overlay_state(
						sink_id,
						// A scene's own managers say what moved in it, so what moves in one doesn't draw another again.
						scene_manager_dirty[sink.scene().index()],
						self.scene_background,
						&self.graph.pass_nodes,
						&mut self.registrations,
						&registration_dirty,
					);

					let key = scene_cache::SinkCacheKey::from_sink(sink, time, pre_overlay_states);
					let action = cache.decide(frame, key, dirty, can_cache);
					match action {
						scene_cache::CacheAction::RestoreCached => {
							*sink = sink.with_scene_changed(false);
						}
						scene_cache::CacheAction::RenderAndSave => {
							// Render the saved frame without overlay VRS coarsening so panels can move/close cleanly.
							*sink = sink.with_coverage(crate::rendering::ScreenCoverage::default());
						}
						scene_cache::CacheAction::RenderOnly => {}
					}
					sink_cache_actions.push((sink_id, action));
				}
				let sink_cache_action = |sink_id: SinkId| {
					sink_cache_actions
						.iter()
						.find_map(|&(id, action)| (id == sink_id).then_some(action))
						.unwrap_or(scene_cache::CacheAction::RenderOnly)
				};
				let is_cached_sink = |sink_id: SinkId| sink_cache_action(sink_id) == scene_cache::CacheAction::RestoreCached;

				{
					let _span = debug_span!("Renderer::resize_render_targets", sinks = sinks.len()).entered();
					for sink in &sinks {
						// A render image follows its sink's extent like the sink's own targets do.
						if let SinkFrame::Image(_, image) = swapchains[sink.index()] {
							frame.resize_image(image.into(), sink.output_extent());
						}
						if is_cached_sink(sink.index()) {
							continue;
						}
						// Targets before the upscaling pass follow the render extent, and the rest the output extent.
						let extents = SinkExtents { render: sink.render_extent(), output: sink.output_extent() };
						// Resize the sink's images to their extent, divided for reduced-resolution targets.
						for (image, extent) in
							self.graph
								.render_targets
								.get_images_for_sink(sink.index(), extents, debug_slots_taken, self.marks)
						{
							frame.resize_image(image, extent);
						}
					}
				}

				// The frame-free work of the enabled passes, which a worker runs while this thread prepares the fields and
				// the scenes. The scene background stays here, since the scene pipelines prepare it.
				self.build_allocator.reset();
				let mut background_registration = None;
				let mut builds = SmallVec::<[crate::rendering::render_pass::RenderPassBuild<'_>; 8]>::new();
				for (index, registration) in self.registrations.iter_mut().enumerate() {
					if self.scene_background == Some(index) {
						background_registration = Some(registration);
						continue;
					}
					if registration.state != RenderPassState::Enabled {
						continue;
					}
					if let RegistrationKind::Pass(passes) = &mut registration.kind {
						// Each pass builds for the sink its node prepares with, apart from the debug views it shows.
						let sink_of = |sink_id: SinkId| {
							let node = self
								.graph
								.pass_nodes
								.iter()
								.find(|node| node.sink == sink_id && matches!(node.work, NodeWork::Pass(pass) if pass == index))?;
							if is_cached_sink(sink_id) && !node.node.is_over() {
								return None;
							}
							Some(node.sink_for(sinks.iter().find(|sink| sink.index() == sink_id)?))
						};
						passes.build(&sink_of, frame_allocator, &mut builds);
					}
				}
				let builds_empty = builds.is_empty();
				let build_allocator = &mut self.build_allocator;
				let build_passes = move || {
					let _span = debug_span!("Renderer::build_render_passes").entered();
					for build in &mut builds {
						build(build_allocator);
					}
				};

				// Per-manager sink slice and prepared schedules.
				type ManagerCommands<'a> = (std::ops::Range<usize>, SmallVec<[(SinkId, FrameSchedule<'a>); 16]>);
				let fields = &self.fields;
				let pipeline_managers = &mut self.pipeline_managers;
				let (debug_view_registry, scene_debug_views) = (&self.graph.debug_views, &self.graph.scene_debug_views);
				let renderer_sinks = &self.graph.sinks;
				let sinks_mut = &mut sinks;
				let scene_frame = &mut *frame;
				let cached_actions = &sink_cache_actions;
				let prepare_scenes = move |alley: &mut crate::core::execution::alley::Alley| {
					let frame = scene_frame;
					let _span = debug_span!("Renderer::prepare_pipeline_managers").entered();
					let sinks = sinks_mut;
					let pipeline_manager_commands: SmallVec<[ManagerCommands<'_>; 4]> = pipeline_managers
						.iter_mut()
						.enumerate()
						.map(|(pipeline_manager_id, (scene, pipeline_manager))| {
							let start = sinks.partition_point(|sink| scene_order(renderer_sinks, sink.index()) < scene.index());
							let end = sinks.partition_point(|sink| scene_order(renderer_sinks, sink.index()) <= scene.index());
							// The scene background is lent to the manager, which prepares it where it chooses.
							let (installed, state) = match background_registration.as_deref_mut() {
								Some(registration) => {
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
							if pipeline_manager.has_in_place_motion() {
								for sink in &mut sinks[start..end] {
									*sink = sink.with_scene_motion(true);
								}
							}
							let active_sinks: SmallVec<[Sink; 16]> = sinks[start..end]
								.iter()
								.copied()
								.filter(|sink| {
									!cached_actions.iter().any(|&(id, action)| {
										id == sink.index() && action == scene_cache::CacheAction::RestoreCached
									})
								})
								.collect();
							if active_sinks.is_empty() {
								return (start..end, SmallVec::new());
							}
							let commands = pipeline_manager.prepare(
								frame,
								&active_sinks,
								frame_allocator,
								transforms,
								alley,
								time,
								&mut scene_background,
								fields,
							);
							(start..end, commands)
						})
						.collect();
					pipeline_manager_commands
				};
				// Without work to overlap, the scenes prepare here and no worker wakes.
				let pipeline_manager_commands = if builds_empty {
					drop(build_passes);
					prepare_scenes(alley)
				} else {
					alley
						.beside(build_passes, prepare_scenes)
						.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
						.1
				};

				// A list of render pass commands with their pass and sink indices and the counter that times them.
				let render_pass_commands: SmallVec<
					[([Option<RenderPassReturn>; 2], PassNodeId, SinkId, Option<GpuCounter>); 64],
				> = {
					let _span = debug_span!("Renderer::prepare_render_passes").entered();
					let registrations = &mut self.registrations;
					let debug_view_registry = &self.graph.debug_views;
					self.graph
						.pass_nodes
						.iter_mut()
						.enumerate()
						.filter_map(|(node_id, node)| {
							if is_cached_sink(node.sink) && !node.node.is_over() {
								return None;
							}
							let sink = node
								.sink_for(sinks.iter().find(|sink| sink.index() == node.sink)?)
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
						if is_cached_sink(sink.index()) {
							continue;
						}
						let extents = SinkExtents { render: sink.render_extent(), output: sink.output_extent() };
						// Placement waits for pass prep so idle nodes alias incoming `main` and stand-ins redirect it.
						let idle = render_pass_commands
							.iter()
							.filter(|(commands, _, of, _)| *of == sink.index() && commands.iter().all(Option::is_none))
							.map(|(_, node, ..)| self.graph.pass_nodes[*node].node)
							.collect::<SmallVec<[RenderNode; 16]>>();
						// Alias non-overlapping targets; re-plan only when extents, uses, or idle/stand-in sets change.
						let standing_in = self
							.graph
							.pass_nodes
							.iter()
							.filter(|node| node.sink == sink.index() && node.hints(&self.registrations).writes_main_stand_in)
							.map(|node| node.node)
							.collect::<SmallVec<[RenderNode; 2]>>();
						if let Some(plan) = self.graph.render_targets.plan(sink.index(), extents, &idle, &standing_in) {
							frame.place_image_group(plan.group, &plan.members);
							first_uses.extend(plan.first_uses.into_iter().map(|first_use| (sink.index(), first_use)));
						}
					}
				}

				// The tiling of the shown debug views records only while a view is shown.
				let mut tail_commands: SmallVec<[(Option<RenderPassReturn>, SinkId, RenderNode); 16]> = SmallVec::new();
				let mut cache_commands: SmallVec<[(RenderPassReturn, SinkId); 16]> = SmallVec::new();
				let pipeline_compilation_client = &self.graph.pipeline_compilation_client;
				for (sink_id, entry) in self.graph.sinks.iter_mut().enumerate() {
					let Some(entry) = entry.as_mut() else {
						continue;
					};
					let Some(sink) = sinks.iter().find(|sink| sink.index() == sink_id) else {
						continue;
					};
					let action = sink_cache_action(sink_id);
					for tail in &mut entry.tails {
						let command = match tail {
							SinkTail::Presentation(_) if action == scene_cache::CacheAction::RestoreCached => continue,
							SinkTail::Presentation(copy) => {
								(copy.prepare(frame, sink, frame_allocator), sink_id, RenderNode::Presentation)
							}
							SinkTail::DebugView(_) if debug_slots_taken == 0 => continue,
							SinkTail::DebugView(present) => (
								present.prepare(frame, sink, frame_allocator, debug_slots_taken),
								sink_id,
								RenderNode::DebugView,
							),
						};
						tail_commands.push(command);
					}
					if let SinkMode::Scene { cache, .. } = &mut entry.mode {
						let final_target = entry.target.final_target();
						let command = match action {
							scene_cache::CacheAction::RenderOnly => None,
							scene_cache::CacheAction::RenderAndSave => cache.prepare_save(
								frame,
								pipeline_compilation_client,
								final_target,
								swapchain_format,
								tile_output_uses,
								sink,
								frame_allocator,
							),
							scene_cache::CacheAction::RestoreCached => cache.prepare_restore(frame, sink, frame_allocator),
						};
						if let Some(command) = command {
							cache_commands.push((command, sink_id));
						}
					}
				}

				let present_keys = swapchains
					.iter()
					.filter_map(|sink_frame| match sink_frame {
						SinkFrame::Acquired(present_key, ..) => Some(*present_key),
						SinkFrame::Hidden | SinkFrame::Unusable | SinkFrame::Removed | SinkFrame::Image(..) => None,
					})
					.collect::<SmallVec<[ghi::PresentKey; 16]>>();
				let mut frame_schedule = FrameSchedule::new(frame_allocator);
				// One-shot setup commands and vector-field updates must complete before any async compute scene stage reads them.
				let has_setup_work = !self.graph.pending_commands.is_empty() || fields_command.is_some();
				let mut prior_stage_waits: SmallVec<[WorkToken; 4]> = SmallVec::new();
				if has_setup_work {
					prior_stage_waits.push(frame_schedule.graphics("Frame Setup", &[], |_| {}));
				}

				for (pipeline_manager_id, (scene_sinks, mut schedules)) in
					pipeline_manager_commands.into_iter().enumerate()
				{
					let mut manager_terminals: SmallVec<[WorkToken; 4]> = SmallVec::new();
					for sink in &sinks[scene_sinks] {
						let sink_index = sink.index();
						if is_cached_sink(sink_index) {
							continue;
						}
						let node = RenderNode::Scene(pipeline_manager_id);
						let counter = scene_counters.iter().find_map(|(manager, counter_sink, counter)| {
							(*manager == pipeline_manager_id && *counter_sink == sink_index).then_some(counter.0)
						});
						let sink_schedule = schedules
							.iter()
							.position(|(id, _)| *id == sink_index)
							.map(|position| schedules.swap_remove(position).1)
							.filter(|schedule| !schedule.is_empty());

						let first_use_iter = first_uses
							.iter()
							.filter(|(first_use_sink, first_use)| *first_use_sink == sink_index && first_use.node == node)
							.map(|(_, first_use)| first_use);

						if let Some(sink_schedule) = sink_schedule {
							let discard_list: SmallVec<[ghi::BaseImageHandle; 8]> =
								first_use_iter.map(|first_use| first_use.image).collect();
							if !discard_list.is_empty() || counter.is_some() {
								frame_schedule.graphics("Scene Start", &prior_stage_waits, move |recording| {
									if !discard_list.is_empty() {
										recording.discard_images(&discard_list);
									}
									if let Some(counter) = counter {
										recording.start_counter(counter);
									}
								});
							}
							let terminals = frame_schedule.append_subschedule(sink_schedule, &prior_stage_waits);
							if let Some(counter) = counter {
								let end_token = frame_schedule.graphics("Scene End", &terminals, move |recording| {
									recording.end_counter(counter);
								});
								manager_terminals.push(end_token);
							} else {
								manager_terminals.extend(terminals);
							}
						} else {
							let clears: SmallVec<[(ghi::BaseImageHandle, ghi::ClearValue); 8]> = first_use_iter
								.filter_map(|first_use| Some((first_use.image, first_use.clear?)))
								.collect();
							if !clears.is_empty() {
								let clear_token = frame_schedule.graphics("Scene Clear", &prior_stage_waits, move |recording| {
									recording.clear_images(&clears);
								});
								manager_terminals.push(clear_token);
							}
						}
					}
					if !manager_terminals.is_empty() {
						prior_stage_waits = manager_terminals;
					}
				}

				drop(prepare_frame_work);

				let record_span = debug_span!("Renderer::record_commands", sinks = sinks.len()).entered();
				#[cfg(target_os = "macos")]
				let reserved = match (self.reserved_window, swapchains.first()) {
					(Some(window), Some(SinkFrame::Acquired(key, extent, swapchain, _))) => {
						Some((window, *key, *extent, *swapchain))
					}
					_ => None,
				};
				#[cfg(target_os = "macos")]
				let defer = reserved.is_some();
				#[cfg(not(target_os = "macos"))]
				let defer = false;

				// Pre-partition deferred window composition items before `submit_scene()` so the post-acquire closure
				// iterates tiny pre-filtered slices with no filtering scans, tracing spans, logging, or allocations.
				#[cfg(target_os = "macos")]
				let deferred_composition = if defer {
					let mut batch = DeferredComposition::default();
					for (index, (_, node, sink, _)) in render_pass_commands.iter().enumerate() {
						if matches!(swapchains[*sink], SinkFrame::Image(..)) {
							continue;
						}
						let pass = &self.graph.pass_nodes[*node];
						if pass.node.is_over() {
							batch.over_passes.push(index);
						} else if pass.terminal {
							batch.before_over_passes.push(index);
						}
					}
					for (index, (_, sink, node)) in tail_commands.iter().enumerate() {
						if matches!(swapchains[*sink], SinkFrame::Image(..)) {
							continue;
						}
						if *node == RenderNode::DebugView {
							batch.over_tails.push(index);
						} else {
							batch.before_over_tails.push(index);
						}
					}
					for (index, (_, sink)) in cache_commands.iter().enumerate() {
						if !matches!(swapchains[*sink], SinkFrame::Image(..)) {
							batch.cache_commands.push(index);
						}
					}
					batch
				} else {
					DeferredComposition::default()
				};

				frame_schedule.execute_frame(
					plan,
					graphics_queue_handle,
					compute_queue_handle,
					if defer { &[] } else { &present_keys },
					async_compute_enabled,
					|command_buffer_recording| {
						if let Some((counter, _)) = frame_counter {
							command_buffer_recording.start_counter(counter);
						}
						self.graph.pending_commands.drain_into(command_buffer_recording);
						if let Some(fields_command) = fields_command {
							fields_command(command_buffer_recording);
						}
					},
					|command_buffer_recording| {
						let mut capture_at = |recording: &mut ghi::implementation::CommandBufferRecording, at| {
							record_captures(recording, &screenshot_captures, &mut screenshot_transfers, at);
						};
						capture_at(command_buffer_recording, CapturePoint::AfterScene);

						{
							let _span = debug_span!("Renderer::record_render_pass_commands").entered();
							// Finish render images before windows so window passes sample this frame's picture.
							let in_phase = |sink: SinkId, images: bool| matches!(swapchains[sink], SinkFrame::Image(..)) == images;
							// Overlays that draw over a sink's final target record after the node or copy that fills it.
							for (images, over) in [(true, false), (true, true), (false, false), (false, true)] {
								for (commands, render_pass_id, sink, counter) in
									render_pass_commands.iter().filter(|(_, node, sink, _)| {
										let pass = &self.graph.pass_nodes[*node];
										in_phase(*sink, images)
											&& pass.node.is_over() == over
											&& !(defer && !images && (pass.terminal || over))
									}) {
									let node = self.graph.pass_nodes[*render_pass_id].node;
									let counter = counter.as_ref().map(|(counter, _)| *counter);
									record_node(command_buffer_recording, &first_uses, *sink, node, commands, counter);
									capture_at(command_buffer_recording, CapturePoint::AfterPass(*render_pass_id));
								}
								// Presentation copies fill the final target before overlays; debug views tile last.
								if defer && !images {
									continue;
								}
								let tails = tail_commands
									.iter()
									.filter(|(_, sink, node)| in_phase(*sink, images) && (*node == RenderNode::DebugView) == over);
								for (command, sink, node) in tails {
									record_node(command_buffer_recording, &first_uses, *sink, *node, &[*command], None);
								}
								// Static scene cache saves after terminal/presentation and restores before `Over` overlays.
								if !over {
									for (command, _) in cache_commands.iter().filter(|(_, sink)| in_phase(*sink, images)) {
										command(command_buffer_recording);
									}
								}
							}
						}

						// Final captures remain after every pass; duplicate requests receive independent transfer handles.
						if defer {
							return;
						}
						capture_at(command_buffer_recording, CapturePoint::Final);
						if let Some((counter, _)) = frame_counter {
							command_buffer_recording.end_counter(counter);
						}
					},
				);
				// Close the scene recording span before waiting for the display link so tracing does not stay open
				// across the wake wait or fire subscriber hooks inside the drawable-held presentation window.
				drop(record_span);

				#[cfg(target_os = "macos")]
				if let Some((window, key, extent, swapchain)) = reserved {
					// Only the terminal pass and overlays need a drawable. Let the GPU run everything
					// else while the app waits for the next display update.
					plan.submit_scene();
					let Some(app) = self.app.as_mut() else {
						return SmallVec::new();
					};
					let context = plan.frame().device();
					let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
					// Exit the run loop as soon as the display link delivers a drawable instead of draining queued
					// AppKit events; remaining events and post-poll UI work run on the next tick after `present()`.
					if !context.swapchain_ready(swapchain) && app.is_visible(window) {
						self.pending_events
							.extend(app.wait_for_wake(deadline, || context.swapchain_ready(swapchain)));
					}
					// The window can resize or become hidden during the wait. Keep the scene submission
					// in the frame synchronizer even when no drawable can accept this composition.
					self.last_display_target = None;
					if !app.is_visible(window) || app.extent(window) != Some(extent) {
						return SmallVec::new();
					}
					// Arm the wall-vs-thread-CPU watchdog right before acquiring the drawable; it stops immediately
					// after `execute_frame` (and `drawable.present()`) returns.
					let watchdog_start = PostAcquireStart::now();
					let Some(target) = context.take_drawable(key) else {
						return SmallVec::new();
					};
					post_acquire_start = Some(watchdog_start);
					self.last_display_target = Some(target);
					plan.graphics(
						graphics_queue_handle,
						Some("Window Composition"),
						&[],
						&present_keys,
						|recording| {
							let mut record_passes =
								|recording: &mut ghi::implementation::CommandBufferRecording, indices: &[usize]| {
									for &index in indices {
										let (commands, render_pass_id, sink, counter) = &render_pass_commands[index];
										let node = self.graph.pass_nodes[*render_pass_id].node;
										let counter = counter.as_ref().map(|(counter, _)| *counter);
										record_node(recording, &first_uses, *sink, node, commands, counter);
										record_captures(
											recording,
											&screenshot_captures,
											&mut screenshot_transfers,
											CapturePoint::AfterPass(*render_pass_id),
										);
									}
								};
							record_passes(recording, &deferred_composition.before_over_passes);
							for &index in &deferred_composition.before_over_tails {
								let (command, sink, node) = &tail_commands[index];
								record_node(recording, &first_uses, *sink, *node, &[*command], None);
							}
							for &index in &deferred_composition.cache_commands {
								let (command, _) = &cache_commands[index];
								command(recording);
							}
							record_passes(recording, &deferred_composition.over_passes);
							for &index in &deferred_composition.over_tails {
								let (command, sink, node) = &tail_commands[index];
								record_node(recording, &first_uses, *sink, *node, &[*command], None);
							}
							record_captures(
								recording,
								&screenshot_captures,
								&mut screenshot_transfers,
								CapturePoint::Final,
							);
							if let Some((counter, _)) = frame_counter {
								recording.end_counter(counter);
							}
						},
					);
				}

				present_keys
			});
		}
		#[cfg(target_os = "macos")]
		if let Some(start) = post_acquire_start {
			self.post_acquire_watchdog.record(&self.graph.metrics, start);
		}
		if let Some(completed_frame) = completed_frame {
			self.publish_gpu_metrics(completed_frame.frame_index());
		}

		if screenshot_transfers.iter().any(|transfer| matches!(transfer, Some(Ok(_)))) {
			self.graph.context.wait_for_synchronizer(self.render_finished_synchronizer);
		}

		let screenshots = screenshot_transfers
			.into_iter()
			.map(|transfer| {
				let handle = transfer.unwrap_or(Err(RendererScreenshotError::SinkUnavailable))?;
				self.graph.context.get_image_data(handle).map_err(RendererScreenshotError::Transfer)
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
		if self.graph.sinks.get(sink).is_none_or(Option::is_none) {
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
					.graph
					.render_targets
					.get(target, sink)
					.filter(|_| self.graph.render_targets.holds_scene_output(target, sink))
					.map(|(image, _)| image)
					.ok_or(RendererScreenshotError::TargetNotWritten)?;
				return Ok(resolved(CapturePoint::AfterScene, image.into()));
			}
			ScreenshotCapture::PreviousSceneTarget { target } => {
				return match self.graph.render_targets.history(target, sink) {
					// No pass writes the previous frame's copy, so any point in the frame reads the same data.
					Some(image) => Ok(ResolvedScreenshotCapture {
						previous_frame: true,
						..resolved(CapturePoint::AfterScene, image.into())
					}),
					None if self.graph.render_targets.get(target, sink).is_some() => {
						Err(RendererScreenshotError::TargetHasNoHistory)
					}
					None => Err(RendererScreenshotError::TargetNotWritten),
				};
			}
			ScreenshotCapture::AfterPass { pass, target } => (pass, target),
		};
		let mut matches = self
			.graph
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
		self.graph.graphics_queue_handle
	}

	/// Borrows the render thread's GHI context for setup work that must run before the first frame.
	pub fn context_mut(&mut self) -> &mut ghi::implementation::Context {
		&mut self.graph.context
	}

	/// Returns a client for requesting renderer-owned asynchronous pipelines.
	pub fn pipeline_manager_client(&self) -> crate::rendering::PipelineManagerClient {
		self.graph.pipeline_compilation_client.clone()
	}

	/// Closes the window for `handle`, draining in-flight GPU work before destroying its swapchain and native window.
	pub fn remove_window(&mut self, handle: Handle) {
		let Some(sink_id) = self.sink_of(handle) else {
			return;
		};
		let Some(SinkEntry {
			target: SinkTarget::Window { window, swapchain, .. },
			..
		}) = self.graph.sinks[sink_id].take_if(|entry| matches!(entry.target, SinkTarget::Window { .. }))
		else {
			return;
		};
		self.forget_sink(sink_id);
		// The swapchain goes before its window, since destroying its surface may still talk to the window.
		self.graph.context.destroy_swapchain(swapchain);
		if let Some(app) = &mut self.app {
			app.destroy_window(window);
		}
	}

	/// Stops rendering the render image for `handle`; targets stay allocated until the renderer drops.
	pub fn remove_render_image(&mut self, handle: Handle) {
		if let Some(sink_id) = self.sink_of(handle)
			&& self.graph.sinks[sink_id]
				.take_if(|entry| matches!(entry.target, SinkTarget::Image { .. }))
				.is_some()
		{
			self.forget_sink(sink_id);
		}
	}

	/// Resizes the render image for `handle` to `extent` from the next frame on, logging if unknown.
	pub fn set_render_image_extent(&mut self, handle: Handle, extent: Extent) {
		let sink_id = self.sink_of(handle);
		let Some(SinkEntry {
			target: SinkTarget::Image {
				extent: current,
				image,
				..
			},
			..
		}) = sink_id.and_then(|sink_id| self.graph.sinks[sink_id].as_mut())
		else {
			log::warn!(
				"The render image was not resized. The most likely cause is a handle that names no open render image, or one the renderer hasn't opened yet. Send the change after the renderer answered with `RenderImageReady`."
			);
			return;
		};
		let image = *image;
		*current = extent;
		let invalid = windows::sink_extent_problem(extent);
		if let Some(problem) = invalid {
			log::warn!(
				"Render image extent {extent:?} is unusable ({problem}), so rendering will be skipped until resized. The most likely cause is a collapsed panel or a dimension >= 65535. Pass width and height in 1..65535."
			);
		}
		// A frame this tick already decided renders at the new extent too, or skips if out of bounds.
		if let Some(decided) = sink_id.and_then(|sink_id| self.acquisitions.1.get_mut(sink_id))
			&& matches!(decided, SinkFrame::Image(..) | SinkFrame::Unusable)
		{
			*decided = if invalid.is_some() {
				SinkFrame::Unusable
			} else {
				SinkFrame::Image(extent, image)
			};
		}
		self.redraw_requested = true;
	}

	/// Removes all references to a closed sink so no subsequent frame renders it.
	fn forget_sink(&mut self, sink_id: SinkId) {
		// A sink decided at the start of this tick must not be rendered or presented.
		if let Some(sink_frame) = self.acquisitions.1.get_mut(sink_id) {
			*sink_frame = SinkFrame::Removed;
		}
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
		self.graph
			.sinks
			.get(self.main_window?)?
			.as_ref()
			.map(|entry| entry.target.handle())
	}

	/// The sink of the open window or render image created with `handle`.
	fn sink_of(&self, handle: Handle) -> Option<SinkId> {
		self.graph
			.sinks
			.iter()
			.position(|entry| entry.as_ref().is_some_and(|entry| entry.target.handle() == handle))
	}

	/// Whether any window is open.
	pub(crate) fn has_windows(&self) -> bool {
		self.open_windows().next().is_some()
	}

	/// Every open window with its sink.
	fn open_windows(&self) -> impl Iterator<Item = (SinkId, ghi::platform::window::WindowId, Handle)> {
		self.graph
			.sinks
			.iter()
			.enumerate()
			.filter_map(|(sink_id, entry)| match &entry.as_ref()?.target {
				SinkTarget::Window { window, handle, .. } => Some((sink_id, *window, *handle)),
				SinkTarget::Image { .. } | SinkTarget::XrView { .. } => None,
			})
	}

	/// Installs a pre-connected windowing app so the first [`Self::create_window`] skips connecting.
	pub(crate) fn set_window_app(&mut self, app: ghi::platform::window::App) {
		self.app = Some(app);
	}
	/// Creates a window's swapchain and sink; pair with [`Self::create_camera`] and update via [`Self::set_window_features`].
	pub fn create_window(&mut self, handle: Handle, window: Window) {
		let _span = tracing::debug_span!("Renderer::create_window").entered();
		let requested_features = window.features();
		let name = window.name();
		let extent = window.extent();
		let camera = window.camera();
		let over = window.over().and_then(|over| self.window_id(over));

		let mut features = ghi::platform::window::Features::empty();
		features.set(
			ghi::platform::window::Features::DECORATIONS,
			window.features().contains(window::Features::DECORATIONS),
		);
		features.set(
			ghi::platform::window::Features::CAPTURE_CURSOR,
			window.features().contains(window::Features::CAPTURE_CURSOR),
		);
		features.set(
			ghi::platform::window::Features::FILE_DROPS,
			window.features().contains(window::Features::FILE_DROPS),
		);
		// Unattended and XR-mirror windows use Immediate so display refresh never stalls the loop or headset.
		let presentation_mode = if self.unattended {
			features |= ghi::platform::window::Features::BACKGROUND;
			ghi::PresentationModes::Inmediate
		} else if self.graph.context.xr_display().is_some() {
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
			let window = app.create_window(name, extent, features, over)?;
			// The window may open at another size than asked, such as on a display of another scale.
			let handles = app.os_handles(window).ok_or("the window closed as it opened")?;
			Ok((window, handles, app.extent(window).unwrap_or(extent)))
		});

		let (window, handles, window_extent) = match window {
			Ok(opened) => opened,
			Err(msg) => {
				log::error!(
					"Failed to create GHI window: {msg}. The most likely cause is missing platform graphics support or an incomplete environment setup. See {}.",
					crate::online_docs_url("use/setup/environment")
				);
				return;
			}
		};
		// Tile functions write swapchains as render attachments, so only compute-backed tiles or debug views need `Storage`.
		// A UI drawn over the window samples it for its backdrop blurs.
		let mut swapchain_uses = ghi::Uses::RenderTarget | ghi::Uses::Image | ghi::Uses::TransferSource;
		if !self.graph.context.supports_tile_functions() || self.graph.debug_view_settings.enabled {
			swapchain_uses |= ghi::Uses::Storage;
		}
		let swapchain_handle = self.graph.context.bind(
			ghi::context::SwapchainTarget::Window {
				handles: &handles,
				presentation_mode,
				desired_image_count: self.swapchain_images,
				fallback_extent: window_extent,
			},
			swapchain_uses,
		);
		if self.present_interval.is_some() {
			self.graph.context.set_present_interval(swapchain_handle, self.present_interval);
		}

		let sink_id = self.graph.sinks.len();
		let mode = match camera {
			Some(camera) => SinkMode::Scene {
				camera: *camera,
				last_shown: None,
				last_view: None,
				pending_init: false,
				cache: scene_cache::SceneFrameCache::default(),
			},
			None => SinkMode::WindowGraph { built: false },
		};
		self.graph.sinks.push(Some(SinkEntry {
			target: SinkTarget::Window {
				scene: SceneId::WORLD,
				window,
				swapchain: swapchain_handle,
				warned: false,
				handle,
				features: requested_features,
			},
			mode,
			tails: SmallVec::new(),
		}));
		self.main_window.get_or_insert(sink_id);
		tracing::info!(name, "Window opened");
		if camera.is_some() {
			self.open_scene_sink(sink_id);
		} else {
			// A window without a camera still closes the render graph.
			self.redraw_requested = true;
			self.start_fusion_catalog();
		}
	}

	/// Creates an offscreen render-image sink (swapchain format, rendered before windows so they can sample it);
	/// resize via [`Self::set_render_image_extent`] and stop via [`Self::remove_render_image`].
	pub fn create_render_image(&mut self, handle: Handle, render_image: RenderImage) -> ghi::ImageHandle {
		let extent = render_image.extent();
		let allocation_extent = if let Some(problem) = windows::sink_extent_problem(extent) {
			log::warn!(
				"Render image extent {extent:?} is unusable ({problem}), so rendering will be skipped until resized. The most likely cause is creating a render image with a zero or >= 65535 axis. Pass width and height in 1..65535, or resize it with `SetRenderImageExtent`."
			);
			Extent::rectangle(extent.width().clamp(1, 65534), extent.height().clamp(1, 65534))
		} else {
			extent
		};
		// Match swapchain uses for terminal passes, plus `Image` so window passes can sample it.
		let image = self.graph.context.build_image(
			ghi::resources::image::Builder::new(
				self.graph.context.swapchain_format(),
				ghi::Uses::RenderTarget | ghi::Uses::Storage | ghi::Uses::TransferSource | ghi::Uses::Image,
			)
			.name("Render image")
			.extent(allocation_extent),
		);
		let scene = render_image.scene();
		assert!(
			scene.index() < self.scenes.len(),
			"Render image names an unknown scene. The most likely cause is a scene id from another application. Show `SceneId::WORLD` or a scene `GraphicsApplication::create_scene` returned."
		);
		let sink_id = self.graph.sinks.len();
		self.graph.sinks.push(Some(SinkEntry {
			target: SinkTarget::Image {
				handle,
				scene,
				image,
				extent,
			},
			mode: SinkMode::Scene {
				camera: render_image.camera(),
				last_shown: None,
				last_view: None,
				pending_init: false,
				cache: scene_cache::SceneFrameCache::default(),
			},
			tails: SmallVec::new(),
		}));
		self.open_scene_sink(sink_id);
		image
	}

	/// Opens one sink per XR view for `display` and returns its controls, or `None` if unavailable/already open;
	/// change camera via [`Self::set_xr_camera`] and close via [`Self::remove_xr_display`].
	pub fn create_xr_display(&mut self, handle: Handle, display: XrDisplay) -> Option<&[ghi::platform::xr::Control]> {
		if self
			.graph
			.sinks
			.iter()
			.flatten()
			.any(|entry| matches!(entry.target, SinkTarget::XrView { .. }))
		{
			log::warn!(
				"The XR display was not opened. The most likely cause is that one is already open. Change the open display's camera with `SetXrCamera` instead."
			);
			return None;
		}
		let Some(xr_display) = self.graph.context.xr_display() else {
			log::warn!(
				"The XR display was not opened. The most likely cause is that the device has no XR runtime or headset. Set `render.ghi.features.xr` to `true`, start the runtime, and connect the headset."
			);
			return None;
		};
		for view in 0..xr_display.views.len() {
			let swapchain = self.graph.context.bind(
				ghi::context::SwapchainTarget::XrView(view),
				ghi::Uses::RenderTarget | ghi::Uses::Storage | ghi::Uses::Image | ghi::Uses::TransferSource,
			);
			let sink_id = self.graph.sinks.len();
			self.graph.sinks.push(Some(SinkEntry {
				target: SinkTarget::XrView {
					handle,
					scene: SceneId::WORLD,
					swapchain,
				},
				mode: SinkMode::Scene {
					camera: display.camera(),
					last_shown: None,
					last_view: None,
					pending_init: false,
					cache: scene_cache::SceneFrameCache::default(),
				},
				tails: SmallVec::new(),
			}));
			self.open_scene_sink(sink_id);
		}
		Some(self.graph.context.xr_controls())
	}

	/// Switches all views of the XR display `handle` to `camera` from the next frame on, logging if unknown.
	pub fn set_xr_camera(&mut self, handle: Handle, camera: Handle) {
		let mut changed = false;
		for entry in self.graph.sinks.iter_mut().flatten() {
			if matches!(entry.target, SinkTarget::XrView { handle: view, .. } if view == handle)
				&& let SinkMode::Scene { camera: current, .. } = &mut entry.mode
			{
				*current = camera;
				changed = true;
			}
		}
		if !changed {
			log::warn!(
				"The XR display's camera was not changed. The most likely cause is a handle that names no open XR display. Send the change after the tick that created the display."
			);
			return;
		}
		self.redraw_requested = true;
	}

	/// Closes the XR display for `handle` and destroys its view swapchains.
	pub fn remove_xr_display(&mut self, handle: Handle) {
		for sink_id in 0..self.graph.sinks.len() {
			let taken = self.graph.sinks[sink_id]
				.take_if(|entry| matches!(entry.target, SinkTarget::XrView { handle: view, .. } if view == handle));
			if let Some(SinkEntry {
				target: SinkTarget::XrView { swapchain, .. },
				..
			}) = taken
			{
				self.graph.context.destroy_swapchain(swapchain);
				self.forget_sink(sink_id);
			}
		}
	}

	/// Appends XR events from [`ghi::context::Context::poll_xr`]; call after [`Self::acquire_swapchain_images`].
	pub(crate) fn poll_xr(&mut self, events: &mut Vec<ghi::platform::xr::Event>) {
		self.graph.context.poll_xr(events);
	}

	/// Sets an output of the XR display, such as `LeftHand.Vibration`; see [`ghi::context::Context::set_xr_output`].
	pub(crate) fn set_xr_output(&mut self, output: &str, value: ghi::platform::xr::ControlValue) -> bool {
		self.graph.context.set_xr_output(output, value)
	}

	/// Closes the render graph and initializes `sink_id`'s scene pipelines and passes (or defers until ready).
	fn open_scene_sink(&mut self, sink_id: SinkId) {
		self.redraw_requested = true;
		// The first sink closes the render graph, so the fusions its steps group with can be read.
		self.start_fusion_catalog();
		if (self.defer_first_frame_sink_setup && self.started_frame_count == 0) || !self.fusions_planned() {
			// Defer pipeline warmup so first-paint window presentation stays fast.
			if let Some(SinkMode::Scene { pending_init, .. }) =
				self.graph.sinks[sink_id].as_mut().map(|entry| &mut entry.mode)
			{
				*pending_init = true;
			}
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

	/// Sets `scene`'s sun to the newest directional light, carried to every sink via [`Sink::sun`].
	pub fn create_directional_light(&mut self, scene: SceneId, handle: Handle, light: DirectionalLight) {
		self.scenes[scene.index()].sun_light = Some((handle, light));
		self.redraw_requested = true;
	}

	/// Sets `scene`'s fog to the newest height fog, carried to every sink via [`Sink::fog`].
	pub fn create_fog(&mut self, scene: SceneId, fog: ExponentialHeightFog) {
		self.scenes[scene.index()].fog = Some(fog);
		self.redraw_requested = true;
	}
}
/// Collects the combined [`SceneDirty`] level and enabled/bypassed pass states for `scene_background` and every
/// non-`Over` node belonging to `sink_id`.
fn collect_pre_overlay_state(
	sink_id: SinkId,
	mut dirty: SceneDirty,
	scene_background: Option<usize>,
	pass_nodes: &[PassNode],
	registrations: &mut [Registration],
	registration_dirty: &[SceneDirty],
) -> (SceneDirty, SmallVec<[RenderPassState; 16]>) {
	let mut states: SmallVec<[RenderPassState; 16]> = SmallVec::new();
	if let Some(background) = scene_background {
		dirty = dirty.max(registration_dirty[background]);
		states.push(registrations[background].state);
	}
	for node in pass_nodes {
		if node.sink != sink_id || node.node.is_over() {
			continue;
		}
		match &node.work {
			NodeWork::Pass(index) => {
				states.push(registrations[*index].state);
				dirty = dirty
					.max(registration_dirty[*index])
					.max(registrations[*index].passes().pass_scene_dirty(sink_id));
			}
			NodeWork::Run(run) => {
				for &step in run.steps() {
					states.push(registrations[step].state);
					dirty = dirty.max(registration_dirty[step]);
				}
			}
		}
	}
	(dirty, states)
}

/// Aggregates per-sink hints (jitter, blur bounds, coverage, scale, metered exposure) and read targets from post-scene pass nodes.
fn apply_pass_node_hints(
	sink: Sink,
	sink_id: SinkId,
	pass_nodes: &[PassNode],
	registrations: &[Registration],
	auto_exposure: bool,
	frame: u64,
) -> Sink {
	let (mut jitters_view, mut render_scale) = (false, 1.0f32);
	let (mut lens_blur, mut motion_blur, mut metered_exposure): (Option<[f32; 2]>, Option<crate::rendering::MotionBlurReach>, Option<f32>) =
		(None, None, None);
	let (mut coverage, mut read_targets) = (crate::rendering::ScreenCoverage::default(), crate::rendering::TargetSet::default());
	for node in pass_nodes.iter().filter(|node| node.sink == sink_id) {
		let hints = node.hints(registrations);
		jitters_view |= hints.jitters_view;
		lens_blur = match (lens_blur, hints.lens_blur) {
			(Some([a, b]), Some([c, d])) => Some([a.min(c), b.min(d)]),
			(left, right) => left.or(right),
		};
		motion_blur = match (motion_blur, hints.motion_blur) {
			(Some(a), Some(b)) => Some(crate::rendering::MotionBlurReach {
				shutter: a.shutter.min(b.shutter),
				max_radius: a.max_radius.min(b.max_radius),
			}),
			(left, right) => left.or(right),
		};
		coverage.extend(&hints.coverage);
		render_scale = render_scale.min(hints.render_scale);
		metered_exposure = hints.metered_exposure.or(metered_exposure);
		if node.state(registrations) == RenderPassState::Enabled {
			read_targets = read_targets.union(node.reads);
		}
	}
	let sink = match metered_exposure.filter(|_| auto_exposure) {
		Some(exposure) => sink.with_exposure_scale(exposure),
		None => sink,
	};
	let jitter = jitters_view.then(|| jitter_offset(frame, render_scale)).unwrap_or_default();
	sink.with_read_targets(read_targets)
		.with_lens_blur(lens_blur)
		.with_motion_blur(motion_blur)
		.with_coverage(coverage)
		.with_render_scale(render_scale)
		.with_jitter(jitter)
}

/// Formats `<kind>.<name>`, appending `@<sink>` on secondary sinks to keep metric names unique.
fn gpu_metric_name(kind: &str, name: &str, sink_id: SinkId) -> String {
	if sink_id == 0 {
		format!("{kind}.{name}")
	} else {
		format!("{kind}.{name}@{sink_id}")
	}
}

/// Records a node's commands under `counter`, discarding first-use targets when active or clearing them when idle so
/// aliased memory never leaks stale data.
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
	let active = commands.iter().any(Option::is_some);
	if active {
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
	match counter.filter(|_| active) {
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

/// Pre-resolved screenshot request so command recording only compares capture points and transfers handles.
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
	/// Named scene-pipeline target captured after all scene pipelines finish and before post-processing.
	SceneTarget {
		target: String,
	},
	/// Previous frame's copy of a [`create_history_target`](crate::rendering::render_pass::RenderPassBuilder::create_history_target) target (invalid on first frame or resize).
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
	submission::command_buffer::{CommandBufferRecording, CommonCommandBufferMode as _, TransferRecording as _},
	submission::frame::Frame as _,
	submission::queue::SubmissionPlan as _,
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
		FrameSchedule, Installed, InstalledBackground, InstalledFeature, InstalledPasses, InstalledSceneBackground, MainPlace,
		MainRenderTarget, PassHints, RenderFeature, RenderFeatureId, RenderPass, RenderPassBuilder, RenderPassState,
		SceneBackground, SceneBackgroundFrame, SceneDirty, SinkScope, WorkToken,
		pixel_steps::{
			Fusion, InstalledStep, InstalledSteps, PixelRun, PixelStep, Planned, has_adjacent_steps, load_fusions, plan,
		},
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
mod scene_cache;
#[cfg(test)]
mod tests;
mod windows;
