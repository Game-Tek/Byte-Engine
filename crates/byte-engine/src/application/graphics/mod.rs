//! Headed application runtime and graphics setup entry points.
//! Construct [`GraphicsApplication`], configure with [`GraphicsApplication::default_setup`] or individual passes, then run its loop.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

/// Owns the headed runtime coordinating windows, input, worlds, resources, audio, and rendering.
/// Configure via [`GraphicsApplication::default_setup`] (or individual passes) and drive with [`Self::do_loop`], [`Self::tick_with`], or [`Self::tick_stepped_with`].
pub struct GraphicsApplication {
	application: BaseApplication,

	clock: FrameClock,
	close: bool,

	inspector: InspectorState,
	configuration: Configuration,

	targets: TargetRoutes,
	/// The handle the open XR display was created with.
	xr_display: Option<crate::core::handle::Handle>,
	/// The devices of the XR display's tracked devices, whose outputs go to the display instead of to a gamepad.
	xr_devices: smallvec::SmallVec<[input::DeviceHandle; 3]>,
	/// This tick's XR display events, kept between ticks so polling allocates nothing.
	polled_xr_events: Vec<ghi::platform::xr::Event>,
	/// This tick's window events, kept between ticks so polling allocates nothing.
	polled_window_events: Vec<ghi::platform::window::Event>,
	/// Last reported pixel size and display scale per window, used by [`Self::layout_size`].
	window_scales: Vec<(ghi::platform::window::WindowId, crate::ui::Size, f32)>,
	/// The `ui.scale` setting, which multiplies every window's display scale, and the route that changes it.
	ui_scale: (f32, crate::configuration::ConfigurationPort),
	/// The text scale in effect.
	text_scale: f32,
	/// The `accessibility.` settings the player chose, and the route that changes them.
	accessibility: (crate::accessibility::Choices, crate::configuration::ConfigurationPort),
	/// The operating system's presentation preferences, as last reported.
	system_preferences: ghi::platform::window::Preferences,

	generator_factory: Factory<std::boxed::Box<dyn Generator>>,
	/// Routes every scene's playbacks to the audio worker once per tick, when `setup_default_audio` started one.
	audio_router: Option<crate::audio::routing::AudioRouter>,

	/// Per-[`SceneId`] message scope and camera/sun/fog routes; index 0 is the world scene.
	scenes: Vec<SceneRoutes>,

	input: InputState,
	/// `EntityHandle`-shared with pipeline compilers, loader lanes, and inspector threads.
	resource_manager: EntityHandle<ResourceManager>,
	renderer: Renderer,
	/// The UI material loader every UI pass shares, spawned by the first [`GraphicsApplication::setup_ui_render_pass`] call.
	ui_materials: Option<crate::ui::material::UiMaterials>,
	/// The loading timeline and whether it already moved to the loading thread.
	loader: LoaderState,
	/// Setup-time loading work executed in order once [`GraphicsApplication::launch_deferred_tasks_thread`] starts.
	deferred_tasks: Vec<defaults::DeferredTask>,

	threads: SmallVec<[Thread; 64]>,
	/// Persistent worker lanes; temporarily `None` during [`Self::run_lanes`] to prevent nested borrows.
	alley: Option<crate::core::execution::alley::Alley>,

	/// Where the metrics summary or rows are written when the application closes, until written.
	metrics_out: Option<std::path::PathBuf>,
	/// Observes world-spawned DDS entities and supplies writers when a debug destination is configured.
	streams: crate::inspector::DebugDataStreams,

	kill_after: Option<u64>,

	/// Per-tick host hooks (such as an installed overlay host bridge), temporarily taken during dispatch.
	tick_hooks: Vec<std::boxed::Box<dyn FnMut(&mut Self)>>,

	/// The device every context comes from. Declared last so the renderer's and the loader's contexts drop first.
	graphics_device: rendering::GraphicsDevice,
}

impl Drop for GraphicsApplication {
	fn drop(&mut self) {
		// An application closed from outside a tick still gets its metrics written and its event waiters released.
		self.inspector.events.close();
		self.write_metrics_out();
		// Join workers before dropping the renderer and its GHI context, since workers may hold transferred views.
		self.stop_worker_threads();
	}
}

/// Frame timing, fixed-step simulation accumulation, and idle loop pacing.
struct FrameClock {
	tick_count: u64,
	start_time: std::time::Instant,
	/// Accumulated frame deltas; kept separate from the wall clock so it stays consistent with paced deltas.
	elapsed: MediaTime,
	last_tick_instant: std::time::Instant,
	/// The display time of the last presented frame the clock has consumed, when the swapchain reported one.
	last_present_time: Option<std::time::Instant>,
	/// The minimum time between presented frames; the `max-frame-rate` parameter when given.
	present_interval: Option<std::time::Duration>,
	/// The fixed simulation step; the `simulation-rate` parameter when given.
	simulation_step: Option<MediaTime>,
	/// Simulated time that has not yet reached a whole fixed step.
	simulation_pending: MediaTime,
	/// The time the fixed steps run so far have consumed.
	simulation_elapsed: MediaTime,
	/// How far the frame lies between the two most recent steps; `1` when simulation runs once per frame.
	simulation_alpha: f32,
	/// Simulation time shown on screen: one step behind in stepped mode, latest step otherwise.
	display_time: MediaTime,
	/// The frame period the loop sleeps for when no window presents; see [`skipped_frame_pace`].
	skipped_frame_pace: std::time::Duration,
	/// The value of `elapsed` when `last_present_time` was consumed; later presented times land relative to it.
	elapsed_at_last_present: MediaTime,
	/// Whether frames are rendered only when something changed; the `render-on-demand` parameter.
	render_on_demand: bool,
	/// The frame period of an unattended run; the `unattended` parameter when given.
	unattended: Option<std::time::Duration>,
	/// When the next unattended tick may start.
	next_frame_at: std::time::Instant,
	/// Whether the last tick rendered because something changed, so this tick expects to render again.
	rendering_active: bool,
	/// Wakes this loop when state it cannot observe through window events changes.
	waker: LoopWaker,
	/// Whether the window system's waker reached [`Self::waker`].
	platform_waker_set: bool,
	/// The earliest tick the application asked for; see [`GraphicsApplication::schedule_tick`].
	requested_tick: Option<std::time::Instant>,
	/// World simulation clock separated from wall-clock pacing.
	world: crate::simulation::time::WorldClock,
	/// Dependency-injected time policy controlling world pause, scale, and single-stepping.
	time_source: std::sync::Arc<dyn crate::simulation::time::TimeSource>,
	/// Additional dependency-injected observers notified on world time state transitions.
	time_sinks: Vec<std::boxed::Box<dyn crate::simulation::time::TimeSink>>,
}

impl FrameClock {
	/// Advances the clock using display present timestamps when available (falling back to wall time without double-counting).
	/// Caps deltas at one pace after idle waits and [`STALL_FRAMES`] paces after stalls so simulation does not jump.
	fn sample_frame_time(&mut self, present_time: Option<std::time::Instant>, waited: bool) -> Time {
		// Unattended runs step by a fixed period regardless of wall time for deterministic replays.
		if let Some(period) = self.unattended {
			let delta = MediaTime::from_std(period);
			self.elapsed += delta;
			return Time::new(self.elapsed, delta);
		}
		let now = std::time::Instant::now();
		// Ignore stale present timestamps from before an idle/hidden stretch so we don't fold that gap into the next delta.
		let present_time =
			present_time.filter(|present_time| *present_time + self.skipped_frame_pace >= self.last_tick_instant);
		let interval = match (present_time, self.last_present_time) {
			(Some(current), Some(previous)) if current > previous => {
				let target = self.elapsed_at_last_present + MediaTime::from_std(current - previous);
				target.max(self.elapsed) - self.elapsed
			}
			_ => MediaTime::from_std(now - self.last_tick_instant),
		};
		let (delta, advance) = frame_delta(interval, MediaTime::from_std(self.skipped_frame_pace), waited);
		self.last_tick_instant = now;
		self.elapsed += advance;
		if present_time.is_some() && present_time != self.last_present_time {
			self.last_present_time = present_time;
			self.elapsed_at_last_present = self.elapsed;
		}
		Time::new(self.elapsed, delta)
	}
}

/// Tracks the main camera-bearing window, the latest camera assigned to it by the game or a sequence,
/// and whether an engine-managed debug camera override is currently shown instead.
#[derive(Default)]
struct MainWindowCamera {
	window: Option<crate::core::handle::Handle>,
	/// Latest camera assigned to [`Self::window`] by window creation or a game/sequence `SetWindowCamera`.
	game_camera: Option<crate::core::handle::Handle>,
	/// Engine-managed debug camera handle created lazily on first [`crate::inspector::DebugCameraCommand::Set`].
	debug_camera: Option<crate::core::handle::Handle>,
	/// Whether [`Self::debug_camera`] is currently overriding [`Self::game_camera`] on [`Self::window`].
	debug_active: bool,
}

impl MainWindowCamera {
	/// Records the first camera-bearing window opened by the application.
	fn register_window(&mut self, window: crate::core::handle::Handle, camera: Option<crate::core::handle::Handle>) {
		if self.window.is_none() && camera.is_some() {
			self.window = Some(window);
			self.game_camera = camera;
		}
	}

	/// Routes a game/sequence `SetWindowCamera` message, always remembering the latest game camera for the main
	/// window while suppressing renderer switches on that window whenever the debug camera override is active.
	fn route_window_camera(
		&mut self,
		window: crate::core::handle::Handle,
		camera: crate::core::handle::Handle,
	) -> Option<(crate::core::handle::Handle, crate::core::handle::Handle)> {
		if self.window == Some(window) {
			self.game_camera = Some(camera);
			if self.debug_active {
				return None;
			}
		}
		Some((window, camera))
	}

	/// Activates the engine-managed debug camera on the main window, returning the renderer camera switch when
	/// transitioning from inactive to active.
	fn activate_debug_camera(
		&mut self,
		debug_camera: crate::core::handle::Handle,
	) -> Option<(crate::core::handle::Handle, crate::core::handle::Handle)> {
		self.debug_camera = Some(debug_camera);
		if !self.debug_active {
			self.debug_active = true;
			return self.window.map(|window| (window, debug_camera));
		}
		None
	}

	/// Releases the debug camera override and returns the renderer switch back to the latest tracked game camera.
	fn release_debug_camera(&mut self) -> Option<(crate::core::handle::Handle, crate::core::handle::Handle)> {
		if self.debug_active {
			self.debug_active = false;
			return self.window.zip(self.game_camera);
		}
		None
	}

	/// Resolves the active camera handle reported to inspector viewport clients.
	fn active_camera(&self, reported: Option<crate::core::handle::Handle>) -> Option<crate::core::handle::Handle> {
		reported.or(if self.debug_active {
			self.debug_camera
		} else {
			self.game_camera
		})
	}
}

/// Runtime inspector, HTTP server, screenshot broker, spatial query bridge, viewport camera override, and event signal.
struct InspectorState {
	/// Shared via `EntityHandle` because console and HTTP `'static` handler threads outlive [`GraphicsApplication::new`]'s by-value return.
	inspector: EntityHandle<DefaultInspector>,
	/// Keeps the HTTP inspector transport listening while the application lives.
	_http: HttpInspectorServer,
	/// Inspector screenshot requests answered by the loop; `Arc`-shared for `'static` handler threads.
	screenshots: std::sync::Arc<crate::inspector::screenshot::ScreenshotBroker>,
	/// Wakes inspector event waiters after each tick and on close; `Arc`-shared for `'static` handler threads.
	events: std::sync::Arc<crate::inspector::EventSignal>,
	/// Main window camera ownership and debug camera override arbitration.
	camera: MainWindowCamera,
	/// World screen scene hit listener answering queued inspector pick requests.
	screen_hits: DefaultListener<CreateMessage<rendering::ScreenSceneHit>>,
	/// World physics raycast response listener answering queued inspector raycast requests.
	ray_responses: DefaultListener<CreateMessage<crate::simulation::physics::RayQueryResponse>>,
	/// In-flight inspector screen pick requests keyed by their world `ScreenSceneQuery` handle.
	pending_picks: Vec<(crate::core::handle::Handle, crate::inspector::queries::PickRequest)>,
	/// In-flight inspector raycast requests keyed by their world `RayQuery` handle.
	pending_raycasts: Vec<(crate::core::handle::Handle, crate::inspector::queries::RaycastRequest)>,
}

/// Message routes for windows, offscreen render images, and XR displays adopted before each frame.
struct TargetRoutes {
	window_events: DefaultChannel<ghi::platform::window::Event>,
	window_factory: (Factory<Window>, DefaultListener<CreateMessage<Window>>),
	window_features: DefaultListener<rendering::SetWindowFeatures>,
	window_pointers: DefaultListener<rendering::SetWindowPointer>,
	window_accessibility: DefaultListener<rendering::SetWindowAccessibility>,
	/// Watched for windows that aren't open; the interfaces read their own.
	window_interactions: DefaultListener<crate::ui::UiInteraction>,
	window_cameras: DefaultListener<rendering::SetWindowCamera>,
	window_closes: DefaultListener<rendering::CloseWindow>,
	render_image_factory: (
		Factory<rendering::RenderImage>,
		DefaultListener<CreateMessage<rendering::RenderImage>>,
	),
	render_images_ready: DefaultChannel<rendering::RenderImageReady>,
	render_image_extents: DefaultListener<rendering::SetRenderImageExtent>,
	render_image_deletes: DefaultListener<DeleteMessage>,
	xr_display_factory: (
		Factory<rendering::XrDisplay>,
		DefaultListener<CreateMessage<rendering::XrDisplay>>,
	),
	xr_cameras: DefaultListener<rendering::SetXrCamera>,
}

impl TargetRoutes {
	fn new(messages: &MessageScope) -> Self {
		let window_factory = messages.factory();
		let window_listener = window_factory.listener();
		let render_image_factory = messages.factory();
		let render_image_listener = render_image_factory.listener();
		let xr_display_factory = messages.factory();
		let xr_display_listener = xr_display_factory.listener();
		Self {
			window_events: messages.channel(),
			window_factory: (window_factory, window_listener),
			window_features: messages.channel().listener(),
			window_pointers: messages.channel().listener(),
			window_accessibility: messages.channel().listener(),
			window_interactions: messages.channel().listener(),
			window_cameras: messages.channel().listener(),
			window_closes: messages.channel().listener(),
			render_image_factory: (render_image_factory, render_image_listener),
			render_images_ready: messages.channel(),
			render_image_extents: messages.channel().listener(),
			render_image_deletes: messages.channel().listener(),
			xr_display_factory: (xr_display_factory, xr_display_listener),
			xr_cameras: messages.channel().listener(),
		}
	}
}

/// Input collector, world action sink, gamepad polling/outputs, and input layers.
struct InputState {
	/// Every window and gamepad event ends up here before the world's actions pull it.
	collector: input::InputCollector,
	/// The sink for actions declared through the world. It captures nothing.
	actions: input::InputSink,
	/// Input layers pulled before the world sink in registration order; see [`GraphicsApplication::add_input_layer`].
	layers: Vec<Box<dyn FnMut(&mut input::InputCollector)>>,
	gamepad_system: input::devices::gamepad::GamepadSystem,
	/// The held values and running pulses of every device output, which end pulses on time for the gamepad and XR layers.
	outputs: input::devices::outputs::DeviceOutputs,
	device_outputs: DefaultListener<input::SetDeviceOutput>,
	gamepad_class: Option<input::devices::device::DeviceClassHandle>,
	/// The keyboard's class, whose repeat timing follows the operating system's keyboard settings.
	keyboard_class: Option<input::devices::device::DeviceClassHandle>,
	/// Default `input.gamepad.` dead zone/curve settings and their configuration port.
	gamepad_analog: (GamepadAnalog, crate::configuration::ConfigurationPort),
}

/// The `LoaderState` enum tracks the application's loader from setup until the loading thread owns it.
enum LoaderState {
	/// No pipeline asked for the loader yet.
	Unused,
	/// Pipelines are adding lanes; the loader waits for the loading thread.
	Pending(rendering::resources::loading::Loader),
	/// The loading thread took the loader and every deferred task, so setup can add neither.
	Launched,
}

/// Per-scene scope and routes; subscribed at scene creation so lights created before sinks still reach them.
struct SceneRoutes {
	scope: MessageScope,
	cameras: DefaultListener<CreateMessage<Camera>>,
	/// Directional lights, the newest of which the renderer shows as the scene's sun.
	directional_lights: DefaultListener<CreateMessage<rendering::DirectionalLight>>,
	/// Fogs, the newest of which the renderer shows in the scene.
	fogs: DefaultListener<CreateMessage<rendering::ExponentialHeightFog>>,
}

impl SceneRoutes {
	/// Subscribes to the cameras, suns, and fogs of the scene whose objects are created on `scope`.
	fn new(scope: MessageScope) -> Self {
		Self {
			cameras: scope.factory::<Camera>().listener(),
			directional_lights: scope.factory::<rendering::DirectionalLight>().listener(),
			fogs: scope.factory::<rendering::ExponentialHeightFog>().listener(),
			scope,
		}
	}
}

impl GraphicsApplication {
	/// Creates the headed runtime and starts pipeline compilation servers; parameters follow `config.json` -> `BE_*` -> CLI override order.
	pub fn new(name: &str, parameters: &[Parameter]) -> Self {
		let start_time = std::time::Instant::now();

		let application = BaseApplication::new(name, parameters);
		// Opened once the base application installed the subscriber. Spans closed before the first tick count in its row.
		let _span = debug_span!("GraphicsApplication::new").entered();
		let messages = application.messages().clone();
		let world_messages = application.message_bus().new_scope("world");
		let application_events = application.events().clone();

		let resources_path = resolve_application_path(application.get_parameter("resources.path"), "resources");
		// Parameters go to the setup lanes as a slice, which can be shared, where the application cannot.
		let parameters = application.parameters();
		let render_parameters = parameters.scope(RENDER_PARAMETERS);
		let unattended = unattended_period(application.get_parameter("unattended"));

		let configuration = Configuration::new();
		let metrics = Arc::clone(application.metrics());
		let mut alley = crate::core::execution::alley::Alley::new();
		let waker = LoopWaker::default();
		// Subscribe config ports before startup parameters are queued below.
		let render_pass_configuration = configuration.register(RENDER_PASS_CONFIGURATION);
		let debug_view_configuration = configuration.register(DEBUG_VIEW_CONFIGURATION);
		let gamepad_analog = configuration.register(GAMEPAD_CONFIGURATION);
		let debug_views = Arc::new(rendering::DebugViewCatalog::default());
		let renderer_debug_views = Arc::clone(&debug_views);
		// The store and CPU services open on worker lanes while the windowing system and graphics device initialize
		// on the main thread (which AppKit requires and Metal's `!Send` device handles live on).
		let (
			(resource_storage, (inspector, console, retained_streams, targets, world, generator_factory)),
			(graphics_device, mut renderer, pipeline_compilation_servers),
		) = alley
			.join(
				(
					|| {
						let _span = debug_span!("GraphicsApplication::open_resource_store").entered();
						ReDBStorageBackend::new_writable(
							resources_path.clone(),
							Some(ResourceStorageMode::Files),
							Some(ResourceGpuCompressionPolicy::native()),
						)
						// The message names the store, the cause, and the fix; startup has no caller to return it to.
						.unwrap_or_else(|error| panic!("{error}"))
					},
					|| {
						let world = SceneRoutes::new(world_messages.clone());

						let mut inspector = DefaultInspector::new(
							application_events.clone(),
							configuration.clone(),
							world_messages.clone(),
							Arc::clone(&metrics),
						);
						inspector.set_debug_views(Arc::clone(&debug_views));
						// The renderer replaces a camera or a light created again under its handle, so an update is a
						// creation.
						let scope = &world_messages;
						inspector.register_message(NAME_UPDATE_MESSAGE_TYPE, scope.channel::<crate::gameplay::NameUpdate>());
						inspector.register_message(CAMERA_UPDATE_MESSAGE_TYPE, scope.channel::<rendering::CameraUpdate>());
						inspector.register_message(
							POINT_LIGHT_UPDATE_MESSAGE_TYPE,
							scope.channel::<rendering::PointLightUpdate>(),
						);
						inspector
							.register_message(CONE_LIGHT_UPDATE_MESSAGE_TYPE, scope.channel::<rendering::ConeLightUpdate>());
						inspector.register_message(
							DIRECTIONAL_LIGHT_UPDATE_MESSAGE_TYPE,
							scope.channel::<rendering::DirectionalLightUpdate>(),
						);
						inspector.register_message(DECAL_UPDATE_MESSAGE_TYPE, scope.channel::<rendering::DecalUpdate>());
						inspector.register_message(MESH_UPDATE_MESSAGE_TYPE, scope.channel::<rendering::MeshUpdate>());
						inspector.register_actions(world_messages.channel());
						let screen_hits = scope.factory::<rendering::ScreenSceneHit>().listener();
						let ray_responses = scope.factory::<crate::simulation::physics::RayQueryResponse>().listener();
						let inspector = EntityHandle::from(inspector);
						let screenshots = inspector.screenshot_broker();
						let events = inspector.event_signal();
						let retained_streams = std::sync::Arc::clone(inspector.streams());
						let console = crate::inspector::console::spawn(
							inspector.clone(),
							waker.clone(),
							application_events.listener(),
							parameters.scope("console"),
						);
						let http = HttpInspectorServer::new(inspector.clone(), waker.clone(), parameters.scope("inspector"));
						let inspector = InspectorState {
							inspector,
							_http: http,
							screenshots,
							events,
							camera: MainWindowCamera::default(),
							screen_hits,
							ray_responses,
							pending_picks: Vec::new(),
							pending_raycasts: Vec::new(),
						};

						let targets = TargetRoutes::new(&messages);
						let generator_factory = messages.factory();
						(inspector, console, retained_streams, targets, world, generator_factory)
					},
				),
				|| {
					let window_app = debug_span!("GraphicsApplication::connect_window_app").in_scope(|| {
						// Headless or non-main-thread callers fall back to lazy connection on first window creation.
						ghi::platform::window::App::new("main_window").ok()
					});
					let graphics_device = debug_span!("GraphicsDevice::new").in_scope(|| {
						rendering::GraphicsDevice::new(
							render_parameters,
							rendering::pipelines::visibility::VisibilityFeatures::from_parameters(render_parameters)
								.traces_rays(),
						)
					});
					let _span = debug_span!("Renderer::new").entered();
					let (mut renderer, servers) = rendering::renderer::Renderer::new(
						&graphics_device,
						&world_messages,
						render_parameters,
						render_pass_configuration,
						debug_view_configuration,
						renderer_debug_views,
						Arc::clone(&metrics),
						unattended.is_some(),
					);
					if let Some(app) = window_app {
						renderer.set_window_app(app);
					}
					(graphics_device, renderer, servers)
				},
			)
			.unwrap_or_else(|panic| std::panic::resume_unwind(panic));

		// InputState holds !Send platform handles (gamepad scanner, input layers), so construct it on the main thread.
		let mut collector = input::InputCollector::new();
		let actions = input::InputSink::new(collector.add_sink(), world_messages.channel())
			.with_declarations(world_messages.factory::<Action>().listener());
		let input = InputState {
			collector,
			actions,
			layers: Vec::new(),
			gamepad_system: input::devices::gamepad::GamepadSystem::new(),
			outputs: input::devices::outputs::DeviceOutputs::default(),
			device_outputs: messages.channel().listener(),
			gamepad_class: None,
			keyboard_class: None,
			gamepad_analog: (GamepadAnalog::DEFAULT, gamepad_analog),
		};

		// Debug builds keep the store on a host thread, so the asset manager installed later bakes into it.
		#[cfg(debug_assertions)]
		let resource_manager = EntityHandle::from(ResourceManager::hosted(resource_storage));
		#[cfg(not(debug_assertions))]
		let resource_manager = EntityHandle::from(ResourceManager::new(resource_storage));

		let refreshes = renderer.set_resource_manager(&resource_manager);
		// Register reflected posts after the renderer's shown-transforms listeners exist.
		inspector.inspector.register_message(
			TRANSFORMATION_UPDATE_MESSAGE_TYPE,
			world_messages.channel::<TransformationUpdate>(),
		);
		inspector
			.inspector
			.register_message(UI_INTERACTION_MESSAGE_TYPE, messages.channel::<crate::ui::UiInteraction>());
		for message_type in [DELETE_MESSAGE_TYPE, DESTROY_MESSAGE_TYPE] {
			inspector
				.inspector
				.register_message(message_type, world_messages.channel::<DeleteMessage>());
		}
		// The inspector lists stored resources, and it was created before the store finished opening.
		inspector.inspector.set_resource_manager(resource_manager.clone());
		// Every server compiles from the first request on, so no setup function has to start them.
		let mut threads = SmallVec::new();
		// Join console on close to restore the terminal; its presence also opens debug data streams.
		let console_running = console.is_some();
		threads.extend(console);
		for server in pipeline_compilation_servers {
			let resources = resource_manager.clone();
			threads.push(Thread::new(application.events().listener(), move |mut events| {
				let runtime = defaults::build_single_threaded_async_runtime();

				runtime.enter(|| {
					runtime.spawn(server.run(resources, Some(refreshes))).detach();
					defaults::drive_runtime(&runtime, || matches!(events.read(), Some(Events::Close)));
				});
			}));
		}
		// An unattended run paces itself, so no presentation cap applies.
		let present_interval = parse_rate_hz(application.get_parameter("max-frame-rate"))
			.filter(|_| unattended.is_none())
			.map(|rate| std::time::Duration::from_secs_f64(1.0 / rate));
		renderer.set_present_interval(present_interval);
		renderer.set_target_frame_interval(unattended);
		let simulation_step =
			parse_rate_hz(application.get_parameter("simulation-rate")).map(|rate| MediaTime::from_seconds_f64(1.0 / rate));
		let render_on_demand = application
			.get_parameter("render-on-demand")
			.is_some_and(|parameter| parameter.as_bool_simple());
		queue_startup_parameters(application.parameters(), &configuration, RENDER_PASS_CONFIGURATION);
		queue_startup_parameters(application.parameters(), &configuration, DEBUG_VIEW_CONFIGURATION);
		let ui_scale = configuration.register(UI_CONFIGURATION);
		ui_scale.declare(
			crate::ui::geometry::scale::SETTINGS
				.iter()
				.map(|setting| setting.parameter(1.0)),
		);
		queue_startup_parameters(application.parameters(), &configuration, UI_CONFIGURATION);
		input.gamepad_analog.1.declare(
			GAMEPAD_SETTINGS
				.iter()
				.map(|setting| setting.parameter(GamepadAnalog::DEFAULT)),
		);
		queue_startup_parameters(application.parameters(), &configuration, GAMEPAD_CONFIGURATION);
		let accessibility = configuration.register(ACCESSIBILITY_CONFIGURATION);
		accessibility.declare(
			crate::accessibility::SETTINGS
				.iter()
				.map(|setting| setting.parameter(crate::accessibility::Choices::default())),
		);
		queue_startup_parameters(application.parameters(), &configuration, ACCESSIBILITY_CONFIGURATION);

		let kill_after = application
			.get_parameter("kill-after")
			.map(|parameter| parameter.parse::<u64>().unwrap_or_else(|error| panic!("{error}")));
		let metrics_out = application
			.get_parameter("metrics-out")
			.map(|parameter| std::path::PathBuf::from(parameter.value()));
		let destination = application
			.get_parameter("debug.streams")
			.map(Parameter::value)
			.filter(|value| !value.is_empty());
		let streams = (destination.is_some() || console_running).then(|| {
			let changes_only = application
				.get_parameter("debug.streams.changes-only")
				.is_some_and(|parameter| parameter.as_bool_simple());
			let output = crate::inspector::StreamOutput::open(destination, changes_only, start_time, retained_streams)
				.unwrap_or_else(|error| {
					panic!(
						"Data stream destination could not be opened. The most likely cause is that the `debug.streams` path '{}' names a directory that does not exist: {error}",
						destination.unwrap_or_default()
					)
				});
			Arc::new(output)
		});

		let streams = crate::inspector::DebugDataStreams::new(&world_messages, streams);
		let time_source = inspector.inspector.time_source();

		GraphicsApplication {
			application,
			clock: FrameClock {
				tick_count: 0,
				start_time,
				elapsed: MediaTime::from_std(start_time.elapsed()),
				last_tick_instant: std::time::Instant::now(),
				last_present_time: None,
				present_interval,
				simulation_step,
				simulation_pending: MediaTime::ZERO,
				simulation_elapsed: MediaTime::ZERO,
				simulation_alpha: 1.0,
				display_time: MediaTime::ZERO,
				skipped_frame_pace: skipped_frame_pace(present_interval, None),
				elapsed_at_last_present: MediaTime::ZERO,
				render_on_demand,
				unattended,
				next_frame_at: std::time::Instant::now(),
				rendering_active: true,
				waker,
				platform_waker_set: false,
				requested_tick: None,
				world: crate::simulation::time::WorldClock::new(),
				time_source,
				time_sinks: Vec::new(),
			},
			close: false,

			inspector,
			configuration,

			targets,
			xr_display: None,
			xr_devices: smallvec::SmallVec::new(),
			polled_xr_events: Vec::new(),
			polled_window_events: Vec::new(),
			window_scales: Vec::new(),
			ui_scale: (1.0, ui_scale),
			text_scale: 1.0,
			accessibility: (crate::accessibility::Choices::default(), accessibility),
			system_preferences: ghi::platform::window::Preferences::default(),

			generator_factory,
			audio_router: None,

			scenes: vec![world],

			input,
			resource_manager,
			renderer,
			ui_materials: None,
			loader: LoaderState::Unused,
			deferred_tasks: Vec::with_capacity(8),

			threads,
			alley: Some(alley),

			metrics_out,
			streams,

			kill_after,

			tick_hooks: Vec::new(),

			graphics_device,
		}
	}

	/// Returns the name the application was created with.
	pub fn get_name(&self) -> &str {
		self.application.get_name()
	}

	/// Runs one graphics tick without application code and returns whether the application keeps running.
	pub fn tick(&mut self) -> bool {
		self.tick_with(|_, _| {}).is_some()
	}

	/// Returns frame-local storage for temporary allocations during the current tick.
	pub fn frame_allocator(&self) -> &bumpalo::Bump {
		&self.application.frame_allocator
	}

	/// Returns the frame's blend factor (`0..=1`) between the two most recent simulation steps; match this for UI tracking [`crate::rendering::ShownTransforms`].
	pub fn simulation_alpha(&self) -> f32 {
		self.clock.simulation_alpha
	}

	/// Returns the configuration exchange used to inspect startup update results.
	pub fn configuration(&self) -> &Configuration {
		&self.configuration
	}

	/// Closes `window`; closing the main window quits the application on the next tick.
	fn close_window(&mut self, window: crate::core::handle::Handle) {
		if self.renderer.main_window() == Some(window) {
			self.application.events().send(Events::Close);
		} else {
			if let Some(id) = self.renderer.window_id(window) {
				self.window_scales.retain(|(window, ..)| *window != id);
			}
			self.renderer.remove_window(window);
		}
	}

	/// Native [`ghi::platform::window::WindowId`] for `window`, or `None` until opened on the tick after creation.
	pub fn window_id(&self, window: crate::core::handle::Handle) -> Option<ghi::platform::window::WindowId> {
		self.renderer.window_id(window)
	}

	/// Window layout size (`pixels / ui_scale`) for [`crate::ui::layout::engine::Engine::evaluate`], or `None` until first resize.
	pub fn layout_size(&self, id: ghi::platform::window::WindowId) -> Option<crate::ui::Size> {
		let (pixels, scale) = self.window_pixels(id)?;
		Some(crate::ui::geometry::scale::layout_size(pixels, scale))
	}

	/// Pixels per layout unit (`display_scale * ui.scale`) for sizing pixel-space targets like render images.
	pub fn ui_scale(&self, id: ghi::platform::window::WindowId) -> Option<f32> {
		self.window_pixels(id).map(|(_, scale)| scale)
	}

	/// The size in pixels of the window `id` and its UI scale, from its last resize.
	fn window_pixels(&self, id: ghi::platform::window::WindowId) -> Option<(crate::ui::Size, f32)> {
		let (_, pixels, scale) = self.window_scales.iter().find(|(window, ..)| *window == id)?;
		let combined = scale * self.ui_scale.0;
		let effective_scale = if combined.is_finite() && combined > 0.0 {
			combined
		} else {
			1.0
		};
		Some((*pixels, effective_scale))
	}

	/// Routes window events and returns whether close was requested; window state changes trigger redraws, raw input does not.
	fn process_window_events(&mut self, wait: ghi::platform::window::Wait) -> bool {
		let _span = debug_span!("GraphicsApplication::process_window_events").entered();
		let mut close = false;
		let mut redraw = false;
		let mut display_changed = false;
		// A new `ui.scale` lays every UI out again, as a resize does.
		let (scale, port) = &mut self.ui_scale;
		let before = *scale;
		port.drain(scale, crate::ui::geometry::scale::SETTINGS);
		redraw |= *scale != before;
		let (choices, port) = &mut self.accessibility;
		port.drain(choices, crate::accessibility::SETTINGS);
		let (analog, port) = &mut self.input.gamepad_analog;
		drain_gamepad_analog(analog, port);
		if let Some(gamepad) = self.input.gamepad_class {
			// Defaults that change nothing are left out, so stick values skip them.
			let GamepadAnalog {
				stick_dead_zone,
				trigger_dead_zone,
				curve,
				actuation,
			} = *analog;
			let set = |dead_zone| (dead_zone != input::DeadZone::OFF).then_some(dead_zone);
			self.input.collector.set_vector_dead_zone(gamepad, set(stick_dead_zone));
			self.input.collector.set_float_dead_zone(gamepad, set(trigger_dead_zone));
			self.input.collector.set_response_curve(gamepad, (curve != 1.0).then_some(curve));
			self.input
				.collector
				.set_actuation(gamepad, (actuation != input::Actuation::DEFAULT).then_some(actuation));
		}
		// The events are taken out of the renderer first, since a closed window is removed from it while they're read.
		let mut events = std::mem::take(&mut self.polled_window_events);
		events.extend(self.renderer.poll_windows(wait));
		for event in events.drain(..) {
			match &event {
				ghi::platform::window::Event::App(ghi::platform::window::AppEvents::Quit) => close = true,
				// Dialog results only matter to whoever opened the dialog, which reads them from the window events.
				ghi::platform::window::Event::App(ghi::platform::window::AppEvents::Dialog { .. }) => {}
				// Assistive-tech requests are handled by the window's UI via window events.
				ghi::platform::window::Event::Accessibility { .. } => {}
				// Whoever made the window take files reads them from the window events.
				ghi::platform::window::Event::Files { .. } => {}
				ghi::platform::window::Event::App(ghi::platform::window::AppEvents::Preferences(preferences)) => {
					self.system_preferences = *preferences;
					if let Some(keyboard) = self.input.keyboard_class {
						self.input.collector.set_repeat(keyboard, keyboard_repeat(preferences));
					}
				}
				&ghi::platform::window::Event::Window { window: id, event } => {
					let window = self.renderer.window_handle(id);
					if matches!(event, ghi::platform::window::Events::Close) {
						// The main window's close button quits; another window's closes that window alone, unless its owner
						// wants to be asked.
						match window {
							Some(window) if self.renderer.main_window() != Some(window) => {
								let features = self.renderer.window_features(window);
								if !features.contains(rendering::Features::ASKS_TO_CLOSE) {
									self.close_window(window);
								}
							}
							_ => close = true,
						}
					}
					match event {
						ghi::platform::window::Events::Resize { width, height, scale } => {
							let pixels = crate::ui::Size::new(width, height);
							match self.window_scales.iter_mut().find(|(window, ..)| *window == id) {
								Some(entry) => *entry = (id, pixels, scale),
								None => self.window_scales.push((id, pixels, scale)),
							}
						}
						_ => {}
					}
					display_changed |= matches!(event, ghi::platform::window::Events::DisplayChanged { .. });
					redraw |= matches!(
						event,
						ghi::platform::window::Events::Resize { .. }
							| ghi::platform::window::Events::FocusChanged(_)
							| ghi::platform::window::Events::Minimize
							| ghi::platform::window::Events::Maximize
							| ghi::platform::window::Events::DisplayChanged { .. }
							| ghi::platform::window::Events::VisibilityChanged(true)
					);
					process_default_window_input(&mut self.input.collector, event, window);
				}
			}
			self.targets.window_events.send(event);
		}
		self.polled_window_events = events;
		// Recompute motion/text-scale preferences so UI animation, motion blur, and text sizing stay in sync.
		let choices = self.accessibility.0;
		let motion = crate::accessibility::motion_in_effect(choices.motion, &self.system_preferences);
		redraw |= self.renderer.motion() != motion;
		self.renderer.set_motion(motion);
		let text_scale = crate::accessibility::text_scale_in_effect(choices.text_scale, &self.system_preferences);
		redraw |= std::mem::replace(&mut self.text_scale, text_scale) != text_scale;
		if redraw {
			self.renderer.request_redraw();
		}
		if display_changed {
			self.clock.skipped_frame_pace = skipped_frame_pace(self.clock.present_interval, self.renderer.refresh_interval());
		}
		close
	}

	/// Pumps window events while waiting for displays to accept a frame (capped at [`STALL_FRAMES`] periods to avoid hanging).
	fn wait_for_displays(&mut self) -> bool {
		let _span = debug_span!("GraphicsApplication::wait_for_displays").entered();
		let deadline = std::time::Instant::now() + self.clock.skipped_frame_pace * STALL_FRAMES as u32;
		let mut close = false;
		while !close && !self.renderer.displays_ready() && std::time::Instant::now() < deadline {
			close |= self.process_window_events(ghi::platform::window::Wait::Until(deadline));
		}
		close
	}

	/// Computes the event wait for idle on-demand loops; callers must pair a blocking wait with `waker.end_wait()`.
	fn event_wait(&mut self) -> ghi::platform::window::Wait {
		if self.kill_after.is_some() {
			// Smoke runs count ticks, so they keep ticking while idle.
			return ghi::platform::window::Wait::Immediate;
		}
		// Unattended runs pace themselves in the tick, so they never wait for events either.
		if !self.clock.render_on_demand || self.clock.rendering_active || self.clock.unattended.is_some() {
			return ghi::platform::window::Wait::Immediate;
		}
		if !self.clock.platform_waker_set {
			let Some(platform_waker) = self.renderer.app_waker() else {
				// Without a window there is no event queue to wait in.
				return ghi::platform::window::Wait::Immediate;
			};
			self.clock.waker.set_platform_waker(move || platform_waker.wake());
			self.clock.platform_waker_set = true;
			// Connecting controllers report nothing through windows, so the event queue also wakes on device changes.
			if let Some(monitor) = self.input.gamepad_system.monitor()
				&& let Err(error) = self.renderer.wake_on_hid_changes(monitor)
			{
				log::warn!("{error}");
			}
		}

		let woken = self.clock.waker.begin_wait();
		let now = std::time::Instant::now();
		// Gamepads report nothing through the window system, so they are polled once per frame when they need it.
		let poll_at = self.input.gamepad_system.needs_polling().then(|| now + self.clock.skipped_frame_pace);
		// A running pulse must end on time even when nothing else wakes the application.
		let poll_at = poll_at.into_iter().chain(self.input.outputs.next_deadline()).min();
		let wait = idle_wait(woken, self.clock.requested_tick.take(), poll_at, now);
		if wait == ghi::platform::window::Wait::Immediate {
			self.clock.waker.end_wait();
		}
		wait
	}

	/// Applies queued gamepad/XR outputs, ends expired pulses, and polls newly connected/active gamepads.
	fn process_gamepad_events(&mut self) {
		let _span = debug_span!("GraphicsApplication::process_gamepad_events").entered();
		let now = std::time::Instant::now();

		let (gamepad_system, xr_devices) = (&self.input.gamepad_system, &self.xr_devices);
		let takes_outputs = |device| xr_devices.contains(&device) || gamepad_system.takes_outputs(device);
		// Forget devices that disconnected, so a pulse that ends later never reaches them.
		self.input.outputs.retain(takes_outputs);

		while let Some(message) = self.input.device_outputs.read() {
			let (output, value, duration) = (message.output(), message.value(), message.duration());
			match message.target() {
				input::OutputTarget::Device(device) => self.input.outputs.set(device, output, value, duration, now),
				input::OutputTarget::Seat(seat) => {
					// Every device records under the stub seat until platform seats are wired through.
					if seat != input::SeatHandle::stub() {
						continue;
					}
					// The output name's class picks the devices, such as `Gamepad` for `Gamepad.LowFrequencyRumble`.
					let class = output.split_once('.').map_or(output, |(class, _)| class);
					let Some(devices) = self.input.collector.devices_by_class_name(class) else {
						continue;
					};
					for device in devices.filter(|&device| takes_outputs(device)) {
						self.input.outputs.set(device, output, value, duration, now);
					}
				}
			}
		}

		// Only values that changed this tick, including pulses that ended, reach the devices.
		self.input.outputs.resolve(now, |device, output, value| {
			if self.xr_devices.contains(&device) {
				let accepted =
					integrations::xr_output_value(value).is_some_and(|value| self.renderer.set_xr_output(output, value));
				if !accepted {
					self.input.gamepad_system.warn_output_once(
						device,
						output,
						"Ignored an XR output. The most likely cause is that the XR display has no output of that name, or that the value isn't a Float. Set `LeftHand.Vibration` or `RightHand.Vibration` to a Float from 0 to 1",
					);
				}
				return;
			}
			self.input.gamepad_system.set_output(device, output, value);
		});
		self.input
			.gamepad_system
			.poll(&mut self.input.collector, self.input.gamepad_class);
	}

	/// Polls XR input/lifecycle events; returns true to close if the XR display closed and no windows remain.
	fn process_xr_events(&mut self) -> bool {
		let mut events = std::mem::take(&mut self.polled_xr_events);
		self.renderer.poll_xr(&mut events);
		let mut close = false;
		for event in events.drain(..) {
			integrations::process_default_xr_input(&mut self.input.collector, event);
			if event == ghi::platform::xr::Event::Closed
				&& let Some(display) = self.xr_display.take()
			{
				self.renderer.remove_xr_display(display);
				close |= !self.renderer.has_windows();
			}
		}
		self.polled_xr_events = events;
		close
	}

	/// Adopts newly created windows, cameras, lights, fogs, render images, and XR displays before rendering.
	fn prepare_renderer_state(&mut self) {
		let _span = debug_span!("GraphicsApplication::prepare_renderer_state").entered();
		while let Some(message) = self.targets.window_factory.1.read() {
			let handle = message.handle();
			let data = message.into_data();
			self.inspector.camera.register_window(handle, data.camera().copied());
			self.renderer.create_window(handle, data);
		}
		while let Some(change) = self.targets.window_features.read() {
			self.renderer.set_window_features(change.window(), change.features());
		}
		while let Some(change) = self.targets.window_pointers.read() {
			self.renderer.set_window_pointer(change.window(), change.pointer());
		}
		while let Some(change) = self.targets.window_accessibility.read() {
			let (window, update) = change.into_parts();
			self.renderer.set_window_accessibility(window, update);
		}
		while let Some(interaction) = self.targets.window_interactions.read() {
			if self.renderer.window_id(interaction.window()).is_none() {
				log::warn!(
					"The interface interaction was not played. The most likely cause is that its target, {}, isn't an open window. Send it to a window's handle, such as the main window's from `GET /viewport`.",
					interaction.window().id()
				);
			}
		}
		while let Some(close) = self.targets.window_closes.read() {
			self.close_window(close.window());
		}
		while let Some(message) = self.targets.render_image_factory.1.read() {
			let handle = message.handle();
			let image = self.renderer.create_render_image(handle, message.into_data());
			self.targets
				.render_images_ready
				.send(rendering::RenderImageReady::new(handle, image));
		}
		while let Some(change) = self.targets.render_image_extents.read() {
			self.renderer.set_render_image_extent(change.render_image(), change.extent());
		}
		while let Some(delete) = self.targets.render_image_deletes.read() {
			self.renderer.remove_render_image(*delete.handle());
			if self.xr_display == Some(*delete.handle()) {
				self.renderer.remove_xr_display(*delete.handle());
				self.xr_display = None;
			}
		}
		while let Some(message) = self.targets.xr_display_factory.1.read() {
			let handle = message.handle();
			if let Some(controls) = self.renderer.create_xr_display(handle, message.into_data()) {
				// The display's devices exist from now on, so actions bound to them resolve.
				self.xr_devices = integrations::register_xr_input(&mut self.input.collector, controls);
				self.xr_display = Some(handle);
			}
		}
		while let Some(change) = self.targets.xr_cameras.read() {
			self.renderer.set_xr_camera(change.display(), change.camera());
		}
		for (index, scene) in self.scenes.iter_mut().enumerate() {
			let id = SceneId::new(index);
			while let Some(message) = scene.cameras.read() {
				self.renderer.create_camera(message.handle(), message.into_data());
			}
			while let Some(message) = scene.directional_lights.read() {
				self.renderer
					.create_directional_light(id, message.handle(), message.into_data());
			}
			while let Some(message) = scene.fogs.read() {
				self.renderer.create_fog(id, message.into_data());
			}
		}
		while let Some(change) = self.targets.window_cameras.read() {
			if let Some((window, camera)) = self
				.inspector
				.camera
				.route_window_camera(change.window(), change.camera())
			{
				self.renderer.set_window_camera(window, camera);
			}
		}
	}

	/// Renders one frame and fulfills all pending screenshot readbacks from it (encoding happens on transport threads).
	fn render_frame(
		&mut self,
		requests: Vec<crate::inspector::screenshot::ScreenshotRequest>,
		time: crate::simulation::time::Time,
	) -> u64 {
		let _span = debug_span!("GraphicsApplication::render_frame").entered();
		let captures = requests
			.iter()
			.flat_map(|request| request.captures.iter().map(|selection| (selection.sink, &selection.capture)))
			.collect::<Vec<_>>();
		let alley = self.alley.as_mut().expect(
			"Alley is not available to render. The most likely cause is that a frame rendered from a lane of a run_lanes execution, which holds the lanes.",
		);
		let (frame, results) = self.renderer.prepare(
			self.clock.display_time,
			&self.application.frame_allocator,
			alley,
			&captures,
			time.elapsed(),
			time.delta(),
		);
		// Results follow the flattened capture order, so each request takes the next run of its own length.
		let mut results = results.into_iter();
		for request in requests {
			let captures = results
				.by_ref()
				.take(request.captures.len())
				.map(|result| result.map_err(crate::inspector::screenshot::ScreenshotError::from))
				.collect();
			request.complete(crate::inspector::screenshot::Screenshots { frame, captures });
		}
		frame
	}

	/// Panics if `simulation-rate` disagrees with presentation cadence under [`Self::tick_with`]; rechecked every tick because display refresh can change.
	fn assert_tied_simulation_rate(&self) {
		let Some(step) = self.clock.simulation_step else {
			return;
		};
		// Frames arrive at the unattended rate, or otherwise no faster than the slower of the cap and the display.
		let Some(present_interval) = self
			.clock
			.unattended
			.or_else(|| self.clock.present_interval.max(self.renderer.refresh_interval()))
		else {
			return;
		};
		assert!(
			rates_are_tied(step, MediaTime::from_std(present_interval)),
			"A simulation rate of {:.2} Hz cannot be met by a loop that presents {:.2} frames per second. The most likely cause is a simulation-rate parameter under GraphicsApplication::tick_with, which simulates once per frame; call GraphicsApplication::tick_stepped_with instead.",
			1.0 / step.as_seconds_f64(),
			1.0 / present_interval.as_secs_f64(),
		);
	}

	/// Runs the whole fixed steps this frame owes and schedules the tick the next one is due in.
	fn run_simulation_steps<S: FnMut(&mut Self, Time)>(&mut self, delta: MediaTime, simulate: &mut S) {
		if delta <= MediaTime::ZERO {
			return;
		}
		let step = self.clock.simulation_step.unwrap_or(DEFAULT_SIMULATION_STEP);
		self.clock.simulation_pending += delta;
		let (steps, remainder) = simulation_steps(self.clock.simulation_pending, step, MAX_SIMULATION_STEPS_PER_FRAME);
		self.clock.simulation_pending = remainder;
		for _ in 0..steps {
			let _span = debug_span!("GraphicsApplication::simulation_step").entered();
			self.clock.simulation_elapsed += step;
			let time = Time::new(self.clock.simulation_elapsed, step);
			simulate(self, time);
			// The step's state is complete once the callback has stepped its systems.
			self.renderer.step(time);
		}
		// Display one step behind so frames interpolate smoothly between the two latest simulation steps.
		self.clock.simulation_alpha = self.clock.simulation_pending.as_seconds_f32() / step.as_seconds_f32();
		self.clock.display_time = self.clock.simulation_elapsed - step + self.clock.simulation_pending;
		// Wake idle on-demand loops in time for the next fixed simulation step.
		self.schedule_tick(Some(std::time::Instant::now() + (step - self.clock.simulation_pending).to_std()));
	}

	/// Runs one tick simulating once per frame; panics if `simulation-rate` disagrees with presentation rate (use [`Self::tick_stepped_with`] instead).
	pub fn tick_with<R, F: FnOnce(&mut Self, Time) -> R>(&mut self, f: F) -> Option<R> {
		self.assert_tied_simulation_rate();
		self.tick_internal(|application, time| {
			let result = debug_span!("GraphicsApplication::user_tick").in_scope(|| f(application, time));
			if time.delta() > MediaTime::ZERO {
				// The step's state is complete once the callback has stepped its systems.
				application.renderer.step(time);
				application.clock.simulation_alpha = 1.0;
				application.clock.display_time = time.elapsed();
			}
			result
		})
	}

	/// Runs `lanes` across all alley lanes synchronously so published entity state is complete before subsequent systems step.
	/// Panics if called nested from a lane or while [`Self::alley_mut`] is borrowed; resumes any lane panic.
	pub fn run_lanes<L>(&mut self, lanes: L)
	where
		L: crate::core::execution::alley::AlleyFunction<()>,
	{
		// Move alley out during execution so lanes cannot re-enter or borrow it.
		let mut alley = self.alley.take().expect(
			"Alley is already executing. The most likely cause is that run_lanes was called from a lane of another execution.",
		);
		let executed = alley.execute(lanes);
		// Return the lanes before a panic resumes, so the application drops with them in place.
		self.alley = Some(alley);
		executed.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
	}

	/// Runs one tick with fixed-step `simulate` calls (decoupled from frame rate) followed by one `frame` update for UI/cameras/animation.
	/// Excess simulation debt is dropped rather than spiralling; frames interpolate one step behind.
	pub fn tick_stepped_with<R, S: FnMut(&mut Self, Time), F: FnOnce(&mut Self, Time) -> R>(
		&mut self,
		mut simulate: S,
		frame: F,
	) -> Option<R> {
		self.tick_internal(move |application, time| {
			application.run_simulation_steps(time.delta(), &mut simulate);
			let _span = debug_span!("GraphicsApplication::user_tick").entered();
			frame(application, time)
		})
	}

	/// Shared tick driver: ends the tick span before recording metrics so the tick's own duration is included.
	fn tick_internal<R, F: FnOnce(&mut Self, Time) -> R>(&mut self, run: F) -> Option<R> {
		let (result, clock) = self.tick_span(run);
		self.application.metrics().end_tick(clock);
		// Raised after the row exists, so a woken request reads this tick and the configuration states it settled.
		if self.close {
			self.inspector.events.close();
			self.write_metrics_out();
		} else {
			self.inspector.events.notify();
		}
		result
	}

	/// Writes the `metrics-out` file once, with every tick that has ended so far.
	fn write_metrics_out(&mut self) {
		let Some(path) = self.metrics_out.take() else {
			return;
		};
		let metrics = self.application.metrics();
		if let Err(error) = write_metrics(&path, metrics, &metrics.summary(None, false)) {
			log::error!(
				"Metrics could not be written to {}. The most likely cause is that the directory does not exist or is not writable: {error}",
				path.display()
			);
		}
	}

	/// Runs one tick inside its span and reports what the tick's metrics row records about it.
	fn tick_span<R, F: FnOnce(&mut Self, Time) -> R>(&mut self, run: F) -> (Option<R>, TickClock) {
		let _span = debug_span!("GraphicsApplication::tick").entered();

		self.application.message_bus().begin_tick();
		debug_span!("GraphicsApplication::reset_frame_allocator").in_scope(|| self.application.frame_allocator.reset());
		let wait = self.event_wait();
		let waited = wait != ghi::platform::window::Wait::Immediate;
		let mut close = self.process_window_events(wait);
		if waited {
			self.clock.waker.end_wait();
		}
		close |= matches!(self.application.next_event(), Some(Events::Close));

		// Hoist swapchain acquisition only when actively rendering (acquired images must be presented; new windows adopt after `run`).
		let present_time = if self.clock.rendering_active {
			close |= self.wait_for_displays();
			self.renderer.acquire_swapchain_images(|_| false)
		} else {
			None
		};
		if let Some(period) = self.clock.unattended {
			// Unattended runs render every window and nothing waits on a display, so the loop holds their rate here.
			std::thread::sleep(self.clock.next_frame_at.saturating_duration_since(std::time::Instant::now()));
			self.clock.next_frame_at = next_frame_deadline(self.clock.next_frame_at, period, std::time::Instant::now());
		} else if self.clock.tick_count > 0 && !waited && !self.renderer.presents_this_frame() {
			// Skip sleeping on tick 0; sleep on later non-presenting, non-waiting ticks to avoid spinning a core.
			std::thread::sleep(self.clock.skipped_frame_pace);
		}
		let wall_time = self.clock.sample_frame_time(present_time, waited);
		let world_tick = self.clock.world.advance(
			wall_time.delta(),
			self.clock.simulation_step,
			self.clock.time_source.as_ref(),
		);
		if world_tick.state_changed {
			use crate::simulation::time::TimeSink as _;
			if let Some(router) = &mut self.audio_router {
				router.on_time_state(world_tick.state);
			}
			for sink in &mut self.clock.time_sinks {
				sink.on_time_state(world_tick.state);
			}
		}

		// Acquisition sampled the XR display's input for the frame it began, so it's recorded with the gamepads'.
		close |= self.process_xr_events();
		self.process_gamepad_events();

		// Input layers pull first; the world sink pulls last without capturing.
		debug_span!("GraphicsApplication::update_input").in_scope(|| {
			// Held actions repeat against wall frame time so editor/UI repeat keeps working while world time is paused.
			self.input.collector.set_time(wall_time.elapsed().to_std());
			for layer in &mut self.input.layers {
				layer(&mut self.input.collector);
			}
			self.input.actions.pull(&mut self.input.collector, |_| input::Capture::Passed)
		});

		// Deliver validated non-blocking inspector posts and queued levels before user tick code so no system sees
		// half-spawned or out-of-order state.
		self.inspector.inspector.deliver_queued_messages();
		let alley = self.alley.as_mut().expect(
			"Alley is not available to spawn requested levels. The most likely cause is that a tick ran from a lane of a run_lanes execution, which holds the lanes.",
		);
		self.inspector.inspector.spawn_requested_levels(alley);
		self.service_inspector_queries();
		self.apply_inspector_debug_camera();

		self.streams.update();
		let result = run(self, world_tick.world);
		self.streams.update();
		self.run_tick_hooks();
		self.service_inspector_queries();
		self.apply_inspector_debug_camera();

		// Drain transforms every tick so publishers never block even when rendering is idle.
		self.renderer.update();
		self.prepare_renderer_state();
		let screenshot_requests = self.inspector.screenshots.drain();
		// Ask the renderer even when rendering anyway so passes adopt this tick's inputs before deciding next tick.
		let changed = self.renderer.needs_frame() || !screenshot_requests.is_empty();
		self.clock.rendering_active = changed || !self.clock.render_on_demand || self.clock.unattended.is_some();
		let frame = (self.clock.rendering_active || self.renderer.presents_this_frame())
			.then(|| self.render_frame(screenshot_requests, world_tick.world));
		self.publish_inspector_viewport();
		// Step audio after transforms are adopted so playbacks match shown positions.
		if let Some(router) = &mut self.audio_router {
			router.step(self.renderer.shown_transforms());
		}
		// Rendering may acquire more than the tick's start did, such as a hidden window a screenshot captures.
		let presented = frame.is_some_and(|frame| self.renderer.frame_acquired(frame));

		let clock = TickClock {
			tick: self.clock.tick_count,
			frame,
			time: self.clock.start_time.elapsed(),
			delta: wall_time.delta().to_std(),
			presented,
		};
		self.clock.tick_count += 1;
		self.streams.set_tick(self.clock.tick_count);

		if let Some(kill_after) = self.kill_after
			&& self.clock.tick_count >= kill_after
		{
			close = true;
		}

		if close {
			self.close();
			(None, clock)
		} else {
			(Some(result), clock)
		}
	}

	/// Drains queued inspector spatial queries (screen picks and physics raycasts) and fulfills completed responses.
	fn service_inspector_queries(&mut self) {
		let world = self.scenes[SceneId::WORLD.index()].scope.clone();
		for request in self.inspector.inspector.query_broker().drain_picks() {
			let query = world
				.create(rendering::ScreenSceneQuery::new(request.camera, request.pixel))
				.handle();
			self.inspector.pending_picks.push((query, request));
		}
		for request in self.inspector.inspector.query_broker().drain_raycasts() {
			let query = world
				.create(crate::simulation::physics::RayQuery::new(
					request.ray,
					request.max_distance,
				))
				.handle();
			self.inspector.pending_raycasts.push((query, request));
		}
		while let Some(message) = self.inspector.screen_hits.read() {
			let hit = message.data();
			if let Some(index) = self
				.inspector
				.pending_picks
				.iter()
				.position(|(query, _)| *query == hit.query())
			{
				let (_, request) = self.inspector.pending_picks.swap_remove(index);
				request.complete(hit.entity());
			}
		}
		while let Some(message) = self.inspector.ray_responses.read() {
			let response = message.data();
			if let Some(index) = self
				.inspector
				.pending_raycasts
				.iter()
				.position(|(query, _)| *query == response.query())
			{
				let (_, request) = self.inspector.pending_raycasts.swap_remove(index);
				request.complete(response.hit().map(crate::inspector::RayHitInfo::from));
			}
		}
		self.inspector.pending_picks.retain(|(_, request)| !request.is_abandoned());
		self.inspector
			.pending_raycasts
			.retain(|(_, request)| !request.is_abandoned());
	}

	/// Applies the latest debug camera override command from the inspector viewport service.
	fn apply_inspector_debug_camera(&mut self) {
		if self.inspector.camera.window.is_none() {
			return;
		}
		let Some(command) = self.inspector.inspector.viewport_service().take_debug_camera() else {
			return;
		};
		let world = self.scenes[SceneId::WORLD.index()].scope.clone();
		match command {
			crate::inspector::DebugCameraCommand::Set { camera, transform } => {
				let handle = match self.inspector.camera.debug_camera {
					Some(handle) => {
						if let Some(settings) = camera {
							world.factory::<Camera>().derive(handle, settings);
						}
						handle
					}
					None => world.create(camera.unwrap_or_else(Camera::new)).handle(),
				};
				world
					.channel::<TransformationUpdate>()
					.send(TransformationUpdate::new(handle, transform));
				if let Some((window, camera)) = self.inspector.camera.activate_debug_camera(handle) {
					self.renderer.set_window_camera(window, camera);
				}
			}
			crate::inspector::DebugCameraCommand::Release => {
				if let Some((window, game_camera)) = self.inspector.camera.release_debug_camera() {
					self.renderer.set_window_camera(window, game_camera);
				}
			}
		}
	}

	/// Publishes the main window's latest camera, view, and pixel extent to the inspector viewport service.
	fn publish_inspector_viewport(&self) {
		let window = self.inspector.camera.window;
		let game_camera = self.inspector.camera.game_camera;
		let (active_camera, view, extent) = window
			.and_then(|window| self.renderer.window_view(window))
			.map_or((None, None, None), |(camera, view, extent)| {
				(Some(camera), Some(view), Some([extent.width(), extent.height()]))
			});
		self.inspector.inspector.viewport_service().publish(
			crate::inspector::ViewportSnapshot {
				window,
				game_camera,
				active_camera: self.inspector.camera.active_camera(active_camera),
				debug_camera_active: self.inspector.camera.debug_active,
				extent,
				view,
			},
		);
	}

	/// Registers a per-tick engine host hook run after user tick code and before renderer adoption.
	pub(crate) fn add_tick_hook(&mut self, hook: impl FnMut(&mut Self) + 'static) {
		self.tick_hooks.push(std::boxed::Box::new(hook));
	}

	/// Runs all registered per-tick host hooks with mutable access to this application.
	fn run_tick_hooks(&mut self) {
		if self.tick_hooks.is_empty() {
			return;
		}
		let mut hooks = std::mem::take(&mut self.tick_hooks);
		for hook in &mut hooks {
			hook(self);
		}
		hooks.append(&mut self.tick_hooks);
		self.tick_hooks = hooks;
	}

	/// Returns the application's lifecycle event listener for background host threads.
	pub(crate) fn close_listener(&self) -> DefaultListener<Events> {
		self.application.events().listener()
	}

	/// Drains lifecycle events, then signals and joins all application worker threads.
	fn stop_worker_threads(&mut self) {
		if self.threads.is_empty() {
			return;
		}

		while self.application.next_event().is_some() {}
		self.application.events().send(Events::Close);
		self.threads.drain(..).for_each(|thread| {
			let _ = thread.join();
		});
	}

	/// Flags the application for closing.
	pub fn close(&mut self) {
		self.close = true;

		self.stop_worker_threads();

		let summary = self.application.metrics().summary(None, false);
		if let Some(delta) = &summary.delta {
			log::debug!(
				"Run stats over the last {} ticks: frame delta mean {:.3} ms, min {:.3} ms, max {:.3} ms, p99 {:.3} ms; time to first frame {:?}.",
				summary.ticks,
				delta.mean,
				delta.min,
				delta.max,
				delta.p99,
				summary.time_to_first_frame,
			);
		}
	}

	/// Returns a cross-thread waker to wake an idle `render-on-demand` loop when non-window state changes.
	pub fn waker(&self) -> LoopWaker {
		self.clock.waker.clone()
	}

	/// Requests a tick at `at` (earliest request wins per tick) so idle `render-on-demand` loops wake for timers/UI.
	pub fn schedule_tick(&mut self, at: Option<std::time::Instant>) {
		self.clock.requested_tick = self.clock.requested_tick.into_iter().chain(at).min();
	}

	/// Borrows the persistent worker alley for systems and frame work; panics if called inside [`Self::run_lanes`].
	pub fn alley_mut(&mut self) -> &mut crate::core::execution::alley::Alley {
		self.alley.as_mut().expect(
			"Alley is not available. The most likely cause is that alley_mut was called from a lane of a run_lanes execution, which holds the lanes.",
		)
	}

	/// Returns the input collector owning registered devices; declared [`Action`] events publish on the world channel.
	pub fn input(&self) -> &input::InputCollector {
		&self.input.collector
	}

	/// Returns mutable access to the input collector and world action sink for rebinding or adding custom sinks.
	pub fn actions_mut(&mut self) -> (&mut input::InputCollector, &mut input::InputSink) {
		(&mut self.input.collector, &mut self.input.actions)
	}

	/// Adds an input layer run before the world sink each tick (in registration order) so overlays/tools can capture input first.
	pub fn add_input_layer(&mut self, layer: impl FnMut(&mut input::InputCollector) + 'static) {
		self.input.layers.push(Box::new(layer));
	}

	/// Returns the renderer used by setup functions and advanced render integrations.
	pub fn renderer(&self) -> &Renderer {
		&self.renderer
	}

	/// Mutable renderer access for startup pipeline/resource setup before rendering begins.
	pub fn renderer_mut(&mut self) -> &mut Renderer {
		&mut self.renderer
	}

	/// Lazily creates and returns the shared resource loader; panics after [`GraphicsApplication::launch_deferred_tasks_thread`] starts.
	pub fn loader_mut(&mut self) -> &mut rendering::resources::loading::Loader {
		self.loader_and_renderer_mut().0
	}

	/// Returns the loader and the renderer together, for setup that shares render buffers with the loader.
	pub(crate) fn loader_and_renderer_mut(&mut self) -> (&mut rendering::resources::loading::Loader, &mut Renderer) {
		if let LoaderState::Unused = self.loader {
			self.loader = LoaderState::Pending(rendering::resources::loading::Loader::new(
				&self.graphics_device,
				self.application.parameters().scope("render.loading"),
				self.graphics_device.create_io_queue(ghi::io::ResourceIoQueueType::Concurrent),
			));
		}
		let LoaderState::Pending(loader) = &mut self.loader else {
			panic!(
				"Loader setup failed. The most likely cause is that a pipeline was set up after `GraphicsApplication::launch_deferred_tasks_thread` started the loading thread. Set up every pipeline first."
			);
		};
		(loader, &mut self.renderer)
	}

	/// Queues loading tasks to run in order on the loading thread; panics if called after [`GraphicsApplication::launch_deferred_tasks_thread`].
	pub fn add_deferred_task(&mut self, task: impl FnOnce(&compio::runtime::Runtime) + Send + 'static) {
		assert!(
			!matches!(self.loader, LoaderState::Launched),
			"Deferred task was not queued. The most likely cause is that it was added after `GraphicsApplication::launch_deferred_tasks_thread` started the loading thread. Add every task first."
		);
		self.deferred_tasks.push(std::boxed::Box::new(task));
	}

	/// Moves the loader and deferred tasks to the loading thread, closing setup to further lanes/tasks.
	pub(crate) fn take_loading_work(&mut self) -> (Option<rendering::resources::loading::Loader>, Vec<defaults::DeferredTask>) {
		let loader = match std::mem::replace(&mut self.loader, LoaderState::Launched) {
			LoaderState::Pending(loader) => Some(loader),
			LoaderState::Unused | LoaderState::Launched => None,
		};
		(loader, std::mem::take(&mut self.deferred_tasks))
	}

	/// Creates an isolated scene with its own message scope, sun, and fog (e.g. for a preview [`rendering::RenderImage`]).
	pub fn create_scene(&mut self, name: &str) -> SceneId {
		let scope = self.application.message_bus().new_scope(name);
		let id = self.renderer.create_scene(&scope);
		assert_eq!(
			id.index(),
			self.scenes.len(),
			"The renderer and the application number scenes alike."
		);
		if let Some(router) = &mut self.audio_router {
			router.follow(&scope);
		}
		self.scenes.push(SceneRoutes::new(scope));
		id
	}

	/// Returns the [`MessageScope`] for `scene`; panics if `scene` is not from this application.
	pub fn scene_messages(&self, scene: SceneId) -> &MessageScope {
		&self
			.scenes
			.get(scene.index())
			.expect("Scene is unknown. The most likely cause is a scene id from another application. Pass `SceneId::WORLD` or the id of a scene `create_scene` returned.")
			.scope
	}

	/// Returns the factory used to request new windows.
	pub fn window_factory(&self) -> &Factory<Window> {
		&self.targets.window_factory.0
	}

	/// Factory for offscreen [`rendering::RenderImage`] targets; listen for [`rendering::RenderImageReady`] on [`Self::messages`].
	pub fn render_image_factory(&self) -> &Factory<rendering::RenderImage> {
		&self.targets.render_image_factory.0
	}

	/// Factory for the [`rendering::XrDisplay`] (requires `render.ghi.features.xr`); registers `Headset`/`LeftHand`/`RightHand` devices.
	pub fn xr_display_factory(&self) -> &Factory<rendering::XrDisplay> {
		&self.targets.xr_display_factory.0
	}

	/// Application-level message scope for custom routes and [`ghi::platform::window::Event`] (subscribe before creating windows).
	pub fn messages(&self) -> &MessageScope {
		self.application.messages()
	}

	/// Shared message bus for diagnostics ([`MessageBus::topics`]) and creating isolated scopes ([`MessageBus::new_scope`]).
	pub fn message_bus(&self) -> &MessageBus {
		self.application.message_bus()
	}

	/// Returns the shared UI material loader, spawning its lane on first call (returns a no-op loader if called after launch).
	pub(crate) fn ui_materials(&mut self) -> crate::ui::material::UiMaterials {
		if let Some(materials) = &self.ui_materials {
			return materials.clone();
		}
		if matches!(self.loader, LoaderState::Launched) {
			log::error!(
				"UI materials can't be read. The most likely cause is that the first UI render pass was set up after `GraphicsApplication::launch_deferred_tasks_thread` started the loading thread. Set up a UI render pass before launching it."
			);
			return crate::ui::material::UiMaterials::none();
		}
		let resources = self.resource_manager_handle();
		let (loader, _) = self.loader_and_renderer_mut();
		// Few elements paint with materials, and a read is one small record, so one lane reads them all.
		let (client, lanes) = loader.spawn(crate::ui::material::UiMaterialLoader { resources }, 1, 1, 16);
		self.add_deferred_task(move |runtime| lanes.into_iter().for_each(|lane| runtime.spawn(lane.run()).detach()));
		let materials = crate::ui::material::UiMaterials::new(client);
		self.ui_materials = Some(materials.clone());
		materials
	}

	/// Spawns an async UI font loader on the application's loading thread; call before
	/// [`Self::launch_deferred_tasks_thread`].
	pub fn spawn_ui_font_loader(
		&mut self,
	) -> crate::rendering::resources::loading::LoaderClient<crate::ui::UiFontLoader> {
		let resources = self.resource_manager_handle();
		let (loader, _) = self.loader_and_renderer_mut();
		let (client, lanes) = loader.spawn(crate::ui::UiFontLoader { resources }, 2, 1, 16);
		self.add_deferred_task(move |runtime| lanes.into_iter().for_each(|lane| runtime.spawn(lane.run()).detach()));
		client
	}

	/// Spawns an async UI vector loader on the application's loading thread; call before
	/// [`Self::launch_deferred_tasks_thread`].
	pub fn spawn_ui_vector_loader(
		&mut self,
	) -> crate::rendering::resources::loading::LoaderClient<crate::ui::UiVectorLoader> {
		let resources = self.resource_manager_handle();
		let (loader, _) = self.loader_and_renderer_mut();
		let (client, lanes) = loader.spawn(crate::ui::UiVectorLoader { resources }, 4, 2, 64);
		self.add_deferred_task(move |runtime| lanes.into_iter().for_each(|lane| runtime.spawn(lane.run()).detach()));
		client
	}

	/// Effective reduced-motion preference (`accessibility.motion` or OS default); pass to [`crate::ui::layout::engine::Engine::set_motion`].
	pub fn motion(&self) -> crate::accessibility::MotionPreference {
		self.renderer.motion()
	}

	/// Effective text scale (`accessibility.text-scale` or OS default); pass to [`crate::ui::layout::engine::Engine::set_text_scale`].
	pub fn text_scale(&self) -> f32 {
		self.text_scale
	}

	/// Replaces the dependency-injected [`TimeSource`](crate::simulation::time::TimeSource) governing world simulation time.
	///
	/// By default, [`GraphicsApplication`] injects its [`DefaultInspector::time_source`] so the editor and HTTP `/time`
	/// control world time. Applications or tests can inject a custom source to override pause/scale behavior.
	pub fn set_time_source(&mut self, source: std::sync::Arc<dyn crate::simulation::time::TimeSource>) {
		self.clock.time_source = source;
	}

	/// Registers a dependency-injected [`TimeSink`](crate::simulation::time::TimeSink) notified whenever world time
	/// pauses, resumes, or changes scale (and immediately with the current state).
	pub fn add_time_sink(&mut self, mut sink: std::boxed::Box<dyn crate::simulation::time::TimeSink>) {
		sink.on_time_state(self.clock.world.state());
		self.clock.time_sinks.push(sink);
	}

	/// Registers a runtime configuration port under `prefix` and queues any matching startup parameters so none are missed.
	///
	/// Pass the returned port to application-owned systems that accept runtime settings, such as
	/// [`Physics::with_configuration`](crate::simulation::physics::Physics::with_configuration).
	pub fn configure(&self, prefix: &str) -> crate::configuration::ConfigurationPort {
		let port = self.configuration.register(prefix);
		queue_startup_parameters(self.application.parameters(), &self.configuration, prefix);
		port
	}

	/// Resolved startup parameters; slice per subsystem via [`Parameters::scope`].
	pub fn parameters(&self) -> &[Parameter] {
		self.application.parameters()
	}

	/// World [`MessageScope`] where entities and world-following systems (physics, scene graph) are created.
	pub fn world(&self) -> &MessageScope {
		&self.scenes[SceneId::WORLD.index()].scope
	}

	/// Shared inspector handle for in-process tools (e.g. editors) to query entities and post messages.
	pub fn inspector(&self) -> &EntityHandle<DefaultInspector> {
		&self.inspector.inspector
	}

	/// Returns the audio generator factory used by default audio setup.
	pub fn generator_factory(&self) -> &Factory<std::boxed::Box<dyn Generator>> {
		&self.generator_factory
	}

	/// Runs ticks until the application is closed.
	pub fn do_loop(&mut self) {
		while !self.close {
			self.tick();
		}
	}

	/// Returns the resource manager shared by rendering and asset setup.
	pub fn resource_manager(&self) -> &ResourceManager {
		&self.resource_manager
	}

	/// Shared resource manager handle for application-owned async loaders such as [`crate::animation::graph::AnimationPool`].
	pub fn resource_manager_handle(&self) -> EntityHandle<ResourceManager> {
		self.resource_manager.clone()
	}
}

impl Parameters for GraphicsApplication {
	fn get_parameter(&self, name: &str) -> Option<&Parameter> {
		self.application.get_parameter(name)
	}
}

/// Configuration prefix for per-pass enable/bypass states (`render.pass.<name>`).
const RENDER_PASS_CONFIGURATION: &str = "render.pass.";
/// The prefix of the UI settings: `ui.scale`.
const UI_CONFIGURATION: &str = "ui.";
/// Configuration prefix for default gamepad dead zones, response curve, and trigger actuation.
const GAMEPAD_CONFIGURATION: &str = "input.gamepad.";

/// Default gamepad dead zone, response curve, and actuation applied to bindings without overrides.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GamepadAnalog {
	/// The sticks' dead zone, which keeps a resting stick's drift from moving anything.
	stick_dead_zone: input::DeadZone,
	/// The triggers' dead zone, off by default so actuation reads a trigger's whole travel.
	trigger_dead_zone: input::DeadZone,
	/// The response curve exponent.
	curve: f32,
	/// Where a trigger presses and releases a Boolean action.
	actuation: input::Actuation,
}

impl GamepadAnalog {
	/// Sticks rest at zero inside 0.15, triggers keep their whole travel, and the response is straight.
	const DEFAULT: Self = Self {
		stick_dead_zone: input::DeadZone { inner: 0.15, outer: 1.0 },
		trigger_dead_zone: input::DeadZone::OFF,
		curve: 1.0,
		actuation: input::Actuation::DEFAULT,
	};
}

/// Largest `input.gamepad.response-curve` exponent accepted so stick remapping stays numerically stable.
const MAX_GAMEPAD_RESPONSE_CURVE: f32 = 10.0;

/// Runtime-validated `input.gamepad.` dead-zone, response-curve, and actuation settings.
const GAMEPAD_SETTINGS: &[crate::configuration::Setting<GamepadAnalog>] = &[
	crate::configuration::Setting {
		name: "stick-dead-zone.inner",
		accepts: crate::configuration::Accepts::Number { min: 0.0 },
		value: |analog| crate::configuration::Read::Number(f64::from(analog.stick_dead_zone.bounds().0)),
		apply: |analog, read| {
			let stick_dead_zone = dead_zone_inner(analog.stick_dead_zone, read.number(), "stick-dead-zone")?;
			Ok(GamepadAnalog {
				stick_dead_zone,
				..analog
			})
		},
	},
	crate::configuration::Setting {
		name: "stick-dead-zone.outer",
		accepts: crate::configuration::Accepts::Number { min: 0.0 },
		value: |analog| crate::configuration::Read::Number(f64::from(analog.stick_dead_zone.bounds().1)),
		apply: |analog, read| {
			let stick_dead_zone = dead_zone_outer(analog.stick_dead_zone, read.number(), "stick-dead-zone")?;
			Ok(GamepadAnalog {
				stick_dead_zone,
				..analog
			})
		},
	},
	crate::configuration::Setting {
		name: "trigger-dead-zone.inner",
		accepts: crate::configuration::Accepts::Number { min: 0.0 },
		value: |analog| crate::configuration::Read::Number(f64::from(analog.trigger_dead_zone.bounds().0)),
		apply: |analog, read| {
			let trigger_dead_zone = dead_zone_inner(analog.trigger_dead_zone, read.number(), "trigger-dead-zone")?;
			Ok(GamepadAnalog {
				trigger_dead_zone,
				..analog
			})
		},
	},
	crate::configuration::Setting {
		name: "trigger-dead-zone.outer",
		accepts: crate::configuration::Accepts::Number { min: 0.0 },
		value: |analog| crate::configuration::Read::Number(f64::from(analog.trigger_dead_zone.bounds().1)),
		apply: |analog, read| {
			let trigger_dead_zone = dead_zone_outer(analog.trigger_dead_zone, read.number(), "trigger-dead-zone")?;
			Ok(GamepadAnalog {
				trigger_dead_zone,
				..analog
			})
		},
	},
	crate::configuration::Setting {
		name: "response-curve",
		accepts: crate::configuration::Accepts::Number { min: 0.0 },
		value: |analog| crate::configuration::Read::Number(f64::from(analog.curve)),
		apply: |analog, read| {
			let curve = read.number() as f32;
			if !curve.is_finite() || curve <= 0.0 || curve > MAX_GAMEPAD_RESPONSE_CURVE {
				return Err(format!(
					"`input.gamepad.response-curve` was not set. The most likely cause is an exponent outside (0, {MAX_GAMEPAD_RESPONSE_CURVE}]. Set it above 0 and at most {MAX_GAMEPAD_RESPONSE_CURVE}, such as 1 for a straight response or 2 for finer control near rest."
				));
			}
			Ok(GamepadAnalog { curve, ..analog })
		},
	},
	crate::configuration::Setting {
		name: "actuation.press",
		accepts: crate::configuration::Accepts::Number { min: 0.0 },
		value: |analog| crate::configuration::Read::Number(f64::from(analog.actuation.bounds().0)),
		apply: |analog, read| {
			let release = analog.actuation.bounds().1;
			let actuation = input::Actuation::new(read.number() as f32, release).map_err(|_| {
				format!(
					"`input.gamepad.actuation.press` was not set. The most likely cause is a point at or below the release point, {release}, or above 1. Set it above `input.gamepad.actuation.release` and at most 1, such as 0.55."
				)
			})?;
			Ok(GamepadAnalog { actuation, ..analog })
		},
	},
	crate::configuration::Setting {
		name: "actuation.release",
		accepts: crate::configuration::Accepts::Number { min: 0.0 },
		value: |analog| crate::configuration::Read::Number(f64::from(analog.actuation.bounds().1)),
		apply: |analog, read| {
			let press = analog.actuation.bounds().0;
			let actuation = input::Actuation::new(press, read.number() as f32).map_err(|_| {
				format!(
					"`input.gamepad.actuation.release` was not set. The most likely cause is a point at or above the press point, {press}. Set it from 0 up to `input.gamepad.actuation.press`, such as 0.45."
				)
			})?;
			Ok(GamepadAnalog { actuation, ..analog })
		},
	},
];

/// Moves the inner bound of `dead_zone` to `inner`, or explains why the gamepad setting `name` can't take it.
fn dead_zone_inner(dead_zone: input::DeadZone, inner: f64, name: &str) -> Result<input::DeadZone, String> {
	let outer = dead_zone.bounds().1;
	input::DeadZone::new(inner as f32, outer).map_err(|_| {
		format!(
			"`input.gamepad.{name}.inner` was not set. The most likely cause is a bound at or above the outer one, {outer}. Set it from 0 up to `input.gamepad.{name}.outer`, such as 0.15."
		)
	})
}

/// Moves the outer bound of `dead_zone` to `outer`, or explains why the gamepad setting `name` can't take it.
fn dead_zone_outer(dead_zone: input::DeadZone, outer: f64, name: &str) -> Result<input::DeadZone, String> {
	let inner = dead_zone.bounds().0;
	input::DeadZone::new(inner, outer as f32).map_err(|_| {
		format!(
			"`input.gamepad.{name}.outer` was not set. The most likely cause is a bound at or below the inner one, {inner}, or above 1. Set it above `input.gamepad.{name}.inner` and at most 1, such as 0.95."
		)
	})
}

/// Drains queued `input.gamepad.` updates, validating paired bounds across the batch so alphabetical key order
/// (such as `actuation.press` arriving before `actuation.release`) never rejects a valid pair.
fn drain_gamepad_analog(analog: &mut GamepadAnalog, port: &crate::configuration::ConfigurationPort) {
	let mut pending: Vec<(usize, crate::configuration::ConfigurationUpdate, Option<String>)> = Vec::new();
	let mut index = 0usize;
	while let Some(update) = port.read() {
		pending.push((index, update, None));
		index += 1;
	}
	if pending.is_empty() {
		return;
	}
	let mut highest_applied: Vec<(String, usize)> = Vec::new();
	loop {
		let mut made_progress = false;
		let mut remaining = Vec::new();
		for (idx, update, _) in pending {
			let superseded = highest_applied
				.iter()
				.any(|(name, applied_idx)| name == update.parameter() && *applied_idx > idx);
			if superseded {
				let reason = match crate::configuration::apply_setting(
					*analog,
					GAMEPAD_SETTINGS,
					GAMEPAD_CONFIGURATION,
					update.parameter(),
					update.value(),
				) {
					Err(reason) => reason,
					Ok(_) => format!(
						"`{GAMEPAD_CONFIGURATION}{}` was not set. The most likely cause is that a later update to the same setting in the same batch superseded it. Send only the desired value.",
						update.parameter()
					),
				};
				port.not_set(update.id(), reason);
				continue;
			}
			match crate::configuration::apply_setting(
				*analog,
				GAMEPAD_SETTINGS,
				GAMEPAD_CONFIGURATION,
				update.parameter(),
				update.value(),
			) {
				Ok((updated, effective_value)) => {
					*analog = updated;
					port.set(update.id(), effective_value);
					if let Some((_, applied_idx)) = highest_applied
						.iter_mut()
						.find(|(name, _)| name == update.parameter())
					{
						*applied_idx = (*applied_idx).max(idx);
					} else {
						highest_applied.push((update.parameter().to_owned(), idx));
					}
					made_progress = true;
				}
				Err(reason) => remaining.push((idx, update, Some(reason))),
			}
		}
		pending = remaining;
		if !made_progress || pending.is_empty() {
			break;
		}
	}
	for (_, update, reason) in pending {
		port.not_set(
			update.id(),
			reason.unwrap_or_else(|| {
				format!(
					"`{GAMEPAD_CONFIGURATION}{}` was not set. The most likely cause is an out-of-range or conflicting bound. Check the paired inner/outer or press/release limits.",
					update.parameter()
				)
			}),
		);
	}
}

/// The prefix of the accessibility settings: `accessibility.motion` and `accessibility.text-scale`.
const ACCESSIBILITY_CONFIGURATION: &str = "accessibility.";
/// The configuration prefix of the debug views, named `<pass>.<view>` inside it.
const DEBUG_VIEW_CONFIGURATION: &str = "render.debug.view.";

pub(crate) fn queue_startup_parameters(parameters: &[Parameter], configuration: &Configuration, prefix: &str) {
	for parameter in parameters {
		if parameter.name().starts_with(prefix) {
			configuration.update(parameter.name(), parameter.value());
		}
	}
}

/// Fallback sleep period for non-presenting ticks when no cap or display refresh rate is known.
const DEFAULT_SKIPPED_FRAME_PACE: std::time::Duration = std::time::Duration::from_micros(16_667);

/// Max frame paces per tick delta; caps stall spikes so simulation does not pop poses or tunnel bodies.
const STALL_FRAMES: i64 = 4;

/// Splits `interval` into `(sim_delta, clock_advance)`: clock always advances fully, while `sim_delta` caps at 1 pace after waits or [`STALL_FRAMES`] paces after stalls.
fn frame_delta(interval: MediaTime, pace: MediaTime, waited: bool) -> (MediaTime, MediaTime) {
	let cap = if waited { pace } else { pace * STALL_FRAMES };
	(interval.min(cap), interval)
}

/// Computes idle on-demand wait: immediate if woken or past deadline, else earliest of `ui_tick`/`poll_at`, else forever.
fn idle_wait(
	woken: bool,
	ui_tick: Option<std::time::Instant>,
	poll_at: Option<std::time::Instant>,
	now: std::time::Instant,
) -> ghi::platform::window::Wait {
	if woken {
		return ghi::platform::window::Wait::Immediate;
	}
	match ui_tick.into_iter().chain(poll_at).min() {
		None => ghi::platform::window::Wait::Forever,
		Some(deadline) if deadline <= now => ghi::platform::window::Wait::Immediate,
		Some(deadline) => ghi::platform::window::Wait::Until(deadline),
	}
}

/// Smallest valid frame or simulation rate in Hz, preventing `Duration` and `MediaTime` overflows.
const MIN_RATE_HZ: f64 = 0.1;
/// Largest valid frame or simulation rate in Hz, keeping fixed steps strictly above zero engine ticks.
const MAX_RATE_HZ: f64 = 10_000.0;

/// Parses a finite rate in Hz within [`MIN_RATE_HZ`]..=[`MAX_RATE_HZ`], logging a warning and ignoring invalid values.
fn parse_rate_hz(parameter: Option<&Parameter>) -> Option<f64> {
	let parameter = parameter?;
	match parameter.parse::<f64>() {
		Ok(rate) if rate.is_finite() && (MIN_RATE_HZ..=MAX_RATE_HZ).contains(&rate) => Some(rate),
		_ => {
			log::warn!(
				"Ignored invalid `{}` rate '{}'. The most likely cause is a non-numeric, non-finite, or out-of-range value. Set `{}` to a rate between {MIN_RATE_HZ} and {MAX_RATE_HZ} Hz, such as 60.",
				parameter.name(),
				parameter.value(),
				parameter.name(),
			);
			None
		}
	}
}

/// Parses the required positive FPS from `unattended` into a frame period; panics on invalid values.
fn unattended_period(parameter: Option<&Parameter>) -> Option<std::time::Duration> {
	parameter.map(|parameter| {
		let rate = parameter
			.parse::<f64>()
			.ok()
			.filter(|rate| rate.is_finite() && (MIN_RATE_HZ..=MAX_RATE_HZ).contains(rate));
		let rate = rate.unwrap_or_else(|| {
			panic!(
				"The `unattended` parameter has no valid rendering rate: '{}'. The most likely cause is a bare `--unattended` or a value outside {MIN_RATE_HZ}..={MAX_RATE_HZ} Hz. Pass a finite rate in frames per second between {MIN_RATE_HZ} and {MAX_RATE_HZ}, such as `--unattended=30`.",
				parameter.value()
			)
		});
		std::time::Duration::from_secs_f64(1.0 / rate)
	})
}

/// Advances the unattended deadline by `period` without drift, clamping to `now` after stalls to avoid catch-up bursts.
fn next_frame_deadline(
	deadline: std::time::Instant,
	period: std::time::Duration,
	now: std::time::Instant,
) -> std::time::Instant {
	(deadline + period).max(now)
}

/// Sleep interval for non-presenting ticks: the slower of the frame cap and display refresh rate.
fn skipped_frame_pace(
	present_interval: Option<std::time::Duration>,
	refresh_interval: Option<std::time::Duration>,
) -> std::time::Duration {
	present_interval.max(refresh_interval).unwrap_or(DEFAULT_SKIPPED_FRAME_PACE)
}

/// The fixed step [`GraphicsApplication::tick_stepped_with`] uses when `simulation-rate` is not given.
const DEFAULT_SIMULATION_STEP: MediaTime = MediaTime::from_ticks(crate::simulation::time::TICKS_PER_SECOND / 60);

/// The most fixed steps one frame runs before the loop drops the outstanding simulation debt.
const MAX_SIMULATION_STEPS_PER_FRAME: u32 = 8;

/// The reciprocal of the largest relative difference at which two rates still count as tied.
const TIED_RATE_TOLERANCE: i64 = 100;

/// Splits `pending` into whole fixed steps (capped at `max_steps`, dropping excess debt to avoid spiral of death) and sub-step remainder.
fn simulation_steps(pending: MediaTime, step: MediaTime, max_steps: u32) -> (u32, MediaTime) {
	if step <= MediaTime::ZERO {
		log::warn!(
			"Simulation step {} is not positive and was skipped. The most likely cause is a zero or negative simulation rate. Set `simulation-rate` to a rate between {MIN_RATE_HZ} and {MAX_RATE_HZ} Hz.",
			step.as_ticks()
		);
		return (0, MediaTime::ZERO);
	}
	if pending < step {
		return (0, pending);
	}
	let steps = pending.as_ticks() / step.as_ticks();
	let remainder = MediaTime::from_ticks(pending.as_ticks() % step.as_ticks());
	(steps.min(i64::from(max_steps)) as u32, remainder)
}

/// Returns whether `step` matches `present_interval` within `1 / TIED_RATE_TOLERANCE` (e.g. 59.94 Hz vs 60 Hz).
fn rates_are_tied(step: MediaTime, present_interval: MediaTime) -> bool {
	if step <= MediaTime::ZERO || present_interval <= MediaTime::ZERO {
		return false;
	}
	let difference = step.max(present_interval).as_ticks() - step.min(present_interval).as_ticks();
	difference
		.checked_mul(TIED_RATE_TOLERANCE)
		.is_some_and(|scaled| scaled <= present_interval.as_ticks())
}

mod pipeline;

use crate::core::execution::waker::LoopWaker;

#[cfg(test)]
mod tests;

/// Writes retained ticks as NDJSON for `.ndjson` paths, otherwise writes the JSON summary.
fn write_metrics(
	path: &std::path::Path,
	metrics: &crate::core::metrics::Metrics,
	summary: &crate::core::metrics::Summary,
) -> std::io::Result<()> {
	use std::io::Write as _;

	let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
	if path.extension().is_some_and(|extension| extension == "ndjson") {
		for row in metrics.ticks_since(None) {
			serde_json::to_writer(&mut file, &row)?;
			file.write_all(b"\n")?;
		}
	} else {
		serde_json::to_writer(&mut file, summary)?;
	}
	file.flush()
}

use std::sync::Arc;

use resource_management::parameters::Parameters;
use resource_management::resource::{
	ReDBStorageBackend, ResourceGpuCompressionPolicy, ResourceStorageMode, resource_manager::ResourceManager,
};
use smallvec::SmallVec;
use tracing::debug_span;
use utils::Box;

use super::{Parameter, application::BaseApplication};
use crate::{
	audio::generator::Generator,
	configuration::{Configuration, resolve_application_path},
	core::metrics::TickClock,
	core::{
		EntityHandle,
		execution::thread::Thread,
		factory::{CreateMessage, Creator, Factory},
		messaging::channel::{Channel, DefaultChannel},
		messaging::listener::{DefaultListener, Listener},
		messaging::message::DeleteMessage,
		messaging::message_bus::{MessageBus, MessageScope},
	},
	input::Action,
	inspector::{
		CAMERA_UPDATE_MESSAGE_TYPE, CONE_LIGHT_UPDATE_MESSAGE_TYPE, DECAL_UPDATE_MESSAGE_TYPE, DELETE_MESSAGE_TYPE,
		DESTROY_MESSAGE_TYPE, DIRECTIONAL_LIGHT_UPDATE_MESSAGE_TYPE, DefaultInspector, MESH_UPDATE_MESSAGE_TYPE,
		NAME_UPDATE_MESSAGE_TYPE, POINT_LIGHT_UPDATE_MESSAGE_TYPE, TRANSFORMATION_UPDATE_MESSAGE_TYPE,
		UI_INTERACTION_MESSAGE_TYPE, http::HttpInspectorServer,
	},
	rendering::{
		pipelines::{
			simple::SimplePipelineManager,
			visibility::{RENDER_PARAMETERS, VisibilityPipelineManager, VisibilityPipelineSettings},
		},
		render_passes::{
			anti_aliasing::smaa::Smaa,
			camera_effects::bloom::{Bloom, BloomPassSettings},
			sky::{AtmosphereSky, AtmosphereSkyRenderPassSettings},
			tone_mapping::lut::{LutGrading, LutWorkflow},
		},
	},
	simulation::space::transform::TransformationUpdate,
	simulation::time::MediaTime,
	ui::{
		layout::engine::Render,
		render_pass::{UiOverlay, UiRenderPass},
	},
};
use crate::{core::execution::thread::Events, simulation::time::Time};
impl Creator<Window> for GraphicsApplication {
	fn publish(&self, handle: crate::core::handle::Handle, window: Window) {
		self.targets.window_factory.0.derive(handle, window);
	}
}

use crate::{
	input,
	rendering::{self, Camera, SceneId, renderer::Renderer, targets::window::Window},
};
// Only debug builds bake on demand, so only they report bakes.
#[cfg(debug_assertions)]
mod asset_stream;
pub mod defaults;
mod integrations;

pub use defaults::{configure_default_baking, default_image_processor};
pub use integrations::process_default_window_input;
pub use integrations::{process_default_xr_input, register_xr_input};

/// Converts OS keyboard repeat preferences into input [`input::RepeatTiming`].
fn keyboard_repeat(preferences: &ghi::platform::window::Preferences) -> Option<input::RepeatTiming> {
	let repeat = preferences.key_repeat?;
	Some(match repeat.interval {
		Some(interval) => input::RepeatTiming {
			delay: repeat.delay,
			interval,
		},
		None => input::RepeatTiming::OFF,
	})
}
