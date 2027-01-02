//! In-game level editor installed via [`install`], running on its own dedicated thread as a slim, non-blocking client
//! over [`DefaultInspector`] and the internal overlay client.
//!
//! All entity inspection, mutations, spatial queries, asset reads/writes, configuration updates, logs, and debug
//! camera control flow through [`DefaultInspector`]; only window/UI presentation, input capture, and overlay passes
//! cross the narrow internal overlay host bridge. See [Edit a level in the running game](/docs/use/editor).

#![expect(
	clippy::disallowed_types,
	reason = "Font byte buffers (`Arc<[u8]>`) and custom panel closures (`Arc<dyn Fn...>`) are shared across the editor thread and renderer"
)]

mod ascii;
mod choosing;
mod create;
mod gym;
mod host;
mod import;
mod interaction;
mod kit;
pub(crate) mod persistence;
mod preparing;
mod saving;
mod scene;
mod shell;
mod thumbnails;
pub mod views;

use std::path::PathBuf;
use std::sync::{
	Arc,
	mpsc::{Sender, TryRecvError},
};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use resource_management::asset::Asset;
use serde::Deserialize as _;
use utils::hash::HashMap;

pub use shell::Shell;
pub use shell::{Button, Label, Panel};
pub use views::icons::Icons;

use crate::accessibility::MotionPreference;
use crate::application::graphics::GraphicsApplication;
use crate::configuration::{ConfigurationEventId, ConfigurationUpdateState, ConfigurationValue};
use crate::core::EntityHandle;
use crate::core::handle::Handle;
use crate::editor::host::{HostEvent, OpenedPreview, OverlayClient, OverlayCommand, OverlayHost, PreviewSubject};
use crate::editor::interaction::history::{Action, Operation};
use crate::editor::persistence::{GizmoSettings, PersistentState, ProjectPalette};
use crate::editor::views::layers::Layer;
use crate::editor::views::preview::Framing;
use crate::gameplay::level::level_entity_handle_from_root;
use crate::input::{ActionPhase, ResolvedAction, Value};
use crate::inspector::{
	CAMERA_UPDATE_MESSAGE_TYPE, DECAL_UPDATE_MESSAGE_TYPE, DELETE_MESSAGE_TYPE, DebugCameraCommand, DefaultInspector,
	Event as InspectorEvent, EventCursor, EventFilter, EventSignal, InspectedEntity, MESH_UPDATE_MESSAGE_TYPE,
	NAME_UPDATE_MESSAGE_TYPE, PickResponse, RaycastResponse, TRANSFORMATION_UPDATE_MESSAGE_TYPE, ViewportSnapshot,
};
use crate::math::{Point, Vector};
use crate::rendering::{Camera, DetailLevel, Pointer};
use crate::simulation::space::Transform;
use crate::ui::layout::engine::Engine;
use crate::ui::{InteractionStep, Key, RenderRevision, Size, UiPoint, UiVector};

/// The size a resource window opens at, in points.
const RESOURCE_WINDOW: [u32; 2] = [1100, 720];

/// How much of the width between the drawers a preview's subject takes at most when its window opens.
const PREVIEW_FILL: f32 = 0.9;

/// Idle wakeup ceiling for the editor thread (events and inputs wake it immediately via [`EventSignal`]).
const IDLE_POLL: Duration = Duration::from_millis(250);
/// Active animation/flight/job cadence ceiling on the editor thread.
const ACTIVE_STEP: Duration = Duration::from_millis(16);

/// Handle to the running in-game editor thread installed via [`install`].
///
/// The editor runs on its own thread and synchronizes with the application automatically on each tick; callers do not
/// need to step it manually in their game loop. Register custom component panels with [`Self::panel`]. Dropping this
/// handle signals shutdown and joins the editor thread cleanly.
pub struct Editor {
	events_tx: Sender<HostEvent>,
	signal: Arc<EventSignal>,
	thread: Option<JoinHandle<()>>,
}

impl Editor {
	/// Registers a custom [`Panel`] shown in registration order at the bottom of the entity's drawer while an entity with
	/// `T` is selected. Register its inspector channels via [`DefaultInspector::register_message`] and
	/// [`DefaultInspector::watch_property`].
	pub fn panel<T: 'static>(&mut self, title: &'static str, panel: impl AsyncFn(&mut Panel<'_>) + Send + Sync + 'static) {
		let panel = Arc::new(panel);
		let mount: shell::Mount = Arc::new(move |ctx, entity| {
			let panel = Arc::clone(&panel);
			Box::pin(async move { panel(&mut Panel::new(ctx, entity)).await })
		});
		let _ = self.events_tx.send(HostEvent::RegisterPanel(shell::Registration {
			component: std::any::type_name::<T>(),
			title,
			mount,
		}));
		self.signal.notify();
	}
}

impl Drop for Editor {
	fn drop(&mut self) {
		let _ = self.events_tx.send(HostEvent::Close);
		self.signal.notify();
		if let Some(thread) = self.thread.take() {
			let _ = thread.join();
		}
	}
}

/// Returns whether the `editor` startup parameter boots straight into the editor (`--editor` or `editor = true`,
/// not `editor = false`).
fn start_open(parameters: &[resource_management::parameters::Parameter]) -> bool {
	use resource_management::parameters::Parameters as _;

	parameters
		.get_parameter("editor")
		.is_some_and(|parameter| parameter.value().is_empty() || parameter.as_bool_simple())
}

/// Installs the decoupled in-game editor over `app` and spawns its dedicated editor thread.
///
/// The editor starts closed unless the `editor` startup parameter is enabled (`--editor` or `editor = true`), in
/// which case it boots straight onto the main screen with simulation paused and input captured.
///
/// Call after game render passes and before the first window or [`GraphicsApplication::launch_deferred_tasks_thread`].
/// `fonts` names the asset IDs of the fonts for labels, values, and titles, in that order, and `icons` names `(purpose, asset_id)` SVG overrides; both load
/// asynchronously on the loading thread.
pub fn install(app: &mut GraphicsApplication, viewport: Size, fonts: &[&'static str], icons: Icons<'_>) -> Editor {
	let _span = tracing::debug_span!("Editor::install").entered();
	let open = start_open(app.parameters());
	let (client, events_tx) = OverlayHost::install(app, fonts, icons, open);
	let inspector = app.inspector().clone();
	let paused_before_open = if open {
		let was_paused = inspector.time().paused;
		inspector.set_time_paused(true);
		was_paused
	} else {
		false
	};
	let signal = inspector.event_signal();
	let waker = app.waker();
	let thread = std::thread::Builder::new()
		.name("Byte Editor".to_owned())
		.spawn(move || {
			let mut runtime = EditorRuntime::new(viewport, inspector, client, waker, PersistentState::path());
			if open {
				runtime.open_at_startup(paused_before_open);
			}
			runtime.run();
		})
		.expect(
			"The editor thread could not start. The most likely cause is a system out of threads. Close other applications.",
		);
	Editor {
		events_tx,
		signal,
		thread: Some(thread),
	}
}

/// Per-window UI engine, last published revision, and accessibility state owned by the editor thread.
struct WindowUi {
	engine: Engine<Shell>,
	published: Option<(Size, RenderRevision)>,
	/// Whether the last published render still waits for the window to adopt it; see [`Self::present`].
	in_flight: bool,
	thumbnails_seen: Option<(u64, u64)>,
	accessible: bool,
	/// Last pointer shape resolved by the UI engine (used when no viewport override is active).
	ui_pointer: Pointer,
	/// Last pointer shape sent to the host for this window.
	sent_pointer: Pointer,
	/// What tools asked to do in the window and wasn't played yet.
	interactions: crate::ui::Interactions,
}

impl WindowUi {
	fn new(engine: Engine<Shell>) -> Self {
		Self {
			engine,
			published: None,
			in_flight: false,
			thumbnails_seen: None,
			accessible: false,
			ui_pointer: Pointer::Default,
			sent_pointer: Pointer::Default,
			interactions: crate::ui::Interactions::default(),
		}
	}

	/// Evaluates the UI engine when due or resized and forwards changed renders, pointers, and accessibility updates
	/// non-blockingly over `host`.
	///
	/// Does nothing until the window adopts the last render. The window draws only the newest render, and each one's
	/// motion blur and damage are relative to the one before, so a render that replaced another would lose both.
	fn present(&mut self, window: Option<Handle>, overlay_window: Option<Handle>, host: &OverlayClient, alloc: &bumpalo::Bump) {
		if self.in_flight {
			return;
		}
		let viewport = self.engine.ctx().viewport;
		let due = self.engine.next_tick().is_some_and(|tick| tick <= Instant::now());
		if !due && self.published.is_some_and(|(size, _)| size == viewport) {
			return;
		}
		self.engine.evaluate(viewport, alloc);
		if let Some(pointer) = self.engine.take_pointer_change() {
			self.ui_pointer = pointer;
		}
		let desired_pointer = if self.engine.ctx().locked_notice_visible {
			Pointer::Hidden
		} else if self.engine.hovered().is_none() && self.engine.ctx().hovered_locked {
			Pointer::NotAllowed
		} else {
			self.ui_pointer
		};
		if let Some(window) = window
			&& desired_pointer != self.sent_pointer
		{
			self.sent_pointer = desired_pointer;
			host.send(OverlayCommand::SetPointer {
				window,
				pointer: desired_pointer,
			});
		}
		if let Some(window) = window.filter(|_| self.accessible)
			&& let Some(update) = self.engine.accessibility_update(window_transform(&self.engine))
		{
			host.send(OverlayCommand::SetAccessibility { window, update });
		}
		let render = self.engine.render();
		if self.published.is_none_or(|(_, revision)| revision != render.revision()) {
			host.send(OverlayCommand::PresentUi {
				window: overlay_window,
				render: render.clone(),
			});
			self.in_flight = true;
		}
		self.published = Some((viewport, render.revision()));
	}

	fn answer_accessibility(
		&mut self,
		window: Handle,
		event: crate::ghi::platform::window::AccessibilityEvents,
		host: &OverlayClient,
	) {
		match event {
			crate::ghi::platform::window::AccessibilityEvents::Activated => {
				self.accessible = true;
				let update = self.engine.accessibility_tree(window_transform(&self.engine));
				host.send(OverlayCommand::SetAccessibility { window, update });
			}
			crate::ghi::platform::window::AccessibilityEvents::Action(request) => self.engine.accessibility_action(request),
		}
	}
}

/// Maps the shell's layout units to its window's pixels.
fn window_transform(engine: &Engine<Shell>) -> crate::ui::accesskit::Affine {
	crate::ui::accesskit::Affine::scale(engine.ctx().scale.into())
}

/// CPU-side framing state for an open resource window's preview slot.
struct ResourcePreview {
	slot: usize,
	framing: Framing,
	detail_level: Option<DetailLevel>,
	extent: [u32; 2],
	dirty: bool,
	/// Whether the camera already moved back until the subject fits between the drawers, which it does once.
	fitted: bool,
}

/// Separate window for editing one resource (material graph, variant, mesh, or texture) beside the game.
struct ResourceWindow {
	window: Handle,
	asset: String,
	ui: WindowUi,
	/// Stage preview slot once opened by [`OverlayHost`].
	preview: Option<ResourcePreview>,
	/// Pending preview request token before [`HostEvent::PreviewOpened`] arrives.
	opening_preview: Option<u64>,
}

/// Resource window queued by [`EditorState`] to be opened on [`EditorRuntime`] without borrowing `resources`.
struct PendingResource {
	id: String,
	layer: Layer,
	/// What the window shows on the preview stage, when the layer has something to show there.
	preview: Option<PreviewSubject>,
	/// Whether it opens over the middle of the main window, where the palette grew to its size, instead of where the
	/// platform puts it.
	over: bool,
}

/// Dedicated-thread runtime owning the main overlay UI, resource windows, and [`EditorState`].
struct EditorRuntime {
	ui: WindowUi,
	resources: Vec<ResourceWindow>,
	state: EditorState,
	frame_allocator: bumpalo::Bump,
	events_buf: Vec<HostEvent>,
	actions_buf: Vec<ResolvedAction>,
	closed: bool,
}

/// Logical-pixel movement past which a viewport press becomes a marquee box drag instead of a click pick.
const MARQUEE_THRESHOLD_PX: f32 = 4.0;

/// Tracks a left-button press in the 3D viewport that resolves as a click pick or a marquee box selection on release.
struct Marquee {
	/// Normalized pointer position where the press started.
	start: UiPoint,
	/// Latest normalized pointer position.
	current: UiPoint,
	/// Whether the pointer moved past [`MARQUEE_THRESHOLD_PX`] to show the selection box.
	active: bool,
	/// Whether Shift or Cmd was held when the gesture started (toggle on click, add on marquee).
	additive: bool,
}

/// The `ClonedEntity` struct is an entity and those below it as a level writes them, which the clipboard holds and
/// duplicates spawn from.
#[derive(Clone)]
struct ClonedEntity {
	/// The entity, then those below it, parents first.
	sources: Vec<serde_json::Value>,
	personal: bool,
}

/// Shared editor state operating exclusively over [`DefaultInspector`] and [`OverlayClient`].
pub(crate) struct EditorState {
	/// Engine debug service handle (entity inspection, mutations, queries, assets, config, logs, viewport).
	inspector: EntityHandle<DefaultInspector>,
	/// Narrow non-blocking overlay host client (UI presentation, input capture, gizmo/ascii/preview commands).
	host: OverlayClient,
	/// Main window handle once reported by the host.
	main_window: Option<Handle>,
	/// Window currently handling an action (`None` for main window, `Some(handle)` for a resource window).
	active_window: Option<Handle>,
	/// Latest viewport snapshot from [`DefaultInspector::viewport`].
	viewport: ViewportSnapshot,
	/// Latest motion preference and text scale from the host.
	motion: MotionPreference,
	text_scale: f32,
	/// Latest ASCII pass font metrics and pipeline readiness from the host.
	ascii_em: Size,
	ascii_ready: bool,
	/// Incremental event cursor for entity deltas, logs, and configuration events.
	event_cursor: Option<EventCursor>,
	/// Whether the initial full entity snapshot has been loaded since opening.
	scene_loaded: bool,
	/// Whether [`Self::entities`] changed since the shell last took them, which waits for a gizmo drag to end.
	scene_dirty: bool,
	/// Cached inspected entities kept updated via incremental `Event::Entity` deltas.
	entities: Vec<InspectedEntity>,
	/// The search the overview's rows were last found for.
	searched: String,
	/// The selected entity [`Self::find_shown`] last pinned over the scene overview (only when a single entity is selected).
	raised: Option<Handle>,
	/// Pending non-blocking screen scene pick response paired with whether the click was additive (Shift/Cmd).
	picking: Option<(PickResponse, bool)>,
	/// Active viewport press/drag that resolves as either a click pick or marquee box selection.
	marquee: Option<Marquee>,
	/// Pending non-blocking physics raycast response for carried placement.
	raycast: Option<RaycastResponse>,
	/// Gizmo draw state and last-drawn view.
	gizmo: interaction::gizmo::State,
	/// Last gizmo state sent to the host (avoids redundant sends when unchanged).
	gizmo_sent: Option<interaction::gizmo::State>,
	/// The camera and the entities of the last outline sent to the host.
	outline_sent: (Option<Handle>, Vec<Handle>),
	/// Whether the editor's scene helpers are enabled while editing the scene.
	helpers_visible: bool,
	/// Per-category scene helper toggles owned by the editor.
	helpers: crate::inspector::HelperSettings,
	/// Intangible scene entity currently hovered by the pointer, highlighted with expanded extents.
	hovered_helper: Option<Handle>,
	/// Pending non-blocking GPU pick used while hovering the 3D viewport when locked entities exist.
	hover_picking: Option<(PickResponse, [u32; 2])>,
	/// Last pixel queried by `hover_picking` so stationary pointers do not re-query the GPU.
	hover_pick_pixel: Option<[u32; 2]>,
	/// Whether the current viewport press landed on a locked entity (suppresses marquee and holds the notice).
	locked_press: bool,
	/// Monotonic pulse counter for the reddish glass "Locked" notice.
	locked_notice_pulse: u64,
	/// Cached local-space AABBs for stored mesh resources so visual selection framing is instant after first load.
	mesh_bounds: HashMap<String, Option<crate::inspector::SelectionBounds>>,
	/// Whether the selection is to be framed once the bounds of its meshes were read; see [`Self::focus`].
	framing: bool,
	/// When the main screen's text last moved on, while any shows.
	pictured: Option<Instant>,
	/// Whether the main screen has shown, which it does by itself only the first time the editor opens.
	greeted: bool,
	/// The entity being dragged with the gizmo or grabbed with G or R, and the drag.
	drag: Option<interaction::grab::Dragging>,
	/// Where the pointer last was, in normalized window coordinates.
	pointer: UiPoint,
	/// The keys held down, which every key's press and release updates through [`Self::press`].
	held: interaction::bindings::Held,
	/// The press that last ran a shortcut, whose text isn't typed; see [`ResolvedAction::press`].
	shortcut_press: Option<u64>,
	/// Whether the editor closed and its pass keeps drawing for the scene drawer to leave.
	closing: bool,
	/// World pause state observed right before the editor opened, restored when the editor closes.
	paused_before_open: bool,
	/// The operations an undo or redo still has to apply.
	applying: Vec<Operation>,
	/// What the editor changed in the game, to undo and redo.
	history: interaction::history::History,
	/// What the editor changed since the last save, and the levels it saves into.
	saving: saving::Saving,
	/// The level to open once the save under way ends.
	opening: Option<String>,
	/// Cloned entity snapshots copied with Cmd+C and pasted with Cmd+V.
	clipboard: Vec<ClonedEntity>,
	/// Reads palette thumbnails on the inspector's background lane.
	thumbnails: thumbnails::ThumbnailLoader,
	/// Scratch buffer of thumbnail IDs that arrived this iteration.
	thumbnail_arrived: Vec<String>,
	/// All in-flight non-blocking inspector requests (assets, meshes, spawns, palettes, graphs, textures, gyms).
	preparing: preparing::Preparing,
	/// The extensions of the files that can be dropped on the window, asked for as the editor first opens. None can in a
	/// build without an asset directory; `None` until the answer comes.
	imports: Option<Vec<&'static str>>,
	/// Pending configuration updates tracked until their systems answer.
	settings: Vec<(ConfigurationEventId, String)>,
	/// What the editor remembers between runs, saved to `persistent_path` as it changes.
	persistent: PersistentState,
	persistent_path: PathBuf,
	/// Where the project's shared editor color swatches are saved (`.byte-editor/palettes.json`).
	palette_path: PathBuf,
	/// Editor fly camera state while taking over the main window's view.
	flight: Option<(interaction::fly::Fly, Handle)>,
	/// How fast the editor's camera flies, as a factor of its starting speed.
	speed: f32,
	/// Editor camera vertical FOV set by Alt+scroll, or `None` to inherit game camera FOV.
	fov: Option<math::Degrees>,
	/// How far the editor's camera has to see at least, in meters, to show what it last framed.
	reach: f32,
	/// Fly thrust this step: right, up, forward.
	thrust: [f32; 3],
	/// Right-button drag delta this step.
	turned: [f32; 2],
	/// Whether the right button's drag turns the camera.
	look: bool,
	/// The resource window whose preview a drag pans.
	pan: Option<Handle>,
	/// The window that captures the cursor while a drag steers its camera, `Some(None)` for the main one.
	captured: Option<Option<Handle>>,
	/// Last fly camera step time.
	flown: Option<Instant>,
	/// Loaded font files shared with newly opened resource windows.
	fonts: Vec<(&'static str, Arc<[u8]>)>,
	/// Loaded icons shared with newly opened resource windows.
	icons: Box<[(&'static str, crate::ui::Vector)]>,
	/// Resource windows requested during action handling.
	pending_resources: Vec<PendingResource>,
	/// Monotonic token generator for async preview opens and picks.
	next_token: u64,
	/// In-flight gym open requests waiting for [`HostEvent::PreviewOpened`].
	pending_gym_opens: Vec<(u64, String, serde_json::Value)>,
	/// Ready preview render images by slot index.
	preview_images: HashMap<usize, crate::ghi::ImageHandle>,
	/// Last gym extent sent for each active gym slot to avoid redundant resize commands.
	last_gym_extent: Option<(usize, [u32; 2])>,
	/// Waker used by UI engines to wake the editor/application loop on timers.
	waker: crate::core::execution::waker::LoopWaker,
}

impl EditorRuntime {
	fn new(
		viewport: Size,
		inspector: EntityHandle<DefaultInspector>,
		host: OverlayClient,
		waker: crate::core::execution::waker::LoopWaker,
		persistent_path: PathBuf,
	) -> Self {
		let persistent = PersistentState::read(&persistent_path).unwrap_or_else(|error| {
			log::warn!("{error}");
			PersistentState::default()
		});
		let palette_path = persistent_path.with_file_name("palettes.json");
		let palette = ProjectPalette::read(&palette_path).unwrap_or_else(|error| {
			log::warn!("{error}");
			ProjectPalette::default()
		});
		let default_icons = views::icons::defaults();
		let mut engine = Engine::with_context(Shell::new(viewport, default_icons.clone()));
		engine.set_waker(waker.clone().into());
		let GizmoSettings { tool, local, snap } = persistent.gizmo;
		let shell = engine.ctx_mut();
		(shell.tool, shell.local, shell.snap) = (tool, local, snap);
		shell.swatches = palette.swatches;
		engine.mount(async |root| shell::shell(root).await);
		Self {
			ui: WindowUi::new(engine),
			resources: Vec::new(),
			state: EditorState {
				inspector,
				host,
				main_window: None,
				active_window: None,
				viewport: ViewportSnapshot::default(),
				motion: MotionPreference::Full,
				text_scale: 1.0,
				ascii_em: Size::new(0.6, 1.2),
				ascii_ready: false,
				event_cursor: None,
				scene_loaded: false,
				scene_dirty: false,
				entities: Vec::new(),
				searched: String::new(),
				raised: None,
				picking: None,
				marquee: None,
				raycast: None,
				gizmo: interaction::gizmo::State::default(),
				gizmo_sent: None,
				outline_sent: (None, Vec::new()),
				helpers_visible: true,
				helpers: crate::inspector::HelperSettings::editor_defaults(),
				hovered_helper: None,
				hover_picking: None,
				hover_pick_pixel: None,
				locked_press: false,
				locked_notice_pulse: 0,
				mesh_bounds: HashMap::default(),
				framing: false,
				pictured: None,
				greeted: false,
				drag: None,
				pointer: UiPoint::new(0.0, 0.0),
				held: interaction::bindings::Held::default(),
				shortcut_press: None,
				closing: false,
				paused_before_open: false,
				applying: Vec::new(),
				history: interaction::history::History::default(),
				saving: saving::Saving::new(persistent_path.with_file_name("personal")),
				opening: None,
				clipboard: Vec::new(),
				thumbnails: thumbnails::ThumbnailLoader::default(),
				thumbnail_arrived: Vec::new(),
				preparing: preparing::Preparing::default(),
				imports: None,
				settings: Vec::new(),
				persistent,
				persistent_path,
				palette_path,
				flight: None,
				speed: 1.0,
				fov: None,
				reach: 0.0,
				thrust: [0.0; 3],
				turned: [0.0; 2],
				look: false,
				pan: None,
				captured: None,
				flown: None,
				fonts: Vec::new(),
				icons: default_icons,
				pending_resources: Vec::new(),
				next_token: 1,
				pending_gym_opens: Vec::new(),
				preview_images: HashMap::default(),
				last_gym_extent: None,
				waker,
			},
			frame_allocator: bumpalo::Bump::new(),
			events_buf: Vec::new(),
			actions_buf: Vec::new(),
			closed: false,
		}
	}

	/// Opens the editor straight onto the main screen at startup when the `editor` startup parameter is enabled.
	///
	/// `paused_before_open` records whether simulation was already paused before [`install`] paused it synchronously,
	/// so closing the editor restores the application's original playback state. Scene loading is left to the first
	/// [`Self::poll_inspector_events`] call so the initial snapshot and subsequent event cursor stay atomic.
	fn open_at_startup(&mut self, paused_before_open: bool) {
		tracing::info!("Editor opened at startup");
		self.state.toggle(&mut self.ui.engine);
		self.state.paused_before_open = paused_before_open;
		self.ui.engine.ctx_mut().paused = self.state.inspector.time().paused;
	}

	/// Runs the dedicated editor event loop until the application closes or the [`Editor`] handle drops.
	fn run(&mut self) {
		while !self.closed {
			let seen = self.state.host.signal_generation();
			self.step();
			if self.closed {
				break;
			}
			let deadline = self.next_wakeup();
			self.state.host.wait(seen, deadline);
		}
		// The application may close while the editor is open, or right after a setting changed.
		self.state.report_settings();
		self.state.remember_view();
		// The editor can also end alone, and the game then goes on without what's personal.
		self.state.hide_personal(true);
	}

	/// Computes the next wakeup deadline so idle editors sleep with ~0% CPU while active animations/flights stay smooth.
	fn next_wakeup(&self) -> Instant {
		let now = Instant::now();
		let ui_due = std::iter::once(&self.ui)
			.chain(self.resources.iter().map(|r| &r.ui))
			// The host wakes the thread when it adopts the render in flight.
			.filter(|ui| !ui.in_flight)
			.filter_map(|ui| if ui.interactions.waiting() { Some(now) } else { ui.engine.next_tick() })
			.min();
		let active = self.state.flight.is_some()
			|| self.state.thrust != [0.0; 3]
			|| self.state.drag.is_some()
			|| self.state.picking.is_some()
			|| self.state.raycast.is_some()
			|| self.state.preparing.has_pending()
			|| self.state.saving.is_saving()
			|| self.ui.engine.ctx().layers.home()
			|| self.ui.engine.ctx().picture.shown > 0.0
			|| matches!(self.ui.engine.ctx().layers.top(), Some(Layer::Carry(_) | Layer::Gym(_)));
		let ceiling = now + if active { ACTIVE_STEP } else { IDLE_POLL };
		ui_due.map_or(ceiling, |due| due.min(ceiling))
	}

	/// Steps one non-blocking iteration of the decoupled editor client.
	fn step(&mut self) {
		self.frame_allocator.reset();
		self.drain_host_events();
		if self.closed {
			return;
		}
		self.sync_viewport();
		self.sync_time();
		self.poll_inspector_events();
		self.finish_save();

		self.state.active_window = None;
		self.state.drain_actions(&mut self.ui.engine, None, None);

		self.actions_buf.clear();
		self.state.host.drain_actions(&mut self.actions_buf);
		let mut actions = std::mem::take(&mut self.actions_buf);
		let open = self.state.host.is_open();
		for action in actions.drain(..) {
			if action.action == self.state.host.actions.toggle {
				if action.value == Value::Bool(true) {
					self.state.active_window = None;
					self.state.toggle(&mut self.ui.engine);
				}
				continue;
			}
			if !open {
				continue;
			}
			match self
				.resources
				.iter_mut()
				.find(|resource| Some(resource.window) == action.window)
			{
				Some(resource) => {
					self.state.active_window = Some(resource.window);
					self.state.act(&mut resource.ui.engine, action, false);
				}
				None => {
					self.state.active_window = None;
					self.state.act(&mut self.ui.engine, action, true);
				}
			}
		}
		self.actions_buf = actions;
		self.state.capture_cursor();
		self.play_interactions();

		self.open_pending_resources();
		self.stay_open_for_changes();
		self.state.sync_open(&mut self.ui.engine);
		self.state.sync_personal(&mut self.ui.engine);
		self.state.find_shown(&mut self.ui.engine, false);
		self.state.poll_pick(&mut self.ui.engine);
		self.state.report_settings();
		self.open_grown();
		self.adopt_prepared();
		self.state.move_carry(&mut self.ui.engine);
		self.state.fly_camera(&mut self.ui.engine);
		self.state.show_gym(&mut self.ui.engine);
		self.state.publish_drag(&mut self.ui.engine);
		self.state.place_gizmo(&self.ui.engine);
		self.state.sync_helpers(&self.ui.engine);
		self.state.write_picture(&mut self.ui.engine);
		self.state.flush_gizmo();

		self.ui
			.present(self.state.main_window, None, &self.state.host, &self.frame_allocator);
		self.state.remember_gizmo(&self.ui.engine);
		self.step_resources();
		self.show_thumbnails();
	}

	/// Plays what tools asked to do in each window the way the user's own input goes.
	fn play_interactions(&mut self) {
		for resource in &mut self.resources {
			for step in resource.ui.interactions.steps(&resource.ui.engine) {
				self.state.active_window = Some(resource.window);
				self.state.interact(&mut resource.ui.engine, step, false);
			}
		}
		self.state.active_window = None;
		if !self.state.host.is_open() {
			// One of them closed the editor, so the rest have nothing to act on.
			self.ui.interactions = crate::ui::Interactions::default();
		}
		for step in self.ui.interactions.steps(&self.ui.engine) {
			self.state.interact(&mut self.ui.engine, step, true);
		}
	}

	/// Keeps an editor that's closing open while a resource window has changes, which would close with it, and has those
	/// windows ask about them.
	fn stay_open_for_changes(&mut self) {
		if self.ui.engine.ctx().layers.open() || !self.state.host.is_open() {
			return;
		}
		let mut unsaved = Vec::new();
		for resource in &mut self.resources {
			if resource.ui.engine.ctx().layers.unsaved() {
				resource.ui.engine.ctx_mut().layers.ask_to_close();
				unsaved.push(resource.asset.rsplit('/').next().unwrap_or(&resource.asset).to_owned());
			}
		}
		if !unsaved.is_empty() {
			let shell = self.ui.engine.ctx_mut();
			shell.layers.push(Layer::Scene);
			let message = format!("The editor stays open. {} has unsaved changes.", unsaved.join(", "));
			shell.toasts.post(log::Level::Warn, &message);
		}
	}

	/// Looks up the UI engine for `window` (`None` = main overlay, `Some` = resource window).
	pub(super) fn engine_for_window(&mut self, window: Option<Handle>) -> Option<&mut Engine<Shell>> {
		engine_of(&mut self.ui, &mut self.resources, window)
	}

	/// Drains non-blocking host events (window resizes, closed windows, assets, preview responses, custom panels).
	fn drain_host_events(&mut self) {
		self.events_buf.clear();
		self.state.host.drain_events(&mut self.events_buf);
		let mut events = std::mem::take(&mut self.events_buf);
		for event in events.drain(..) {
			match event {
				HostEvent::Close => {
					self.closed = true;
					break;
				}
				HostEvent::WindowState {
					window,
					viewport,
					scale,
					main,
				} => {
					if main {
						self.state.main_window = Some(window);
						if (self.ui.engine.ctx().viewport, self.ui.engine.ctx().scale) != (viewport, scale) {
							let shell = self.ui.engine.ctx_mut();
							(shell.viewport, shell.scale) = (viewport, scale);
						}
					} else if let Some(resource) = self.resources.iter_mut().find(|r| r.window == window)
						&& (resource.ui.engine.ctx().viewport, resource.ui.engine.ctx().scale) != (viewport, scale)
					{
						let shell = resource.ui.engine.ctx_mut();
						(shell.viewport, shell.scale) = (viewport, scale);
					}
				}
				HostEvent::CloseRequested(window) => {
					if let Some(resource) = self.resources.iter_mut().find(|r| r.window == window) {
						resource.ui.engine.request_close();
					}
				}
				HostEvent::UiAdopted { window: None } => self.ui.in_flight = false,
				HostEvent::UiAdopted { window: Some(window) } => {
					if let Some(resource) = self.resources.iter_mut().find(|resource| resource.window == window) {
						resource.ui.in_flight = false;
						// Its first picture is on screen, right over the palette that grew to its place.
						import::take_over(&mut self.ui.engine, &resource.asset);
					}
				}
				HostEvent::Preferences { motion, text_scale } => {
					self.state.motion = motion;
					self.state.text_scale = text_scale;
					self.ui.engine.set_motion(motion);
					self.ui.engine.set_text_scale(text_scale);
					for resource in &mut self.resources {
						resource.ui.engine.set_motion(motion);
						resource.ui.engine.set_text_scale(text_scale);
					}
				}
				HostEvent::Accessibility { window, event } => {
					if let Some(resource) = self.resources.iter_mut().find(|r| r.window == window) {
						resource.ui.answer_accessibility(window, event, &self.state.host);
					} else if self.state.main_window == Some(window) {
						self.ui.answer_accessibility(window, event, &self.state.host);
					}
				}
				HostEvent::Interaction { window, interaction } => {
					if let Some(resource) = self.resources.iter_mut().find(|r| r.window == window) {
						resource.ui.interactions.push(interaction);
					} else if self.state.main_window == Some(window) && self.state.host.is_open() {
						// While the editor is closed, the window is the game's.
						self.ui.interactions.push(interaction);
					}
				}
				HostEvent::Files { window, event } => {
					if let Some(engine) = engine_of(&mut self.ui, &mut self.resources, window) {
						self.state.follow_files(engine, window, event);
					}
				}
				HostEvent::FontsLoaded(fonts) => {
					self.state.fonts = fonts;
					self.ui.engine.set_fonts(&self.state.fonts);
					self.ui.published = None;
					for resource in &mut self.resources {
						resource.ui.engine.set_fonts(&self.state.fonts);
						resource.ui.published = None;
					}
				}
				HostEvent::IconsLoaded(icons) => {
					self.state.icons = icons;
					self.ui.engine.ctx_mut().set_icons(self.state.icons.clone());
					self.ui.published = None;
					for resource in &mut self.resources {
						resource.ui.engine.ctx_mut().set_icons(self.state.icons.clone());
						resource.ui.published = None;
					}
				}
				HostEvent::AsciiStatus { em, ready } => {
					self.state.ascii_em = em;
					self.state.ascii_ready = ready;
				}
				HostEvent::PreviewOpened { token, result } => {
					if let Some(index) = self.state.pending_gym_opens.iter().position(|(t, _, _)| *t == token) {
						let (_, id, source) = self.state.pending_gym_opens.remove(index);
						match result {
							Ok(OpenedPreview {
								slot,
								level: Some((spawned, origin)),
								..
							}) => {
								let gym = gym::Gym::new(&id, slot, origin, spawned, &source);
								let extent = gym_extent(self.ui.engine.ctx());
								self.state.host.send(OverlayCommand::UpdatePreview {
									slot: gym.slot,
									camera_transform: gym.camera(),
									subject_transform: None,
									camera: None,
									extent,
								});
								self.state.last_gym_extent = Some((gym.slot, extent));
								self.ui.engine.ctx_mut().layers.push(Layer::Gym(gym));
							}
							Ok(_) => log::warn!("The editor couldn't open the gym '{id}': preview returned no level."),
							Err(error) => log::warn!("The editor couldn't open the gym. {error}"),
						}
					} else if let Some(resource) = self.resources.iter_mut().find(|r| r.opening_preview == Some(token)) {
						resource.opening_preview = None;
						match result {
							Ok(OpenedPreview { slot, framing, .. }) => {
								resource.preview = Some(ResourcePreview {
									slot,
									framing,
									detail_level: None,
									extent: RESOURCE_WINDOW,
									dirty: true,
									fitted: false,
								});
							}
							Err(error) => log::warn!("The editor couldn't open preview for '{}'. {error}", resource.asset),
						}
					}
				}
				HostEvent::PreviewImage { slot, image } => {
					self.state.preview_images.insert(slot, image);
				}
				HostEvent::PreviewPick { query_token, entity } => {
					let layers = &mut self.ui.engine.ctx_mut().layers;
					if layers.gym_mut().is_some_and(|gym| gym.answer_pick(query_token, entity)) {
						layers.touch();
					}
				}
				HostEvent::RegisterPanel(registration) => {
					self.ui.engine.ctx_mut().panels.push(registration);
				}
			}
		}
		self.events_buf = events;
	}

	/// Reads the latest viewport snapshot from [`DefaultInspector::viewport`] (camera, view matrices, extent).
	fn sync_viewport(&mut self) {
		let snapshot = self.state.inspector.viewport();
		if snapshot.window.is_some() {
			self.state.main_window = snapshot.window;
		}
		if snapshot.game_camera != self.ui.engine.ctx().game_camera {
			self.ui.engine.ctx_mut().game_camera = snapshot.game_camera;
		}
		if snapshot.debug_camera_active {
			if self.ui.engine.ctx().view_camera != snapshot.active_camera {
				self.ui.engine.ctx_mut().view_camera = snapshot.active_camera;
			}
		} else if self.ui.engine.ctx().view_camera.is_some() {
			self.ui.engine.ctx_mut().view_camera = None;
		}
		self.state.gizmo.view = snapshot
			.view
			.zip(snapshot.extent)
			.map(|(view, [w, h])| (view, utils::Extent::rectangle(w, h)));
		self.state.viewport = snapshot;
	}

	/// Reads the latest world time state from [`DefaultInspector::time`] so the playback bar stays in sync with
	/// external clients (such as HTTP `/time`).
	fn sync_time(&mut self) {
		let paused = self.state.inspector.time().paused;
		if self.ui.engine.ctx().paused != paused {
			self.ui.engine.ctx_mut().paused = paused;
		}
	}

	/// Polls incremental entity deltas, log records, and closing status through [`DefaultInspector::wait_for_events`].
	fn poll_inspector_events(&mut self) {
		let open = self.state.host.is_open();
		let filter = EventFilter {
			tick: false,
			gpu: false,
			configuration: true,
			entity: true,
			log: true,
		};
		let Ok(batch) = self
			.state
			.inspector
			.wait_for_events(self.state.event_cursor, filter, Duration::ZERO)
		else {
			return;
		};
		self.state.event_cursor = Some(batch.cursor);

		let mut needs_full_resync = open && !self.state.scene_loaded;

		for event in batch.events {
			match event {
				InspectorEvent::Closing => {
					self.closed = true;
					return;
				}
				InspectorEvent::Log(entry) => {
					if open {
						let level = match entry.level {
							"ERROR" => Some(log::Level::Error),
							"WARN" => Some(log::Level::Warn),
							_ => None,
						};
						if let Some(level) = level {
							self.ui.engine.ctx_mut().toasts.post(level, &entry.message);
						}
					}
				}
				InspectorEvent::Entity {
					updated,
					removed,
					lagged,
				} => {
					if lagged {
						needs_full_resync = true;
					} else if self.state.scene_loaded {
						let debug_cam = self
							.state
							.viewport
							.debug_camera_active
							.then_some(self.state.viewport.active_camera)
							.flatten();
						if !removed.is_empty() {
							self.state
								.entities
								.retain(|entity| !removed.contains(&entity.handle().id()));
							self.state.scene_dirty = true;
						}
						for entity in updated {
							if Some(entity.handle()) == debug_cam {
								continue;
							}
							match self.state.entities.iter_mut().find(|e| e.handle() == entity.handle()) {
								Some(existing) => *existing = entity,
								None => self.state.entities.push(entity),
							}
							self.state.scene_dirty = true;
						}
					}
					self.state
						.saving
						.sync_origins(&self.state.inspector.level_origins());
				}
				InspectorEvent::Configuration(_) | InspectorEvent::Tick(_) | InspectorEvent::Gpu(_) | InspectorEvent::Lagged { .. } => {}
			}
		}

		if self.state.drag.is_some() {
			// The shell shows the dragged entity where the pointer puts it, ahead of what the game reports, so it takes
			// the game's changes once the drag ends.
			self.state.scene_loaded &= !needs_full_resync;
		} else if needs_full_resync {
			self.state.refresh_scene(&mut self.ui.engine);
		} else if self.state.scene_dirty && open {
			self.state.apply_entities_to_shell(&mut self.ui.engine);
		}
	}

	/// Requests missing thumbnails on the inspector's background lane and forwards arrived pixels to open palettes.
	fn show_thumbnails(&mut self) {
		let arrived = &mut self.state.thumbnail_arrived;
		arrived.clear();
		self.state.thumbnails.receive(|id| arrived.push(id.to_owned()));
		let loader = &mut self.state.thumbnails;
		let inspector = &self.state.inspector;
		let mut any_palette_open = false;
		let windows = std::iter::once(&mut self.ui).chain(self.resources.iter_mut().map(|resource| &mut resource.ui));
		for ui in windows {
			let shell = ui.engine.ctx();
			let Some(palette) = shell.layers.palette() else {
				ui.thumbnails_seen = None;
				if !shell.thumbnails.is_empty() {
					ui.engine.ctx_mut().thumbnails.clear();
				}
				continue;
			};
			any_palette_open = true;
			let key = (shell.layers.revision, palette.revision);
			if arrived.is_empty() && ui.thumbnails_seen == Some(key) {
				continue;
			}
			ui.thumbnails_seen = Some(key);
			let mut needs_insert = false;
			for entry in palette.results.iter().filter(|entry| entry.has_thumbnail()) {
				loader.want(inspector, &entry.label);
				let missing = !shell.thumbnails.contains_key(&entry.label);
				if (missing || arrived.contains(&entry.label)) && loader.pixels(&entry.label).is_some() {
					needs_insert = true;
				}
			}
			if needs_insert {
				let shell = ui.engine.ctx_mut();
				if let Some(palette) = shell.layers.palette() {
					for entry in palette.results.iter().filter(|entry| entry.has_thumbnail()) {
						let missing = !shell.thumbnails.contains_key(&entry.label);
						if (missing || arrived.contains(&entry.label))
							&& let Some(pixels) = loader.pixels(&entry.label)
						{
							if let Some(existing) = shell.thumbnails.get_mut(&entry.label) {
								*existing = pixels.clone();
							} else {
								shell.thumbnails.insert(entry.label.clone(), pixels.clone());
							}
						}
					}
				}
				shell.thumbnail_revision += 1;
			}
		}
		if !any_palette_open {
			loader.cancel_pending();
		}
	}

	/// Persists edits, updates previews, and presents each resource window; closes any whose layers emptied or when the editor closes.
	fn step_resources(&mut self) {
		let open = self.ui.engine.ctx().layers.open();
		let mut index = 0;
		while index < self.resources.len() {
			let resource = &mut self.resources[index];
			self.state.active_window = Some(resource.window);
			self.state
				.drain_actions(&mut resource.ui.engine, Some(resource.window), resource.preview.as_mut());
			let layers = &resource.ui.engine.ctx().layers;
			// A window that asked about its changes closes once they're saved.
			if !open || !layers.open() || (layers.asks_to_close() && !layers.unsaved()) {
				self.close_window(index);
				continue;
			}
			let resource = &mut self.resources[index];
			if let Some(preview) = resource.preview.as_mut() {
				let shell = resource.ui.engine.ctx();
				let viewport = [shell.viewport.x(), shell.viewport.y()];
				let room = shell::open_room(viewport[0], shell.drawer_shown, shell.drawers);
				let extent = viewport.map(|side| (side * shell.scale).round().max(1.0) as u32);
				let center = (room[0] + room[1]) * 0.5;
				let offset = center - viewport[0] * 0.5;
				let between = viewport[0] - shell.drawers[0] - shell.drawers[1];
				// The drawers record their widths once they're declared.
				if !preview.fitted && shell.drawers != [0.0; 2] {
					preview.framing.fit(between * PREVIEW_FILL, viewport[1]);
					(preview.fitted, preview.dirty) = (true, true);
				}
				let level_changed = preview.detail_level != shell.detail_level;
				let extent_changed = preview.extent != extent;
				let old_cam = preview.framing.camera_transform();
				preview.framing.place(offset, [between, viewport[1]]);
				let shift_changed = preview.framing.camera_transform() != old_cam;
				if preview.dirty || level_changed || extent_changed || shift_changed {
					preview.detail_level = shell.detail_level;
					preview.extent = extent;
					preview.dirty = false;
					let camera = level_changed.then(|| preview.framing.camera().with_detail_level(preview.detail_level));
					self.state.host.send(OverlayCommand::UpdatePreview {
						slot: preview.slot,
						camera_transform: preview.framing.camera_transform(),
						subject_transform: Some(preview.framing.subject_transform()),
						camera,
						extent,
					});
				}
				let width = preview.framing.width(viewport[1]);
				let drawer_open = shell::fits(width, viewport[0], shell.drawers);
				let image = self.state.preview_images.get(&preview.slot).copied();
				if (drawer_open, image) != (shell.drawer_open, shell.preview) {
					let shell = resource.ui.engine.ctx_mut();
					(shell.drawer_open, shell.preview) = (drawer_open, image);
				}
			}
			resource.ui.present(
				Some(resource.window),
				Some(resource.window),
				&self.state.host,
				&self.frame_allocator,
			);
			index += 1;
		}
		self.open_pending_resources();
	}

	/// Closes the window that shows `asset`, if there's one.
	fn close_resource(&mut self, asset: &str) {
		if let Some(index) = self.resources.iter().position(|resource| resource.asset == asset) {
			self.close_window(index);
		}
	}

	/// Closes the resource window at `index`.
	fn close_window(&mut self, index: usize) {
		let resource = self.resources.remove(index);
		self.state.host.send(OverlayCommand::CloseWindow(resource.window));
		self.release(&resource);
	}

	/// Frees the stage slot a closed resource window previewed in.
	fn release(&mut self, resource: &ResourceWindow) {
		// A window closed before its first picture leaves nothing for the palette to give way to.
		import::take_over(&mut self.ui.engine, &resource.asset);
		if let Some(preview) = &resource.preview {
			self.state.host.send(OverlayCommand::ClosePreview(preview.slot));
		}
	}

	/// Opens any resource windows queued during action handling, deduplicating already-open assets.
	fn open_pending_resources(&mut self) {
		let pending = std::mem::take(&mut self.state.pending_resources);
		// A closed editor closes its windows.
		if !self.ui.engine.ctx().layers.open() {
			return;
		}
		// The window opens on the main window's display, and is sized in pixels.
		let scale = self.ui.engine.ctx().scale;
		let extent = RESOURCE_WINDOW.map(|side| (side as f32 * scale).round() as u32);
		for PendingResource { id, layer, preview, over } in pending {
			if self.resources.iter().any(|resource| resource.asset == id) {
				continue;
			}
			let window = Handle::new();
			self.state.host.send(OverlayCommand::OpenWindow {
				window,
				title: id.clone(),
				extent,
				over,
				takes_files: matches!(layer, Layer::Variant(_)),
			});
			let mut shell = Shell::new(Size::new(RESOURCE_WINDOW[0], RESOURCE_WINDOW[1]), self.state.icons.clone());
			shell.layers.push(layer);
			let mut engine = Engine::with_context(shell).with_fonts(&self.state.fonts);
			engine.set_motion(self.state.motion);
			engine.set_text_scale(self.state.text_scale);
			engine.set_waker(self.state.waker.clone().into());
			engine.mount(async |root| shell::window(root).await);

			engine.ctx_mut().scale = scale;
			let opening_preview = preview.map(|subject| self.state.open_preview(engine.ctx(), subject));

			self.resources.push(ResourceWindow {
				window,
				asset: id,
				ui: WindowUi::new(engine),
				preview: None,
				opening_preview,
			});
		}
	}
}

impl EditorState {
	pub(super) fn next_preview_token(&mut self) -> u64 {
		let token = self.next_token;
		self.next_token = self.next_token.wrapping_add(1).max(1);
		token
	}

	/// Asks for a picture of `subject` that fills the window of `shell`, and returns the token its answer carries.
	fn open_preview(&mut self, shell: &Shell, subject: PreviewSubject) -> u64 {
		let token = self.next_preview_token();
		let extent = [shell.viewport.x(), shell.viewport.y()].map(|side| (side * shell.scale).round().max(1.0) as u32);
		self.host.send(OverlayCommand::OpenPreview { token, subject, extent });
		token
	}

	/// Queues a window titled `id` that says the mesh is on its way, `over` the middle of the main window or wherever the
	/// platform puts it.
	fn queue_loading(&mut self, id: &str, over: bool) {
		self.pending_resources.push(PendingResource {
			id: id.to_owned(),
			layer: Layer::Loading(views::layers::Loading::baking(id)),
			preview: None,
			over,
		});
	}

	/// Queues `layer` (and optional preview) to open in a dedicated window titled `id`.
	fn queue_resource(&mut self, id: &str, layer: Layer, preview: Option<PreviewSubject>) {
		self.pending_resources.push(PendingResource {
			id: id.to_owned(),
			layer,
			preview,
			over: false,
		});
	}

	/// Plays one step of an interaction as the action the user's device would resolve to, so it meets the same shortcuts,
	/// menus, and scene as theirs.
	fn interact(&mut self, engine: &mut Engine<Shell>, step: InteractionStep, scene: bool) {
		use interaction::bindings::Key as Shortcut;
		let actions = &self.host.actions;
		let place = |at: UiPoint| Value::Vector2(crate::input::Axis2 { x: at.x, y: at.y });
		let (action, value, phase) = match step {
			InteractionStep::Move(at) => (Some(actions.pointer), place(at), ActionPhase::Updated),
			InteractionStep::Press(at) => (Some(actions.drag), place(at), ActionPhase::Started),
			InteractionStep::Drag(at) => (Some(actions.drag), place(at), ActionPhase::Updated),
			InteractionStep::Release(at) => (Some(actions.drag), place(at), ActionPhase::Ended),
			InteractionStep::Cancel => (Some(actions.drag), place(self.pointer), ActionPhase::Cancelled),
			InteractionStep::Character(character) => (
				Some(actions.character),
				Value::Unicode(character),
				ActionPhase::Updated,
			),
			InteractionStep::Key(key) => {
				let action = match key {
					Key::Backspace => Some(actions.backspace),
					Key::Escape => actions.of(Shortcut::Escape),
					Key::Enter => actions.of(Shortcut::Enter),
					Key::Up => actions.of(Shortcut::Up),
					Key::Down => actions.of(Shortcut::Down),
				};
				(action, Value::Bool(true), ActionPhase::Updated)
			}
			// No device does these, so nothing of the editor's comes before the engine.
			InteractionStep::Focus(_) | InteractionStep::Reveal(_) | InteractionStep::Scroll(..) => return engine.play(step),
		};
		let Some(action) = action else {
			return;
		};
		let mut play = |value| {
			let action = ResolvedAction {
				action,
				handle: None,
				value,
				phase,
				window: self.active_window,
				press: None,
			};
			self.act(engine, action, scene);
		};
		play(value);
		// A key goes back up at once.
		if value == Value::Bool(true) {
			play(Value::Bool(false));
		}
	}

	/// Dispatches one resolved action to `engine`; gizmo grabbing and scene picking only apply when `scene` is the main window.
	fn act(&mut self, engine: &mut Engine<Shell>, action: ResolvedAction, scene: bool) {
		let handle = action.action;
		let repeat = action.phase == ActionPhase::Repeated;
		if let (Value::Bool(down), Some(key)) = (action.value, self.host.actions.key(handle)) {
			if self.press(engine, key, down, repeat, scene) {
				self.shortcut_press = action.press;
			}
			return;
		}
		if scene && self.grab_takes(engine, &action) {
			return;
		}
		match action.value {
			Value::Vector3(push) if handle == self.host.actions.fly => {
				if matches!(action.phase, ActionPhase::Ended | ActionPhase::Cancelled) {
					self.thrust = [0.0; 3];
				} else if scene && self.flies(engine) && self.look {
					self.thrust = [push.x, push.y, push.z];
				} else {
					self.thrust = [0.0; 3];
				}
			}
			Value::Vector2(v) if handle == self.host.actions.look => match action.phase {
				ActionPhase::Started => {
					self.look = scene && self.flies(engine) && engine.hit(UiPoint::new(v.x, v.y)).is_none();
				}
				ActionPhase::Ended | ActionPhase::Cancelled => {
					self.look = false;
					self.thrust = [0.0; 3];
				}
				ActionPhase::Updated | ActionPhase::Repeated => {}
			},
			Value::Vector2(v) if handle == self.host.actions.motion => {
				if self.look {
					let viewport = engine.ctx().viewport;
					self.turned[0] += v.x * 2.0 / viewport.x();
					self.turned[1] += v.y * 2.0 / viewport.y();
				} else if self.pan.is_some() {
					engine.ctx_mut().queue(shell::ShellAction::PanPreview([v.x, -v.y]));
				}
			}
			Value::Vector2(v) if handle == self.host.actions.pan => {
				self.pan_preview(engine, action.phase, UiPoint::new(v.x, v.y));
			}
			Value::Vector2(v) if handle == self.host.actions.drag => {
				let pointer = UiPoint::new(v.x, v.y);
				if scene {
					match action.phase {
						ActionPhase::Started => self.history.begin_gesture(),
						ActionPhase::Ended | ActionPhase::Cancelled => self.history.end_gesture(),
						ActionPhase::Updated | ActionPhase::Repeated => {}
					}
					self.pointer = pointer;
				}
				if self.layer_takes(engine, action.phase, pointer) {
					return;
				}
				// Shift pans for those without a middle button, such as on a trackpad.
				let pans = self.pan.is_some() || self.held.contains(interaction::bindings::Key::Shift);
				if pans && self.pan_preview(engine, action.phase, pointer) {
					return;
				}
				// The interface was told of the press, whoever took it, so it's told of the release too. Otherwise it believes
				// the button is still down, and the scene's list, for one, stays slim under the pointer as it does for a drag.
				match action.phase {
					ActionPhase::Ended => {
						engine.pointer_released(pointer);
					}
					ActionPhase::Cancelled => {
						engine.cancel();
					}
					_ => {}
				}
				match action.phase {
					ActionPhase::Started => {
						let editing = scene && engine.ctx().layers.editing();
						if !engine.pointer_pressed(pointer) && editing && !self.grab(engine, pointer) {
							if engine.ctx().hovered_locked {
								// Already hovering a locked entity: scale the "Locked" notice in on press and hide the cursor.
								self.locked_press = true;
								self.trigger_locked_notice(engine, pointer, true);
							} else {
								let additive = self.held.contains(interaction::bindings::Key::Shift)
									|| self.held.contains(interaction::bindings::Key::Cmd);
								self.marquee = Some(Marquee {
									start: pointer,
									current: pointer,
									active: false,
									additive,
								});
							}
						}
					}
					ActionPhase::Updated if self.locked_press => self.move_locked_notice(engine, pointer),
					ActionPhase::Updated if self.drag.is_some() => self.drag_to(engine, pointer),
					ActionPhase::Updated if self.marquee.is_some() => self.update_marquee(engine, pointer),
					ActionPhase::Updated => {
						engine.pointer_moved(pointer);
					}
					ActionPhase::Ended | ActionPhase::Cancelled if self.locked_press => {
						self.locked_press = false;
						if let Some(notice) = engine.ctx_mut().locked_notice.as_mut() {
							notice.held = false;
						}
					}
					ActionPhase::Ended | ActionPhase::Cancelled if self.drag.is_some() => self.finish_drag(engine),
					ActionPhase::Ended if self.marquee.is_some() => self.finish_marquee(engine, pointer),
					ActionPhase::Cancelled if self.marquee.is_some() => self.cancel_marquee(engine),
					ActionPhase::Ended | ActionPhase::Cancelled | ActionPhase::Repeated => {}
				}
			}
			Value::Vector2(v) if handle == self.host.actions.pointer => {
				let pointer = UiPoint::new(v.x, v.y);
				engine.pointer_moved(pointer);
				if scene {
					self.pointer = pointer;
					self.move_locked_notice(engine, pointer);
					self.hover(engine, pointer);
				}
			}
			Value::Float(v) if handle == self.host.actions.scroll => {
				if scene && v != 0.0 && self.flies(engine) && engine.hit(self.pointer).is_none() {
					let gym = matches!(engine.ctx().layers.top(), Some(Layer::Gym(_)));
					if self.held.contains(interaction::bindings::Key::Alt) && !gym {
						self.widen(engine, v);
					} else {
						self.speed = interaction::fly::throttle(self.speed, v);
						engine.ctx_mut().fly_speed = Some(interaction::fly::top_speed(self.speed));
					}
				} else if self.held.contains(interaction::bindings::Key::Alt) {
					engine.adjust(UiVector::new(0.0, v));
				} else {
					engine.update_scroll_state(UiVector::new(0.0, v));
				}
			}
			Value::Unicode(character) if handle == self.host.actions.character => {
				// Text of a press that ran a shortcut isn't typed, such as the K that opened the palette, whose field would
				// take it, or its repeats while K stays down.
				if action.press.is_none() || action.press != self.shortcut_press {
					engine.input_character(character);
				}
			}
			Value::Bool(down) if handle == self.host.actions.backspace => {
				if repeat {
					engine.repeat_key(Key::Backspace);
				} else {
					engine.update_key_state(Key::Backspace, down);
				}
				if down {
					if !repeat
						&& scene
						&& self.drag.is_none()
						&& !self.look
						&& self.held.modifiers() == interaction::bindings::Held::default()
						&& matches!(engine.ctx().layers.top(), Some(Layer::Scene))
						&& engine.ctx().selection().is_some()
					{
						engine.ctx_mut().delete_selection();
					} else {
						engine.delete_text_backward();
					}
				}
			}
			_ => {}
		}
	}

	/// Opens the editor on the scene when it's closed, or pops every layer when it's open, which closes it.
	fn toggle(&mut self, engine: &mut Engine<Shell>) {
		if !engine.ctx_mut().layers.open() {
			let layers = &mut engine.ctx_mut().layers;
			layers.push(Layer::Scene);
			if !std::mem::replace(&mut self.greeted, true) {
				layers.push(Layer::Home);
			}
			if self.imports.is_none() {
				self.preparing.list_imports(&self.inspector);
			}
			return;
		}
		while engine.ctx_mut().layers.open() {
			self.pop(engine);
		}
		engine.ctx_mut().dropping = None;
	}

	/// Pops the top layer and undoes what it left in the game: a carried mesh or light is removed.
	fn pop(&mut self, engine: &mut Engine<Shell>) {
		match engine.ctx_mut().layers.pop() {
			Some(Layer::Carry(carry)) => self.remove_carried(carry),
			Some(Layer::Gym(gym)) => {
				self.host.send(OverlayCommand::ClosePreview(gym.slot));
				self.last_gym_extent = None;
				engine.ctx_mut().gym_image = None;
			}
			_ => {}
		}
	}

	/// Reads level `id` asynchronously and opens it on the preview stage as a gym.
	fn open_gym(&mut self, engine: &mut Engine<Shell>, id: &str) {
		let extent = gym_extent(engine.ctx());
		self.preparing.open_gym(&self.inspector, id, extent);
	}

	/// The waypoints Cmd+G lists, by name with the views they mark: the gym's while one is open, otherwise the scene's.
	fn waypoints(&self, engine: &Engine<Shell>) -> Vec<(String, Transform)> {
		let shell = engine.ctx();
		if let Some(gym) = shell.layers.gym() {
			return gym.waypoints();
		}
		let waypoint = std::any::type_name::<crate::gameplay::Waypoint>();
		shell
			.scene
			.iter()
			.filter(|entity| entity.types.contains(&waypoint))
			.map(|entity| (entity.name.clone(), entity.transform.clone()))
			.collect()
	}

	/// Teleports the gym or editor camera to waypoint `index` from [`Self::waypoints`].
	fn go_to(&mut self, engine: &mut Engine<Shell>, index: usize) {
		let Some((_, view)) = self.waypoints(engine).into_iter().nth(index) else {
			return;
		};
		if let Some(gym) = engine.ctx_mut().layers.gym_mut() {
			let slot = gym.slot;
			let camera = gym.fly_to(&view);
			let extent = gym_extent(engine.ctx());
			self.host.send(OverlayCommand::UpdatePreview {
				slot,
				camera_transform: camera,
				subject_transform: None,
				camera: None,
				extent,
			});
			return;
		}
		self.move_camera(engine, |fly| {
			*fly = interaction::fly::Fly::from_transform(&view);
			fly.transform()
		});
	}

	/// Selects `entity` and frames it, as [`Self::focus`] does.
	fn look_at(&mut self, engine: &mut Engine<Shell>, entity: Handle) {
		engine.ctx_mut().select_one(entity);
		self.focus(engine);
	}

	/// Glides the editor's camera until the whole selection is in view, by the bounds of what it draws, or to where the
	/// selected camera looks from. Waits for the bounds of a stored mesh that haven't been read yet.
	pub(super) fn focus(&mut self, engine: &mut Engine<Shell>) {
		let selected: Vec<_> = engine.ctx().selected_entities().collect();
		if let [camera] = selected[..]
			&& let Some(settings) = &camera.camera
		{
			self.fov = Some(settings.vertical_fov());
			self.reach = settings.far();
			let view = interaction::fly::Fly::from_transform(&camera.transform);
			return self.glide_camera(engine, |_| view);
		}
		let mut boxes = Vec::with_capacity(selected.len());
		for entity in selected {
			let bounds = match self.known_bounds(entity) {
				Ok(bounds) => bounds.unwrap_or(interaction::fly::POINT),
				Err(mesh_id) => {
					self.framing = true;
					self.preparing.load_selection_bounds(&self.inspector, mesh_id);
					continue;
				}
			};
			boxes.push((&entity.transform, bounds));
		}
		let Some((center, radius)) = interaction::fly::subject(&boxes).filter(|_| !self.framing) else {
			return;
		};
		let shell = engine.ctx();
		let window = [shell.viewport.x(), shell.viewport.y()];
		let game = shell.game_view().and_then(|game| game.camera.clone()).unwrap_or_default();
		let fov = self.fov.unwrap_or(game.vertical_fov());
		// The near plane would cut a small subject seen from as close as it fits.
		let distance = interaction::fly::fitting(radius, fov).max(radius + game.near() * 2.0);
		let room = shell::open_room(window[0], 1.0, [shell::DRAWERS_WIDTH, 0.0]);
		let (distance, aside) = interaction::fly::beside(room, window, fov, distance);
		self.reach = (distance + radius) * 1.5;
		self.glide_camera(engine, |fly| fly.framing(center, distance, aside));
	}

	/// Glides the editor's camera to what `view` makes of it, or puts it there at once when the user reduced motion.
	fn glide_camera(&mut self, engine: &mut Engine<Shell>, view: impl FnOnce(&interaction::fly::Fly) -> interaction::fly::Fly) {
		let motion = self.motion;
		self.move_camera(engine, |fly| {
			let to = view(fly);
			match motion {
				MotionPreference::Full => fly.glide(&to),
				MotionPreference::Reduced => *fly = to,
			}
			fly.transform()
		});
	}

	/// Spawns a numbered waypoint, or a camera with the game camera's settings, where the editor's camera stands. A
	/// `personal` one needs a level to belong to.
	fn save_view(&mut self, engine: &mut Engine<Shell>, as_camera: bool, personal: bool) {
		if personal && !self.saving.has_current() {
			return toast_failure(
				engine,
				"The editor couldn't mark the view for you. The most likely cause is that no level file is in the scene at its own place. Load a `.level` first.",
			);
		}
		self.take_over(engine);
		let Some((fly, _)) = &self.flight else {
			engine.ctx_mut().toasts.post(
				log::Level::Info,
				"There's no view to save. The scene has no camera yet. Place a camera, then save the view.",
			);
			return;
		};
		let view = fly.transform();
		let (name, kind, settings) = if as_camera {
			let scene = &engine.ctx().scene;
			let cameras = scene.iter().filter(|entity| entity.camera.is_some()).count();
			let game = engine.ctx().game_view();
			let mut camera = game.and_then(|game| game.camera.clone()).unwrap_or_default();
			if let Some(fov) = self.fov {
				camera.set_fov(fov);
			}
			let mut settings = serde_json::to_value(&camera)
				.expect("Camera failed to serialize. The most likely cause is a non-finite setting. Check the game's camera.");
			if let Some(settings) = settings.as_object_mut() {
				settings.retain(|_, setting| !setting.is_null());
			}
			(format!("Camera {cameras}"), "camera", saving::shortened(settings))
		} else {
			let name = format!("Waypoint {}", self.waypoints(engine).len() + 1);
			(name, "waypoint", serde_json::json!({}))
		};
		let entity = interaction::carry::level_entity(&name, &view, kind, settings);
		match self
			.inspector
			.request_level(interaction::carry::level_source(std::slice::from_ref(&entity)))
		{
			Ok(response) => self.preparing.spawn_view(name, entity, personal, response),
			Err(_) => log::warn!("The editor couldn't mark the view. The engine spawn queue is full."),
		}
	}

	/// Closes the gym and goes back to the levels to browse.
	fn leave_gym(&mut self, engine: &mut Engine<Shell>) {
		self.pop(engine);
		self.open_palette(engine, None, views::palette::Scope::Gyms);
	}

	/// Closes the gym and carries what was picked in it into the scene.
	fn place_from_gym(&mut self, engine: &mut Engine<Shell>) {
		let Some(pick) = engine.ctx().layers.gym().and_then(|gym| gym.picked.clone()) else {
			engine
				.ctx_mut()
				.toasts
				.post(log::Level::Info, "Click a mesh in the gym to pick it first.");
			return;
		};
		self.pop(engine);
		match pick.asset {
			gym::Asset::Prefab(id) => self.carry_prefab(engine, &id, false),
			gym::Asset::Mesh(settings) => {
				self.carry_spawned(
					&pick.name,
					interaction::carry::Style::Upright,
					"mesh",
					settings,
					false,
					None,
					true,
				);
			}
		}
	}

	/// Syncs open/closed state with layers: enables the pass and capture flag when open; restores them when closed.
	fn sync_open(&mut self, engine: &mut Engine<Shell>) {
		let shell = engine.ctx();
		let open = shell.layers.open();
		if self.closing && shell.drawer_gone && shell.home_gone && shell.picture.shown == 0.0 {
			self.closing = false;
			self.inspector
				.update_configuration("render.pass.editor", ConfigurationValue::from("bypassed"));
		}
		if self.host.is_open() == open {
			return;
		}
		self.host.set_open(open);
		if open {
			tracing::info!("Editor opened");
			self.closing = false;
			self.paused_before_open = self.inspector.time().paused;
			let state = self.inspector.set_time_paused(true);
			engine.ctx_mut().paused = state.paused;
			self.inspector
				.update_configuration("render.pass.editor", ConfigurationValue::from("enabled"));
			self.refresh_scene(engine);
		} else {
			self.closing = true;
			let state = self.inspector.set_time_paused(self.paused_before_open);
			engine.ctx_mut().paused = state.paused;
			engine.cancel();
			self.finish_drag(engine);
			self.land(engine);
		}
	}

	/// Toggles world simulation pause from the playback bar, `Cmd+P`, or palette.
	pub(super) fn toggle_pause(&mut self, engine: &mut Engine<Shell>) {
		let state = self.inspector.toggle_time_paused();
		engine.ctx_mut().paused = state.paused;
	}

	/// Pauses world simulation (if running) and advances it by one frame from the playback bar, `Cmd+Shift+P`, or palette.
	pub(super) fn step_frame(&mut self, engine: &mut Engine<Shell>) {
		let state = self.inspector.step_time(1, None);
		engine.ctx_mut().paused = state.paused;
	}

	/// True when fly keys/look drag should steer the camera.
	fn flies(&self, engine: &Engine<Shell>) -> bool {
		!self.held.contains(interaction::bindings::Key::Cmd)
			&& self.drag.is_none()
			&& matches!(engine.ctx().layers.top(), Some(Layer::Scene | Layer::Gym(_)))
	}

	/// Steps the gym or editor camera from this frame's thrust/look input via [`DefaultInspector::set_debug_camera`].
	fn fly_camera(&mut self, engine: &mut Engine<Shell>) {
		let now = Instant::now();
		let dt = self
			.flown
			.map_or(0.0, |flown| now.duration_since(flown).as_secs_f32())
			.min(0.1);
		self.flown = Some(now);
		if !self.flies(engine) || !self.look {
			self.thrust = [0.0; 3];
		}
		let thrust = self.thrust;
		let turned = std::mem::take(&mut self.turned);
		if let Some(gym) = engine.ctx_mut().layers.gym_mut() {
			let slot = gym.slot;
			if let Some(transform) = gym.fly(thrust, turned, self.speed, dt) {
				let extent = gym_extent(engine.ctx());
				self.host.send(OverlayCommand::UpdatePreview {
					slot,
					camera_transform: transform,
					subject_transform: None,
					camera: None,
					extent,
				});
			}
			return;
		}
		let steered = thrust != [0.0; 3] || turned != [0.0; 2];
		// An open editor goes back to the view it was left at. The scene may have no camera to take over from yet, so
		// this asks until it does.
		let returning = self.host.is_open() && self.persistent.camera.is_some();
		if steered || returning {
			self.take_over(engine);
		}
		let Some((fly, _)) = &mut self.flight else {
			return;
		};
		if !steered && !fly.moving() {
			return;
		}
		fly.turn(turned);
		let transform = fly.step(thrust, self.speed, dt);
		let camera = self.debug_camera_settings(engine);
		self.inspector
			.set_debug_camera(DebugCameraCommand::Set { camera, transform });
	}

	/// Takes over the game camera and updates its flight and debug camera transform via `update`.
	fn move_camera(&mut self, engine: &mut Engine<Shell>, update: impl FnOnce(&mut interaction::fly::Fly) -> Transform) {
		self.take_over(engine);
		let Some((fly, _)) = &mut self.flight else {
			return;
		};
		let transform = update(fly);
		let camera = self.debug_camera_settings(engine);
		self.inspector
			.set_debug_camera(DebugCameraCommand::Set { camera, transform });
	}

	/// Returns the camera settings for the debug camera (inheriting the game camera's settings and optional FOV).
	fn debug_camera_settings(&self, engine: &Engine<Shell>) -> Option<Camera> {
		let (_, game) = self.flight.as_ref()?;
		let mut settings = engine
			.ctx()
			.scene
			.iter()
			.find(|entity| entity.handle == *game)
			.and_then(|e| e.camera.clone())?;
		if let Some(fov) = self.fov {
			settings.set_fov(fov);
		}
		// What was framed from afar stays in view, though the game's camera wouldn't see that far.
		settings.set_clip_planes(settings.near(), settings.far().max(self.reach));
		Some(settings)
	}

	/// Switches the main window to the engine-managed debug camera, at the view the editor was left at, or else at the
	/// game camera's pose so the view doesn't jump.
	fn take_over(&mut self, engine: &mut Engine<Shell>) {
		if self.flight.is_some() {
			return;
		}
		let Some(game) = engine.ctx().game_view().filter(|entity| entity.camera.is_some()) else {
			return;
		};
		let fly = interaction::fly::Fly::from_transform(self.persistent.camera.as_ref().unwrap_or(&game.transform));
		let transform = fly.transform();
		self.flight = Some((fly, game.handle));
		let camera = self.debug_camera_settings(engine);
		self.inspector.set_debug_camera(DebugCameraCommand::Set { camera, transform });
	}

	/// Adjusts the debug camera's FOV by Alt+scroll `delta` without altering the game camera's FOV.
	fn widen(&mut self, engine: &mut Engine<Shell>, delta: f32) {
		self.take_over(engine);
		let fov = self.debug_camera_settings(engine).unwrap_or_default().vertical_fov();
		self.fov = Some(interaction::fly::widen(fov, delta));
		self.move_camera(engine, |fly| fly.transform());
	}

	/// Saves where the editor's camera is, for the next time the editor opens. Without a flight, the last view stays.
	fn remember_view(&mut self) {
		if let Some((fly, _)) = &self.flight {
			self.persistent.camera = Some(fly.transform());
			self.save_persistent();
		}
	}

	/// Saves the gizmo's tool and snapping when they changed. The toolbar and the palette both change them in the main
	/// window's [`Shell`], so comparing once a step covers every way to.
	fn remember_gizmo(&mut self, engine: &Engine<Shell>) {
		let shell = engine.ctx();
		let gizmo = GizmoSettings {
			tool: shell.tool,
			local: shell.local,
			snap: shell.snap,
		};
		if self.persistent.gizmo != gizmo {
			self.persistent.gizmo = gizmo;
			self.save_persistent();
		}
	}

	/// Writes what the editor remembers to its file.
	fn save_persistent(&self) {
		if let Err(error) = self.persistent.write(&self.persistent_path) {
			log::warn!("{error}");
		}
	}

	/// Writes the project's shared editor color swatches to `.byte-editor/palettes.json`.
	fn save_palette(&self, engine: &mut Engine<Shell>) {
		let shell = engine.ctx_mut();
		let palette = ProjectPalette {
			swatches: shell.swatches.clone(),
		};
		if let Err(error) = palette.write(&self.palette_path) {
			log::warn!("{error}");
			shell.toasts.post(log::Level::Warn, &error);
		}
	}

	/// Releases the debug camera so the main window returns to the game's camera.
	fn land(&mut self, engine: &mut Engine<Shell>) {
		self.remember_view();
		if self.flight.take().is_some() {
			self.inspector.set_debug_camera(DebugCameraCommand::Release);
		}
		let shell = engine.ctx_mut();
		shell.view_camera = None;
		shell.hovered_locked = false;
		shell.locked_notice = None;
		shell.locked_notice_visible = false;
		self.hovered_helper = None;
		self.hover_picking = None;
		self.hover_pick_pixel = None;
		self.locked_press = false;
		self.thrust = [0.0; 3];
		self.turned = [0.0; 2];
		self.look = false;
		self.held = interaction::bindings::Held::default();
	}

	/// Updates an in-progress viewport press/drag and publishes the logical marquee rectangle once past threshold.
	fn update_marquee(&mut self, engine: &mut Engine<Shell>, pointer: UiPoint) {
		let Some(marquee) = &mut self.marquee else {
			return;
		};
		marquee.current = pointer;
		let viewport = engine.ctx().viewport;
		let dx = (marquee.current.x - marquee.start.x) * 0.5 * viewport.x();
		let dy = (marquee.current.y - marquee.start.y) * 0.5 * viewport.y();
		if !marquee.active && dx * dx + dy * dy >= MARQUEE_THRESHOLD_PX * MARQUEE_THRESHOLD_PX {
			marquee.active = true;
		}
		if marquee.active {
			let to_layout = |p: UiPoint| [(p.x + 1.0) * 0.5 * viewport.x(), (1.0 - p.y) * 0.5 * viewport.y()];
			let [ax, ay] = to_layout(marquee.start);
			let [bx, by] = to_layout(marquee.current);
			let rect = [ax.min(bx), ay.min(by), (ax - bx).abs(), (ay - by).abs()];
			engine.ctx_mut().marquee = Some(rect);
		}
	}

	/// Finishes an in-progress viewport press/drag as either a marquee box selection or a click pick.
	fn finish_marquee(&mut self, engine: &mut Engine<Shell>, pointer: UiPoint) {
		let Some(mut marquee) = self.marquee.take() else {
			return;
		};
		marquee.current = pointer;
		engine.ctx_mut().marquee = None;
		if marquee.active {
			self.select_marquee(engine, marquee.start, marquee.current, marquee.additive);
		} else {
			self.pick(engine, pointer, marquee.additive);
		}
	}

	/// Cancels an in-progress viewport press/drag and clears the marquee overlay.
	fn cancel_marquee(&mut self, engine: &mut Engine<Shell>) {
		self.marquee = None;
		engine.ctx_mut().marquee = None;
	}

	/// Selects every scene entity whose projected world center falls within the normalized box `start..current`.
	fn select_marquee(&mut self, engine: &mut Engine<Shell>, start: UiPoint, current: UiPoint, additive: bool) {
		let Some((view, _)) = self.gizmo.view else {
			return;
		};
		let min_x = start.x.min(current.x);
		let max_x = start.x.max(current.x);
		let min_y = start.y.min(current.y);
		let max_y = start.y.max(current.y);
		let shell = engine.ctx();
		let active_camera = shell.camera();
		let mut hits = Vec::new();
		for entity in &shell.scene {
			if active_camera == Some(entity.handle) || shell.is_locked(entity.handle) {
				continue;
			}
			let center = self.entity_world_center(entity);
			let Some(ndc) = view.project(center) else {
				continue;
			};
			if ndc[0] >= min_x && ndc[0] <= max_x && ndc[1] >= min_y && ndc[1] <= max_y {
				hits.push(entity.handle);
			}
		}
		engine.ctx_mut().select_many(hits, additive);
	}

	/// Returns the world-space center of `entity`, using its cached mesh bounds center when available.
	fn entity_world_center(&self, entity: &scene::SceneEntity) -> crate::math::Point {
		let pos = entity.transform.get_position();
		let Ok(Some(bounds)) = self.known_bounds(entity) else {
			return pos;
		};
		let scale = entity.transform.scale().into_maths();
		let local = crate::math::Vector::<crate::math::WorldSpace>::new(
			bounds.center[0] * scale.x,
			bounds.center[1] * scale.y,
			bounds.center[2] * scale.z,
		);
		let rotated = entity.transform.get_orientation().rotate_vector(local);
		crate::math::Point::new(pos.x() + rotated.x(), pos.y() + rotated.y(), pos.z() + rotated.z())
	}

	/// Returns the box of what `entity` draws, in its own space, or `None` when it draws no mesh or one without a box.
	/// Fails with the ID of a stored mesh that [`Preparing::load_selection_bounds`] has yet to read the box of.
	fn known_bounds<'a>(&self, entity: &'a scene::SceneEntity) -> Result<Option<crate::inspector::SelectionBounds>, &'a str> {
		let Some(mesh) = entity.property("mesh") else {
			return Ok(None);
		};
		match mesh["resource"].as_str() {
			Some(id) => self.mesh_bounds.get(id).copied().ok_or(id),
			None => {
				Ok(crate::inspector::SelectionBounds::deserialize(mesh.get("bounds").unwrap_or(&serde_json::Value::Null)).ok())
			}
		}
	}

	/// Applies a single pick result to selection: triggers the "Locked" notice and keeps selection intact when
	/// clicking a locked entity; otherwise replaces selection or toggles `entity` when `additive`.
	fn apply_pick(&mut self, engine: &mut Engine<Shell>, entity: Option<Handle>, additive: bool) {
		if entity.is_some_and(|handle| engine.ctx().is_locked(handle)) {
			let pointer = self.pointer;
			self.trigger_locked_notice(engine, pointer, false);
			return;
		}
		let shell = engine.ctx_mut();
		match (entity, additive) {
			(Some(handle), true) => shell.toggle_selection(handle),
			(None, true) => {}
			(Some(handle), false) => shell.select_one(handle),
			(None, false) => shell.clear_selection(),
		}
	}

	/// Triggers or restarts the reddish glass "Locked" notice centered at `pointer`, hiding the cursor while it shows.
	fn trigger_locked_notice(&mut self, engine: &mut Engine<Shell>, pointer: UiPoint, held: bool) {
		self.locked_notice_pulse += 1;
		let pulse = self.locked_notice_pulse;
		let shell = engine.ctx_mut();
		let position = pointer_layout_position(shell, pointer);
		shell.locked_notice = Some(shell::LockedNotice { pulse, position, held });
		shell.locked_notice_visible = true;
	}

	/// Keeps the active "Locked" notice centered on the hidden cursor as the pointer moves.
	fn move_locked_notice(&self, engine: &mut Engine<Shell>, pointer: UiPoint) {
		let shell = engine.ctx_mut();
		if shell.locked_notice.is_some() {
			let position = pointer_layout_position(shell, pointer);
			if let Some(notice) = shell.locked_notice.as_mut() {
				notice.position = position;
			}
		}
	}

	/// Selects the scene helper under `pointer` immediately if one was hit; otherwise issues a non-blocking GPU
	/// screen pick query through [`DefaultInspector::request_screen_pick`].
	fn pick(&mut self, engine: &mut Engine<Shell>, pointer: UiPoint, additive: bool) {
		if let Some((helper, locked)) = self.hit_helper_any(engine, pointer) {
			self.picking = None;
			if locked {
				self.trigger_locked_notice(engine, pointer, false);
			} else {
				self.apply_pick(engine, Some(helper), additive);
			}
			return;
		}
		let shell = engine.ctx();
		let Some(camera) = shell.camera() else {
			return;
		};
		let point = pointer_pixel(shell, pointer);
		if let Ok(pending) = self.inspector.request_screen_pick(camera, point) {
			self.picking = Some((pending, additive));
		}
	}

	/// Hit-tests visible unlocked scene helpers in screen space around `pointer`, returning the closest to the camera
	/// within [`HELPER_HIT_RADIUS_PX`] logical pixels.
	#[cfg(test)]
	fn hit_helper(&self, engine: &Engine<Shell>, pointer: UiPoint) -> Option<Handle> {
		self.hit_helper_any(engine, pointer)
			.filter(|(_, locked)| !*locked)
			.map(|(handle, _)| handle)
	}

	/// Hit-tests visible scene helpers (including locked ones) in screen space around `pointer`, returning the closest
	/// handle and whether it is locked.
	fn hit_helper_any(&self, engine: &Engine<Shell>, pointer: UiPoint) -> Option<(Handle, bool)> {
		let shell = engine.ctx();
		if !self.helpers_visible || !matches!(shell.layers.top(), Some(Layer::Scene)) {
			return None;
		}
		let (view, extent) = self.gizmo.view?;
		let active_camera = shell.camera();
		let width = extent.width() as f32;
		let height = extent.height() as f32;
		if width <= 0.0 || height <= 0.0 {
			return None;
		}
		let pointer_px = [(pointer.x + 1.0) * 0.5 * width, (1.0 - pointer.y) * 0.5 * height];
		let radius = HELPER_HIT_RADIUS_PX * shell.scale.max(1.0);
		let max_dist_sq = radius * radius;
		let eye = view.eye();

		let mut best: Option<(Handle, bool, f32)> = None;
		for entity in &shell.scene {
			let locked = shell.is_locked(entity.handle);
			let Some(kind) = entity.helper_kind() else {
				continue;
			};
			if !kind.enabled_in(self.helpers) {
				continue;
			}
			if kind == scene::HelperKind::Camera && active_camera == Some(entity.handle) {
				continue;
			}
			let world_pos = entity.transform.get_position();
			let Some(ndc) = view.project(world_pos) else {
				continue;
			};
			let px = [(ndc[0] + 1.0) * 0.5 * width, (1.0 - ndc[1]) * 0.5 * height];
			let dx = px[0] - pointer_px[0];
			let dy = px[1] - pointer_px[1];
			if dx * dx + dy * dy > max_dist_sq {
				continue;
			}
			let depth = maths_rs::length(world_pos.into_maths() - eye);
			if best.is_none_or(|(_, _, best_depth)| depth < best_depth) {
				best = Some((entity.handle, locked, depth));
			}
		}
		best.map(|(handle, locked, _)| (handle, locked))
	}

	/// Toggles one scene helper category from the command palette.
	pub(super) fn toggle_helper(&mut self, toggle: views::palette::HelperToggle) {
		use views::palette::HelperToggle;
		match toggle {
			HelperToggle::All => self.helpers_visible = !self.helpers_visible,
			HelperToggle::Cameras => self.helpers.cameras = !self.helpers.cameras,
			HelperToggle::Lights => {
				let any = self.helpers.point_lights || self.helpers.cone_lights || self.helpers.directional_lights;
				let next = !any;
				self.helpers.point_lights = next;
				self.helpers.cone_lights = next;
				self.helpers.directional_lights = next;
			}
			HelperToggle::Decals => self.helpers.decals = !self.helpers.decals,
			HelperToggle::Particles => self.helpers.particles = !self.helpers.particles,
			HelperToggle::Fields => self.helpers.fields = !self.helpers.fields,
			HelperToggle::Waypoints => self.helpers.waypoints = !self.helpers.waypoints,
			HelperToggle::Extents => self.helpers.extents = !self.helpers.extents,
		}
	}

	/// Publishes the editor's active scene helper state, selection, and hover to [`DefaultInspector::set_helpers`], and
	/// has [`OverlayHost`] outline the selected entities that draw a mesh, which need no marker.
	fn sync_helpers(&mut self, engine: &Engine<Shell>) {
		let shell = engine.ctx();
		let editing_scene = self.host.is_open() && !shell.layers.home() && shell.layers.gym().is_none();
		let active = editing_scene && self.helpers_visible;
		let selection: &[Handle] = if editing_scene { &shell.selected } else { &[] };
		let meshes = selection
			.iter()
			.filter_map(|&handle| shell.scene.iter().find(|entity| entity.handle == handle))
			.filter(|entity| entity.property("mesh").is_some());
		// The gizmo sits at the center of these boxes, and framing fits them.
		for mesh in meshes.clone() {
			if let Err(mesh_id) = self.known_bounds(mesh) {
				self.preparing.load_selection_bounds(&self.inspector, mesh_id);
			}
		}
		let drawn = meshes.clone().map(|entity| entity.handle);
		let camera = shell.camera();
		let (outlined_in, outlined) = &mut self.outline_sent;
		if *outlined_in != camera || !drawn.clone().eq(outlined.iter().copied()) {
			*outlined_in = camera;
			outlined.clear();
			outlined.extend(drawn.clone());
			self.host.send(OverlayCommand::SetOutline {
				camera,
				entities: outlined.clone(),
			});
		}
		let keeps_marker = |handle: &Handle| !drawn.clone().any(|drawn| drawn == *handle);
		let selected = editing_scene.then(|| shell.primary()).flatten();
		let next = crate::inspector::HelperOverlayState {
			active,
			categories: self.helpers,
			selected: selected.filter(keeps_marker),
			hovered: active.then_some(self.hovered_helper).flatten(),
			selection_bounds: None,
			extra_selected: selection
				.iter()
				.copied()
				.filter(|handle| Some(*handle) != selected && keeps_marker(handle))
				.collect(),
		};
		if self.inspector.set_helpers(next) {
			self.waker.wake();
		}
	}

	/// Polls any pending click or hover screen scene pick responses without blocking.
	fn poll_pick(&mut self, engine: &mut Engine<Shell>) {
		if let Some((pending, additive)) = &self.picking {
			let additive = *additive;
			match pending.try_recv() {
				Ok(entity) => {
					self.picking = None;
					self.apply_pick(engine, entity, additive);
				}
				Err(TryRecvError::Empty) => {}
				Err(TryRecvError::Disconnected) => self.picking = None,
			}
		}
		if let Some((pending, pixel)) = &self.hover_picking {
			let pixel = *pixel;
			match pending.try_recv() {
				Ok(entity) => {
					self.hover_picking = None;
					self.hover_pick_pixel = Some(pixel);
					let in_scene = matches!(engine.ctx().layers.top(), Some(Layer::Scene))
						&& engine.hit(self.pointer).is_none()
						&& self.gizmo.hovered.is_none();
					engine.ctx_mut().hovered_locked =
						in_scene && entity.is_some_and(|handle| engine.ctx().is_locked(handle));
				}
				Err(TryRecvError::Empty) => {}
				Err(TryRecvError::Disconnected) => self.hover_picking = None,
			}
		}
	}

	/// Gives the gym's panels the pointer first, and picks on the gym's scene with a press they don't take.
	fn point_in_gym(&mut self, engine: &mut Engine<Shell>, phase: ActionPhase, pointer: UiPoint) {
		match phase {
			ActionPhase::Started => {
				if !engine.pointer_pressed(pointer) {
					self.pick_in_gym(engine, pointer);
				}
			}
			ActionPhase::Updated => {
				engine.pointer_moved(pointer);
			}
			ActionPhase::Ended => {
				engine.pointer_released(pointer);
			}
			ActionPhase::Cancelled => {
				engine.cancel();
			}
			ActionPhase::Repeated => {}
		}
	}

	/// Asks which entity the gym's camera shows under `pointer`, via [`OverlayCommand::PickPreview`].
	fn pick_in_gym(&mut self, engine: &mut Engine<Shell>, pointer: UiPoint) {
		let shell = engine.ctx();
		let viewport = [shell.viewport.x(), shell.viewport.y()];
		let Some(point) = gym::picture_point([pointer.x, pointer.y], viewport) else {
			return;
		};
		let pixel = point.map(|side| (side * shell.scale) as u32);
		let query_token = self.next_preview_token();
		let Some(gym) = engine.ctx_mut().layers.gym_mut() else {
			return;
		};
		let slot = gym.slot;
		gym.expect_pick(query_token);
		self.host
			.send(OverlayCommand::PickPreview { slot, pixel, query_token });
	}

	/// Keeps the gym's preview slot sized to its picture and publishes its rendered image handle to the shell.
	fn show_gym(&mut self, engine: &mut Engine<Shell>) {
		let shell = engine.ctx();
		let Some(gym) = shell.layers.gym() else {
			return;
		};
		let slot = gym.slot;
		let extent = gym_extent(shell);
		if self.last_gym_extent != Some((slot, extent)) {
			self.last_gym_extent = Some((slot, extent));
			self.host.send(OverlayCommand::UpdatePreview {
				slot,
				camera_transform: gym.camera(),
				subject_transform: None,
				camera: None,
				extent,
			});
		}
		let image = self.preview_images.get(&slot).copied();
		if image != shell.gym_image {
			engine.ctx_mut().gym_image = image;
		}
	}

	/// Moves selection by `step` rows in the scene list with wraparound.
	fn step_selection(&mut self, engine: &mut Engine<Shell>, step: isize) {
		let shell = engine.ctx_mut();
		let order = scene::shown(&self.entities, &shell.scene, &shell.search);
		let rows = order.len();
		if rows == 0 {
			return;
		}
		let listed = shell
			.primary()
			.and_then(|selected| order.iter().position(|shown| *shown == selected));
		let row = match listed {
			Some(row) => views::palette::wrapped(row, step, rows),
			None if step < 0 => rows - 1,
			None => 0,
		};
		shell.select_one(order[row]);
	}

	/// Moves the highlight of the palette, or of the setting it found, by `delta` rows.
	fn move_highlight(&mut self, engine: &mut Engine<Shell>, delta: isize) {
		match engine.ctx_mut().layers.top_mut() {
			Some(Layer::Palette(palette)) => palette.move_highlight(delta),
			Some(Layer::Setting(setting)) => setting.move_highlight(delta),
			_ => {}
		}
	}

	/// Picks the palette's highlighted entry.
	fn pick_highlighted(&mut self, engine: &mut Engine<Shell>) {
		if let Some(entry) = highlighted(engine) {
			self.pick_entry(engine, &entry);
		}
	}

	/// Carries what the palette's highlighted entry stands for into the scene.
	fn place_highlighted(&mut self, engine: &mut Engine<Shell>) {
		if let Some(entry) = highlighted(engine) {
			self.place_entry(engine, &entry, false);
		}
	}

	/// Snapshot of active window/layer/drag state used to match key bindings.
	fn situation<'a>(&self, engine: &'a Engine<Shell>, scene: bool) -> interaction::bindings::Situation<'a> {
		let dragging = self.drag.is_some();
		let shell = engine.ctx();
		interaction::bindings::Situation {
			layers: &shell.layers,
			scene,
			dragging,
			grabbing: self.drag.as_ref().is_some_and(|dragging| dragging.grab.is_some()),
			looking: self.look,
			tool: shell.active_tool(),
			selected: shell.selection().is_some(),
		}
	}

	/// Unified key handler: updates [`Self::held`], forwards Enter/Escape to fields, re-evaluates drag snaps, and runs matching bindings.
	/// Returns whether a binding ran.
	fn press(
		&mut self,
		engine: &mut Engine<Shell>,
		key: interaction::bindings::Key,
		down: bool,
		repeat: bool,
		scene: bool,
	) -> bool {
		self.held.set(key, down);
		let shell = engine.ctx_mut();
		shell.held = self.held;
		if self.held.modifiers() == interaction::bindings::Held::default() {
			shell.finished = false;
		}
		let field_key = match key {
			interaction::bindings::Key::Enter => Some(Key::Enter),
			interaction::bindings::Key::Escape => Some(Key::Escape),
			interaction::bindings::Key::Up => Some(Key::Up),
			interaction::bindings::Key::Down => Some(Key::Down),
			_ => None,
		};
		match field_key {
			// A held arrow moves on through a list.
			Some(arrow @ (Key::Up | Key::Down)) if repeat => engine.repeat_key(arrow),
			Some(field_key) => engine.update_key_state(field_key, down),
			None => {}
		}
		if key.modifier() {
			let pointer = self.pointer;
			self.drag_to(engine, pointer);
			return false;
		}
		if !down {
			return false;
		}
		let held = self.held;
		let Some(run) = interaction::bindings::pressed(&self.situation(engine, scene), held, key, repeat) else {
			return false;
		};
		engine.ctx_mut().finished = true;
		run(self, engine);
		true
	}

	/// Opens, switches, or closes the command palette for `asked` (resolved against the active layer).
	fn toggle_palette(&mut self, engine: &mut Engine<Shell>, asked: views::palette::Scope) {
		let layers = &mut engine.ctx_mut().layers;
		if matches!(layers.top(), None | Some(Layer::Carry(_) | Layer::Typing)) {
			return;
		}
		let scope = layers.palette_scope(asked);
		let same = layers.palette().is_some_and(|palette| palette.scope == scope);
		layers.close_palettes();
		if !same {
			let window = self.active_window;
			self.open_palette(engine, window, scope);
		}
	}

	/// Closes the palette on a press beside it, then routes pointer events to a top carry or gym layer, returning whether
	/// consumed.
	fn layer_takes(&mut self, engine: &mut Engine<Shell>, phase: ActionPhase, pointer: UiPoint) -> bool {
		let pressed = phase == ActionPhase::Started;
		// A step that only waits leaves as it's done or on Escape, and takes no press.
		if pressed && engine.ctx().layers.import().is_some_and(|import| import.loading().is_some()) {
			return true;
		}
		if pressed && !over_palette(engine, pointer) {
			// What was added before the palette asked about the rest still has to be finished.
			if engine.ctx().layers.import().is_some_and(|import| import.asks_about_taken()) {
				self.back(engine);
				return true;
			}
			engine.ctx_mut().layers.close_palettes();
		}
		match engine.ctx().layers.top() {
			Some(Layer::Carry(carry)) => {
				match (phase, carry.held) {
					(ActionPhase::Started, false) | (ActionPhase::Ended, true) => self.place_carry(engine),
					(ActionPhase::Cancelled, true) => self.pop(engine),
					_ => {}
				}
				true
			}
			Some(Layer::Gym(_)) => {
				self.point_in_gym(engine, phase, pointer);
				true
			}
			_ => false,
		}
	}

	/// Returns the world ray under the pointer through the latest viewport [`View`].
	fn pointer_ray(&self) -> Option<crate::math::Ray> {
		let (view, _) = self.gizmo.view?;
		Some(view.ray([self.pointer.x, self.pointer.y]))
	}

	/// Returns where a carry starts: under the pointer, or at the origin until the camera's view is known.
	fn pointed_ground(&self) -> Point {
		self.pointer_ray().map_or(Point::origin(), interaction::carry::ground_point)
	}

	/// Starts carrying `entry` at the ground under the pointer (`held` if dragged).
	fn spawn_carry(&mut self, engine: &mut Engine<Shell>, entry: &views::palette::Entry, held: bool) {
		let (style, kind, settings, asset_id) = match entry.kind {
			views::palette::Kind::Prefab => {
				self.carry_prefab(engine, &entry.label, held);
				return;
			}
			views::palette::Kind::Decal => (
				interaction::carry::Style::Decal,
				"decal",
				serde_json::json!({ "$resource": entry.label }),
				None,
			),
			views::palette::Kind::Light(light) => {
				let settings = serde_json::from_str(light.settings).expect(
					"A light's settings failed to parse. The most likely cause is a typo in the editor's light presets. Check `interaction::carry::LIGHTS`.",
				);
				(interaction::carry::Style::Light(light), light.kind, settings, None)
			}
			_ => (
				interaction::carry::Style::Upright,
				"mesh",
				serde_json::json!({ "resource": { "$resource": entry.label } }),
				Some(entry.label.clone()),
			),
		};
		self.carry_spawned(entry.name(), style, kind, settings, held, asset_id, entry.baked);
	}

	/// Starts carrying prefab `id`, loading it off-thread meanwhile.
	fn carry_prefab(&mut self, engine: &mut Engine<Shell>, id: &str, held: bool) {
		self.preparing.place_prefab(&self.inspector, id);
		let carry = interaction::carry::Carry::prefab(id, self.pointed_ground(), held);
		engine.ctx_mut().layers.push(Layer::Carry(carry));
	}

	/// Queues spawning a carried mesh, decal, or light entity via [`DefaultInspector::request_level`] without blocking.
	#[expect(clippy::too_many_arguments)]
	fn carry_spawned(
		&mut self,
		name: &str,
		style: interaction::carry::Style,
		kind: &str,
		settings: serde_json::Value,
		held: bool,
		asset_id: Option<String>,
		baked: bool,
	) {
		let position = self.pointed_ground();
		let normal = interaction::carry::ground_normal();
		let entity = interaction::carry::level_entity(
			name,
			&interaction::carry::placed(position, normal, style),
			kind,
			settings,
		);
		match self
			.inspector
			.request_level(interaction::carry::level_source(std::slice::from_ref(&entity)))
		{
			Ok(response) => {
				self.preparing.spawn_carried(
					name.to_owned(),
					style,
					entity,
					position,
					normal,
					held,
					asset_id,
					baked,
					response,
				);
			}
			Err(_) => log::warn!("The editor couldn't place '{name}'. The engine spawn queue is full."),
		}
	}

	/// Raycasts the carried entity onto the physics surface or ground plane under the pointer via [`DefaultInspector::request_raycast`].
	fn move_carry(&mut self, engine: &mut Engine<Shell>) {
		let ray = self.pointer_ray();
		if !matches!(engine.ctx().layers.top(), Some(Layer::Carry(_))) {
			self.raycast = None;
			return;
		}
		let Some(carry) = engine.ctx_mut().layers.carry_mut() else {
			return;
		};
		let Some(ray) = ray else {
			return;
		};
		let mut target = None;
		if let Some(pending) = &self.raycast {
			match pending.try_recv() {
				Ok(hit) => {
					self.raycast = None;
					target = Some(hit.map_or_else(
						|| (interaction::carry::ground_point(ray), interaction::carry::ground_normal()),
						|hit| {
							(
								Point::new(hit.point[0], hit.point[1], hit.point[2]),
								Vector::new(hit.normal[0], hit.normal[1], hit.normal[2]),
							)
						},
					));
				}
				Err(TryRecvError::Empty) => {}
				Err(TryRecvError::Disconnected) => self.raycast = None,
			}
		}
		if self.raycast.is_none()
			&& let Ok(pending) = self.inspector.request_raycast(ray, f32::INFINITY)
		{
			self.raycast = Some(pending);
		}
		if let Some((position, normal)) = target
			&& (position != carry.position || normal != carry.normal)
		{
			carry.position = position;
			carry.normal = normal;
			let interaction::carry::Load::Spawned { entity, .. } = carry.load else {
				return;
			};
			let transform = interaction::carry::placed(position, normal, carry.style);
			let payload = serde_json::to_string(&transform).expect(
				"Transform failed to serialize. The most likely cause is a non-finite component. Check the pointer's ray.",
			);
			post_inspector(
				&self.inspector,
				TRANSFORMATION_UPDATE_MESSAGE_TYPE,
				entity,
				&payload,
				"The editor couldn't move the carried entity.",
			);
		}
	}

	/// Drains queued UI→Editor commands from `engine`.
	fn drain_actions(&mut self, engine: &mut Engine<Shell>, window: Option<Handle>, mut preview: Option<&mut ResourcePreview>) {
		if engine.ctx().pending.is_empty() {
			return;
		}
		let actions = std::mem::take(&mut engine.ctx_mut().pending);
		let mut turn: Option<([f32; 2], [f32; 2])> = None;
		let mut zoom = 0.0_f32;
		let mut pan = [0.0_f32; 2];
		let mut save = None;
		for action in actions {
			match action {
				shell::ShellAction::SaveLevels | shell::ShellAction::SaveGraph => save = Some(action),
				shell::ShellAction::DeleteEntities(handles) => {
					self.in_step(|this| {
						for handle in handles {
							if this.saving.holds(handle) {
								this.edit(
									engine,
									Operation {
										entity: handle,
										action: Action::Delete,
									},
								);
							} else {
								this.saving.record_unsavable(handle);
								this.delete(handle);
							}
						}
					});
				}
				shell::ShellAction::KeepEntities(handles, personal) => {
					self.in_step(|this| {
						let mut seen = Vec::with_capacity(handles.len());
						for handle in handles {
							let entity = this.saving.whole(handle);
							if seen.contains(&entity) {
								continue;
							}
							seen.push(entity);
							if this.saving.keeps(entity) == Some(personal) || this.saving.keeps(entity).is_none() {
								continue;
							}
							// Only a move that happened is there to undo.
							if this.keep(engine, entity, personal) {
								this.history.record(Operation {
									entity,
									action: Action::Keep { personal },
								});
							}
						}
					});
				}
				shell::ShellAction::PostMessage(entity, message_type, payload) => {
					if let Err(error) = self.inspector.queue_message(message_type, entity, &payload) {
						log::warn!(
							"A panel's message didn't reach the game. {error} Register it with `DefaultInspector::register_message` before the panel posts it."
						);
					}
				}
				shell::ShellAction::EditEntities(edits) => {
					if edits.len() > 1 {
						self.in_step(|this| {
							for (handle, change) in edits {
								this.apply_entity_edit(engine, handle, change);
							}
						});
					} else if let Some((handle, change)) = edits.into_iter().next() {
						self.apply_entity_edit(engine, handle, change);
					}
				}
				shell::ShellAction::PlaceGym => self.place_from_gym(engine),
				shell::ShellAction::EditSetting(edit) => {
					if let Some(texture) = engine.ctx_mut().layers.texture_mut() {
						texture.edit(edit);
					} else if let Some(mesh) = engine.ctx_mut().layers.mesh_mut()
						&& let Some(model) = &mut mesh.model
					{
						model.edit(edit);
						self.preparing
							.check_model(&self.inspector, window, &mesh.id, model.changes.waiting());
					}
				}
				shell::ShellAction::BakeSettings => self.bake_settings(engine, window),
				shell::ShellAction::UndoSettings => {
					if let Some(texture) = engine.ctx_mut().layers.texture_mut() {
						texture.undo();
					} else if let Some(mesh) = engine.ctx_mut().layers.mesh_mut()
						&& let Some(model) = &mut mesh.model
					{
						model.undo();
						self.preparing.check_model(&self.inspector, window, &mesh.id, &[]);
					}
				}
				shell::ShellAction::KeepOpen => engine.ctx_mut().layers.keep_open(),
				shell::ShellAction::Close => self.leave_window(engine),
				shell::ShellAction::DiscardChanges => while engine.ctx_mut().layers.pop().is_some() {},
				shell::ShellAction::SaveAndClose => {
					if engine.ctx().layers.graph().is_some() {
						self.save_graph(engine, window);
					} else {
						self.bake_settings(engine, window);
					}
				}
				shell::ShellAction::CreateParts => {
					if let Some(mesh) = engine.ctx_mut().layers.mesh_mut()
						&& let Some(model) = &mut mesh.model
						&& !model.picked.is_empty()
						&& !model.creating
					{
						model.creating = true;
						self.preparing
							.create_parts(&self.inspector, window, &mesh.id, model.picked.clone());
					}
				}
				shell::ShellAction::ListVariants => self.preparing.list_variants(&self.inspector, window),
				shell::ShellAction::RemoveImport => {
					if let Some((id, created)) = engine.ctx().layers.created() {
						self.preparing.remove_import(&self.inspector, window, id, created);
					}
				}
				shell::ShellAction::EditVariant(name, value) => {
					if let Some(variant) = engine.ctx_mut().layers.variant_mut() {
						let source = variant.set(&name, value);
						let id = variant.id.clone();
						self.save_variant(window, &id, &source);
					}
				}
				shell::ShellAction::OpenPalette(scope, from) => {
					self.open_palette(engine, window, scope);
					if let Some(palette) = engine.ctx_mut().layers.palette_mut() {
						palette.from = from;
					}
				}
				shell::ShellAction::Open(entry) => self.choose(engine, &entry, false),
				// A second click lands on rows that leave, whose entry the palette doesn't list anymore.
				shell::ShellAction::PickEntry(entry) if engine.ctx().layers.lists(&entry) => {
					if let Some(setting) = engine.ctx_mut().layers.setting_mut() {
						setting.pick(&entry);
						self.set_setting(engine);
					} else {
						self.pick_entry(engine, &entry);
					}
				}
				shell::ShellAction::DragEntry(entry)
					if engine.ctx().layers.lists(&entry) && !over_palette(engine, self.pointer) =>
				{
					// The scene takes the drag over, so the row lets go of the pointer.
					engine.cancel();
					self.place_entry(engine, &entry, true);
				}
				shell::ShellAction::PickEntry(_) | shell::ShellAction::DragEntry(_) => {}
				shell::ShellAction::OpenLevel { id, save } => {
					if save {
						self.save_levels(engine);
					}
					self.open_level(engine, &id);
				}
				shell::ShellAction::OpenDocs(page) => self.host.send(OverlayCommand::OpenUrl(crate::online_docs_url(page))),
				shell::ShellAction::CopyText(text) => self.host.send(OverlayCommand::SetClipboard(text)),
				shell::ShellAction::TurnPreview(from, to) => {
					turn = Some((turn.map_or(from, |(start, _)| start), to));
				}
				shell::ShellAction::ZoomPreview(delta) => zoom += delta,
				shell::ShellAction::PanPreview([x, y]) => pan = [pan[0] + x, pan[1] + y],
				shell::ShellAction::ReframePreview => {
					// Undoes the zoom and the pan that came before it in this drain too.
					(zoom, pan) = (0.0, [0.0; 2]);
					if let Some(preview) = preview.as_deref_mut() {
						preview.framing.reset();
						// The next step fits it between the drawers again, whose room it then leaves them.
						(preview.fitted, preview.dirty) = (false, true);
					}
				}
				shell::ShellAction::TogglePause => self.toggle_pause(engine),
				shell::ShellAction::StepFrame => self.step_frame(engine),
				shell::ShellAction::ToggleSnap => self.toggle_snap(engine),
				shell::ShellAction::ToggleSnapGrid => {
					engine.ctx_mut().snap.grid = engine.ctx().snap.grid.toggled();
				}
				shell::ShellAction::ToggleSpace => {
					engine.ctx_mut().local = !engine.ctx().local;
				}
				shell::ShellAction::SetSnapStep(tool, step) => engine.ctx_mut().snap.set_step(tool, step),
				shell::ShellAction::AddSwatch(swatch) => {
					let shell = engine.ctx_mut();
					if let Some(existing) = shell
						.swatches
						.iter_mut()
						.find(|other| other.name.eq_ignore_ascii_case(&swatch.name))
					{
						existing.color = swatch.color;
					} else {
						shell.swatches.push(swatch);
					}
					shell.swatch_revision += 1;
					self.save_palette(engine);
				}
				shell::ShellAction::RemoveSwatch(index) => {
					let shell = engine.ctx_mut();
					if index < shell.swatches.len() {
						shell.swatches.remove(index);
						shell.hovered_swatch = None;
						shell.swatch_revision += 1;
						self.save_palette(engine);
					}
				}
			}
		}
		// A save comes after the edits asked for with it, and waits for a field that still takes text to hand over its own.
		if let Some(save) = save {
			if matches!(engine.ctx().layers.top(), Some(Layer::Typing)) {
				engine.ctx_mut().queue(save);
			} else if matches!(save, shell::ShellAction::SaveGraph) {
				self.save_graph(engine, window);
			} else {
				self.save_levels(engine);
			}
		}
		if let Some(preview) = preview
			&& (turn.is_some() || zoom != 0.0 || pan != [0.0; 2])
		{
			if let Some((from, to)) = turn {
				preview.framing.turn(from, to);
			}
			preview.framing.zoom(zoom);
			preview.framing.pan(pan);
			preview.dirty = true;
		}
	}

	/// Writes the open material graph asynchronously via [`DefaultInspector::write_source_asset_async`].
	fn save_graph(&mut self, engine: &mut Engine<Shell>, window: Option<Handle>) {
		let Some(graph) = engine.ctx_mut().layers.graph_mut() else {
			return;
		};
		match graph.save_text() {
			Ok(text) => {
				let id = graph.id.clone();
				self.preparing.write_source(
					&self.inspector,
					&id,
					&text,
					format!("The editor couldn't save material graph '{id}'."),
					window,
					true,
				);
			}
			Err(error) => {
				log::warn!("The editor couldn't save material graph '{}'. {error}", graph.id);
				graph.fail(error);
				engine.ctx_mut().layers.keep_open();
			}
		}
	}

	/// Writes the new `source` of the variant `id`, open in `window`, which bakes it again.
	fn save_variant(&mut self, window: Option<Handle>, id: &str, source: &str) {
		let failed = format!("The editor couldn't save '{id}'.");
		self.preparing
			.write_source(&self.inspector, id, source, failed, window, false);
	}

	/// Writes the changes that wait in the window's texture or model, and bakes it with them.
	fn bake_settings(&mut self, engine: &mut Engine<Shell>, window: Option<Handle>) {
		let layers = &mut engine.ctx_mut().layers;
		if let Some(changes) = layers.changes_mut().and_then(views::changes::Changes::write)
			&& let Some((id, _)) = layers.changes()
		{
			self.preparing
				.write_settings(&self.inspector, window, id, layers.texture().is_some(), changes);
		}
	}

	/// Closes the resource window `engine` draws, or asks about the changes that would be lost with it.
	fn leave_window(&mut self, engine: &mut Engine<Shell>) {
		let layers = &mut engine.ctx_mut().layers;
		if layers.unsaved() {
			layers.ask_to_close();
		} else {
			// A window without layers closes; see `step_resources`.
			while layers.pop().is_some() {}
		}
	}

	/// Applies one property panel edit for `handle` and posts it to the game via the inspector.
	fn apply_entity_edit(&mut self, engine: &mut Engine<Shell>, handle: Handle, change: views::fields::Change) {
		let shell = engine.ctx_mut();
		let Some(entity) = shell.scene.iter_mut().find(|entity| entity.handle == handle) else {
			return;
		};
		let setting = |kind, from, to| {
			const PLAIN: &str =
				"The edited value failed to serialize. The most likely cause is a non-finite value. Check the edited field.";
			let [from, to] = [from, to].map(|value: Result<_, serde_json::Error>| value.expect(PLAIN));
			Action::Setting { kind, from, to }
		};
		let action = match change {
			views::fields::Change::Transform(transform) => {
				Action::Transform(interaction::history::Delta::between(&entity.transform, &transform))
			}
			views::fields::Change::Name(name) => {
				setting("name", serde_json::to_value(&entity.name), serde_json::to_value(name))
			}
			views::fields::Change::Camera(camera) => {
				setting("camera", serde_json::to_value(&entity.camera), serde_json::to_value(camera))
			}
			views::fields::Change::Light(light) => {
				let Some(from) = entity.light.as_ref() else {
					return;
				};
				setting(light.kind.property(), Ok(from.payload.clone()), Ok(light.payload))
			}
			views::fields::Change::Mesh(mesh) => {
				let Some(from) = entity.mesh() else {
					return;
				};
				let payload = |id: &str| Ok(serde_json::json!({ "resource": { "$resource": id } }));
				setting("mesh", payload(from), payload(&mesh))
			}
			views::fields::Change::Decal(material) => {
				let Some(from) = entity.decal.as_deref() else {
					return;
				};
				setting(
					"decal",
					Ok(serde_json::json!({ "$resource": from })),
					Ok(serde_json::json!({ "$resource": material })),
				)
			}
		};
		self.edit(engine, Operation { entity: handle, action });
	}

	/// Finalizes and selects a carried mesh/decal/light, or leaves a carried prefab to spawn at its position once loaded.
	fn place_carry(&mut self, engine: &mut Engine<Shell>) {
		let layers = &mut engine.ctx_mut().layers;
		if layers.carry_mut().is_none() {
			return;
		}
		let Some(Layer::Carry(carry)) = layers.pop() else {
			return;
		};
		let entity = match carry.load {
			interaction::carry::Load::Spawned {
				root,
				entity,
				mut source,
			} => {
				let transform = interaction::carry::placed(carry.position, carry.normal, carry.style);
				source["components"]["transform"] = saving::transform_payload(&transform);
				self.adopt_placed(root, entity, source, false);
				entity
			}
			interaction::carry::Load::Prefab(id) => {
				self.preparing.put_prefab(&id, carry.position);
				return;
			}
		};
		engine.ctx_mut().select_one(entity);
	}

	/// Advances the main screen's ASCII picture and sends its frame parameters to [`OverlayHost`].
	fn write_picture(&mut self, engine: &mut Engine<Shell>) {
		let now = Instant::now();
		let dt = (self.pictured.replace(now)).map_or(0.0, |last| now.duration_since(last).as_secs_f32());
		let moves = self.motion == MotionPreference::Full;
		let open = engine.ctx().layers.home();
		if !open && engine.ctx().picture.shown == 0.0 {
			self.pictured = None;
			self.host.send(OverlayCommand::SetAscii(None));
			return;
		}
		let em = self.ascii_em;
		let ready = self.ascii_ready;
		let shell = engine.ctx_mut();
		let grid = ascii::Grid::cover(shell.viewport, em, shell::home::HEIGHT);
		shell.picture.advance(&ascii::Moment { dt, open, ready, grid });
		let request = shell.camera().map(|camera| ascii::Request {
			camera,
			viewport: shell.viewport,
			grid,
			shown: shell.picture.shown,
			time: shell.picture.time,
			pointer: [(self.pointer.x + 1.0) * 0.5, (1.0 - self.pointer.y) * 0.5],
			moves,
		});
		self.host.send(OverlayCommand::SetAscii(request));
	}

	/// Stands the gizmo at the unlocked selection pivot while the editor is open on the scene, and hides it otherwise.
	fn place_gizmo(&mut self, engine: &Engine<Shell>) {
		let shell = engine.ctx();
		let state = &mut self.gizmo;
		state.target = shell
			.layers
			.editing()
			.then(|| shell.unlocked_selection_pivot())
			.flatten();
		state.camera = shell.camera();
		let tool = shell.active_tool();
		if state.target.is_none() || state.tool != tool {
			state.hovered = None;
		}
		state.tool = tool;
		// Keep the toolbar's Local/World space unless a keyboard grab has temporarily overridden it.
		if self.drag.as_ref().is_none_or(|dragging| dragging.grab.is_none()) {
			state.local = shell.local;
		}
	}

	/// Sends gizmo draw state to [`OverlayHost`] only when changed.
	fn flush_gizmo(&mut self) {
		let changed = self.gizmo_sent.as_ref().is_none_or(|sent| {
			sent.target != self.gizmo.target
				|| sent.tool != self.gizmo.tool
				|| sent.local != self.gizmo.local
				|| sent.camera != self.gizmo.camera
				|| sent.hovered != self.gizmo.hovered
				|| sent.active != self.gizmo.active
				|| sent.stretch != self.gizmo.stretch
		});
		if changed {
			self.gizmo_sent = Some(self.gizmo.clone());
			self.host.send(OverlayCommand::SetGizmo(self.gizmo.clone()));
		}
	}

	/// Lights the gizmo part or scene helper under `pointer`, and tracks whether `pointer` hovers a locked entity in
	/// the 3D viewport so the window shows [`Pointer::NotAllowed`].
	fn hover(&mut self, engine: &mut Engine<Shell>, pointer: UiPoint) {
		let clear_locked = |this: &mut Self, engine: &mut Engine<Shell>| {
			this.hover_picking = None;
			this.hover_pick_pixel = None;
			engine.ctx_mut().hovered_locked = false;
		};
		let over_ui = engine.hit(pointer).is_some();
		let on_scene = matches!(engine.ctx().layers.top(), Some(Layer::Scene));
		if self.drag.is_some() || !on_scene || over_ui {
			self.gizmo.hovered = None;
			self.hovered_helper = None;
			clear_locked(self, engine);
			return;
		}
		let target = engine.ctx().unlocked_selection_pivot();
		let state = &mut self.gizmo;
		state.hovered = target
			.and_then(|target| state.placement(&target))
			.and_then(|placement| placement.pick(placement.pixel([pointer.x, pointer.y])));
		if self.gizmo.hovered.is_some() {
			self.hovered_helper = None;
			clear_locked(self, engine);
			return;
		}
		match self.hit_helper_any(engine, pointer) {
			Some((handle, false)) => {
				self.hovered_helper = Some(handle);
				clear_locked(self, engine);
				return;
			}
			Some((_, true)) => {
				self.hovered_helper = None;
				self.hover_picking = None;
				self.hover_pick_pixel = None;
				engine.ctx_mut().hovered_locked = true;
				return;
			}
			None => {
				self.hovered_helper = None;
			}
		}
		let shell = engine.ctx();
		if shell.locked.is_empty() || self.look || self.marquee.is_some() {
			clear_locked(self, engine);
			return;
		}
		let Some(camera) = shell.camera() else {
			clear_locked(self, engine);
			return;
		};
		let pixel = pointer_pixel(shell, pointer);
		if self.hover_picking.is_none()
			&& self.hover_pick_pixel != Some(pixel)
			&& let Ok(pending) = self.inspector.request_screen_pick(camera, pixel)
		{
			self.hover_picking = Some((pending, pixel));
		}
	}

	/// Copies the selected entities into the editor's clipboard (Cmd+C).
	fn copy(&mut self, engine: &mut Engine<Shell>) {
		let clones = self.snapshot_selected(engine);
		if clones.is_empty() {
			return;
		}
		let count = clones.len();
		self.clipboard = clones;
		let noun = if count == 1 { "entity" } else { "entities" };
		engine
			.ctx_mut()
			.toasts
			.post(log::Level::Info, &format!("Copied {count} {noun}."));
	}

	/// Pastes the entities in the editor's clipboard into the scene and selects them (Cmd+V).
	fn paste(&mut self, engine: &mut Engine<Shell>) {
		if self.clipboard.is_empty() {
			engine.ctx_mut().toasts.post(log::Level::Info, "Nothing to paste.");
			return;
		}
		let clones = self.clipboard.clone();
		self.spawn_clones(engine, clones, true);
	}

	/// Duplicates the selected entities in place and selects the duplicates (Cmd+D).
	fn duplicate(&mut self, engine: &mut Engine<Shell>) {
		let clones = self.snapshot_selected(engine);
		if !clones.is_empty() {
			self.spawn_clones(engine, clones, true);
		}
	}

	/// Takes the selected entities, each with those below it, as a level writes them, to make copies of. Says why an
	/// entity can't be copied.
	fn snapshot_selected(&mut self, engine: &mut Engine<Shell>) -> Vec<ClonedEntity> {
		let selected: Vec<_> = engine.ctx().selected_entities().cloned().collect();
		let mut copies: Vec<(saving::Copied, bool)> = Vec::with_capacity(selected.len());
		for entity in &selected {
			let whole = self.saving.whole(entity.handle);
			let copied = if self.saving.holds(whole) {
				let read = self.saving.reader(&self.inspector);
				self.saving.copy(whole, read)
			} else {
				scene_entity_source(entity).map(|source| saving::Copied {
					entities: vec![whole],
					sources: vec![source],
				})
			};
			match copied {
				Ok(copied) => copies.push((copied, self.saving.keeps(whole) == Some(true))),
				Err(error) => toast_failure(engine, &format!("The editor couldn't copy '{}'. {error}", entity.label())),
			}
		}
		// One below another that's selected, or two parts of one prefab, would come twice.
		let covered = |index: usize| {
			let lead = copies[index].0.entities[0];
			copies.iter().enumerate().any(|(other, (copied, _))| {
				let holds = if other < index { 0 } else { 1 };
				copied.entities.iter().skip(holds).any(|held| other != index && *held == lead)
			})
		};
		let keep: Vec<bool> = (0..copies.len()).map(|index| !covered(index)).collect();
		(copies.into_iter().zip(keep))
			.filter(|(_, keep)| *keep)
			.map(|((copied, personal), _)| ClonedEntity {
				sources: copied.sources,
				personal,
			})
			.collect()
	}

	/// Queues asynchronous level spawns for each entity in `clones`, under IDs of their own. When `select` is true, the
	/// spawned clones replace the current selection once they arrive.
	fn spawn_clones(&mut self, engine: &mut Engine<Shell>, clones: Vec<ClonedEntity>, select: bool) {
		for (index, ClonedEntity { mut sources, personal }) in clones.into_iter().enumerate() {
			let read = self.saving.reader(&self.inspector);
			if let Err(error) = self.saving.name_copy(&mut sources, personal, read) {
				toast_failure(engine, &format!("The editor couldn't duplicate the selection. {error}"));
				break;
			}
			match self.inspector.request_level(interaction::carry::level_source(&sources)) {
				Ok(response) => self.preparing.spawn_clone(sources, personal, select, index == 0, response),
				Err(_) => {
					toast_failure(
						engine,
						"The editor couldn't duplicate the selection. The engine spawn queue is full.",
					);
					break;
				}
			}
		}
	}

	/// Begins dragging the unlocked selection by the gizmo part under `pointer`. Holding Alt duplicates the selection
	/// in place before moving so the original stays behind while the active selection drags away.
	fn grab(&mut self, engine: &mut Engine<Shell>, pointer: UiPoint) -> bool {
		let shell = engine.ctx();
		let Some(target) = shell.unlocked_selection_pivot() else {
			return false;
		};
		let targets: Vec<_> = shell
			.unlocked_selected_entities()
			.map(|entity| (entity.handle, entity.transform.clone()))
			.collect();
		let state = &mut self.gizmo;
		let Some(drag) = state
			.placement(&target)
			.and_then(|placement| placement.grab(&target, placement.pixel([pointer.x, pointer.y])))
		else {
			return false;
		};
		let duplicated = self.held.contains(interaction::bindings::Key::Alt);
		if duplicated {
			let clones = self.snapshot_selected(engine);
			if !clones.is_empty() {
				self.spawn_clones(engine, clones, false);
			}
		}
		self.gizmo.active = Some(drag.part);
		self.drag = Some(interaction::grab::Dragging {
			targets,
			drag,
			grab: None,
			duplicated,
		});
		true
	}

	/// Starts or ends panning the preview of a resource window by a drag that starts over its picture, and returns whether
	/// the drag pans it.
	fn pan_preview(&mut self, engine: &mut Engine<Shell>, phase: ActionPhase, pointer: UiPoint) -> bool {
		if phase == ActionPhase::Started {
			self.pan = self.active_window.filter(|_| over_picture(engine, pointer));
		}
		let pans = self.pan.is_some();
		if matches!(phase, ActionPhase::Ended | ActionPhase::Cancelled) {
			self.pan = None;
		}
		pans
	}

	/// Has the window whose camera a drag steers capture the cursor, so the drag has no end and passes over nothing, and
	/// frees it once the drag ends.
	fn capture_cursor(&mut self) {
		let steered = if self.look { Some(None) } else { self.pan.map(Some) };
		let captured = std::mem::replace(&mut self.captured, steered);
		if captured != steered {
			for (window, captures) in [(captured, false), (steered, true)] {
				if let Some(window) = window {
					self.host.send(OverlayCommand::CaptureCursor { window, captures });
				}
			}
		}
	}

	/// Gives `action` to the grab under way, and returns whether it took it: the entity follows the pointer, over the
	/// panels too, a left press keeps it there and a right one puts it back, and typing sets the amount.
	fn grab_takes(&mut self, engine: &mut Engine<Shell>, action: &ResolvedAction) -> bool {
		let Some(grab) = self.drag.as_mut().and_then(|dragging| dragging.grab.as_mut()) else {
			return false;
		};
		let actions = &self.host.actions;
		let handle = action.action;
		let pressed = action.phase == ActionPhase::Started;
		match action.value {
			Value::Vector2(_) if handle == actions.look && pressed => {
				self.cancel_grab(engine);
				return true;
			}
			// A button already down when the grab started neither moves nor ends anything.
			Value::Vector2(_) if handle == actions.drag && !pressed => {
				if matches!(action.phase, ActionPhase::Ended | ActionPhase::Cancelled) {
					engine.cancel();
					self.cancel_marquee(engine);
				}
				return true;
			}
			Value::Vector2(v) if handle == actions.pointer || handle == actions.drag => {
				self.pointer = UiPoint::new(v.x, v.y);
			}
			Value::Unicode(character) if handle == actions.character && grab.type_character(character) => {}
			Value::Bool(true) if handle == actions.backspace => grab.erase(),
			_ => return false,
		}
		let keeps = handle == actions.drag;
		self.drag_to(engine, self.pointer);
		if keeps {
			self.finish_drag(engine);
		}
		true
	}

	/// Starts moving, turning, or scaling the unlocked selection with the pointer (G, R, or S), whichever tool the
	/// toolbar picked. A grab already under way is dropped first, so R during a move turns the entity where it was.
	fn start_grab(&mut self, engine: &mut Engine<Shell>, tool: interaction::gizmo::Tool) {
		self.cancel_grab(engine);
		let shell = engine.ctx();
		let Some(target) = shell.unlocked_selection_pivot() else {
			return;
		};
		let targets: Vec<_> = shell
			.unlocked_selected_entities()
			.map(|entity| (entity.handle, entity.transform.clone()))
			.collect();
		let local = shell.local;
		let pointer = self.pointer;
		let state = &mut self.gizmo;
		state.tool = tool;
		state.local = local;
		let Some(placement) = state.placement(&target) else {
			return;
		};
		let center = placement.center();
		let Some(drag) = placement.drag(&target, center, tool.free_part()) else {
			return;
		};
		state.active = Some(drag.part);
		self.drag = Some(interaction::grab::Dragging {
			targets,
			drag,
			grab: Some(interaction::grab::Grab::new(placement.pixel([pointer.x, pointer.y]), center)),
			duplicated: false,
		});
		self.drag_to(engine, pointer);
	}

	/// Locks the grab under way to the axis or plane of `asked`, or takes the lock off; see
	/// [`interaction::grab::next_lock`]. A lock the view can't follow the pointer along changes nothing.
	fn lock_grab(&mut self, engine: &mut Engine<Shell>, asked: interaction::gizmo::Part) {
		let base_local = engine.ctx().local;
		let Some(interaction::grab::Dragging {
			drag, grab: Some(grab), ..
		}) = &mut self.drag
		else {
			return;
		};
		let state = &mut self.gizmo;
		let unlocked = state.local;
		let (asked, free) = (state.tool.locked_part(asked), state.tool.free_part());
		let (part, local) = interaction::grab::next_lock(state.tool, drag.part, state.local, asked, free, base_local);
		state.local = local;
		let locked = state.placement(drag.start()).and_then(|placement| {
			let center = placement.center();
			Some((center, placement.drag(drag.start(), center, part)?))
		});
		match locked {
			Some((center, locked)) => {
				grab.center = center;
				*drag = locked;
				state.active = Some(part);
			}
			None => state.local = unlocked,
		}
		self.drag_to(engine, self.pointer);
	}

	/// Runs `f` inside a single undo step unless a pointer gesture is already open.
	fn in_step(&mut self, f: impl FnOnce(&mut Self)) {
		let open_batch = !self.history.in_gesture();
		if open_batch {
			self.history.begin_gesture();
		}
		f(self);
		if open_batch {
			self.history.end_gesture();
		}
	}

	/// Ends the drag under way where it is. A grab becomes one step of the history; a gizmo drag recorded its own as it
	/// went.
	fn finish_drag(&mut self, engine: &Engine<Shell>) {
		let operations = self.grab_operations(engine);
		if !operations.is_empty() {
			self.in_step(|this| {
				for operation in operations {
					this.history.record(operation);
				}
			});
		}
		self.release_gizmo();
	}

	/// Puts what the grab under way changed back as it was, and records nothing.
	fn cancel_grab(&mut self, engine: &mut Engine<Shell>) {
		for operation in self.grab_operations(engine) {
			self.apply(engine, -operation);
		}
		self.release_gizmo();
	}

	/// What the grab under way did so far for every participating entity, or empty when nothing changed or none is.
	fn grab_operations(&self, engine: &Engine<Shell>) -> Vec<Operation> {
		let Some(dragging) = self.drag.as_ref().filter(|dragging| dragging.grab.is_some()) else {
			return Vec::new();
		};
		let scene = &engine.ctx().scene;
		dragging
			.targets
			.iter()
			.filter_map(|(handle, start)| {
				let entity = scene.iter().find(|entity| entity.handle == *handle)?;
				(entity.transform != *start).then(|| Operation {
					entity: *handle,
					action: Action::Transform(interaction::history::Delta::between(start, &entity.transform)),
				})
			})
			.collect()
	}

	/// Turns the gizmo's snapping on or off, and has a drag under way follow it at once.
	fn toggle_snap(&mut self, engine: &mut Engine<Shell>) {
		let snap = &mut engine.ctx_mut().snap;
		snap.enabled = !snap.enabled;
		self.drag_to(engine, self.pointer);
	}

	/// Applies the active gizmo drag at `pointer` (with snap/carry modifiers) and posts the updated transforms.
	fn drag_to(&mut self, engine: &mut Engine<Shell>, pointer: UiPoint) {
		let held = self.held;
		let situation = self.situation(engine, true);
		let holding = |binding| interaction::bindings::holding(binding, &situation, held);
		let snap_config = engine.ctx().snap;
		let snap = snap_config.resolve(
			held.contains(interaction::bindings::Key::Cmd),
			held.contains(interaction::bindings::Key::Shift),
		);
		let duplicated = self.drag.as_ref().is_some_and(|dragging| dragging.duplicated);
		let carry = !duplicated && holding(&interaction::bindings::CARRY);
		let prev_pivot = engine.ctx().unlocked_selection_pivot();
		let Some(interaction::grab::Dragging { targets, drag, grab, .. }) = &mut self.drag else {
			return;
		};
		if targets.is_empty() {
			return;
		}
		let pivot_now_ref = prev_pivot.as_ref().unwrap_or_else(|| drag.start());
		let state = &mut self.gizmo;
		// What moved behind the camera has no place on screen, but its start still tells where the pointer aims.
		let Some(placement) = state
			.placement(pivot_now_ref)
			.or_else(|| state.placement(drag.start()))
		else {
			return;
		};
		let mut pixel = placement.pixel([pointer.x, pointer.y]);
		// A grab knows the amount it changes the entity by once one is typed, and always while turning.
		let amount = grab.as_mut().and_then(|grab| {
			grab.follow(pixel, placement.center());
			pixel = grab.pixel();
			grab.amount()
				.or_else(|| drag.degrees(&placement, grab.swept, snap, snap_config))
		});
		let pivot_next = match amount {
			Some(amount) => drag.by(amount),
			None => drag.transform_with(&placement, pixel, snap, snap_config),
		};
		let Some(pivot_next) = pivot_next else {
			return;
		};
		let grab_label = grab.as_ref().map(|grab| {
			let amount = amount.unwrap_or_else(|| drag.distance(&pivot_next));
			(state.tool, grab.label(state.tool, drag.part, state.local, amount))
		});
		state.stretch = amount
			.and_then(|factor| drag.stretch_by(factor))
			.or_else(|| drag.stretch_with(pixel, snap, snap_config));
		let multi = targets.len() > 1;
		let pivot_start = drag.start().clone();
		let record = grab.is_none();
		let mut operations = Vec::with_capacity(targets.len());
		{
			let shell = engine.ctx_mut();
			shell.grab = grab_label;
			for (handle, start) in targets.iter() {
				let Some(entity) = shell.scene.iter().find(|entity| entity.handle == *handle) else {
					continue;
				};
				let next = interaction::grab::apply_pivot_transform(&pivot_start, &pivot_next, start, multi);
				if entity.transform != next {
					operations.push(Operation {
						entity: *handle,
						action: Action::Transform(interaction::history::Delta::between(&entity.transform, &next)),
					});
				}
			}
		}
		let moved = pivot_next.get_position() - pivot_now_ref.get_position();
		for operation in operations {
			// A grab is recorded once it's kept, so cancelling leaves the history as it was.
			if record {
				self.history.record(operation.clone());
			}
			self.apply(engine, operation);
		}
		if carry {
			self.carry_camera(engine, moved);
		}
	}

	/// Publishes the gizmo drag pointer to the shell only when changed so the hint bar stays asleep while idle.
	fn publish_drag(&mut self, engine: &mut Engine<Shell>) {
		let dragged = self.drag.is_some().then_some([self.pointer.x, self.pointer.y]);
		if engine.ctx().dragged != dragged {
			engine.ctx_mut().dragged = dragged;
		}
		if dragged.is_none() && engine.ctx().grab.is_some() {
			engine.ctx_mut().grab = None;
		}
	}

	/// Shifts the editor camera by `offset` during a carry-drag so the moved entity stays fixed on screen.
	fn carry_camera(&mut self, engine: &mut Engine<Shell>, offset: Vector) {
		if offset == Vector::new(0.0, 0.0, 0.0) {
			return;
		}
		self.move_camera(engine, |fly| fly.carry(offset));
	}

	/// Records a placed entity for undo and level saving, in the user's own file when it's `personal`.
	fn adopt_placed(&mut self, root: Handle, handle: Handle, source: serde_json::Value, personal: bool) {
		self.saving.place(root, handle, vec![source], personal);
		self.history.record(Operation {
			entity: handle,
			action: Action::Spawn,
		});
	}

	/// Applies `operation` and records it in history.
	fn edit(&mut self, engine: &mut Engine<Shell>, operation: Operation) {
		self.history.record(operation.clone());
		self.apply(engine, operation);
	}

	/// Undoes or redoes the last history step and toasts if empty.
	fn step_history(&mut self, engine: &mut Engine<Shell>, redo: bool) {
		self.release_gizmo();
		if redo {
			self.applying.extend(self.history.redo());
		} else {
			self.applying.extend(self.history.undo());
		}
		if self.applying.is_empty() {
			let message = if redo {
				"Nothing left to redo."
			} else {
				"Nothing left to undo."
			};
			engine.ctx_mut().toasts.post(log::Level::Info, message);
		}
		while !self.applying.is_empty() {
			let operation = self.applying.remove(0);
			let async_restore = matches!(operation.action, Action::Spawn);
			self.apply(engine, operation);
			// A restore spawns asynchronously on the engine tick; remaining operations resume when it completes.
			if async_restore {
				break;
			}
		}
	}

	/// Applies `operation` to the cached entity immediately and queues it non-blockingly on [`DefaultInspector`].
	fn apply(&mut self, engine: &mut Engine<Shell>, operation: Operation) {
		let handle = operation.entity;
		match operation.action {
			Action::Spawn => return self.restore(engine, handle),
			Action::Delete => {
				if let Some(root) = self.saving.delete(handle) {
					self.delete(handle);
					if root != handle {
						self.delete(root);
					}
				}
				return;
			}
			Action::Keep { personal } => {
				self.keep(engine, handle, personal);
				return;
			}
			Action::Transform(_) | Action::Setting { .. } => {}
		}
		let shell = engine.ctx_mut();
		let Some(entity) = shell.scene.iter_mut().find(|entity| entity.handle == handle) else {
			log::warn!(
				"The editor couldn't change an entity it no longer lists. The most likely cause is that the game removed it. Undo or redo the next step instead."
			);
			return;
		};
		match post(&self.inspector, entity, &operation.action) {
			Ok(()) => self.saving.record(operation),
			Err(error) => {
				log::warn!("The editor couldn't change the entity. {error} Check that the game registers inspector messages.")
			}
		}
	}

	/// Moves `entity` to the user's `personal` file, or back to the shared level. Returns whether it could.
	fn keep(&mut self, engine: &mut Engine<Shell>, entity: Handle, personal: bool) -> bool {
		let read = self.saving.reader(&self.inspector);
		let kept = self.saving.keep(entity, personal, read);
		if let Err(error) = &kept {
			toast_failure(engine, &format!("The entity couldn't change files. {error}"));
		}
		kept.is_ok()
	}

	/// Opens the level `id` in place of the scene's, whose unsaved changes it asks to save first: undo doesn't reach back
	/// into a level that left. The levels leave once `id` has spawned, so one that can't be opened changes nothing.
	pub(super) fn open_level(&mut self, engine: &mut Engine<Shell>, id: &str) {
		if self.saving.is_saving() {
			self.opening = Some(id.to_owned());
		} else if self.saving.has_changes() {
			let does = shell::ShellAction::OpenLevel {
				id: id.to_owned(),
				save: true,
			};
			let action = views::toasts::Action {
				label: "Save and open",
				does,
			};
			let message = format!("Save your changes before you open {id}. It takes the place of the levels in the scene.");
			engine.ctx_mut().toasts.offer(log::Level::Info, &message, action);
		} else {
			self.preparing.open_level(&self.inspector, id);
		}
	}

	/// Takes the scene's levels out of it, except the spawn at `root`, which takes their place.
	fn leave_levels(&mut self, root: Handle) {
		self.saving.sync_origins(&self.inspector.level_origins());
		for entity in self.saving.leave(root) {
			self.delete(entity);
		}
		// The steps to undo are about entities that are gone.
		self.history = Default::default();
		self.applying.clear();
	}

	/// Keeps the personal entities in the scene while the editor is open, and out of it otherwise, and tells the shell
	/// which entities they are; see [presence](/docs/reference/editor/personal-entities#presence).
	fn sync_personal(&mut self, engine: &mut Engine<Shell>) {
		let open = self.host.is_open();
		self.hide_personal(!open);
		while open && let Some(showing) = self.saving.show(self.next_token) {
			self.next_token += 1;
			let showing = match showing {
				Ok(showing) => showing,
				Err(error) => {
					toast_failure(engine, &format!("Your personal entities couldn't be shown. {error}"));
					continue;
				}
			};
			if showing.sources.is_empty() {
				continue;
			}
			let source = serde_json::json!({ "entities": showing.sources }).to_string();
			match self.inspector.request_level(source) {
				Ok(response) => self.preparing.show_personal(showing, response),
				// The queue empties as the application ticks, so the next step asks again.
				Err(_) => {
					self.saving.postpone(showing.token);
					break;
				}
			}
		}
		if !open {
			return;
		}
		let shell = engine.ctx();
		// Show the Visibility toggle if any selected entity can move between files; it reads ON only when all keepable
		// selected entities are personal, so clicking makes a mixed selection personal first.
		let mut any_keepable = false;
		let mut all_personal = true;
		for &handle in &shell.selected {
			if let Some(personal) = self.saving.keeps(handle) {
				any_keepable = true;
				all_personal &= personal;
			}
		}
		let kept = any_keepable.then_some(all_personal);
		if kept != shell.kept {
			engine.ctx_mut().kept = kept;
		}
		if !self.saving.personal().eq(engine.ctx().personal.iter().copied()) {
			let shell = engine.ctx_mut();
			shell.personal = self.saving.personal().collect();
			shell.scene_revision += 1;
		}
	}

	/// Takes the personal entities out of the scene: those of every level when `all`, otherwise of those that left it.
	fn hide_personal(&mut self, all: bool) {
		for entity in self.saving.hide(all) {
			self.delete(entity);
		}
	}

	/// Deletes `handle` non-blockingly via [`DefaultInspector::queue_message`].
	fn delete(&mut self, handle: Handle) {
		self.release_gizmo();
		if let Err(error) = self.inspector.queue_message(DELETE_MESSAGE_TYPE, handle, "null") {
			log::warn!("The editor couldn't delete the entity. {error} Check that the game registers inspector messages.");
		}
	}

	/// Spawns the deleted entity `handle` again asynchronously via [`DefaultInspector::request_level`].
	fn restore(&mut self, engine: &mut Engine<Shell>, handle: Handle) {
		let read = self.saving.reader(&self.inspector);
		let source = self
			.saving
			.source(handle, read)
			.map(|entities| interaction::carry::level_source(&entities));
		let source = match source {
			Ok(source) => source,
			Err(error) => return toast_failure(engine, &format!("The editor couldn't bring the entity back. {error}")),
		};
		match self.inspector.request_level(source) {
			Ok(response) => self.preparing.restore_entity(handle, response),
			Err(_) => toast_failure(
				engine,
				"The editor couldn't bring the entity back. The engine spawn queue is full.",
			),
		}
	}

	/// Ends a gizmo drag.
	fn release_gizmo(&mut self) {
		self.drag = None;
		let state = &mut self.gizmo;
		state.active = None;
		state.stretch = None;
	}

	/// Loads a full entity snapshot and level origins from [`DefaultInspector`].
	fn refresh_scene(&mut self, engine: &mut Engine<Shell>) {
		self.entities = self.inspector.entities(None, None);
		let debug_cam = self
			.viewport
			.debug_camera_active
			.then_some(self.viewport.active_camera)
			.flatten();
		if let Some(camera) = debug_cam {
			self.entities.retain(|entity| entity.handle() != camera);
		}
		self.saving.sync_origins(&self.inspector.level_origins());
		self.scene_loaded = true;
		self.apply_entities_to_shell(engine);
	}

	/// Pushes `self.entities` into `engine`'s shell and recomputes filtered rows.
	fn apply_entities_to_shell(&mut self, engine: &mut Engine<Shell>) {
		self.scene_dirty = false;
		let scene = scene::collect(&self.entities);
		if scene != engine.ctx().scene {
			let shell = engine.ctx_mut();
			shell.scene_revision += u64::from(scene::relisted(&shell.scene, &scene));
			shell.locked.retain(|handle| scene.iter().any(|entity| entity.handle == *handle));
			shell.scene = scene;
		}
		self.find_shown(engine, true);
	}

	/// Recomputes filtered scene rows when updated or search/selection changed.
	fn find_shown(&mut self, engine: &mut Engine<Shell>, updated: bool) {
		let shell = engine.ctx();
		// Pin only a single selected entity over the list so multi-selected rows stay in place for Shift/Cmd selection.
		let pin = (shell.selected.len() == 1).then(|| shell.selected[0]);
		if !updated && shell.search == self.searched && pin == self.raised {
			return;
		}
		self.searched.clone_from(&shell.search);
		self.raised = pin;
		let mut shown = scene::shown(&self.entities, &shell.scene, &shell.search);
		let row = pin.and_then(|pin| shown.iter().position(|handle| *handle == pin));
		let pinned = row.map(|row| shown.remove(row));
		if shown != shell.shown || pinned != shell.pinned {
			let shell = engine.ctx_mut();
			shell.shown = shown;
			shell.pinned = pinned;
			shell.scene_revision += 1;
		}
	}

	/// Removes a carried mesh or light from the scene via [`DefaultInspector::queue_message`].
	fn remove_carried(&self, carry: interaction::carry::Carry) {
		if let interaction::carry::Load::Spawned { root, .. } = carry.load {
			post_inspector(
				&self.inspector,
				DELETE_MESSAGE_TYPE,
				root,
				"null",
				"The editor couldn't remove the carried mesh.",
			);
		}
	}
}

/// Builds a `.level`-format JSON entity snapshot from a live [`scene::SceneEntity`] when no saved level source owns it.
/// Fails for a mesh that code generated, which only the code knows how to make again.
fn scene_entity_source(entity: &scene::SceneEntity) -> Result<serde_json::Value, String> {
	let mut components = serde_json::Map::new();
	if !entity.name.is_empty() {
		components.insert("name".to_owned(), serde_json::Value::String(entity.name.clone()));
	}
	components.insert("transform".to_owned(), saving::transform_payload(&entity.transform));
	if let Some(camera) = &entity.camera
		&& let Ok(mut settings) = serde_json::to_value(camera)
	{
		if let Some(map) = settings.as_object_mut() {
			map.retain(|_, value| !value.is_null());
		}
		components.insert("camera".to_owned(), saving::shortened(settings));
	}
	if let Some(light) = &entity.light {
		components.insert(light.kind.property().to_owned(), light.payload.clone());
	}
	if let Some(decal) = &entity.decal {
		components.insert("decal".to_owned(), serde_json::json!({ "$resource": decal }));
	}
	if let Some(mesh) = entity.property("mesh") {
		let mesh_id = mesh["resource"].as_str().ok_or(
			"The most likely cause is that game code generates its mesh, so no level can spawn another. Write the mesh into a level file, and copy that.",
		)?;
		components.insert(
			"mesh".to_owned(),
			serde_json::json!({ "resource": { "$resource": mesh_id } }),
		);
	}
	if entity.types.contains(&std::any::type_name::<crate::gameplay::Waypoint>()) {
		components.insert("waypoint".to_owned(), serde_json::json!({}));
	}
	Ok(serde_json::json!({ "components": components }))
}

/// The UI engine of `window` among `resources`, or of the main overlay `ui` for `None`. Unlike
/// [`EditorRuntime::engine_for_window`], it leaves the runtime's state free to use with it.
fn engine_of<'a>(
	ui: &'a mut WindowUi,
	resources: &'a mut [ResourceWindow],
	window: Option<Handle>,
) -> Option<&'a mut Engine<Shell>> {
	match window {
		None => Some(&mut ui.engine),
		Some(window) => resources
			.iter_mut()
			.find(|resource| resource.window == window)
			.map(|resource| &mut resource.ui.engine),
	}
}

/// Posts a warning toast flattened onto one line.
pub(super) fn toast_failure(engine: &mut Engine<Shell>, message: &str) {
	let message: Vec<_> = message.split_whitespace().collect();
	engine.ctx_mut().toasts.post(log::Level::Warn, &message.join(" "));
}

/// Pixel extent of the gym preview picture for `shell`'s viewport and scale.
fn gym_extent(shell: &Shell) -> [u32; 2] {
	let [.., width, height] = gym::picture([shell.viewport.x(), shell.viewport.y()]).map(|side| side * shell.scale);
	[width as u32, height as u32]
}

/// Queues a non-blocking inspector message for `entity`, warning with `context` if delivery fails.
fn post_inspector(inspector: &DefaultInspector, message_type: &str, entity: Handle, payload: &str, context: &str) {
	if let Err(error) = inspector.queue_message(message_type, entity, payload) {
		log::warn!("{context} {error} Check that the game registers inspector messages.");
	}
}

/// Applies `action`, a change to a component of `entity`, to the editor's copy, and queues it via [`DefaultInspector`].
fn post(inspector: &DefaultInspector, entity: &mut scene::SceneEntity, action: &Action) -> Result<(), String> {
	const PLAIN: &str = "The entity failed to serialize. The most likely cause is a non-finite value. Check the edited field.";
	let refused =
		|kind: &str| format!("The most likely cause is that the entity has no `{kind}` that takes the change anymore.");
	let (message_type, payload) = match action {
		Action::Transform(delta) => {
			entity.transform = delta.applied_to(&entity.transform);
			(
				TRANSFORMATION_UPDATE_MESSAGE_TYPE,
				serde_json::to_string(&entity.transform).expect(PLAIN),
			)
		}
		Action::Setting { kind: "name", to, .. } => {
			let name = to.as_str().filter(|name| !name.is_empty()).ok_or_else(|| refused("name"))?;
			entity.name = name.to_owned();
			(NAME_UPDATE_MESSAGE_TYPE, serde_json::to_string(name).expect(PLAIN))
		}
		Action::Setting {
			kind: "camera",
			from,
			to,
		} => {
			let mut payload = serde_json::to_value(&entity.camera).expect(PLAIN);
			interaction::history::change(&mut payload, from, to);
			let camera = serde_json::from_value::<Camera>(payload).map_err(|_| refused("camera"))?;
			let payload = serde_json::to_string(&camera).expect(PLAIN);
			entity.camera = Some(camera);
			(CAMERA_UPDATE_MESSAGE_TYPE, payload)
		}
		Action::Setting {
			kind: "decal",
			to,
			..
		} => {
			let material = to
				.get("$resource")
				.and_then(serde_json::Value::as_str)
				.filter(|material| !material.is_empty())
				.ok_or_else(|| refused("decal"))?;
			entity.decal = Some(material.to_owned());
			(
				DECAL_UPDATE_MESSAGE_TYPE,
				serde_json::to_string(&crate::rendering::Decal::new(material)).expect(PLAIN),
			)
		}
		Action::Setting { kind: "mesh", to, .. } => {
			let mesh = entity.properties.iter_mut().find(|(name, _)| *name == "mesh");
			let id = to.pointer("/resource/$resource").and_then(serde_json::Value::as_str);
			let (Some((_, mesh)), Some(id)) = (mesh, id) else {
				return Err(refused("mesh"));
			};
			*mesh = serde_json::json!({ "resource": id });
			(MESH_UPDATE_MESSAGE_TYPE, mesh.to_string())
		}
		Action::Setting { kind, from, to } => {
			let light = entity.light.as_mut().filter(|light| light.kind.property() == *kind);
			let light = light.ok_or_else(|| refused(kind))?;
			let mut payload = light.payload.clone();
			interaction::history::change(&mut payload, from, to);
			*light = light.with_payload(payload).ok_or_else(|| refused(kind))?;
			(light.kind.update_message(), light.payload.to_string())
		}
		Action::Spawn | Action::Delete | Action::Keep { .. } => return Ok(()),
	};
	inspector.queue_message(message_type, entity.handle, &payload)
}

/// Screen-space click/hover radius around a scene helper's projected anchor, in logical pixels.
const HELPER_HIT_RADIUS_PX: f32 = 18.0;

/// Converts normalized window coordinates (`[-1, 1]`, Y up) to logical viewport coordinates (`[0..width, 0..height]`, Y down).
fn pointer_layout_position(shell: &Shell, pointer: UiPoint) -> [f32; 2] {
	[
		(pointer.x + 1.0) * 0.5 * shell.viewport.x(),
		(1.0 - pointer.y) * 0.5 * shell.viewport.y(),
	]
}

/// Converts normalized window coordinates (`[-1, 1]`, Y up) to physical render pixel coordinates for GPU picking.
fn pointer_pixel(shell: &Shell, pointer: UiPoint) -> [u32; 2] {
	let pixel = |normalized: f32, extent: f32| ((normalized + 1.0) * 0.5 * extent).clamp(0.0, (extent - 1.0).max(0.0)) as u32;
	let [width, height] = [shell.viewport.x() * shell.scale, shell.viewport.y() * shell.scale];
	[pixel(pointer.x, width), pixel(-pointer.y, height)]
}

/// Whether the palette's panel is under `pointer`, in the last frame.
fn over_palette(engine: &Engine<Shell>, pointer: UiPoint) -> bool {
	let viewport = engine.ctx().viewport;
	let [x, y] = [(pointer.x + 1.0) * 0.5 * viewport.x(), (1.0 - pointer.y) * 0.5 * viewport.y()];
	engine.find(["palette", "frame"]).is_some_and(|panel| {
		let panel = panel.display;
		(panel.x()..panel.right()).contains(&x) && (panel.y()..panel.bottom()).contains(&y)
	})
}

/// Whether `pointer` is over the picture of a mesh's or a material's preview, with nothing in front of it.
fn over_picture(engine: &Engine<Shell>, pointer: UiPoint) -> bool {
	let hit = engine.hit(pointer);
	hit.is_some()
		&& ["mesh", "variant"]
			.into_iter()
			.any(|view| engine.locate([view, "base", "preview", "surface"]) == hit)
}

/// The entry the open palette highlights.
fn highlighted(engine: &Engine<Shell>) -> Option<views::palette::Entry> {
	engine
		.ctx()
		.layers
		.palette()
		.and_then(|palette| palette.highlighted().cloned())
}

/// Immediate local palette entries shown at 0 ms while async asset/folder queries complete.
/// `selected` says whether an entity of the scene is, and is `None` in a window without the scene.
fn immediate_palette_entries(
	inspector: &DefaultInspector,
	scope: &views::palette::Scope,
	include_main_screen: bool,
	helpers_visible: bool,
	helpers: crate::inspector::HelperSettings,
	snap: interaction::gizmo::SnapConfig,
	selected: Option<bool>,
) -> Vec<views::palette::Entry> {
	use views::palette::{Entry, HelperToggle, Kind, Scope};
	let mut entries = Vec::new();
	match scope {
		Scope::Nodes => {
			entries.extend(
				resource_management::formats::bemx::kinds::KINDS
					.iter()
					.map(|kind| Entry::new(kind.name, Kind::Node)),
			);
		}
		Scope::All | Scope::Place => {
			if *scope == Scope::All {
				entries.extend(selected.into_iter().flat_map(Entry::focus));
			}
			entries.extend(
				interaction::carry::LIGHTS
					.iter()
					.map(|light| Entry::new(light.name, Kind::Light(light))),
			);
			entries.push(Entry::new("Browse gym", Kind::BrowseGym));
			if *scope == Scope::All {
				entries.push(Entry::toggle_pause(inspector.time().paused));
				entries.push(Entry::new("Step simulation 1 frame", Kind::StepFrame));
				entries.push(Entry::toggle_snap(snap.enabled));
				entries.push(Entry::toggle_snap_grid(snap.grid));
				entries.push(Entry::new("Save view as waypoint", Kind::SaveWaypoint { personal: false }));
				entries.push(Entry::new(
					"Save view as personal waypoint",
					Kind::SaveWaypoint { personal: true },
				));
				entries.push(Entry::new("Save view as camera", Kind::SaveCamera));
				entries.push(Entry::new("Import asset from disk", Kind::ImportAsset));
				entries.push(Entry::new("Rename an asset", Kind::Rename));
				entries.push(Entry::new("New level", Kind::NewLevel));
				entries.push(Entry::new("Open level", Kind::OpenLevel));
				entries.push(Entry::new("New material", Kind::NewMaterial));
				entries.push(Entry::new("New variant", Kind::NewVariant));
				entries.extend(
					HelperToggle::ALL
						.into_iter()
						.map(|toggle| Entry::helper(toggle, toggle.is_on(helpers_visible, helpers))),
				);
				entries.extend(inspector.configuration_parameters().into_iter().map(Entry::setting));
				if include_main_screen {
					entries.push(Entry::new("Main screen", Kind::MainScreen));
				}
			}
		}
		_ => {}
	}
	entries
}

/// Starts non-blocking inspector queries for an asset-backed palette scope.
fn start_palette_load(
	inspector: &DefaultInspector,
	window: Option<Handle>,
	scope: views::palette::Scope,
	graph: Option<String>,
	include_main_screen: bool,
) -> preparing::PaletteLoad {
	use views::palette::Scope;
	let mut load = preparing::PaletteLoad {
		window,
		scope: scope.clone(),
		graph: graph.clone(),
		include_main_screen,
		assets: None,
		assets_done: None,
		headers: None,
		headers_done: None,
		graphs: None,
		graphs_done: None,
		sources: None,
		sources_done: None,
		folders: None,
		folders_done: None,
	};
	match scope {
		Scope::Nodes => {
			if graph.is_some() {
				load.assets = Some(inspector.assets_async(&["Material"]));
				load.headers = Some(inspector.material_headers_async());
			}
		}
		Scope::Explore | Scope::Rename => {
			load.assets = Some(inspector.assets_async(&["Mesh", "Image", "Flipbook", "Material", "Variant"]));
			load.graphs = Some(inspector.source_assets_async("bemx"));
			load.headers = Some(inspector.material_headers_async());
		}
		Scope::Materials | Scope::Parent => {
			load.assets = Some(inspector.assets_async(&["Material"]));
			load.headers = Some(inspector.material_headers_async());
		}
		Scope::EntityMesh => {
			load.assets = Some(inspector.assets_async(&["Mesh"]));
		}
		Scope::Textures(_) => {
			load.assets = Some(inspector.assets_async(&["Image", "Flipbook"]));
		}
		Scope::DecalMaterial => {
			load.assets = Some(inspector.assets_async(&["Variant"]));
			load.headers = Some(inspector.material_headers_async());
		}
		Scope::Levels | Scope::Gyms => {
			load.sources = Some(inspector.source_assets_async("level"));
		}
		Scope::Folders(_) => {
			load.folders = Some(inspector.source_folders_async());
		}
		Scope::NewName(id) => {
			let extension = resource_management::ResourceId::new(&id).get_asset_type();
			load.sources = Some(inspector.source_assets_async(extension));
		}
		Scope::Name { what, .. } => {
			let mut lists = what.extensions().iter().map(|extension| inspector.source_assets_async(extension));
			load.sources = lists.next();
			load.graphs = lists.next();
		}
		Scope::All => {
			load.assets = Some(inspector.assets_async(&["Mesh", "Prefab", "Image", "Flipbook", "Material", "Variant"]));
			load.graphs = Some(inspector.source_assets_async("bemx"));
			load.headers = Some(inspector.material_headers_async());
		}
		Scope::Place => {
			load.assets = Some(inspector.assets_async(&["Mesh", "Prefab", "Variant"]));
			load.headers = Some(inspector.material_headers_async());
		}
		Scope::Configure | Scope::Waypoints | Scope::Entities | Scope::Mesh { .. } | Scope::Import(_) => {}
	}
	load
}

/// The entries of `kind` for the IDs in `done`, or none, with a warning that names `what` they are, when listing them
/// failed.
fn listed(done: &Option<Result<Vec<String>, String>>, what: &str, kind: views::palette::Kind) -> Vec<views::palette::Entry> {
	match done {
		Some(Ok(ids)) => ids.iter().map(|id| views::palette::Entry::new(id, kind)).collect(),
		Some(Err(error)) => {
			log::warn!("The palette couldn't list the game's {what}. {error}");
			Vec::new()
		}
		None => Vec::new(),
	}
}

/// Builds the full palette entry list once a [`preparing::PaletteLoad`] completes.
/// See [`immediate_palette_entries`] for `selected`.
fn build_loaded_palette(
	inspector: &DefaultInspector,
	load: &preparing::PaletteLoad,
	helpers_visible: bool,
	helpers: crate::inspector::HelperSettings,
	snap: interaction::gizmo::SnapConfig,
	selected: Option<bool>,
) -> Vec<views::palette::Entry> {
	use views::palette::{Entry, HelperToggle, Kind, Scope};
	let assets = match &load.assets_done {
		Some(Ok(assets)) => assets.as_slice(),
		Some(Err(error)) => {
			log::warn!("The palette couldn't list the game's assets. {error}");
			&[]
		}
		None => &[],
	};
	let headers = match &load.headers_done {
		Some(Ok(headers)) => headers.as_slice(),
		Some(Err(error)) => {
			log::warn!("The palette couldn't read the game's material headers. {error}");
			&[]
		}
		None => &[],
	};
	let settings = || inspector.configuration_parameters().into_iter().map(Entry::setting);
	let mut entries = Vec::new();
	match &load.scope {
		Scope::Nodes => {
			if let Some(graph) = &load.graph {
				entries.extend(
					create::root_materials(assets, headers)
						.filter(|(_, of)| *of == graph.as_str())
						.map(|(material, _)| Entry {
							detail: "New variant".to_owned(),
							..Entry::asset(material, Kind::Material)
						}),
				);
			}
			entries.extend(
				resource_management::formats::bemx::kinds::KINDS
					.iter()
					.map(|kind| Entry::new(kind.name, Kind::Node)),
			);
			return entries;
		}
		Scope::Configure => return settings().collect(),
		Scope::Explore | Scope::Rename => {
			append_explorable(assets, headers, &load.graphs_done, &mut entries);
			entries.extend(of_class(assets, "Mesh").map(|asset| Entry::asset(asset, Kind::MeshPreview)));
			return entries;
		}
		Scope::Materials | Scope::Parent => {
			return create::root_materials(assets, headers)
				.map(|(material, _)| Entry::asset(material, Kind::Material))
				.collect();
		}
		Scope::Textures(_) => return textures(assets).collect(),
		Scope::EntityMesh => {
			return of_class(assets, "Mesh")
				.map(|asset| Entry::asset(asset, Kind::MeshPreview))
				.collect();
		}
		Scope::DecalMaterial => {
			return create::decal_materials(assets, headers)
				.map(|asset| Entry::asset(asset, Kind::Decal))
				.collect();
		}
		Scope::Levels => return listed(&load.sources_done, "levels", Kind::Level),
		Scope::Gyms => {
			return listed(&load.sources_done, "levels", Kind::Gym);
		}
		Scope::Folders(_) => {
			return listed(&load.folders_done, "folders", Kind::Folder);
		}
		Scope::NewName(_) => return listed(&load.sources_done, "assets", Kind::NewName),
		Scope::Name { what, .. } => {
			let mut taken = listed(&load.sources_done, "assets", what.kind());
			taken.extend(listed(&load.graphs_done, "graphs", what.kind()));
			return taken;
		}
		Scope::Waypoints | Scope::Entities | Scope::Mesh { .. } | Scope::Import(_) => return entries,
		Scope::All | Scope::Place => {}
	}
	if load.scope == Scope::All {
		entries.extend(selected.into_iter().flat_map(Entry::focus));
	}
	// Among everything, a mesh opens as every other resource does, and can still be placed; see `State::placed`.
	let mesh = if load.scope == Scope::All {
		Kind::MeshPreview
	} else {
		Kind::Mesh
	};
	entries.extend(of_class(assets, "Mesh").map(|asset| Entry::asset(asset, mesh)));
	entries.extend(of_class(assets, "Prefab").map(|asset| Entry::asset(asset, Kind::Prefab)));
	entries.extend(create::decal_materials(assets, headers).map(|asset| {
		let mut entry = Entry::asset(asset, Kind::Decal);
		if load.scope == Scope::All {
			entry.detail = "Place decal".to_owned();
		}
		entry
	}));
	entries.extend(
		interaction::carry::LIGHTS
			.iter()
			.map(|light| Entry::new(light.name, Kind::Light(light))),
	);
	entries.push(Entry::new("Browse gym", Kind::BrowseGym));
	if load.scope == Scope::All {
		entries.push(Entry::toggle_pause(inspector.time().paused));
		entries.push(Entry::new("Step simulation 1 frame", Kind::StepFrame));
		entries.push(Entry::toggle_snap(snap.enabled));
		entries.push(Entry::toggle_snap_grid(snap.grid));
		entries.push(Entry::new("Save view as waypoint", Kind::SaveWaypoint { personal: false }));
		entries.push(Entry::new(
			"Save view as personal waypoint",
			Kind::SaveWaypoint { personal: true },
		));
		entries.push(Entry::new("Save view as camera", Kind::SaveCamera));
		entries.push(Entry::new("Import asset from disk", Kind::ImportAsset));
		entries.push(Entry::new("Rename an asset", Kind::Rename));
		entries.push(Entry::new("New level", Kind::NewLevel));
		entries.push(Entry::new("Open level", Kind::OpenLevel));
		entries.push(Entry::new("New material", Kind::NewMaterial));
		entries.push(Entry::new("New variant", Kind::NewVariant));
		entries.extend(
			HelperToggle::ALL
				.into_iter()
				.map(|toggle| Entry::helper(toggle, toggle.is_on(helpers_visible, helpers))),
		);
		append_explorable(assets, headers, &load.graphs_done, &mut entries);
		entries.extend(settings());
		if load.include_main_screen {
			entries.push(Entry::new("Main screen", Kind::MainScreen));
		}
	}
	entries
}

/// The `assets` that are, or can bake to, a resource of `class`.
fn of_class<'a>(assets: &'a [Asset], class: &str) -> impl Iterator<Item = &'a Asset> {
	assets.iter().filter(move |asset| asset.classes.iter().any(|of| of == class))
}

/// Appends `.bemx` graphs, material variants, and textures from preloaded async results.
fn append_explorable(
	assets: &[Asset],
	headers: &[crate::inspector::MaterialHeader],
	graphs: &Option<Result<Vec<String>, String>>,
	entries: &mut Vec<views::palette::Entry>,
) {
	use views::palette::{Entry, Kind};
	match graphs {
		Some(Ok(items)) => entries.extend(items.iter().cloned().map(|id| Entry::new(id, Kind::Graph))),
		Some(Err(error)) => {
			log::warn!("The palette couldn't list the game's material graphs. {error}");
			return;
		}
		None => return,
	}
	entries.extend(create::variants(assets, headers).map(|asset| Entry::asset(asset, Kind::Variant)));
	entries.extend(textures(assets));
}

/// The PNG, JPEG, and EXR images in `assets`, excluding embedded model textures.
fn textures(assets: &[Asset]) -> impl Iterator<Item = views::palette::Entry> {
	assets
		.iter()
		.filter(|asset| {
			!asset.id.contains('#') && [".png", ".jpg", ".jpeg", ".exr"].iter().any(|extension| asset.id.ends_with(extension))
		})
		.map(|asset| views::palette::Entry::asset(asset, views::palette::Kind::Texture))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::configuration::Configuration;
	use crate::core::Creator as _;
	use crate::core::messaging::message::DeleteMessage;
	use crate::core::messaging::message_bus::MessageBus;
	use crate::core::metrics::Metrics;
	use crate::gameplay::{Name, NameUpdate};
	use crate::simulation::space::TransformationUpdate;

	#[test]
	fn editor_runtime_runs_headlessly_over_inspector_and_overlay_client_without_blocking() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-decoupled-test");
		let inspector = DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		);
		inspector.register_message(NAME_UPDATE_MESSAGE_TYPE, world.channel::<NameUpdate>());
		inspector.register_message(
			TRANSFORMATION_UPDATE_MESSAGE_TYPE,
			world.channel::<TransformationUpdate>(),
		);
		inspector.register_message(DELETE_MESSAGE_TYPE, world.channel::<DeleteMessage>());

		// Spawn an entity BEFORE the editor exists to prove mid-run discovery works through DefaultInspector alone.
		let crate_handle = world
			.create(Name::new("crate"))
			.with(Transform::from_position(Point::new(1.0, 2.0, 3.0)))
			.handle();

		let inspector = EntityHandle::from(inspector);
		let (client, events_tx, actions_tx, commands_rx) = OverlayClient::mock(inspector.event_signal());
		let toggle_action = client.actions.toggle;
		let mut runtime = EditorRuntime::new(
			Size::new(1280, 720),
			inspector.clone(),
			client,
			crate::core::execution::waker::LoopWaker::default(),
			persistence::test_path(),
		);

		// Simulate F5 toggle from input layer.
		actions_tx
			.send(ResolvedAction {
				action: toggle_action,
				handle: None,
				value: Value::Bool(true),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("send toggle");
		runtime.step();

		// Editor opens, enables input capture, discovers the pre-existing entity, and publishes UI render snapshots.
		assert!(runtime.state.host.is_open());
		assert!(
			runtime
				.ui
				.engine
				.ctx()
				.scene
				.iter()
				.any(|e| e.handle == crate_handle && e.name == "crate")
		);
		let commands: Vec<_> = commands_rx.try_iter().collect();
		assert!(commands.iter().any(|cmd| matches!(cmd, OverlayCommand::SetOpen(true))));
		assert!(commands.iter().any(|cmd| matches!(cmd, OverlayCommand::PresentUi { window: None, .. })));

		// The window draws only the newest render, so nothing replaces this one until the window adopts it.
		let presents = |commands: &std::sync::mpsc::Receiver<OverlayCommand>| {
			commands
				.try_iter()
				.filter(|command| matches!(command, OverlayCommand::PresentUi { window: None, .. }))
				.count()
		};
		for _ in 0..3 {
			runtime.ui.engine.ctx_mut().toasts.post(log::Level::Error, "changes what the editor shows");
			runtime.step();
		}
		assert_eq!(presents(&commands_rx), 0);
		events_tx.send(HostEvent::UiAdopted { window: None }).expect("send adopted");
		runtime.step();
		assert_eq!(presents(&commands_rx), 1);

		// Rename the entity via editor operation -> queued non-blockingly through DefaultInspector::queue_message.
		runtime.state.apply_entity_edit(
			&mut runtime.ui.engine,
			crate_handle,
			views::fields::Change::Name("renamed_crate".to_owned()),
		);
		// Engine has not ticked yet, so the queued message waits safely without blocking the editor.
		assert_eq!(inspector.entities(None, Some("crate")).len(), 1);
		// When the engine ticks and delivers queued messages, the name updates cleanly.
		inspector.deliver_queued_messages();
		assert_eq!(inspector.entities(None, Some("renamed_crate")).len(), 1);

		// Closing event cleanly stops the runtime.
		events_tx.send(HostEvent::Close).expect("send close");
		runtime.step();
		assert!(runtime.closed);
	}

	#[test]
	fn held_fly_thrust_persists_across_editor_steps_and_clears_on_release() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-fly-speed-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));

		let camera = world
			.create(Name::new("main camera"))
			.with(Transform::identity())
			.with(Camera::new())
			.handle();
		inspector.viewport_service().publish(crate::inspector::ViewportSnapshot {
			window: Some(Handle::new()),
			game_camera: Some(camera),
			active_camera: Some(camera),
			debug_camera_active: false,
			extent: Some([1280, 720]),
			view: None,
		});

		let (client, _events_tx, actions_tx, _commands_rx) = OverlayClient::mock(inspector.event_signal());
		let toggle = client.actions.toggle;
		let fly = client.actions.fly;
		let look = client.actions.look;
		let mut runtime = EditorRuntime::new(
			Size::new(1280, 720),
			inspector.clone(),
			client,
			crate::core::execution::waker::LoopWaker::default(),
			persistence::test_path(),
		);
		// Skip the initial home screen so we land directly on Layer::Scene.
		runtime.state.greeted = true;
		actions_tx
			.send(ResolvedAction {
				action: toggle,
				handle: None,
				value: Value::Bool(true),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("open editor");
		runtime.step();

		// Pressing a fly key without holding right-click on the viewport must not move the camera.
		actions_tx
			.send(ResolvedAction {
				action: fly,
				handle: None,
				value: Value::Vector3(crate::input::Axis3 { x: 0.0, y: 0.0, z: 1.0 }),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("fly without rmb");
		runtime.step();
		assert_eq!(runtime.state.thrust, [0.0, 0.0, 0.0]);

		// Hold right-click on the open viewport, then press forward; subsequent editor steps must keep applying thrust.
		actions_tx
			.send(ResolvedAction {
				action: look,
				handle: None,
				value: Value::Vector2(crate::input::Axis2 { x: 0.5, y: 0.0 }),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("hold rmb on viewport");
		actions_tx
			.send(ResolvedAction {
				action: fly,
				handle: None,
				value: Value::Vector3(crate::input::Axis3 { x: 0.0, y: 0.0, z: 1.0 }),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("start fly");
		runtime.step();
		assert_eq!(runtime.state.thrust, [0.0, 0.0, 1.0]);

		let mut latest = Transform::identity();
		for _ in 0..8 {
			std::thread::sleep(Duration::from_millis(16));
			runtime.step();
			if let Some(DebugCameraCommand::Set { transform, .. }) = inspector.viewport_service().take_debug_camera() {
				latest = transform;
			}
		}
		// ~128 ms of continuous forward acceleration at 100 m/s^2 moves roughly 0.5-1.0 m, never ~0.01 m.
		assert!(
			latest.get_position().z() > 0.3,
			"expected held fly key to accelerate continuously across editor steps, got z={}",
			latest.get_position().z()
		);

		// Releasing the fly key clears held thrust cleanly.
		actions_tx
			.send(ResolvedAction {
				action: fly,
				handle: None,
				value: Value::Vector3(crate::input::Axis3 { x: 0.0, y: 0.0, z: 0.0 }),
				phase: ActionPhase::Ended,
				window: None,
				press: None,
			})
			.expect("end fly");
		runtime.step();
		assert_eq!(runtime.state.thrust, [0.0; 3]);
	}

	/// The `Stage` struct is an open editor with one selected crate, five meters in front of the camera, for tests to play
	/// input to.
	struct Stage {
		runtime: EditorRuntime,
		inspector: EntityHandle<DefaultInspector>,
		world: crate::core::messaging::message_bus::MessageScope,
		entity: Handle,
		actions: interaction::input::Actions,
		actions_tx: std::sync::mpsc::Sender<ResolvedAction>,
		events_tx: std::sync::mpsc::Sender<HostEvent>,
		commands_rx: std::sync::mpsc::Receiver<OverlayCommand>,
	}

	impl Stage {
		fn start() -> Point {
			Point::new(0.0, 0.0, 5.0)
		}

		fn new(scope: &'static str) -> Self {
			use crate::rendering::View;

			let bus = MessageBus::default();
			bus.observe().expect("observe bus");
			let world = bus.new_scope(scope);
			let inspector = DefaultInspector::new(
				crate::core::standalone::channel(),
				Configuration::new(),
				world.clone(),
				Arc::new(Metrics::new()),
			);
			inspector.register_message(
				TRANSFORMATION_UPDATE_MESSAGE_TYPE,
				world.channel::<TransformationUpdate>(),
			);
			let inspector = EntityHandle::from(inspector);
			let camera = world
				.create(Name::new("main camera"))
				.with(Transform::identity())
				.with(Camera::new())
				.handle();
			let entity = world
				.create(Name::new("crate"))
				.with(Transform::from_position(Self::start()))
				.handle();
			inspector.viewport_service().publish(crate::inspector::ViewportSnapshot {
				window: Some(Handle::new()),
				game_camera: Some(camera),
				active_camera: Some(camera),
				debug_camera_active: false,
				extent: Some([1280, 720]),
				view: Some(View::new_perspective(
					math::Degrees::new(60.0),
					1280.0 / 720.0,
					0.1,
					100.0,
					Point::origin(),
					math::UnitVector::z_axis(),
				)),
			});
			let (client, events_tx, actions_tx, commands_rx) = OverlayClient::mock(inspector.event_signal());
			let actions = client.actions.clone();
			let mut runtime = EditorRuntime::new(
				Size::new(1280, 720),
				inspector.clone(),
				client,
				crate::core::execution::waker::LoopWaker::default(),
				persistence::test_path(),
			);
			// Skip the initial home screen so we land directly on Layer::Scene.
			runtime.state.greeted = true;
			let mut stage = Self {
				actions,
				runtime,
				inspector,
				world,
				entity,
				actions_tx,
				events_tx,
				commands_rx,
			};
			stage.play(stage.actions.toggle, Value::Bool(true), ActionPhase::Started);
			stage.runtime.ui.engine.ctx_mut().select_one(entity);
			stage.runtime.step();
			stage
		}

		fn play(&mut self, action: crate::input::ActionHandle, value: Value, phase: ActionPhase) {
			self.actions_tx
				.send(ResolvedAction {
					action,
					handle: None,
					value,
					phase,
					window: None,
					press: None,
				})
				.expect("send action");
			self.runtime.step();
		}

		/// Presses or releases `key`.
		fn key(&mut self, key: interaction::bindings::Key, down: bool) {
			let (action, _) = *(self.actions.keys.iter())
				.find(|(_, listened)| *listened == key)
				.expect("the key has an action");
			let phase = if down { ActionPhase::Started } else { ActionPhase::Ended };
			self.play(action, Value::Bool(down), phase);
		}

		/// Presses `keys` together, then releases them.
		fn tap(&mut self, keys: &[interaction::bindings::Key]) {
			keys.iter().for_each(|&key| self.key(key, true));
			keys.iter().rev().for_each(|&key| self.key(key, false));
		}

		/// Moves the pointer with no button held.
		fn point(&mut self, x: f32, y: f32) {
			let at = Value::Vector2(crate::input::Axis2 { x, y });
			self.play(self.actions.pointer, at, ActionPhase::Updated);
		}

		/// Runs a step after the last frame got on screen, as the next one waits for.
		fn show(&mut self) {
			self.events_tx
				.send(HostEvent::UiAdopted { window: None })
				.expect("the editor listens");
			self.runtime.step();
		}

		/// See [`interact`].
		fn interact(&mut self, interactions: &[&str]) {
			interact(&mut self.runtime, &self.events_tx, interactions);
		}

		fn type_text(&mut self, text: &str) {
			for character in text.chars() {
				self.play(self.actions.character, Value::Unicode(character), ActionPhase::Started);
			}
		}

		/// What the shell says the grab under way does.
		fn label(&self) -> &str {
			self.runtime.ui.engine.ctx().grab.as_ref().map_or("", |(_, label)| label)
		}

		/// Where the editor shows the crate.
		fn transform(&self) -> &Transform {
			&(self.runtime.ui.engine.ctx().scene.iter())
				.find(|scene| scene.handle == self.entity)
				.expect("the entity is listed")
				.transform
		}

		/// How far the editor shows the crate from where it started.
		fn moved(&self) -> Vector {
			self.transform().get_position() - Self::start()
		}
	}

	/// Asserts that the crate stands where it started, with its X axis pointing along `x`.
	fn assert_turned(stage: &Stage, x: [f32; 3]) {
		assert_moved(stage, [0.0; 3]);
		let axis = stage.transform().get_orientation().axes::<math::WorldSpace>()[0].into_maths();
		let off = (0..3).map(|lane| (axis[lane] - x[lane]).abs()).fold(0.0, f32::max);
		assert!(off < 1e-3, "X points along {axis:?} instead of {x:?}");
	}

	fn assert_moved(stage: &Stage, [x, y, z]: [f32; 3]) {
		let moved = stage.moved();
		let off = moved - Vector::new(x, y, z);
		assert!(off.dot(off).sqrt() < 1e-3, "moved {moved:?} instead of {:?}", [x, y, z]);
	}

	/// A Move drag with Alt held moves the camera as far as the entity, and the editor keeps showing the entity there.
	#[test]
	fn a_move_drag_with_alt_held_brings_the_camera_and_keeps_the_entity_where_it_was_dropped() {
		let mut stage = Stage::new("editor-carry-camera-test");
		let drag = stage.actions.drag;
		let at = |x: f32| Value::Vector2(crate::input::Axis2 { x, y: 0.0 });
		stage.play(drag, at(0.0), ActionPhase::Started);
		assert!(stage.runtime.state.drag.is_some(), "the press didn't grab the gizmo");
		stage.key(interaction::bindings::Key::Alt, true);
		for step in 1..=5 {
			stage.play(drag, at(step as f32 * 0.05), ActionPhase::Updated);
		}

		let moved = stage.moved();
		assert!(moved.x().abs() > 0.1, "the drag moved nothing: {moved:?}");
		let Some(DebugCameraCommand::Set { transform, .. }) = stage.inspector.viewport_service().take_debug_camera() else {
			panic!("the camera stayed behind");
		};
		let carried = transform.get_position() - Point::origin();
		assert!((carried.x() - moved.x()).abs() < 1e-3, "the entity moved {moved:?}, the camera {carried:?}");

		// The game reports the move while the pointer still holds the entity, and something else changes after the release.
		stage.inspector.deliver_queued_messages();
		stage.runtime.step();
		stage.play(drag, at(0.25), ActionPhase::Ended);
		stage.world.create(Name::new("bystander"));
		stage.runtime.step();
		let kept = stage.moved();
		assert!((kept.x() - moved.x()).abs() < 1e-3, "the entity moved {moved:?}, but the editor shows it at {kept:?}");
	}

	#[test]
	fn g_moves_the_selection_with_the_pointer_until_a_click_keeps_it() {
		use interaction::bindings::Key;
		let mut stage = Stage::new("editor-grab-test");
		stage.runtime.ui.engine.ctx_mut().tool = interaction::gizmo::Tool::Rotate;
		// The grab starts away from the crate, which moves by as much as the pointer instead of jumping to it.
		stage.point(0.5, 0.5);
		stage.tap(&[Key::G]);
		assert_moved(&stage, [0.0; 3]);
		stage.point(0.6, 0.6);
		let moved = stage.moved();
		assert!(moved.x().abs() > 0.1 && moved.y() > 0.1 && moved.z().abs() < 1e-3, "{moved:?}");

		// The press that keeps it does nothing else, and the pointer lets go of it.
		let at = Value::Vector2(crate::input::Axis2 { x: 0.6, y: 0.6 });
		stage.play(stage.actions.drag, at, ActionPhase::Started);
		stage.play(stage.actions.drag, at, ActionPhase::Ended);
		stage.point(0.0, 0.0);
		assert_moved(&stage, moved.to_array());
		let shell = stage.runtime.ui.engine.ctx();
		assert_eq!(shell.selected, vec![stage.entity], "the click picked something else");
		assert_eq!(shell.active_tool(), interaction::gizmo::Tool::Rotate, "the toolbar's tool changed");

		stage.tap(&[Key::Cmd, Key::Z]);
		assert_moved(&stage, [0.0; 3]);
	}

	#[test]
	fn a_grab_locks_to_an_axis_or_a_plane() {
		use interaction::bindings::Key;
		let mut stage = Stage::new("editor-grab-lock-test");
		stage.point(0.0, 0.0);
		stage.tap(&[Key::G]);
		stage.point(0.2, 0.2);
		let free = stage.moved();
		stage.tap(&[Key::X]);
		assert_moved(&stage, [free.x(), 0.0, 0.0]);
		stage.tap(&[Key::Y]);
		assert_moved(&stage, [0.0, free.y(), 0.0]);
		stage.tap(&[Key::Shift, Key::Z]);
		assert_moved(&stage, free.to_array());
		// A lock works through the modifier that snaps: the crate moves whole meters along X.
		stage.point(0.4, 0.2);
		stage.key(Key::Cmd, true);
		stage.tap(&[Key::X]);
		let snapped = stage.moved();
		assert!(snapped.x().abs() >= 1.0 && (snapped.x() - snapped.x().round()).abs() < 1e-3, "{snapped:?}");
		assert_eq!([snapped.y(), snapped.z()], [0.0; 2]);
		stage.key(Key::Cmd, false);

		// Snapping also toggles on its own, and stays as the toolbar shows it.
		stage.tap(&[Key::Shift, Key::Tab]);
		assert_moved(&stage, snapped.to_array());
		assert!(stage.runtime.ui.engine.ctx().snap.enabled);
	}

	#[test]
	fn a_typed_distance_moves_exactly_and_escape_puts_the_selection_back() {
		use interaction::bindings::Key;
		let mut stage = Stage::new("editor-grab-type-test");
		stage.point(0.0, 0.0);
		stage.tap(&[Key::G]);
		stage.tap(&[Key::Y]);
		stage.type_text("2.5");
		stage.point(0.3, 0.3);
		assert_moved(&stage, [0.0, 2.5, 0.0]);
		assert_eq!(stage.label(), "Move 2.5 m along Y");
		stage.type_text("-");
		stage.play(stage.actions.backspace, Value::Bool(true), ActionPhase::Started);
		stage.play(stage.actions.backspace, Value::Bool(true), ActionPhase::Started);
		assert_moved(&stage, [0.0, -2.0, 0.0]);
		stage.tap(&[Key::Enter]);
		assert_moved(&stage, [0.0, -2.0, 0.0]);

		// The next grab is dropped, so undo takes back the one before it.
		stage.tap(&[Key::G]);
		stage.point(-0.3, 0.1);
		stage.tap(&[Key::Escape]);
		assert_moved(&stage, [0.0, -2.0, 0.0]);
		assert!(stage.runtime.state.host.is_open(), "Escape closed the editor too");
		stage.tap(&[Key::G]);
		stage.point(0.3, 0.1);
		stage.play(
			stage.actions.look,
			Value::Vector2(crate::input::Axis2 { x: 0.3, y: 0.1 }),
			ActionPhase::Started,
		);
		assert_moved(&stage, [0.0, -2.0, 0.0]);
		stage.tap(&[Key::Cmd, Key::Z]);
		assert_moved(&stage, [0.0; 3]);
	}

	#[test]
	fn a_drag_that_turns_the_camera_captures_the_cursor_until_its_release() {
		let mut stage = Stage::new("editor-look-test");
		let vector = |x, y| Value::Vector2(crate::input::Axis2 { x, y });
		let captures = |stage: &Stage| {
			let commands = stage.commands_rx.try_iter();
			let captures = commands.filter_map(|command| match command {
				OverlayCommand::CaptureCursor { window: None, captures } => Some(captures),
				_ => None,
			});
			captures.collect::<Vec<_>>()
		};
		stage.play(stage.actions.motion, vector(200.0, 0.0), ActionPhase::Updated);
		assert!(captures(&stage).is_empty(), "moving the pointer alone captures nothing");

		stage.play(stage.actions.look, vector(0.0, 0.5), ActionPhase::Started);
		assert_eq!(captures(&stage), [true]);
		stage.play(stage.actions.motion, vector(200.0, 0.0), ActionPhase::Updated);
		assert!(captures(&stage).is_empty(), "the capture lasts as long as the drag");

		stage.play(stage.actions.look, vector(0.0, 0.5), ActionPhase::Ended);
		assert_eq!(captures(&stage), [false]);
	}

	#[test]
	fn r_turns_the_selection_with_the_pointer_around_it() {
		use interaction::bindings::Key;
		let mut stage = Stage::new("editor-turn-test");
		// The crate shows at the middle, and the pointer goes a quarter counterclockwise around it, from the right to above.
		// The view is 16 by 9, so the two are equally far from it.
		let above = 0.3 * 16.0 / 9.0;
		stage.point(0.3, 0.0);
		stage.tap(&[Key::R]);
		assert_turned(&stage, [1.0, 0.0, 0.0]);
		stage.point(0.0, above);
		assert_turned(&stage, [0.0, 1.0, 0.0]);
		assert_eq!(stage.label(), "Rotate 90.0°");
		// Around Z, which points away from the camera, the entity still turns the way the pointer went.
		stage.tap(&[Key::Z]);
		assert_turned(&stage, [0.0, 1.0, 0.0]);
		// Y takes the same sweep, and leaves Y alone.
		stage.tap(&[Key::Y]);
		assert_eq!(stage.transform().get_orientation().axes::<math::WorldSpace>()[1].into_maths().y, 1.0);
		assert!(stage.label().ends_with("around Y"), "{}", stage.label());

		stage.tap(&[Key::Z]);
		stage.tap(&[Key::Enter]);
		stage.tap(&[Key::Cmd, Key::Z]);
		assert_turned(&stage, [1.0, 0.0, 0.0]);
	}

	#[test]
	fn a_typed_angle_turns_exactly_and_g_and_r_change_what_a_grab_does() {
		use interaction::bindings::Key;
		let mut stage = Stage::new("editor-turn-type-test");
		stage.point(0.3, 0.0);
		stage.tap(&[Key::R]);
		stage.tap(&[Key::Z]);
		stage.type_text("90");
		assert_turned(&stage, [0.0, 1.0, 0.0]);
		assert_eq!(stage.label(), "Rotate 90° around Z");

		// G drops the turn and moves instead, and R drops the move.
		stage.tap(&[Key::G]);
		stage.point(0.4, 0.0);
		assert!(stage.moved().x().abs() > 0.1, "{:?}", stage.moved());
		assert_eq!(stage.transform().get_orientation(), math::Orientation::identity());
		stage.tap(&[Key::R]);
		assert_turned(&stage, [1.0, 0.0, 0.0]);

		// Snapped, a turn goes in whole steps.
		stage.key(Key::Cmd, true);
		stage.point(0.4, 0.1);
		assert_eq!(stage.label(), "Rotate 10.0°");
		stage.key(Key::Cmd, false);
		stage.tap(&[Key::Escape]);
		assert_turned(&stage, [1.0, 0.0, 0.0]);
	}

	#[test]
	fn editor_enables_helpers_when_open_and_picks_hovered_helpers_in_screen_space() {
		use crate::rendering::{LightColor, PhotometricIntensity, PointLight};

		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-helper-pick-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));

		let camera = world
			.create(Name::new("main camera"))
			.with(Transform::from_position(Point::new(0.0, 0.0, 0.0)))
			.with(Camera::new())
			.handle();
		let light = world
			.create(Name::new("key light"))
			.with(Transform::from_position(Point::new(0.0, 0.0, 5.0)))
			.with(
				PointLight::new(
					LightColor::Kelvin(4000.0),
					PhotometricIntensity::LuminousIntensity {
						candela: 100.0,
						reference_distance_m: 1.0,
					},
				)
				.unwrap(),
			)
			.handle();
		let view = crate::rendering::View::new_perspective(
			math::Degrees::new(60.0),
			16.0 / 9.0,
			0.1,
			100.0,
			Point::origin(),
			math::UnitVector::z_axis(),
		);
		inspector.viewport_service().publish(crate::inspector::ViewportSnapshot {
			window: Some(Handle::new()),
			game_camera: Some(camera),
			active_camera: Some(camera),
			debug_camera_active: false,
			extent: Some([1280, 720]),
			view: Some(view),
		});

		let (client, _events_tx, actions_tx, _commands_rx) = OverlayClient::mock(inspector.event_signal());
		let toggle = client.actions.toggle;
		let pointer_action = client.actions.pointer;
		let drag_action = client.actions.drag;
		let mut runtime = EditorRuntime::new(
			Size::new(1280, 720),
			inspector.clone(),
			client,
			crate::core::execution::waker::LoopWaker::default(),
			persistence::test_path(),
		);
		runtime.state.greeted = true;

		// Closed editor leaves helpers inactive.
		runtime.step();
		assert!(!inspector.helpers().active);

		// Opening the editor activates helpers by default.
		actions_tx
			.send(ResolvedAction {
				action: toggle,
				handle: None,
				value: Value::Bool(true),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("open");
		runtime.step();
		assert!(inspector.helpers().active);
		assert!(inspector.helpers().categories.show_point_lights());

		// Moving pointer to screen center (0, 0) where `light` sits at (0, 0, 5) highlights it.
		actions_tx
			.send(ResolvedAction {
				action: pointer_action,
				handle: None,
				value: Value::Vector2(crate::input::Axis2 { x: 0.0, y: 0.0 }),
				phase: ActionPhase::Updated,
				window: None,
				press: None,
			})
			.expect("hover");
		runtime.step();
		assert_eq!(inspector.helpers().hovered, Some(light));

		// Clicking at screen center immediately selects `light` without queuing a GPU pick.
		for phase in [ActionPhase::Started, ActionPhase::Ended] {
			actions_tx
				.send(ResolvedAction {
					action: drag_action,
					handle: None,
					value: Value::Vector2(crate::input::Axis2 { x: 0.0, y: 0.0 }),
					phase,
					window: None,
					press: None,
				})
				.expect("click");
		}
		runtime.step();
		assert_eq!(runtime.ui.engine.ctx().selected, vec![light]);
		assert_eq!(inspector.helpers().selected, Some(light));
		assert!(runtime.state.picking.is_none());

		// Toggling lights off hides light helpers from screen-space picking too.
		runtime.state.toggle_helper(views::palette::HelperToggle::Lights);
		runtime.step();
		assert!(!inspector.helpers().categories.show_point_lights());
		assert!(runtime.state.hit_helper(&runtime.ui.engine, UiPoint::new(0.0, 0.0)).is_none());

		// Closing the editor deactivates editor helpers.
		actions_tx
			.send(ResolvedAction {
				action: toggle,
				handle: None,
				value: Value::Bool(true),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("close");
		runtime.step();
		assert!(!inspector.helpers().active);
	}

	#[test]
	fn editor_pauses_world_time_on_open_toggles_playback_steps_and_restores_on_close() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-time-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world,
			Arc::new(Metrics::new()),
		));

		let (client, _events_tx, actions_tx, _commands_rx) = OverlayClient::mock(inspector.event_signal());
		let toggle = client.actions.toggle;
		let mut runtime = EditorRuntime::new(
			Size::new(1280, 720),
			inspector.clone(),
			client,
			crate::core::execution::waker::LoopWaker::default(),
			persistence::test_path(),
		);
		runtime.state.greeted = true;

		// Before opening, world time is running.
		runtime.step();
		assert!(!inspector.time().paused);
		assert!(!runtime.ui.engine.ctx().paused);

		// Opening the editor pauses world time automatically.
		actions_tx
			.send(ResolvedAction {
				action: toggle,
				handle: None,
				value: Value::Bool(true),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("open");
		runtime.step();
		assert!(inspector.time().paused);
		assert!(runtime.ui.engine.ctx().paused);

		// Clicking the Play/Pause button resumes world time while staying in the editor.
		runtime.ui.engine.ctx_mut().queue(shell::ShellAction::TogglePause);
		runtime.step();
		assert!(!inspector.time().paused);
		assert!(!runtime.ui.engine.ctx().paused);

		// Clicking Step pauses world time and queues one simulation step on the injected TimeSource.
		let source = inspector.time_source();
		runtime.ui.engine.ctx_mut().queue(shell::ShellAction::StepFrame);
		runtime.step();
		assert!(inspector.time().paused);
		assert!(runtime.ui.engine.ctx().paused);
		assert_eq!(source.take_step(), Some(None));
		assert_eq!(source.take_step(), None);

		// Closing the editor restores the pre-open running state.
		actions_tx
			.send(ResolvedAction {
				action: toggle,
				handle: None,
				value: Value::Bool(true),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("close");
		runtime.step();
		assert!(!inspector.time().paused);
		assert!(!runtime.ui.engine.ctx().paused);
	}

	/// Asks for each of `interactions` in the main window, as the inspector posts them, and lets the editor play them.
	pub(super) fn interact(runtime: &mut EditorRuntime, events: &Sender<HostEvent>, interactions: &[&str]) {
		let window = *(runtime.state.main_window).get_or_insert_with(Handle::new);
		for json in interactions {
			let interaction = facet_json::from_str(json).unwrap_or_else(|error| panic!("{json}: {error}"));
			events
				.send(HostEvent::Interaction { window, interaction })
				.expect("the editor listens");
		}
		let started = Instant::now();
		loop {
			// The last frame reached the screen, so the next one is drawn.
			events
				.send(HostEvent::UiAdopted { window: None })
				.expect("the editor listens");
			runtime.step();
			let ui = &runtime.ui;
			if !ui.interactions.waiting() && ui.engine.next_tick().is_none_or(|tick| tick > Instant::now()) {
				return;
			}
			assert!(
				started.elapsed() < std::time::Duration::from_secs(20),
				"the interactions never finished"
			);
			std::thread::sleep(std::time::Duration::from_millis(2));
		}
	}

	/// Starts an editor over `inspector` that keeps its state at `path`, skipping the main screen, and returns it with
	/// what opens and closes it, which returns what the editor asked its host for until then.
	pub(super) fn editor_at(
		inspector: &EntityHandle<DefaultInspector>,
		path: &std::path::Path,
	) -> (EditorRuntime, Sender<HostEvent>, impl Fn(&mut EditorRuntime) -> Vec<OverlayCommand> + use<>) {
		let (client, events, actions, commands) = OverlayClient::mock(inspector.event_signal());
		let toggle = client.actions.toggle;
		let mut runtime = EditorRuntime::new(
			Size::new(1280, 720),
			inspector.clone(),
			client,
			crate::core::execution::waker::LoopWaker::default(),
			path.to_owned(),
		);
		runtime.state.greeted = true;
		let press = move |runtime: &mut EditorRuntime| {
			actions
				.send(ResolvedAction {
					action: toggle,
					handle: None,
					value: Value::Bool(true),
					phase: ActionPhase::Started,
					window: None,
					press: None,
				})
				.expect("toggle");
			runtime.step();
			commands.try_iter().collect()
		};
		(runtime, events, press)
	}

	#[test]
	fn the_editor_opens_where_its_camera_was_left_in_this_run_and_the_next() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-view-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));
		world.create(Name::new("main camera")).with(Transform::identity()).with(Camera::new());
		let shown = || match inspector.viewport_service().take_debug_camera() {
			Some(DebugCameraCommand::Set { transform, .. }) => Some(transform.get_position()),
			_ => None,
		};
		let path = persistence::test_path();

		let (mut runtime, events, toggle) = editor_at(&inspector, &path);
		toggle(&mut runtime);
		assert_eq!(shown(), None, "with nothing saved, it opens on the game's camera");
		let left = Point::new(4.0, 5.0, 6.0);
		let there = Transform::from_position(left);
		runtime.state.move_camera(&mut runtime.ui.engine, |fly| {
			*fly = interaction::fly::Fly::from_transform(&there);
			fly.transform()
		});
		toggle(&mut runtime);
		assert_eq!(shown(), None, "closing goes back to the game's camera");
		toggle(&mut runtime);
		assert_eq!(shown(), Some(left));

		// The application closes with the editor open and its camera somewhere else.
		let left = Point::new(-1.0, 2.0, 0.5);
		let there = Transform::from_position(left);
		runtime.state.move_camera(&mut runtime.ui.engine, |fly| {
			*fly = interaction::fly::Fly::from_transform(&there);
			fly.transform()
		});
		events.send(HostEvent::Close).expect("close");
		runtime.run();
		shown();

		let (mut runtime, _events, toggle) = editor_at(&inspector, &path);
		toggle(&mut runtime);
		assert_eq!(shown(), Some(left));
		let _ = std::fs::remove_dir_all(path.parent().unwrap());
	}

	#[test]
	fn personal_entities_are_in_the_scene_only_while_the_editor_is_open() {
		use crate::core::execution::alley::Alley;
		use crate::gameplay::Spawner;
		use crate::gameplay::level::LevelOrigin;

		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-personal-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));
		inspector.register_message(TRANSFORMATION_UPDATE_MESSAGE_TYPE, world.channel::<TransformationUpdate>());
		inspector.register_message(DELETE_MESSAGE_TYPE, world.channel::<DeleteMessage>());
		inspector.set_spawner(Arc::new(Spawner::with_engine_kinds()));
		world.create(LevelOrigin {
			id: "levels/arena.level".to_owned(),
			entities: 0,
			transform: Transform::identity(),
		});

		let path = persistence::test_path();
		let file = path.with_file_name("personal").join("levels/arena.level");
		let level = r#"{ entities: [
			{ components: { name: "Desk", waypoint: {}, transform: { position: [1, 0, 0] } } },
			{ components: { name: "Lamp", transform: { position: [2, 0, 0] } } },
		] }"#;
		utils::file::write_atomically(&file, level.as_bytes()).unwrap();

		let (mut runtime, _events, toggle) = editor_at(&inspector, &path);
		let mut alley = Alley::with_parallelism(1);
		// The application's side of a tick, then the editor's.
		let mut tick = |runtime: &mut EditorRuntime| {
			inspector.deliver_queued_messages();
			inspector.spawn_requested_levels(&mut alley);
			runtime.step();
			runtime.step();
		};
		let find = |name: &str| {
			inspector
				.entities(None, None)
				.iter()
				.find(|entity| entity.name() == name)
				.map(|entity| entity.handle())
		};
		let place = |name: &str| {
			let entities = inspector.entities(None, None);
			let entity = entities.iter().find(|entity| entity.name() == name)?;
			entity.property("transform")?.pointer("/position/0")?.as_f64()
		};

		tick(&mut runtime);
		assert_eq!(find("Desk"), None, "a closed editor adds nothing to the game");
		let before = inspector.entities(None, None).len();
		toggle(&mut runtime);
		tick(&mut runtime);
		let desk = find("Desk").expect("the editor shows it");
		let waypoints = runtime.state.waypoints(&runtime.ui.engine);
		assert_eq!(waypoints.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), ["Desk"]);
		assert!(runtime.ui.engine.ctx().personal.contains(&desk));

		// One moves, and the other becomes everyone's.
		let offset = Transform::from_position(Point::new(4.0, 0.0, 0.0));
		let action = Action::Transform(interaction::history::Delta::between(&Transform::identity(), &offset));
		runtime.state.edit(&mut runtime.ui.engine, Operation { entity: desk, action });
		let lamp = find("Lamp").expect("the editor shows it");
		runtime.ui.engine.ctx_mut().queue(shell::ShellAction::KeepEntities(vec![lamp], false));
		tick(&mut runtime);
		assert_eq!(place("Desk"), Some(5.0));

		toggle(&mut runtime);
		tick(&mut runtime);
		assert_eq!((find("Desk"), find("Lamp")), (None, Some(lamp)));

		// It comes back with its unsaved change, which undo still takes back, after the lamp's.
		toggle(&mut runtime);
		tick(&mut runtime);
		assert_eq!(place("Desk"), Some(5.0));
		runtime.state.step_history(&mut runtime.ui.engine, false);
		tick(&mut runtime);
		assert!(runtime.ui.engine.ctx().personal.contains(&lamp));
		runtime.state.step_history(&mut runtime.ui.engine, false);
		tick(&mut runtime);
		assert_eq!(place("Desk"), Some(1.0));

		// Closed before they spawn, they don't stay.
		toggle(&mut runtime);
		toggle(&mut runtime);
		toggle(&mut runtime);
		tick(&mut runtime);
		tick(&mut runtime);
		assert_eq!((find("Desk"), find("Lamp")), (None, None));
		assert_eq!(inspector.entities(None, None).len(), before, "nothing builds up in the game");
		assert_eq!(std::fs::read_to_string(&file).unwrap(), level, "nothing was saved");
		let _ = std::fs::remove_dir_all(path.parent().unwrap());
	}

	#[test]
	fn a_duplicate_of_what_a_level_places_has_its_mesh_and_what_is_below_it() {
		use crate::core::execution::alley::Alley;
		use crate::gameplay::Spawner;
		use crate::gameplay::level::LevelOrigin;

		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-duplicate-level-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));
		inspector.register_message(DELETE_MESSAGE_TYPE, world.channel::<DeleteMessage>());
		inspector.set_spawner(Arc::new(Spawner::with_engine_kinds()));
		world.create(LevelOrigin {
			id: "levels/arena.level".to_owned(),
			entities: 0,
			transform: Transform::identity(),
		});
		let path = persistence::test_path();
		let level = r#"{ entities: [
			{ id: "door", components: { name: "Door", transform: {}, mesh: { box: { half_extents: [1, 2, 3], material: { "$resource": "door.bema" } } } } },
			{ id: "knob", parent: "door", components: { name: "Knob", waypoint: {}, transform: { position: [1, 0, 0] } } },
		] }"#;
		let file = path.with_file_name("personal").join("levels/arena.level");
		utils::file::write_atomically(&file, level.as_bytes()).unwrap();

		let (mut runtime, _events, toggle) = editor_at(&inspector, &path);
		let mut alley = Alley::with_parallelism(1);
		let mut tick = |runtime: &mut EditorRuntime| {
			inspector.deliver_queued_messages();
			inspector.spawn_requested_levels(&mut alley);
			runtime.step();
			runtime.step();
		};
		let all = |name: &str| -> Vec<InspectedEntity> {
			let entities = inspector.entities(None, None);
			entities.into_iter().filter(|entity| entity.name() == name).collect()
		};
		toggle(&mut runtime);
		tick(&mut runtime);
		let (door, knob) = (all("Door")[0].handle(), all("Knob")[0].handle());

		// The knob is below the door, so it comes once.
		runtime.ui.engine.ctx_mut().select_many([knob, door], false);
		runtime.state.duplicate(&mut runtime.ui.engine);
		tick(&mut runtime);
		let doors = all("Door");
		assert_eq!((doors.len(), all("Knob").len()), (2, 2));
		assert_eq!(
			doors[1]
				.property("mesh")
				.and_then(|mesh| mesh.pointer("/bounds/half_extents")),
			Some(&serde_json::json!([1.0, 2.0, 3.0]))
		);
		assert_eq!(
			runtime.ui.engine.ctx().selected,
			[doors[1].handle()],
			"the duplicate is selected"
		);

		// One undo takes the whole duplicate away.
		runtime.state.step_history(&mut runtime.ui.engine, false);
		tick(&mut runtime);
		assert_eq!(all("Door").len(), 1);
		let _ = std::fs::remove_dir_all(path.parent().unwrap());
	}

	#[test]
	fn the_scene_list_opens_under_the_pointer_after_a_press_in_the_scene() {
		let mut stage = Stage::new("editor-list-hover-test");
		let (scene, list) = ([0.3, 0.3], [-0.98, 0.5]);
		let drag = stage.actions.drag;
		let at = |[x, y]: [f32; 2]| Value::Vector2(crate::input::Axis2 { x, y });
		let opens = |stage: &mut Stage| {
			for (place, open) in [(list, true), (scene, false)] {
				stage.point(place[0], place[1]);
				for _ in 0..20 {
					std::thread::sleep(Duration::from_millis(10));
					stage.show();
				}
				let shell = stage.runtime.ui.engine.ctx();
				assert_eq!(shell.pointed, open, "pointed at {place:?}");
			}
		};
		opens(&mut stage);
		// A click, a marquee, a press that's cancelled, and one that ends a grab.
		let crate_entity = stage.entity;
		for (to, end) in [
			(scene, ActionPhase::Ended),
			([0.5, 0.5], ActionPhase::Ended),
			(scene, ActionPhase::Cancelled),
		] {
			stage.play(drag, at(scene), ActionPhase::Started);
			stage.play(drag, at(to), ActionPhase::Updated);
			stage.play(drag, at(to), end);
			stage.runtime.ui.engine.ctx_mut().select_one(crate_entity);
			opens(&mut stage);
		}
		stage.play(drag, at(scene), ActionPhase::Started);
		stage.tap(&[interaction::bindings::Key::G]);
		stage.play(drag, at(scene), ActionPhase::Ended);
		stage.tap(&[interaction::bindings::Key::Enter]);
		opens(&mut stage);
	}

	#[test]
	fn selected_meshes_are_outlined_and_other_entities_keep_their_marker() {
		let mut stage = Stage::new("editor-outline-test");
		let marker = stage.entity;
		let mesh = (stage.world.create(Name::new("box")))
			.with(Transform::identity())
			.with(crate::rendering::RenderableMesh::r#box(maths_rs::Vec3f::new(1.0, 1.0, 1.0)))
			.handle();
		stage.runtime.step();
		// The entities of the newest outline the editor sent since the last call, if it sent any.
		let outlined = |stage: &Stage| {
			let sent = stage.commands_rx.try_iter().filter_map(|command| match command {
				OverlayCommand::SetOutline { entities, .. } => Some(entities),
				_ => None,
			});
			sent.last()
		};
		outlined(&stage);

		stage.runtime.ui.engine.ctx_mut().select_many([mesh, marker], false);
		stage.runtime.step();
		assert_eq!(outlined(&stage), Some(vec![mesh]));
		assert!(stage.inspector.helpers().is_selected(marker));
		assert!(!stage.inspector.helpers().is_selected(mesh));

		stage.runtime.step();
		assert_eq!(outlined(&stage), None, "an unchanged outline isn't sent again");

		stage.play(stage.actions.toggle, Value::Bool(true), ActionPhase::Started);
		assert_eq!(outlined(&stage), Some(vec![]), "a closed editor outlines nothing");
	}

	#[test]
	fn the_locked_notice_leaves_while_the_pointer_moves_on() {
		let mut stage = Stage::new("editor-locked-notice-test");
		stage.point(0.3, 0.3);
		stage.runtime.ui.engine.ctx_mut().hovered_locked = true;
		let drag = stage.actions.drag;
		let at = Value::Vector2(crate::input::Axis2 { x: 0.3, y: 0.3 });
		stage.play(drag, at, ActionPhase::Started);
		assert!(stage.runtime.ui.engine.ctx().locked_notice_visible);
		stage.play(drag, at, ActionPhase::Ended);
		let released = Instant::now();
		let mut step = 0;
		while stage.runtime.ui.engine.ctx().locked_notice_visible {
			assert!(released.elapsed() < Duration::from_secs(5), "the notice never left");
			step += 1;
			stage.point(0.3 + (step % 10) as f32 * 0.01, 0.3);
			stage.show();
			std::thread::sleep(Duration::from_millis(8));
		}
		assert!(stage.runtime.ui.engine.ctx().locked_notice.is_none());
	}

	#[test]
	fn framing_takes_in_a_whole_mesh_and_looks_through_a_camera() {
		use crate::rendering::RenderableMesh;

		let mut stage = Stage::new("editor-frame-test");
		stage.runtime.state.motion = MotionPreference::Reduced;
		let floor = stage
			.world
			.create(Name::new("floor"))
			.with(Transform::identity())
			.with(RenderableMesh::r#box(maths_rs::Vec3f::new(100.0, 0.5, 100.0)))
			.handle();
		let looking = Transform::new(
			Point::new(3.0, 4.0, 5.0),
			math::Scale::identity(),
			crate::math::orientation_from_direction(math::UnitVector::<crate::math::WorldSpace>::x_axis()),
		);
		let camera = stage
			.world
			.create(Name::new("security camera"))
			.with(looking.clone())
			.with(Camera::new().with_fov(math::Degrees::new(70.0)))
			.handle();
		stage.runtime.step();
		let frame = |stage: &mut Stage, entity: Handle| {
			stage.runtime.ui.engine.ctx_mut().select_one(entity);
			stage.tap(&[interaction::bindings::Key::F]);
			let settings = stage.runtime.state.debug_camera_settings(&stage.runtime.ui.engine).unwrap();
			(stage.runtime.state.flight.as_ref().unwrap().0.transform(), settings)
		};
		let (view, settings) = frame(&mut stage, floor);
		let away = (view.get_position() - Point::origin()).length();
		assert!(away > 141.0 * 2.0, "the floor's corners are out of view from {away} m");
		assert!(settings.far() > away + 141.0, "the far plane cuts the floor off");

		let (view, settings) = frame(&mut stage, camera);
		assert!((view.get_position() - looking.get_position()).length() < 1e-4);
		let direction =
			|transform: &Transform| crate::math::direction_from_orientation(transform.get_orientation()).into_vector();
		assert!((direction(&view) - direction(&looking)).length() < 1e-3);
		assert!((settings.vertical_fov().value() - 70.0).abs() < 1e-3);
	}

	#[test]
	fn the_gizmo_keeps_its_tool_and_snapping_in_the_next_run() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			bus.new_scope("editor-gizmo-test"),
			Arc::new(Metrics::new()),
		));
		let path = persistence::test_path();
		let (mut runtime, _events, toggle) = editor_at(&inspector, &path);
		toggle(&mut runtime);
		assert!(!path.exists(), "nothing changed, so nothing is saved");

		// As the toolbar's buttons do.
		let shell = runtime.ui.engine.ctx_mut();
		shell.tool = interaction::gizmo::Tool::Rotate;
		shell.queue(shell::ShellAction::ToggleSnap);
		shell.queue(shell::ShellAction::ToggleSnapGrid);
		shell.queue(shell::ShellAction::SetSnapStep(shell.tool, 15.0));
		runtime.step();
		let set = (runtime.ui.engine.ctx().tool, runtime.ui.engine.ctx().snap);
		assert!(set.1.enabled);
		assert_eq!(set.1.grid, interaction::gizmo::SnapGrid::World);
		assert_eq!(set.1.step_label(set.0), "15°");

		let (next, _events, _toggle) = editor_at(&inspector, &path);
		let _ = std::fs::remove_dir_all(path.parent().unwrap());
		assert_eq!((next.ui.engine.ctx().tool, next.ui.engine.ctx().snap), set);
	}

	#[test]
	fn a_mesh_found_among_everything_is_inspected_or_placed() {
		use views::palette::{Entry, Kind, Scope};

		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-mesh-choice-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world,
			Arc::new(Metrics::new()),
		));
		let path = persistence::test_path();
		let (mut runtime, _events, toggle) = editor_at(&inspector, &path);
		toggle(&mut runtime);
		let EditorRuntime { ui, state, .. } = &mut runtime;
		let engine = &mut ui.engine;
		let mesh = Entry {
			baked: false,
			..Entry::new("props/crate.glb", Kind::MeshPreview)
		};
		let find = |state: &mut EditorState, engine: &mut Engine<Shell>, search: &str| {
			state.open_palette(engine, None, Scope::All);
			let palette = engine.ctx_mut().layers.palette_mut().unwrap();
			palette.replace_entries(vec![mesh.clone()], &[]);
			palette.search = search.to_owned();
			palette.find();
		};
		// What the palette did: the windows that opened, and whether a mesh is on its way into the scene.
		let done = |state: &mut EditorState, engine: &Engine<Shell>| {
			assert!(engine.ctx().layers.palette().is_none(), "no palette stays open");
			let opened: Vec<_> = state.pending_resources.drain(..).map(|resource| resource.id).collect();
			let placing = state.preparing.carries();
			state.preparing = preparing::Preparing::default();
			(opened, placing)
		};
		let inspected = (vec![mesh.label.clone()], false);
		let placed = (Vec::new(), true);

		// Cmd+Enter places without asking.
		find(state, engine, "crate");
		state.place_highlighted(engine);
		assert_eq!(done(state, engine), placed);

		// Picking asks, and backing out returns to the search.
		find(state, engine, "crate");
		state.pick_highlighted(engine);
		let choices = engine.ctx().layers.palette().unwrap().results.clone();
		assert_eq!([choices[0].kind, choices[1].kind], [Kind::Inspect, Kind::Place]);
		state.pop(engine);
		assert_eq!(engine.ctx().layers.palette().unwrap().search, "crate");
		// Picking again inspects, as that answer is highlighted first.
		state.pick_highlighted(engine);
		state.pick_highlighted(engine);
		assert_eq!(done(state, engine), inspected);
		find(state, engine, "crate");
		state.pick_highlighted(engine);
		state.pick_entry(engine, &choices[1]);
		assert_eq!(done(state, engine), placed);
		// Cmd+Enter places from there too, whichever answer is highlighted.
		find(state, engine, "crate");
		state.pick_highlighted(engine);
		state.place_highlighted(engine);
		assert_eq!(done(state, engine), placed);

		// The mesh is what the palette remembers, not the answer about it.
		find(state, engine, "");
		assert_eq!(state.persistent.recent, [views::palette::Recent::new(&mesh)]);
		// The palette that only places lists it as used too.
		assert!(state.persistent.recent[0].names(&Entry::new(mesh.label.as_str(), Kind::Mesh)));
		let _ = std::fs::remove_dir_all(path.parent().unwrap());
	}

	#[test]
	fn the_palette_lists_what_was_used_in_the_last_run_first() {
		use views::palette::{Entry, Scope};

		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-recent-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));
		world.create(Name::new("main camera")).with(Transform::identity()).with(Camera::new());
		for name in ["crate", "crate", "lamp"] {
			world.create(Name::new(name)).with(Transform::identity());
		}
		let path = persistence::test_path();
		let listed = |runtime: &mut EditorRuntime, scope: Scope| -> Vec<Entry> {
			let engine = &mut runtime.ui.engine;
			runtime.state.open_palette(engine, None, scope);
			engine.ctx().layers.palette().unwrap().results.clone()
		};
		let labels = |entries: &[Entry]| entries.iter().map(|entry| entry.label.clone()).collect::<Vec<_>>();

		let (mut runtime, _events, toggle) = editor_at(&inspector, &path);
		toggle(&mut runtime);
		let entities = listed(&mut runtime, Scope::Entities);
		let crates: Vec<_> = entities.iter().filter(|entry| entry.label == "crate").cloned().collect();
		let light = listed(&mut runtime, Scope::Place).into_iter().nth(2).unwrap();
		// Both crates were looked at, the second one last.
		for entry in [&crates[0], &light, &crates[1]] {
			runtime.state.pick_entry(&mut runtime.ui.engine, entry);
		}
		assert_eq!(listed(&mut runtime, Scope::Entities)[..2], [crates[1].clone(), crates[0].clone()]);

		let (mut runtime, _events, toggle) = editor_at(&inspector, &path);
		toggle(&mut runtime);
		assert_eq!(listed(&mut runtime, Scope::Place)[0], light);
		let entities = listed(&mut runtime, Scope::Entities);
		let _ = std::fs::remove_dir_all(path.parent().unwrap());
		assert_eq!(labels(&entities)[..2], ["crate", "crate"]);
		assert_ne!(entities[0], entities[1], "each stands for an entity of its own");
	}

	#[test]
	fn a_press_that_runs_a_shortcut_types_nothing_even_while_held() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			bus.new_scope("editor-shortcut-test"),
			Arc::new(Metrics::new()),
		));
		let (client, events, actions_tx, _commands) = OverlayClient::mock(inspector.event_signal());
		let actions = client.actions.clone();
		let mut runtime = EditorRuntime::new(
			Size::new(1280, 720),
			inspector,
			client,
			crate::core::execution::waker::LoopWaker::default(),
			persistence::test_path(),
		);
		runtime.state.greeted = true;
		let mut send = |action, value, press| {
			let phase = ActionPhase::Updated;
			let action = ResolvedAction {
				action,
				handle: None,
				value,
				phase,
				window: None,
				press: Some(press),
			};
			actions_tx.send(action).expect("the editor listens");
			// The field focuses, and takes text, a few evaluations later, each after the last frame is on screen.
			for _ in 0..5 {
				events
					.send(HostEvent::UiAdopted { window: None })
					.expect("the editor listens");
				runtime.step();
			}
			match runtime.ui.engine.ctx().layers.top() {
				Some(Layer::Palette(palette)) => Some(palette.search.clone()),
				_ => None,
			}
		};
		let search = actions
			.keys
			.iter()
			.find(|(_, key)| *key == interaction::bindings::Key::K)
			.unwrap()
			.0;
		send(actions.toggle, Value::Bool(true), 1);
		assert_eq!(send(search, Value::Bool(true), 2).as_deref(), Some(""));
		// K's own text, and that of its key repeats.
		assert_eq!(send(actions.character, Value::Unicode('k'), 2).as_deref(), Some(""));
		assert_eq!(send(actions.character, Value::Unicode('k'), 2).as_deref(), Some(""));
		send(search, Value::Bool(true), 3);
		assert_eq!(
			send(actions.character, Value::Unicode('k'), 3).as_deref(),
			Some("k"),
			"a new press types"
		);
	}

	#[test]
	fn interactions_reach_the_palette_and_the_scene_list_by_element() {
		use interaction::bindings::Key;

		let mut stage = Stage::new("editor-interactions-test");
		stage.runtime.ui.engine.ctx_mut().clear_selection();
		stage.interact(&[]);
		let second = stage.runtime.ui.engine.ctx().shown[1];
		let list = r#""sidebar", "content", "scene", "list""#;
		stage.interact(&[&format!(r#"{{ "Click": {{ "element": [{list}, {{ "item": 1 }}, "row"] }} }}"#)]);
		assert_eq!(stage.runtime.ui.engine.ctx().selected, vec![second]);

		stage.inspector.viewport_service().take_debug_camera();
		stage.tap(&[Key::K]);
		stage.interact(&[
			r#"{ "Type": { "text": "focus sel" } }"#,
			r#"{ "Click": { "element": ["palette", "frame", "track", ["page", 0], "rows", "0"] } }"#,
		]);
		assert!(stage.runtime.ui.engine.ctx().layers.palette().is_none(), "the entry was picked");
		let moved = stage.inspector.viewport_service().take_debug_camera();
		assert!(matches!(moved, Some(DebugCameraCommand::Set { .. })), "the camera moves to the selection");

		stage.tap(&[Key::K]);
		stage.interact(&[r#"{ "Press": { "key": "Escape" } }"#]);
		assert!(stage.runtime.ui.engine.ctx().layers.palette().is_none(), "Escape closes it");
	}

	#[test]
	fn the_pointer_picks_a_palette_row_drags_it_into_the_scene_and_closes_the_palette_beside_it() {
		use interaction::bindings::Key;

		let mut stage = Stage::new("editor-palette-pointer-test");
		let drag = |stage: &mut Stage, at: UiPoint, phase| {
			let at = Value::Vector2(crate::input::Axis2 { x: at.x, y: at.y });
			stage.play(stage.actions.drag, at, phase);
		};
		let open = |stage: &mut Stage, search: &str| {
			stage.tap(&[Key::K]);
			stage.type_text(search);
			stage.interact(&[]);
		};
		let palette = |stage: &Stage| stage.runtime.ui.engine.ctx().layers.palette().map(|palette| palette.scope.clone());
		let row = |stage: &Stage| {
			let path: [crate::ui::PathKey; 6] =
				["palette".into(), "frame".into(), "track".into(), ("page", 0).into(), "rows".into(), "0".into()];
			let engine = &stage.runtime.ui.engine;
			engine.locate(path).and_then(|row| engine.visible_center(row)).expect("the first row shows")
		};
		let beside = UiPoint::new(0.0, -0.9);

		// A second click lands on the row as it leaves, and picks nothing more.
		open(&mut stage, "focus an entity");
		let at = row(&stage);
		for _ in 0..2 {
			drag(&mut stage, at, ActionPhase::Started);
			drag(&mut stage, at, ActionPhase::Ended);
		}
		stage.interact(&[]);
		assert_eq!(palette(&stage), Some(views::palette::Scope::Entities));

		// A press beside it closes it.
		drag(&mut stage, beside, ActionPhase::Started);
		drag(&mut stage, beside, ActionPhase::Ended);
		assert_eq!(palette(&stage), None);
		stage.interact(&[]);

		// A row dragged within the palette stays there. Past its edge, the scene takes it until the release.
		open(&mut stage, "point light");
		let at = row(&stage);
		drag(&mut stage, at, ActionPhase::Started);
		drag(&mut stage, UiPoint::new(at.x + 0.1, at.y), ActionPhase::Updated);
		stage.interact(&[]);
		assert_eq!(palette(&stage), Some(views::palette::Scope::All));
		drag(&mut stage, beside, ActionPhase::Updated);
		stage.interact(&[]);
		assert_eq!(palette(&stage), None);
		assert!(stage.runtime.state.preparing.carries(), "the light is on its way to the pointer");
	}

	#[test]
	fn the_palette_focuses_the_selected_entity_before_it_offers_to_find_one() {
		use views::palette::{Entry, Kind, Scope};

		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-focus-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));
		world
			.create(Name::new("main camera"))
			.with(Transform::identity())
			.with(Camera::new());
		let far = Point::new(100.0, 0.0, 0.0);
		let lamp = world.create(Name::new("lamp")).with(Transform::from_position(far)).handle();
		let path = persistence::test_path();
		let (mut runtime, _events, toggle) = editor_at(&inspector, &path);
		runtime.state.motion = MotionPreference::Reduced;
		toggle(&mut runtime);
		// The entries that focus something, in the order that `search` lists them.
		let offered = |runtime: &mut EditorRuntime, scope: Scope, search: &str| -> Vec<Entry> {
			let engine = &mut runtime.ui.engine;
			runtime.state.open_palette(engine, None, scope);
			let palette = engine.ctx_mut().layers.palette_mut().unwrap();
			palette.search = search.to_owned();
			palette.find();
			let results = palette.results.clone();
			runtime.state.pop(engine);
			let focuses = |entry: &Entry| matches!(entry.kind, Kind::Focus | Kind::FindEntity);
			results.into_iter().filter(focuses).collect()
		};
		let kinds = |entries: &[Entry]| entries.iter().map(|entry| entry.kind).collect::<Vec<_>>();

		let find = offered(&mut runtime, Scope::All, "focus");
		assert_eq!(kinds(&find), [Kind::FindEntity], "nothing is selected");
		runtime.state.open_palette(&mut runtime.ui.engine, None, Scope::All);
		runtime.state.pick_entry(&mut runtime.ui.engine, &find[0]);
		let palette = runtime.ui.engine.ctx().layers.palette().expect("it opens the entities");
		assert!(palette.scope == Scope::Entities);
		// The rows look like the scene list's.
		let icon = |name: &str| {
			let entry = palette.entries.iter().find(|entry| entry.label == name).expect("it's listed");
			entry.kind.icon()
		};
		assert_eq!(
			[icon("main camera"), icon("lamp")],
			[views::icons::CAMERA_ENTITY, views::icons::ENTITY]
		);
		runtime.state.pop(&mut runtime.ui.engine);

		runtime.ui.engine.ctx_mut().select_one(lamp);
		assert_eq!(offered(&mut runtime, Scope::Place, ""), [], "they place nothing");
		// Finding was used last, and the history always leads an empty search, even over what acts on the selection.
		let entries = offered(&mut runtime, Scope::All, "");
		assert_eq!(kinds(&entries), [Kind::FindEntity, Kind::Focus]);
		// A search favors what acts on the selection.
		let entries = offered(&mut runtime, Scope::All, "focus");
		assert_eq!(kinds(&entries), [Kind::Focus, Kind::FindEntity]);
		let entry = &entries[0];
		runtime.state.open_palette(&mut runtime.ui.engine, None, Scope::All);

		inspector.viewport_service().take_debug_camera();
		runtime.state.pick_entry(&mut runtime.ui.engine, entry);
		runtime.step();
		let _ = std::fs::remove_dir_all(path.parent().unwrap());
		let Some(DebugCameraCommand::Set { transform, .. }) = inspector.viewport_service().take_debug_camera() else {
			panic!("the camera moves");
		};
		assert!((transform.get_position() - far).length() < 20.0, "it stands by the lamp");
	}

	#[test]
	fn the_editor_saves_the_settings_systems_accept_and_no_others() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let configuration = Configuration::new();
		let port = configuration.register("render.lod.");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			configuration,
			bus.new_scope("editor-settings-test"),
			Arc::new(Metrics::new()),
		));
		let path = persistence::test_path();
		let (mut runtime, _events, _toggle) = editor_at(&inspector, &path);

		// As the palette sends them.
		for name in ["render.lod.bias", "render.lod.force"] {
			let event = inspector.update_configuration(name, ConfigurationValue::Integer(9));
			runtime.state.settings.push((event.id(), name.to_owned()));
		}
		// Set by something else, such as the console.
		inspector.update_configuration("render.lod.other", ConfigurationValue::Integer(9));
		runtime.step();
		assert_eq!(PersistentState::read(&path), Ok(PersistentState::default()), "no system answered yet");

		// The system takes the first at a value of its own.
		port.set(port.read().unwrap().id(), ConfigurationValue::Float(1.5));
		port.not_set(port.read().unwrap().id(), "It was refused.");
		port.set(port.read().unwrap().id(), ConfigurationValue::Integer(9));
		runtime.step();
		let saved = PersistentState::read(&path).unwrap().configuration;
		let _ = std::fs::remove_dir_all(path.parent().unwrap());
		assert_eq!(
			saved.into_iter().collect::<Vec<_>>(),
			[("render.lod.bias".to_owned(), ConfigurationValue::Float(1.5))]
		);
	}

	#[test]
	fn multi_selection_supports_shift_click_marquee_batch_grab_and_atomic_undo() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-multi-select-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));
		inspector.register_message(
			TRANSFORMATION_UPDATE_MESSAGE_TYPE,
			world.channel::<crate::simulation::space::TransformationUpdate>(),
		);
		inspector.register_message(DELETE_MESSAGE_TYPE, world.channel::<DeleteMessage>());

		let camera = world
			.create(Camera::new())
			.with(Transform::identity())
			.handle();
		let make_light = |name: &'static str, x: f32| {
			world
				.create(
					crate::rendering::PointLight::new(
						crate::rendering::LightColor::Kelvin(5500.0),
						crate::rendering::PhotometricIntensity::LuminousIntensity {
							candela: 100.0,
							reference_distance_m: 1.0,
						},
					)
					.unwrap(),
				)
				.with(crate::gameplay::Name::new(name))
				.with(Transform::from_position(Point::new(x, 0.0, 5.0)))
				.handle()
		};
		let left = make_light("Left", -1.0);
		let right = make_light("Right", 1.0);
		let far = make_light("Far", 8.0);
		let view = crate::rendering::View::new_perspective(
			math::Degrees::new(60.0),
			16.0 / 9.0,
			0.1,
			100.0,
			Point::origin(),
			math::UnitVector::z_axis(),
		);
		inspector.viewport_service().publish(crate::inspector::ViewportSnapshot {
			window: Some(Handle::new()),
			game_camera: Some(camera),
			active_camera: Some(camera),
			debug_camera_active: false,
			extent: Some([1280, 720]),
			view: Some(view),
		});

		let (client, _events_tx, actions_tx, _commands_rx) = OverlayClient::mock(inspector.event_signal());
		let toggle = client.actions.toggle;
		let drag_action = client.actions.drag;
		let shift_action = client.actions.of(interaction::bindings::Key::Shift).expect("shift");
		let g_action = client.actions.of(interaction::bindings::Key::G).expect("g");
		let x_action = client.actions.of(interaction::bindings::Key::X).expect("x");
		let enter_action = client.actions.of(interaction::bindings::Key::Enter).expect("enter");
		let cmd_action = client.actions.of(interaction::bindings::Key::Cmd).expect("cmd");
		let z_action = client.actions.of(interaction::bindings::Key::Z).expect("z");
		let char_action = client.actions.character;

		let path = persistence::test_path();
		let mut runtime = EditorRuntime::new(
			Size::new(1280, 720),
			inspector.clone(),
			client,
			crate::core::execution::waker::LoopWaker::default(),
			path.clone(),
		);
		runtime.state.greeted = true;
		let send = |action, value, phase| {
			actions_tx
				.send(ResolvedAction {
					action,
					handle: None,
					value,
					phase,
					window: None,
					press: None,
				})
				.expect("send action");
		};

		// Open editor.
		send(toggle, Value::Bool(true), ActionPhase::Started);
		runtime.step();

		let ndc_of = |pos: Point| {
			let ndc = view.project(pos).expect("in front of camera");
			Value::Vector2(crate::input::Axis2 { x: ndc[0], y: ndc[1] })
		};

		// Click Left helper -> single selection.
		let left_pt = ndc_of(Point::new(-1.0, 0.0, 5.0));
		send(drag_action, left_pt, ActionPhase::Started);
		send(drag_action, left_pt, ActionPhase::Ended);
		runtime.step();
		assert_eq!(runtime.ui.engine.ctx().selected, vec![left]);

		// Shift+click Right helper -> both Left and Right are selected, and helper overlay reports both.
		let right_pt = ndc_of(Point::new(1.0, 0.0, 5.0));
		send(shift_action, Value::Bool(true), ActionPhase::Started);
		send(drag_action, right_pt, ActionPhase::Started);
		send(drag_action, right_pt, ActionPhase::Ended);
		send(shift_action, Value::Bool(false), ActionPhase::Ended);
		runtime.step();
		assert_eq!(runtime.ui.engine.ctx().selected, vec![left, right]);
		assert!(inspector.helpers().is_selected(left));
		assert!(inspector.helpers().is_selected(right));
		assert_eq!(runtime.ui.engine.ctx().pinned, None, "multi-selection unpins rows");

		// G -> X -> "2" -> Enter moves BOTH entities +2 m on X in one undo step.
		send(g_action, Value::Bool(true), ActionPhase::Started);
		send(g_action, Value::Bool(false), ActionPhase::Ended);
		send(x_action, Value::Bool(true), ActionPhase::Started);
		send(x_action, Value::Bool(false), ActionPhase::Ended);
		send(char_action, Value::Unicode('2'), ActionPhase::Updated);
		send(enter_action, Value::Bool(true), ActionPhase::Started);
		send(enter_action, Value::Bool(false), ActionPhase::Ended);
		runtime.step();

		let pos_of = |runtime: &EditorRuntime, handle: Handle| {
			runtime
				.ui
				.engine
				.ctx()
				.scene
				.iter()
				.find(|e| e.handle == handle)
				.unwrap()
				.transform
				.get_position()
		};
		assert!((pos_of(&runtime, left).x() - 1.0).abs() < 1e-3);
		assert!((pos_of(&runtime, right).x() - 3.0).abs() < 1e-3);

		// One Cmd+Z undoes BOTH moves back to (-1, 0, 5) and (1, 0, 5).
		send(cmd_action, Value::Bool(true), ActionPhase::Started);
		send(z_action, Value::Bool(true), ActionPhase::Started);
		send(z_action, Value::Bool(false), ActionPhase::Ended);
		send(cmd_action, Value::Bool(false), ActionPhase::Ended);
		runtime.step();
		assert!((pos_of(&runtime, left).x() - (-1.0)).abs() < 1e-3);
		assert!((pos_of(&runtime, right).x() - 1.0).abs() < 1e-3);

		// Marquee drag covering the center selects Left and Right, excluding Far.
		let box_start = Value::Vector2(crate::input::Axis2 { x: -0.5, y: 0.5 });
		let box_end = Value::Vector2(crate::input::Axis2 { x: 0.5, y: -0.5 });
		send(drag_action, box_start, ActionPhase::Started);
		send(drag_action, box_end, ActionPhase::Updated);
		runtime.step();
		assert!(runtime.ui.engine.ctx().marquee.is_some(), "marquee box shows while dragging");
		send(drag_action, box_end, ActionPhase::Ended);
		runtime.step();
		assert!(runtime.ui.engine.ctx().marquee.is_none(), "marquee box hides on release");
		let selected = &runtime.ui.engine.ctx().selected;
		assert!(selected.contains(&left) && selected.contains(&right) && !selected.contains(&far));

		let _ = std::fs::remove_dir_all(path.parent().unwrap());
	}

	#[test]
	fn duplicate_copy_paste_and_alt_drag_clone_entities_with_transform_and_settings() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-clone-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));
		inspector.register_message(
			TRANSFORMATION_UPDATE_MESSAGE_TYPE,
			world.channel::<crate::simulation::space::TransformationUpdate>(),
		);
		inspector.register_message(DELETE_MESSAGE_TYPE, world.channel::<DeleteMessage>());

		inspector.set_spawner(Arc::new(crate::gameplay::level::Spawner::with_engine_kinds()));

		let camera = world
			.create(Camera::new())
			.with(Transform::identity())
			.handle();
		let lamp_transform = Transform::new(
			Point::new(1.5, 2.0, 5.0),
			math::Scale::new(1.2, 1.5, 1.8),
			math::Orientation::identity(),
		);
		let lamp = world
			.create(
				crate::rendering::PointLight::new(
					crate::rendering::LightColor::Kelvin(3200.0),
					crate::rendering::PhotometricIntensity::LuminousIntensity {
						candela: 250.0,
						reference_distance_m: 1.0,
					},
				)
				.unwrap(),
			)
			.with(crate::gameplay::Name::new("Warm Lamp"))
			.with(lamp_transform.clone())
			.handle();
		let view = crate::rendering::View::new_perspective(
			math::Degrees::new(60.0),
			16.0 / 9.0,
			0.1,
			100.0,
			Point::origin(),
			math::UnitVector::z_axis(),
		);
		inspector.viewport_service().publish(crate::inspector::ViewportSnapshot {
			window: Some(Handle::new()),
			game_camera: Some(camera),
			active_camera: Some(camera),
			debug_camera_active: false,
			extent: Some([1280, 720]),
			view: Some(view),
		});

		let (client, _events_tx, actions_tx, _commands_rx) = OverlayClient::mock(inspector.event_signal());
		let toggle = client.actions.toggle;
		let cmd = client.actions.of(interaction::bindings::Key::Cmd).expect("cmd");
		let key_d = client.actions.of(interaction::bindings::Key::D).expect("d");
		let key_c = client.actions.of(interaction::bindings::Key::C).expect("c");
		let key_v = client.actions.of(interaction::bindings::Key::V).expect("v");
		let key_z = client.actions.of(interaction::bindings::Key::Z).expect("z");

		let path = persistence::test_path();
		let mut runtime = EditorRuntime::new(
			Size::new(1280, 720),
			inspector.clone(),
			client,
			crate::core::execution::waker::LoopWaker::default(),
			path.clone(),
		);
		runtime.state.greeted = true;
		let mut alley = crate::core::execution::alley::Alley::with_parallelism(1);
		let send = |action, value, phase| {
			actions_tx
				.send(ResolvedAction {
					action,
					handle: None,
					value,
					phase,
					window: None,
					press: None,
				})
				.expect("send action");
		};
		let mut tick = |runtime: &mut EditorRuntime| {
			runtime.step();
			inspector.deliver_queued_messages();
			inspector.spawn_requested_levels(&mut alley);
			runtime.step();
		};

		// Open editor and select `lamp`.
		send(toggle, Value::Bool(true), ActionPhase::Started);
		tick(&mut runtime);
		runtime.ui.engine.ctx_mut().select_one(lamp);
		tick(&mut runtime);

		// Cmd+D duplicates `lamp` with its transform, name, and 3200 K light settings, and selects the duplicate.
		send(cmd, Value::Bool(true), ActionPhase::Started);
		send(key_d, Value::Bool(true), ActionPhase::Started);
		send(key_d, Value::Bool(false), ActionPhase::Ended);
		send(cmd, Value::Bool(false), ActionPhase::Ended);
		tick(&mut runtime);

		let duplicated = runtime.ui.engine.ctx().primary().expect("duplicate selected");
		assert_ne!(duplicated, lamp, "duplicate is a new entity");
		let dup_entity = runtime
			.ui
			.engine
			.ctx()
			.scene
			.iter()
			.find(|e| e.handle == duplicated)
			.expect("duplicate in scene");
		assert_eq!(dup_entity.name, "Warm Lamp");
		assert_eq!(dup_entity.transform.get_position(), lamp_transform.get_position());
		assert_eq!(dup_entity.transform.scale(), lamp_transform.scale());
		assert_eq!(
			dup_entity.light.as_ref().and_then(|l| l.payload.pointer("/color/kelvin")),
			Some(&serde_json::json!(3200.0))
		);

		// Cmd+C then Cmd+V copies both selected entities and pastes 2 more clones.
		runtime.ui.engine.ctx_mut().select_many([lamp, duplicated], false);
		send(cmd, Value::Bool(true), ActionPhase::Started);
		send(key_c, Value::Bool(true), ActionPhase::Started);
		send(key_c, Value::Bool(false), ActionPhase::Ended);
		send(key_v, Value::Bool(true), ActionPhase::Started);
		send(key_v, Value::Bool(false), ActionPhase::Ended);
		send(cmd, Value::Bool(false), ActionPhase::Ended);
		tick(&mut runtime);

		assert_eq!(runtime.ui.engine.ctx().selected.len(), 2, "both pasted clones selected");
		let lamps_after_paste = runtime
			.ui
			.engine
			.ctx()
			.scene
			.iter()
			.filter(|e| e.name == "Warm Lamp")
			.count();
		assert_eq!(lamps_after_paste, 4, "original + duplicate + 2 pasted");

		// One Cmd+Z undoes the entire 2-entity paste atomically.
		send(cmd, Value::Bool(true), ActionPhase::Started);
		send(key_z, Value::Bool(true), ActionPhase::Started);
		send(key_z, Value::Bool(false), ActionPhase::Ended);
		send(cmd, Value::Bool(false), ActionPhase::Ended);
		tick(&mut runtime);

		let lamps_after_undo = runtime
			.ui
			.engine
			.ctx()
			.scene
			.iter()
			.filter(|e| e.name == "Warm Lamp")
			.count();
		assert_eq!(lamps_after_undo, 2, "one undo removes both pasted clones");

		let _ = std::fs::remove_dir_all(path.parent().unwrap());
	}

	#[test]
	fn s_grab_tool_shortcuts_local_space_toggle_and_delete_shortcut_work_together() {
		use interaction::bindings::Key;
		use interaction::gizmo::Tool;

		let mut stage = Stage::new("editor-scale-space-shortcuts-test");

		// 1, 2, 3 switch gizmo tools.
		stage.tap(&[Key::Num2]);
		assert_eq!(stage.runtime.ui.engine.ctx().tool, Tool::Rotate);
		stage.tap(&[Key::Num3]);
		assert_eq!(stage.runtime.ui.engine.ctx().tool, Tool::Scale);
		stage.tap(&[Key::Num1]);
		assert_eq!(stage.runtime.ui.engine.ctx().tool, Tool::Move);

		// Local / World toolbar toggle updates gizmo.local and survives a keyboard grab.
		assert!(!stage.runtime.state.gizmo.local);
		stage.runtime.ui.engine.ctx_mut().queue(shell::ShellAction::ToggleSpace);
		stage.runtime.step();
		assert!(stage.runtime.ui.engine.ctx().local);
		assert!(stage.runtime.state.gizmo.local);
		stage.tap(&[Key::G]);
		stage.tap(&[Key::X]);
		assert!(stage.runtime.state.gizmo.local, "first axis lock follows toolbar Local space");
		stage.tap(&[Key::X]);
		assert!(!stage.runtime.state.gizmo.local, "second press toggles to World space");
		stage.tap(&[Key::Escape]);
		assert!(stage.runtime.state.gizmo.local, "canceling grab restores toolbar Local space");

		// S starts a Scale grab: typing 2 scales uniformly, S+X+0.5 scales only X, S+Shift+Y+2 scales X and Z.
		stage.tap(&[Key::S]);
		stage.type_text("2");
		assert_eq!(stage.label(), "Scale 2×");
		stage.tap(&[Key::Enter]);
		assert_eq!(stage.transform().scale().to_array(), [2.0, 2.0, 2.0]);

		stage.tap(&[Key::S]);
		stage.tap(&[Key::X]);
		stage.type_text("0.5");
		assert_eq!(stage.label(), "Scale 0.5× along X");
		stage.tap(&[Key::Enter]);
		assert_eq!(stage.transform().scale().to_array(), [1.0, 2.0, 2.0]);

		stage.tap(&[Key::S]);
		stage.tap(&[Key::Shift, Key::Y]);
		stage.type_text("2");
		assert_eq!(stage.label(), "Scale 2× along X and Z");
		stage.tap(&[Key::Enter]);
		assert_eq!(stage.transform().scale().to_array(), [2.0, 2.0, 4.0]);

		// Undo reverts the last scale grab in one step.
		stage.tap(&[Key::Cmd, Key::Z]);
		assert_eq!(stage.transform().scale().to_array(), [1.0, 2.0, 2.0]);

		// Backspace does NOT delete the entity while typing in a text field.
		stage.runtime.ui.engine.ctx_mut().layers.push(Layer::Typing);
		stage.play(stage.actions.backspace, Value::Bool(true), ActionPhase::Started);
		stage.play(stage.actions.backspace, Value::Bool(false), ActionPhase::Ended);
		assert_eq!(stage.runtime.ui.engine.ctx().selected, vec![stage.entity]);
		stage.runtime.ui.engine.ctx_mut().layers.stop_typing();

		// Delete key removes the selected entity when on the scene.
		stage.tap(&[Key::Delete]);
		assert!(stage.runtime.ui.engine.ctx().selected.is_empty());
		assert!(
			!stage
				.runtime
				.ui
				.engine
				.ctx()
				.scene
				.iter()
				.any(|entity| entity.handle == stage.entity)
		);
	}

	#[test]
	fn locked_entities_cannot_be_viewport_picked_marquee_selected_transformed_or_deleted() {
		use interaction::bindings::Key;

		let mut stage = Stage::new("editor-lock-entity-test");
		let entity = stage.entity;

		// Lock the selected entity via L: gizmo hides and G/Delete have no effect.
		stage.tap(&[Key::L]);
		assert!(stage.runtime.ui.engine.ctx().is_locked(entity));
		assert!(stage.runtime.state.gizmo.target.is_none(), "gizmo hides when selection is locked");

		stage.tap(&[Key::G]);
		stage.tap(&[Key::X]);
		stage.type_text("3");
		stage.tap(&[Key::Enter]);
		assert_moved(&stage, [0.0, 0.0, 0.0]);

		stage.tap(&[Key::Delete]);
		assert_eq!(stage.runtime.ui.engine.ctx().selected, vec![entity], "locked entity resists Delete");

		// Viewport pick and marquee ignore locked entities.
		stage.runtime.ui.engine.ctx_mut().clear_selection();
		stage.runtime.state.apply_pick(&mut stage.runtime.ui.engine, Some(entity), false);
		assert!(stage.runtime.ui.engine.ctx().selected.is_empty(), "viewport pick ignores locked entity");
		stage.runtime.state.select_marquee(
			&mut stage.runtime.ui.engine,
			UiPoint::new(-1.0, -1.0),
			UiPoint::new(1.0, 1.0),
			false,
		);
		assert!(stage.runtime.ui.engine.ctx().selected.is_empty(), "marquee ignores locked entity");

		// Still selectable from the outliner to unlock with L, after which gizmo, grabs, and Delete work again.
		assert!(
			stage.runtime.ui.engine.ctx().locked_notice_visible,
			"clicking a locked entity triggers the Locked notice and hides the cursor"
		);
		assert!(stage.runtime.ui.engine.ctx().locked_notice.is_some());
		stage.runtime.ui.engine.ctx_mut().select_one(entity);
		stage.runtime.step();
		stage.tap(&[Key::L]);
		assert!(!stage.runtime.ui.engine.ctx().is_locked(entity));
		assert!(stage.runtime.state.gizmo.target.is_some());

		stage.tap(&[Key::G]);
		stage.tap(&[Key::X]);
		stage.type_text("2");
		stage.tap(&[Key::Enter]);
		assert_moved(&stage, [2.0, 0.0, 0.0]);
	}

	#[test]
	fn the_selected_entities_draw_another_stored_mesh_until_its_undone() {
		use interaction::bindings::Key;
		use views::palette::{Entry, Kind, Scope};

		let mut stage = Stage::new("editor-mesh-swap-test");
		stage.inspector.register_message(
			MESH_UPDATE_MESSAGE_TYPE,
			stage.world.channel::<crate::rendering::MeshUpdate>(),
		);
		let mesh = crate::rendering::RenderableMesh::resource;
		let generated = crate::rendering::RenderableMesh::sphere(1.0);
		let entities = [mesh("crate.glb"), mesh("lamp.glb"), generated]
			.map(|mesh| stage.world.create(mesh).with(Transform::identity()).handle());
		stage.runtime.step();
		stage.runtime.ui.engine.ctx_mut().select_many(entities, false);
		let drawn = |stage: &mut Stage| {
			stage.inspector.deliver_queued_messages();
			stage.runtime.step();
			let inspected = stage.inspector.entities(None, None);
			entities.map(|handle| {
				let entity = inspected.iter().find(|entity| entity.handle() == handle).unwrap();
				entity.property("mesh").unwrap()["resource"].as_str().map(str::to_owned)
			})
		};
		let ids = |ids: [Option<&str>; 3]| ids.map(|id| id.map(str::to_owned));

		let picked = Entry::new("barrel.glb", Kind::MeshPreview);
		let palette = views::palette::State::new(Scope::EntityMesh, vec![picked.clone()], &[]);
		stage.runtime.ui.engine.ctx_mut().layers.push(Layer::Palette(palette));
		stage.runtime.state.pick_entry(&mut stage.runtime.ui.engine, &picked);
		stage.runtime.step();
		assert_eq!(
			drawn(&mut stage),
			ids([Some("barrel.glb"), Some("barrel.glb"), None]),
			"a generated mesh stays"
		);

		stage.tap(&[Key::Cmd, Key::Z]);
		assert_eq!(drawn(&mut stage), ids([Some("crate.glb"), Some("lamp.glb"), None]));
	}

	#[test]
	fn decals_can_be_placed_onto_surfaces_swapped_undone_and_duplicated() {
		use interaction::bindings::Key;
		use views::palette::{Entry, Kind, Scope};

		let mut stage = Stage::new("editor-decal-test");
		stage.inspector.register_message(
			DECAL_UPDATE_MESSAGE_TYPE,
			stage.world.channel::<crate::rendering::DecalUpdate>(),
		);
		stage
			.inspector
			.set_spawner(Arc::new(crate::gameplay::Spawner::with_engine_kinds()));
		stage.world.create(crate::gameplay::level::LevelOrigin {
			id: "levels/arena.level".to_owned(),
			entities: 0,
			transform: Transform::identity(),
		});
		let mut alley = crate::core::execution::alley::Alley::with_parallelism(1);

		// Start carrying a decal from the Place palette, resolve its queued level spawn, and drain raycast onto a wall.
		let entry = Entry::new("decals/hole.bema", Kind::Decal);
		stage
			.runtime
			.state
			.spawn_carry(&mut stage.runtime.ui.engine, &entry, false);
		stage.inspector.spawn_requested_levels(&mut alley);
		stage.runtime.step();
		assert!(matches!(
			stage.runtime.ui.engine.ctx().layers.top(),
			Some(Layer::Carry(carry)) if carry.style == interaction::carry::Style::Decal
		));

		// Move pointer so move_carry submits a raycast, then answer it with a vertical wall hit (+X normal).
		stage.point(0.0, 0.0);
		for request in stage.inspector.query_broker().drain_raycasts() {
			request.complete(Some(crate::inspector::RayHitInfo {
				body: 0,
				distance: 4.0,
				point: [3.0, 1.5, -2.0],
				normal: [1.0, 0.0, 0.0],
			}));
		}
		stage.runtime.step();
		stage.inspector.deliver_queued_messages();
		stage.runtime.state.place_carry(&mut stage.runtime.ui.engine);
		for _ in 0..2 {
			stage.runtime.step();
		}

		// Placed decal is selected, aligned to +X normal, scaled to DECAL_SCALE, and recognized as a decal entity.
		let decal_handle = stage
			.runtime
			.ui
			.engine
			.ctx()
			.selected
			.first()
			.copied()
			.expect("placed decal is selected");
		let decal_entity = stage
			.runtime
			.ui
			.engine
			.ctx()
			.scene
			.iter()
			.find(|entity| entity.handle == decal_handle)
			.expect("placed decal appears in scene");
		assert_eq!(decal_entity.decal.as_deref(), Some("decals/hole.bema"));
		assert_eq!(decal_entity.icon(), views::icons::DECAL_ENTITY);
		assert_eq!(decal_entity.helper_kind(), Some(scene::HelperKind::Decal));
		assert_eq!(decal_entity.transform.get_position(), Point::new(3.0, 1.5, -2.0));
		assert_eq!(decal_entity.transform.scale().to_array(), interaction::carry::DECAL_SCALE);
		let plus_z: Vector = decal_entity
			.transform
			.get_orientation()
			.rotate_vector(Vector::new(0.0, 0.0, 1.0));
		assert!(plus_z.x() > 0.999, "placed decal +Z aligns to wall normal, got {plus_z:?}");

		// Swapping material via Scope::DecalMaterial posts DecalUpdate and supports undo.
		let swap = Entry::new("decals/scorch.bema", Kind::Decal);
		let palette = views::palette::State::new(Scope::DecalMaterial, vec![swap.clone()], &[]);
		stage.runtime.ui.engine.ctx_mut().layers.push(Layer::Palette(palette));
		stage.runtime.state.pick_entry(&mut stage.runtime.ui.engine, &swap);
		stage.runtime.step();
		stage.inspector.deliver_queued_messages();
		stage.runtime.step();
		assert_eq!(
			stage
				.runtime
				.ui
				.engine
				.ctx()
				.scene
				.iter()
				.find(|entity| entity.handle == decal_handle)
				.and_then(|entity| entity.decal.as_deref()),
			Some("decals/scorch.bema")
		);

		// Undo reverts the decal material to decals/hole.bema.
		stage.tap(&[Key::Cmd, Key::Z]);
		stage.inspector.deliver_queued_messages();
		stage.runtime.step();
		assert_eq!(
			stage
				.runtime
				.ui
				.engine
				.ctx()
				.scene
				.iter()
				.find(|entity| entity.handle == decal_handle)
				.and_then(|entity| entity.decal.as_deref()),
			Some("decals/hole.bema")
		);

		// Duplicate (Cmd+D) clones the decal with its material and transform intact.
		stage.tap(&[Key::Cmd, Key::D]);
		stage.inspector.spawn_requested_levels(&mut alley);
		stage.runtime.step();
		let cloned_handle = stage
			.runtime
			.ui
			.engine
			.ctx()
			.selected
			.first()
			.copied()
			.expect("duplicated decal is selected");
		assert_ne!(cloned_handle, decal_handle);
		let cloned = stage
			.runtime
			.ui
			.engine
			.ctx()
			.scene
			.iter()
			.find(|entity| entity.handle == cloned_handle)
			.expect("duplicated decal appears in scene");
		assert_eq!(cloned.decal.as_deref(), Some("decals/hole.bema"));
	}

	#[test]
	fn editor_startup_parameter_accepts_presence_and_boolean_values() {
		use resource_management::parameters::Parameter;

		assert!(!start_open(&[]), "absent parameter leaves editor closed");
		assert!(start_open(&[Parameter::new("editor", "")]), "bare --editor opens it");
		assert!(start_open(&[Parameter::new("editor", "true")]));
		assert!(start_open(&[Parameter::new("editor", "TRUE")]));
		assert!(start_open(&[Parameter::new("editor", "1")]));
		assert!(!start_open(&[Parameter::new("editor", "false")]));
		assert!(!start_open(&[Parameter::new("editor", "0")]));
		assert!(!start_open(&[Parameter::new("editor", "nope")]));
	}

	#[test]
	fn editor_boots_straight_onto_main_screen_and_restores_playback_on_close() {
		let bus = MessageBus::default();
		bus.observe().expect("observe bus");
		let world = bus.new_scope("editor-boot-open-test");
		let inspector = EntityHandle::from(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		));
		let prop = world
			.create(Name::new("Crate"))
			.with(Transform::identity())
			.handle();

		let (client, _events_tx, actions_tx, _commands_rx) = OverlayClient::mock(inspector.event_signal());
		let toggle = client.actions.toggle;
		// Mirror `install`: capturing starts true and simulation is paused before the editor thread runs.
		client.set_open(true);
		let paused_before_open = inspector.time().paused;
		assert!(!paused_before_open);
		inspector.set_time_paused(true);

		let mut runtime = EditorRuntime::new(
			Size::new(1280, 720),
			inspector.clone(),
			client,
			crate::core::execution::waker::LoopWaker::default(),
			persistence::test_path(),
		);
		runtime.open_at_startup(paused_before_open);
		runtime.step();

		// Opens straight onto Layer::Home (main screen) over Layer::Scene, with scene synced and simulation paused.
		assert!(runtime.state.host.is_open());
		assert!(matches!(runtime.ui.engine.ctx().layers.top(), Some(Layer::Home)));
		assert!(inspector.time().paused);
		assert!(
			runtime.ui.engine.ctx().scene.iter().any(|entity| entity.handle == prop),
			"initial step loads scene entities"
		);

		// Pressing F5 closes the editor and restores the pre-open running playback state.
		actions_tx
			.send(ResolvedAction {
				action: toggle,
				handle: None,
				value: Value::Bool(true),
				phase: ActionPhase::Started,
				window: None,
				press: None,
			})
			.expect("send F5");
		runtime.step();
		assert!(!runtime.state.host.is_open());
		assert!(!runtime.ui.engine.ctx().layers.open());
		assert!(!inspector.time().paused, "closing restores unpaused playback");
	}
}
