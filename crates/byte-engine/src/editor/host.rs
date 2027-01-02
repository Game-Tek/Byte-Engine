//! Engine-side overlay host bridge (`OverlayHost`) and its decoupled, non-blocking client handle (`OverlayClient`).
//!
//! This module is the ONLY place in `editor` that touches [`GraphicsApplication`], window/render-pass setup, input
//! layers, font/icon loaders, or the preview [`Stage`]. The dedicated editor thread owns only an [`OverlayClient`] and
//! an [`EntityHandle<DefaultInspector>`], communicating exclusively over non-blocking channels and atomics.

#![expect(
	clippy::disallowed_types,
	reason = "OverlayHost bridges the main GraphicsApplication thread and the dedicated editor thread"
)]

use std::sync::{
	Arc,
	atomic::{AtomicBool, Ordering},
	mpsc::{Receiver, Sender, channel},
};
use std::time::Instant;

use crate::accessibility::MotionPreference;
use crate::application::graphics::GraphicsApplication;
use crate::configuration::ConfigurationValue;
use crate::core::execution::thread::Events as AppEvents;
use crate::core::execution::waker::LoopWaker;
use crate::core::factory::{CreateMessage, Factory};
use crate::core::handle::Handle;
use crate::core::messaging::channel::{Channel as _, DefaultChannel};
use crate::core::messaging::listener::{DefaultListener, Listener as _};
use crate::editor::ascii;
use crate::editor::interaction::{gizmo, input, outline};
use crate::editor::kit::theme::{TITLE_FONT, VALUE_FONT};
use crate::editor::shell;
use crate::editor::views::icons::{self, Icons};
use crate::editor::views::preview::{Framing, Stage, Subject};
use crate::ghi::platform::window::{
	AccessibilityEvents, AppEvents as WindowAppEvents, Dialog, DialogId, DialogResult, Event as WindowEvent,
	Events as WindowEvents, FileEvents, FileFilter, WindowId,
};
use crate::input::{ResolvedAction, SeatHandle};
use crate::inspector::{EventSignal, Spawned};
use crate::math::Point;
use crate::rendering::{
	Camera, CloseWindow, Features, Pointer, RenderFeatureId, SetWindowAccessibility, SetWindowFeatures, SetWindowPointer,
	Window,
};
use crate::simulation::space::Transform;
use crate::ui::render_pass::UiOverlay;
use crate::ui::{Interaction, Render, Size, UiInteraction, Vector};

/// Preview subject requested by the editor thread for the engine-side preview stage.
pub(crate) enum PreviewSubject {
	Material(String),
	Mesh(String, crate::math::AABB<resource_management::resources::ModelSpace>),
	Level(String),
}

/// Answer returned to the editor thread when a preview opens on the stage.
pub(crate) struct OpenedPreview {
	pub(crate) slot: usize,
	pub(crate) framing: Framing,
	pub(crate) level: Option<(Spawned, Point)>,
}

/// One event pushed non-blockingly from [`OverlayHost`] (engine tick thread) to [`OverlayClient`] (editor thread).
pub(crate) enum HostEvent {
	/// Window opened or changed layout size / display scale.
	WindowState {
		window: Handle,
		viewport: Size,
		scale: f32,
		main: bool,
	},
	/// The user asked the system to close a resource window, such as with its close button.
	CloseRequested(Handle),
	/// The window drew from the last [`OverlayCommand::PresentUi`], so the next render can follow it. `None` is the main
	/// overlay.
	UiAdopted { window: Option<Handle> },
	/// Motion or text-scale preference changed.
	Preferences { motion: MotionPreference, text_scale: f32 },
	/// Screen reader activated or requested an action on `window`.
	Accessibility {
		window: Handle,
		event: AccessibilityEvents,
	},
	/// A tool asked for an interaction with an element of `window`.
	Interaction {
		window: Handle,
		interaction: Interaction,
	},
	/// Files dragged from another application moved over the main window (`window: None`) or a resource window that takes
	/// files (`Some`), left it, or were dropped on it. The answer to [`OverlayCommand::PickFiles`] is a drop on the
	/// window that asked, so picked files are added just as dropped ones.
	Files { window: Option<Handle>, event: FileEvents },
	/// Assembled fonts updated after async font loading completed.
	FontsLoaded(Vec<(&'static str, Arc<[u8]>)>),
	/// Custom SVG icons updated after async vector loading completed.
	IconsLoaded(Box<[(&'static str, Vector)]>),
	/// Main-screen GPU ASCII pass font metrics or pipeline readiness changed.
	AsciiStatus { em: Size, ready: bool },
	/// Result of an [`OverlayCommand::OpenPreview`] request.
	PreviewOpened {
		token: u64,
		result: Result<OpenedPreview, String>,
	},
	/// Rendered offscreen image handle became ready for preview `slot`.
	PreviewImage { slot: usize, image: crate::ghi::ImageHandle },
	/// Answer to an [`OverlayCommand::PickPreview`] query.
	PreviewPick { query_token: u64, entity: Option<Handle> },
	/// Custom component panel registered by the host application.
	RegisterPanel(shell::Registration),
	/// Application is shutting down; exit the editor thread cleanly.
	Close,
}

/// One command sent non-blockingly from [`OverlayClient`] (editor thread) to [`OverlayHost`] (engine tick thread).
pub(crate) enum OverlayCommand {
	/// Enables or disables input capture and frees or restores the main window's cursor capture.
	SetOpen(bool),
	/// Publishes the latest UI render snapshot to the main overlay (`window: None`) or a resource window (`Some`), which
	/// [`HostEvent::UiAdopted`] answers.
	PresentUi { window: Option<Handle>, render: Render },
	/// Sets the OS cursor pointer shape for `window`.
	SetPointer { window: Handle, pointer: Pointer },
	/// Makes a window, `None` for the main one, capture the cursor or give it back, so a drag that steers the camera has
	/// no end. The main window's only changes while the editor is open.
	CaptureCursor { window: Option<Handle>, captures: bool },
	/// Sends an accessibility tree update for `window`.
	SetAccessibility {
		window: Handle,
		update: crate::ui::accesskit::TreeUpdate,
	},
	/// Copies `text` to the system clipboard.
	SetClipboard(String),
	/// Opens a web page in the user's browser.
	OpenUrl(String),
	/// Asks for files with these extensions in the system's file dialog, or for any files when there are none, answering
	/// with [`HostEvent::Files`] for `window`, the main one or a resource window, once the user picks them.
	PickFiles {
		window: Option<Handle>,
		extensions: Vec<&'static str>,
	},
	/// Opens a dedicated resource window with pre-allocated handle `window`.
	OpenWindow {
		window: Handle,
		title: String,
		extent: [u32; 2],
		/// Whether it opens over the middle of the main window.
		over: bool,
		/// Whether files can be dropped on it, which [`HostEvent::Files`] reports.
		takes_files: bool,
	},
	/// Closes a previously opened resource window.
	CloseWindow(Handle),
	/// Updates the engine's gizmo overlay state for the next frame.
	SetGizmo(gizmo::State),
	/// Outlines `entities` in the view of `camera`, in place of the ones outlined before.
	SetOutline { camera: Option<Handle>, entities: Vec<Handle> },
	/// Updates the engine's main-screen ASCII overlay request for the next frame.
	SetAscii(Option<ascii::Request>),
	/// Opens a material, mesh, or gym level preview on the stage, answering with [`HostEvent::PreviewOpened`].
	OpenPreview {
		token: u64,
		subject: PreviewSubject,
		extent: [u32; 2],
	},
	/// Updates a preview slot's camera transform, optional subject transform, optional camera settings, and pixel extent.
	UpdatePreview {
		slot: usize,
		camera_transform: Transform,
		subject_transform: Option<Transform>,
		camera: Option<Camera>,
		extent: [u32; 2],
	},
	/// Issues a screen scene pick on preview `slot` at `pixel`, answering with [`HostEvent::PreviewPick`].
	PickPreview {
		slot: usize,
		pixel: [u32; 2],
		query_token: u64,
	},
	/// Frees a preview slot and shrinks its render image.
	ClosePreview(usize),
}

/// Client end of the overlay bridge owned exclusively by the dedicated editor thread.
pub(crate) struct OverlayClient {
	pub(crate) actions: input::Actions,
	capturing: Arc<AtomicBool>,
	commands: Sender<OverlayCommand>,
	events: Receiver<HostEvent>,
	actions_rx: Receiver<ResolvedAction>,
	waker: LoopWaker,
	signal: Arc<EventSignal>,
}

impl OverlayClient {
	/// Sends a non-blocking overlay command to the engine host and wakes an idle render-on-demand loop.
	pub(crate) fn send(&self, command: OverlayCommand) {
		let _ = self.commands.send(command);
		self.waker.wake();
	}

	/// Sets whether the editor currently captures game input, updating the atomic flag immediately and notifying the host.
	pub(crate) fn set_open(&self, open: bool) {
		self.capturing.store(open, Ordering::Release);
		self.send(OverlayCommand::SetOpen(open));
	}

	/// Returns whether the editor is currently capturing input.
	pub(crate) fn is_open(&self) -> bool {
		self.capturing.load(Ordering::Acquire)
	}

	/// Drains all currently queued host events without blocking.
	pub(crate) fn drain_events(&self, out: &mut Vec<HostEvent>) {
		out.extend(self.events.try_iter());
	}

	/// Drains all currently queued input actions without blocking.
	pub(crate) fn drain_actions(&self, out: &mut Vec<ResolvedAction>) {
		out.extend(self.actions_rx.try_iter());
	}

	/// Current wakeup generation of the shared event signal.
	pub(crate) fn signal_generation(&self) -> u64 {
		self.signal.generation_raw()
	}

	/// Sleeps until the shared signal advances past `seen` or `deadline` arrives (bounded so UI timers fire on time).
	pub(crate) fn wait(&self, seen: u64, deadline: Instant) {
		self.signal.wait_until(seen, deadline);
	}

	/// Creates a decoupled mock [`OverlayClient`] paired with its host-side channels for headless editor tests.
	#[cfg(test)]
	pub(crate) fn mock(
		signal: Arc<EventSignal>,
	) -> (
		Self,
		Sender<HostEvent>,
		Sender<ResolvedAction>,
		Receiver<OverlayCommand>,
	) {
		use crate::core::standalone;
		use crate::input::{InputCollector, InputSink};

		let mut collector = InputCollector::new();
		let mut sink = InputSink::new(collector.add_sink(), standalone::channel());
		let actions = input::declare_for_test(&mut sink, &collector);
		let (commands_tx, commands_rx) = channel();
		let (events_tx, events_rx) = channel();
		let (actions_tx, actions_rx) = channel();
		let client = Self {
			actions,
			capturing: Arc::new(AtomicBool::new(false)),
			commands: commands_tx,
			events: events_rx,
			actions_rx,
			waker: LoopWaker::default(),
			signal,
		};
		(client, events_tx, actions_tx, commands_rx)
	}
}

/// Per-resource-window host bookkeeping owned by [`OverlayHost`] on the engine thread.
struct HostResourceWindow {
	window: Handle,
	/// The features it opened with.
	features: Features,
	id: Option<WindowId>,
	renders: Factory<Render>,
	overlay: RenderFeatureId<UiOverlay>,
	last_state: Option<(Size, f32)>,
}

/// Engine-side overlay host stepped once per tick via [`GraphicsApplication::add_tick_hook`].
pub(crate) struct OverlayHost {
	commands: Receiver<OverlayCommand>,
	events_tx: Sender<HostEvent>,
	signal: Arc<EventSignal>,
	main_renders: Factory<Render>,
	resource_windows: Vec<HostResourceWindow>,
	windows: DefaultListener<CreateMessage<Window>>,
	main_window: Option<(Handle, Features)>,
	main_window_state: Option<(Size, f32)>,
	last_preferences: Option<(MotionPreference, f32)>,
	window_features: DefaultChannel<SetWindowFeatures>,
	window_pointers: DefaultChannel<SetWindowPointer>,
	window_accessibility: DefaultChannel<SetWindowAccessibility>,
	close_windows: DefaultChannel<CloseWindow>,
	window_events: DefaultListener<WindowEvent>,
	interactions: DefaultListener<UiInteraction>,
	outline_feature: RenderFeatureId<outline::Outline>,
	gizmo_feature: RenderFeatureId<gizmo::Gizmo>,
	ascii_feature: RenderFeatureId<ascii::Ascii>,
	last_ascii_status: Option<(Size, bool)>,
	overlay_feature: RenderFeatureId<UiOverlay>,
	fonts: Vec<(&'static str, Arc<[u8]>)>,
	font_slots: Vec<&'static str>,
	loaded_fonts: Vec<(&'static str, Arc<[u8]>)>,
	font_loader: crate::rendering::resources::loading::LoaderClient<crate::ui::UiFontLoader>,
	icon_assets: Vec<(&'static str, &'static str)>,
	vector_loader: crate::rendering::resources::loading::LoaderClient<crate::ui::UiVectorLoader>,
	icons: Box<[(&'static str, Vector)]>,
	stage: Stage,
	stage_images_sent: Vec<Option<crate::ghi::ImageHandle>>,
	pending_preview_picks: Vec<(Handle, u64)>,
	/// The open file dialog, whose answer [`OverlayCommand::PickFiles`] waits for, and the window that asked for it.
	file_dialog: Option<(DialogId, Option<Handle>)>,
	close_events: DefaultListener<AppEvents>,
	/// Whether the editor is currently open (used to apply editor window features as soon as the main window arrives).
	open: bool,
	closed: bool,
}

impl OverlayHost {
	/// Installs the overlay host onto `app`, returning the decoupled [`OverlayClient`] for the editor thread and a
	/// channel sender for registering custom component panels. When `start_open` is `true`, the editor render pass and
	/// input capture start active immediately.
	pub(crate) fn install(
		app: &mut GraphicsApplication,
		fonts: &[&'static str],
		icons: Icons<'_>,
		start_open: bool,
	) -> (OverlayClient, Sender<HostEvent>) {
		icons::warn_unknown(icons);
		let default_icons = icons::defaults();
		let main_renders = crate::core::standalone::factory();
		let outline_feature = outline::register(app.renderer_mut());
		let gizmo_feature = gizmo::register(app.renderer_mut());
		let ascii_feature = ascii::register(app.renderer_mut());
		let overlay_feature = app.setup_ui_render_pass(None, "editor", &main_renders, &[]);
		app.inspector().update_configuration(
			"render.pass.editor",
			ConfigurationValue::from(if start_open { "enabled" } else { "bypassed" }),
		);

		let signal = app.inspector().event_signal();
		let capturing = Arc::new(AtomicBool::new(start_open));
		let (commands_tx, commands_rx) = channel();
		let (events_tx, events_rx) = channel();
		let (actions_tx, actions_rx) = channel();

		let wake_signal = Arc::clone(&signal);
		let actions = input::install(app, Arc::clone(&capturing), actions_tx, move || wake_signal.notify());

		let mut font_loader = app.spawn_ui_font_loader();
		for &font_id in fonts {
			font_loader.request(font_id.to_string());
		}
		let mut vector_loader = app.spawn_ui_vector_loader();
		for &(_, asset_id) in icons {
			vector_loader.request(asset_id.to_string());
		}

		let panel_tx = events_tx.clone();
		let client = OverlayClient {
			actions,
			capturing,
			commands: commands_tx,
			events: events_rx,
			actions_rx,
			waker: app.waker(),
			signal: Arc::clone(&signal),
		};

		let mut host = Self {
			commands: commands_rx,
			events_tx,
			signal,
			main_renders,
			resource_windows: Vec::new(),
			windows: app.window_factory().listener(),
			main_window: None,
			main_window_state: None,
			last_preferences: None,
			window_features: app.messages().channel(),
			window_pointers: app.messages().channel(),
			window_accessibility: app.messages().channel(),
			close_windows: app.messages().channel(),
			window_events: app.messages().channel::<WindowEvent>().listener(),
			interactions: app.messages().channel::<UiInteraction>().listener(),
			outline_feature,
			gizmo_feature,
			ascii_feature,
			last_ascii_status: None,
			overlay_feature,
			fonts: Vec::new(),
			font_slots: fonts.to_vec(),
			loaded_fonts: Vec::new(),
			font_loader,
			icon_assets: icons.to_vec(),
			vector_loader,
			icons: default_icons,
			stage: Stage::install(app),
			stage_images_sent: Vec::new(),
			pending_preview_picks: Vec::new(),
			file_dialog: None,
			close_events: app.close_listener(),
			open: start_open,
			closed: false,
		};

		app.add_tick_hook(move |app| host.step(app));
		(client, panel_tx)
	}

	/// Advances engine-side overlay synchronization once per tick without ever blocking on the editor thread.
	fn step(&mut self, app: &mut GraphicsApplication) {
		if self.closed {
			return;
		}
		let mut sent_event = false;
		while let Some(event) = self.close_events.read() {
			if event == AppEvents::Close {
				self.closed = true;
				let _ = self.events_tx.send(HostEvent::Close);
				self.signal.notify();
				return;
			}
		}

		sent_event |= self.adopt_assets(app);
		sent_event |= self.follow_windows(app);
		sent_event |= self.drain_commands(app);
		sent_event |= self.step_stage();

		let ascii = app.renderer_mut().render_feature_mut(self.ascii_feature);
		let status = (ascii.em(), ascii.ready());
		if self.last_ascii_status != Some(status) {
			self.last_ascii_status = Some(status);
			let _ = self.events_tx.send(HostEvent::AsciiStatus {
				em: status.0,
				ready: status.1,
			});
			sent_event = true;
		}

		if sent_event {
			self.signal.notify();
		}
	}

	/// Adopts loaded fonts and custom SVG icons from the loading thread and notifies the editor thread.
	fn adopt_assets(&mut self, app: &mut GraphicsApplication) -> bool {
		use crate::rendering::resources::loading::Event as LoadEvent;
		let mut sent = false;

		let mut fonts_changed = false;
		while let Some(event) = self.font_loader.poll() {
			match event {
				LoadEvent::Ready { key, resident } => {
					if let Some(&slot) = self.font_slots.iter().find(|&&slot| slot == key) {
						match self.loaded_fonts.iter_mut().find(|(id, _)| *id == slot) {
							Some((_, bytes)) => *bytes = resident,
							None => self.loaded_fonts.push((slot, resident)),
						}
						fonts_changed = true;
					}
				}
				LoadEvent::Failed { error, .. } => log::error!("{error}"),
			}
		}
		if fonts_changed {
			self.fonts = assemble_fonts(&self.font_slots, &self.loaded_fonts);
			app.renderer_mut()
				.render_feature_mut(self.overlay_feature)
				.set_fonts(&self.fonts);
			app.renderer_mut()
				.render_feature_mut(self.ascii_feature)
				.set_fonts(&self.fonts);
			for resource in &self.resource_windows {
				app.renderer_mut()
					.render_feature_mut(resource.overlay)
					.set_fonts(&self.fonts);
			}
			let _ = self.events_tx.send(HostEvent::FontsLoaded(self.fonts.clone()));
			sent = true;
		}

		let mut icons_changed = false;
		while let Some(event) = self.vector_loader.poll() {
			match event {
				LoadEvent::Ready { key, resident } => {
					for (purpose, icon) in &mut self.icons {
						if (self.icon_assets.iter()).any(|(name, asset)| name == purpose && *asset == key) {
							*icon = resident.clone();
							icons_changed = true;
						}
					}
				}
				LoadEvent::Failed { error, .. } => log::error!("{error}"),
			}
		}
		if icons_changed {
			let _ = self.events_tx.send(HostEvent::IconsLoaded(self.icons.clone()));
			sent = true;
		}
		sent
	}

	/// Applies editor window features (enabling file drops, and capturing the cursor only when the editor `captures` it)
	/// when `open`, or restores the game's original features when closed.
	fn apply_window_features(&self, window: Handle, mut features: Features, open: bool, captures: bool) {
		// Files are only taken while the editor is open, so a game that runs never gets one.
		if open {
			features.insert(Features::FILE_DROPS);
			features.set(Features::CAPTURE_CURSOR, captures);
		}
		self.window_features.send(SetWindowFeatures::new(window, features));
	}

	/// Tracks window creation, resizing, closing, preferences, and accessibility events.
	fn follow_windows(&mut self, app: &GraphicsApplication) -> bool {
		let mut sent = false;
		while let Some(message) = self.windows.read() {
			if self.main_window.is_none() && message.data().camera().is_some() {
				let window = message.handle();
				let features = message.data().features();
				self.main_window = Some((window, features));
				if self.open {
					self.apply_window_features(window, features, true, false);
				}
			}
		}
		for resource in self.resource_windows.iter_mut().filter(|r| r.id.is_none()) {
			resource.id = app.window_id(resource.window);
		}
		let main_window = self.main_window.and_then(|(window, _)| Some((window, app.window_id(window)?)));

		while let Some(event) = self.window_events.read() {
			match event {
				WindowEvent::Accessibility { window: id, event } => {
					let handle = self
						.resource_windows
						.iter()
						.find(|r| r.id == Some(id))
						.map(|r| r.window)
						.or_else(|| main_window.filter(|(_, main)| *main == id).map(|(w, _)| w));
					if let Some(window) = handle {
						let _ = self.events_tx.send(HostEvent::Accessibility { window, event });
						sent = true;
					}
				}
				WindowEvent::Files { window: id, event } => {
					let window = match main_window {
						Some((_, main)) if main == id => Some(None),
						_ => self
							.resource_windows
							.iter()
							.find(|r| r.id == Some(id))
							.map(|r| Some(r.window)),
					};
					if let Some(window) = window {
						let _ = self.events_tx.send(HostEvent::Files { window, event });
						sent = true;
					}
				}
				WindowEvent::App(WindowAppEvents::Dialog { id, result })
					if let Some((_, window)) = self.file_dialog.take_if(|(asked, _)| *asked == id) =>
				{
					match result {
						DialogResult::Files(files) => {
							let event = FileEvents::Dropped(files);
							let _ = self.events_tx.send(HostEvent::Files { window, event });
							sent = true;
						}
						DialogResult::Failed(error) => log::warn!("{error}"),
						_ => {}
					}
				}
				WindowEvent::Window {
					window: id,
					event: WindowEvents::Close,
				} => {
					// The window's interface answers it, once the user said what becomes of the changes made there.
					if let Some(asked) = self.resource_windows.iter().find(|r| r.id == Some(id)) {
						let _ = self.events_tx.send(HostEvent::CloseRequested(asked.window));
						sent = true;
					}
				}
				_ => {}
			}
		}

		while let Some(asked) = self.interactions.read() {
			let window = asked.window();
			let interaction = asked.into_interaction();
			let _ = self.events_tx.send(HostEvent::Interaction { window, interaction });
			sent = true;
		}

		let prefs = (app.motion(), app.text_scale());
		if self.last_preferences != Some(prefs) {
			self.last_preferences = Some(prefs);
			let _ = self.events_tx.send(HostEvent::Preferences {
				motion: prefs.0,
				text_scale: prefs.1,
			});
			sent = true;
		}

		if let Some((window, id)) = main_window
			&& let (Some(viewport), Some(scale)) = (app.layout_size(id), app.ui_scale(id))
			&& self.main_window_state != Some((viewport, scale))
		{
			self.main_window_state = Some((viewport, scale));
			let _ = self.events_tx.send(HostEvent::WindowState {
				window,
				viewport,
				scale,
				main: true,
			});
			sent = true;
		}
		for resource in &mut self.resource_windows {
			let Some(id) = resource.id else { continue };
			let (Some(viewport), Some(scale)) = (app.layout_size(id), app.ui_scale(id)) else {
				continue;
			};
			if resource.last_state != Some((viewport, scale)) {
				resource.last_state = Some((viewport, scale));
				let _ = self.events_tx.send(HostEvent::WindowState {
					window: resource.window,
					viewport,
					scale,
					main: false,
				});
				sent = true;
			}
		}
		sent
	}

	/// Applies all queued commands from the editor thread without blocking.
	fn drain_commands(&mut self, app: &mut GraphicsApplication) -> bool {
		let mut sent = false;
		while let Ok(command) = self.commands.try_recv() {
			match command {
				OverlayCommand::SetOpen(open) => {
					self.open = open;
					if let Some((window, features)) = self.main_window {
						self.apply_window_features(window, features, open, false);
					}
					if open {
						app.actions_mut().1.cancel_seat(SeatHandle::stub());
					}
				}
				OverlayCommand::PresentUi { window, render } => {
					let target = match window {
						None => Some((&mut self.main_renders, self.overlay_feature)),
						Some(window) => self
							.resource_windows
							.iter_mut()
							.find(|resource| resource.window == window)
							.map(|resource| (&mut resource.renders, resource.overlay)),
					};
					if let Some((renders, overlay)) = target {
						renders.create(render);
						// Adopted here and not with the frame, so the editor thread has the whole frame to build the next one.
						app.renderer_mut().render_feature_mut(overlay).adopt();
					}
					// A closed window answers too, so the editor never waits for it.
					let _ = self.events_tx.send(HostEvent::UiAdopted { window });
					sent = true;
				}
				OverlayCommand::SetPointer { window, pointer } => {
					self.window_pointers.send(SetWindowPointer::new(window, pointer));
				}
				OverlayCommand::CaptureCursor { window: None, captures } => {
					if let Some((window, features)) = self.main_window {
						self.apply_window_features(window, features, self.open, captures);
					}
				}
				OverlayCommand::CaptureCursor {
					window: Some(window),
					captures,
				} => {
					// It may have closed during the drag.
					if let Some(resource) = self.resource_windows.iter().find(|resource| resource.window == window) {
						let mut features = resource.features;
						features.set(Features::CAPTURE_CURSOR, captures);
						self.window_features.send(SetWindowFeatures::new(window, features));
					}
				}
				OverlayCommand::SetAccessibility { window, update } => {
					self.window_accessibility
						.send(SetWindowAccessibility::new(window, update));
				}
				OverlayCommand::OpenUrl(url) => {
					if let Err(error) = crate::ghi::platform::open_url(&url) {
						log::warn!("{error}");
					}
				}
				// The dialog that's open already asks for the file.
				OverlayCommand::PickFiles { .. } if self.file_dialog.is_some() => {}
				OverlayCommand::PickFiles { window, extensions } => {
					let filter = FileFilter {
						name: "Assets",
						extensions: &extensions,
					};
					let dialog = Dialog::Open {
						title: "Import assets",
						directory: None,
						filters: if extensions.is_empty() { &[] } else { &[filter] },
						multiple: true,
						folders: false,
					};
					match app.renderer_mut().open_dialog(&dialog) {
						Ok(id) => self.file_dialog = Some((id, window)),
						Err(error) => log::warn!("{error}"),
					}
				}
				OverlayCommand::SetClipboard(text) => {
					if let Err(error) = app.renderer_mut().set_clipboard_text(&text) {
						log::warn!("{error}");
					}
				}
				OverlayCommand::OpenWindow {
					window,
					title,
					extent,
					over,
					takes_files,
				} => {
					let rect = utils::Extent::rectangle(extent[0], extent[1]);
					let mut opened = Window::new(&title, rect)
						.with_feature(Features::DECORATIONS)
						.with_feature(Features::ASKS_TO_CLOSE);
					if takes_files {
						opened = opened.with_feature(Features::FILE_DROPS);
					}
					if let Some((main, _)) = self.main_window.filter(|_| over) {
						opened = opened.opening_over(main);
					}
					let features = opened.features();
					app.window_factory().derive(window, opened);
					let renders = crate::core::standalone::factory();
					let overlay = app.setup_ui_render_pass(Some(window), "editor window", &renders, &self.fonts);
					self.resource_windows.push(HostResourceWindow {
						window,
						features,
						id: None,
						renders,
						overlay,
						last_state: None,
					});
				}
				OverlayCommand::CloseWindow(window) => {
					self.resource_windows.retain(|r| r.window != window);
					self.close_windows.send(CloseWindow::new(window));
				}
				OverlayCommand::SetGizmo(state) => {
					app.renderer_mut().render_feature_mut(self.gizmo_feature).show(&state);
				}
				OverlayCommand::SetOutline { camera, entities } => {
					let renderer = app.renderer_mut();
					renderer.mark_entities(&entities);
					renderer
						.render_feature_mut(self.outline_feature)
						.show(camera.filter(|_| !entities.is_empty()));
				}
				OverlayCommand::SetAscii(request) => {
					app.renderer_mut().render_feature_mut(self.ascii_feature).ask(request);
				}
				OverlayCommand::OpenPreview { token, subject, extent } => {
					let result = match subject {
						PreviewSubject::Material(id) => {
							let slot = self.stage.open(app, Subject::Material(&id), extent);
							let framing = self.stage.framing_of(slot).expect("newly opened slot has framing");
							Ok(OpenedPreview {
								slot,
								framing,
								level: None,
							})
						}
						PreviewSubject::Mesh(id, bounds) => {
							let slot = self.stage.open(app, Subject::Mesh(&id, bounds), extent);
							let framing = self.stage.framing_of(slot).expect("newly opened slot has framing");
							Ok(OpenedPreview {
								slot,
								framing,
								level: None,
							})
						}
						PreviewSubject::Level(source) => self.stage.open_level(app, &source, extent).map(|(slot, spawned, origin)| {
							let framing = self.stage.framing_of(slot).expect("newly opened level slot has framing");
							OpenedPreview {
								slot,
								framing,
								level: Some((spawned, origin)),
							}
						}),
					};
					if let Ok(opened) = &result
						&& self.stage_images_sent.len() <= opened.slot
					{
						self.stage_images_sent.resize(opened.slot + 1, None);
					}
					let _ = self.events_tx.send(HostEvent::PreviewOpened { token, result });
					sent = true;
				}
				OverlayCommand::UpdatePreview {
					slot,
					camera_transform,
					subject_transform,
					camera,
					extent,
				} => {
					self.stage
						.update_slot(slot, camera_transform, subject_transform, camera, extent);
				}
				OverlayCommand::PickPreview {
					slot,
					pixel,
					query_token,
				} => {
					let query = self.stage.ask(slot, pixel);
					self.pending_preview_picks.push((query, query_token));
				}
				OverlayCommand::ClosePreview(slot) => {
					self.stage.close(slot);
				}
			}
		}
		sent
	}

	/// Adopts newly ready preview images and completed preview screen picks and forwards them to the editor thread.
	fn step_stage(&mut self) -> bool {
		let mut sent = false;
		self.stage.adopt();
		for (slot, last_sent) in self.stage_images_sent.iter_mut().enumerate() {
			let current = self.stage.image(slot);
			if current != *last_sent {
				*last_sent = current;
				if let Some(image) = current {
					let _ = self.events_tx.send(HostEvent::PreviewImage { slot, image });
					sent = true;
				}
			}
		}
		for (query, entity) in self.stage.answered() {
			if let Some(index) = self.pending_preview_picks.iter().position(|(q, _)| *q == query) {
				let (_, query_token) = self.pending_preview_picks.swap_remove(index);
				let _ = self.events_tx.send(HostEvent::PreviewPick { query_token, entity });
				sent = true;
			}
		}
		sent
	}
}

/// Assembles loaded font bytes in `slots` order, followed by the names the editor asks for them by: [`VALUE_FONT`] for
/// the second and [`TITLE_FONT`] for the third, or for the first where the game gives no such font.
fn assemble_fonts(slots: &[&'static str], loaded: &[(&'static str, Arc<[u8]>)]) -> Vec<(&'static str, Arc<[u8]>)> {
	let mut typefaces: Vec<(&'static str, Arc<[u8]>)> = slots
		.iter()
		.filter_map(|slot| {
			loaded
				.iter()
				.find(|(id, _)| id == slot)
				.map(|(_, data)| (*slot, data.clone()))
		})
		.collect();
	for (index, name) in [(1, VALUE_FONT), (2, TITLE_FONT)] {
		let slot = slots.get(index).or(slots.first());
		if let Some(slot) = slot
			&& let Some((_, data)) = loaded.iter().find(|(id, _)| id == slot)
		{
			typefaces.push((name, data.clone()));
		}
	}
	typefaces
}
