//! In-game level editor installed via [`install`] and stepped per tick with [`Editor::frame`] over the game's frame.
//! Edits scenes through the inspector protocol with layered modes (scene, gizmo, palette, resource windows, fly camera); see [Edit a level in the running game](/docs/use/editor).

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

mod choosing;
mod create;
mod gym;
mod interaction;
mod kit;
mod preparing;
mod saving;
mod scene;
mod shell;
mod thumbnails;
pub mod views;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub use shell::Shell;
pub use shell::{Button, Label, Panel};
pub use views::icons::Icons;

use resource_management::asset::Asset;

use crate::accessibility::MotionPreference;
use crate::application::graphics::GraphicsApplication;
use crate::configuration::{ConfigurationEventId, ConfigurationUpdateState, ConfigurationValue};
use crate::core::Creator as _;
use crate::core::messaging::channel::{Channel as _, DefaultChannel};
use crate::core::messaging::listener::{DefaultListener, Listener as _};
use crate::core::messaging::message::DeleteMessage;
use crate::core::{
	factory::{CreateMessage, Factory},
	handle::Handle,
};
use crate::editor::interaction::history::{Action, Operation};
use crate::editor::views::layers::Layer;
use crate::gameplay::level::level_entity_handle_from_root;
use crate::ghi::platform::window::{Event, Events};
use crate::input::{ActionPhase, ResolvedAction, SeatHandle, Value};
use crate::inspector::{CAMERA_UPDATE_MESSAGE_TYPE, DELETE_MESSAGE_TYPE, InspectedEntity, TRANSFORMATION_UPDATE_MESSAGE_TYPE};
use crate::math::{Point, Vector};
use crate::rendering::{
	Camera, CloseWindow, Features, ScreenSceneHit, ScreenSceneQuery, SetWindowCamera, SetWindowAccessibility, SetWindowFeatures, SetWindowPointer,
	Window,
};
use crate::simulation::physics::{RayQuery, RayQueryResponse};
use crate::simulation::space::Transform;
use crate::simulation::space::transform::TransformationUpdate;
use crate::ui::layout::engine::Engine;
use crate::ui::{Key, Render, RenderRevision, Size, UiPoint, UiVector};

/// The size a resource window opens at, in points.
const RESOURCE_WINDOW: [u32; 2] = [1100, 720];

/// Separate window for editing one resource (material graph, variant, mesh, or texture) beside the game.
struct ResourceWindow {
	/// The handle the window was created with.
	window: Handle,
	/// The window's native id, which its events carry, once the renderer opened it.
	id: Option<crate::ghi::platform::window::WindowId>,
	/// The asset the window shows, such as `materials/floor.bemx`.
	asset: String,
	/// Lays out the window's interface, from its own [`Shell`].
	engine: Engine<Shell>,
	/// Where the window's renders go to its own UI render pass.
	renders: Factory<Render>,
	/// The window's UI overlay feature, updated when async-loaded fonts arrive.
	overlay: crate::rendering::RenderFeatureId<crate::ui::render_pass::UiOverlay>,
	/// The window size of the last evaluation and the revision of the last render sent; see [`present`].
	published: Option<(Size, RenderRevision)>,
	/// The stage slot the window's main panel shows, while it previews a mesh or material.
	preview: Option<usize>,
	/// Whether assistive technology reads the window, so its interface sends accessibility updates.
	accessible: bool,
}

/// How often the editor asks the inspector for the scene, the same rate the console refreshes at.
const SCENE_POLL: Duration = Duration::from_millis(250);

/// In-game editor overlay; create with [`install`] before the first window and step each tick via [`Editor::frame`].
pub struct Editor {
	/// Lays out the editor's panels from the [`Shell`] state.
	engine: Engine<Shell>,
	/// Where the editor's renders go to its own UI render pass.
	renders: Factory<Render>,
	/// Last evaluated size and sent render revision so idle or unchanged UIs skip work; see [`present`].
	published: Option<(Size, RenderRevision)>,
	/// The editor's actions, which its input layer resolves before the game's.
	actions: interaction::input::Actions,
	/// What the input layer resolved, and whether it takes the game's input.
	layer: Rc<RefCell<interaction::input::Layer>>,
	/// The resolved actions this frame reads, swapped with the layer's so neither list allocates again.
	resolved: Vec<ResolvedAction>,
	/// The game's windows as they open, so the editor learns which window to free the cursor of.
	windows: DefaultListener<CreateMessage<Window>>,
	/// The game's window and the features it opened with, once it opened.
	window: Option<(Handle, Features)>,
	window_features: DefaultChannel<SetWindowFeatures>,
	/// The pointer shapes the editor's interfaces ask their windows to show.
	window_pointers: DefaultChannel<SetWindowPointer>,
	/// The accessibility tree updates the editor's interfaces send their windows.
	window_accessibility: DefaultChannel<SetWindowAccessibility>,
	/// Whether assistive technology reads the game's window, so the editor's interface sends accessibility updates.
	accessible: bool,
	/// Resizes, so the editor lays out at the window's size.
	window_events: DefaultListener<Event>,
	/// When the editor last read the scene from the inspector, or `None` before the first read.
	polled: Option<Instant>,
	/// Every entity the inspector reported in that read, which the scene search runs over.
	entities: Vec<InspectedEntity>,
	/// The search the overview's rows were last found for.
	searched: String,
	/// The query of the last click on the game view, whose hit becomes the selection.
	picking: Option<Handle>,
	/// The renderer's answers to screen scene queries.
	hits: DefaultListener<CreateMessage<ScreenSceneHit>>,
	/// Gizmo draw state and last-drawn view, published once per frame via `gizmo_feature`.
	gizmo: interaction::gizmo::State,
	gizmo_feature: crate::rendering::RenderFeatureId<interaction::gizmo::Gizmo>,
	/// The entity being dragged with the gizmo, and the drag.
	drag: Option<(Handle, interaction::gizmo::Drag)>,
	/// Where the pointer last was, in normalized window coordinates.
	pointer: UiPoint,
	/// The keys held down, which every key's press and release updates through [`Self::press`].
	held: interaction::bindings::Held,
	/// Whether the editor closed and its pass keeps drawing for the scene drawer to leave.
	closing: bool,
	/// The operations an undo or redo still has to apply.
	applying: Vec<Operation>,
	/// What the editor changed in the game, to undo and redo.
	history: interaction::history::History,
	/// What the editor changed since the last save, and the levels it saves into.
	saving: saving::Saving,
	/// The palette result the pointer pressed, until it leaves the palette or is released.
	palette_press: Option<usize>,
	/// What the palette was last used for, newest first, by label and kind, which it lists first when it opens.
	recent: Vec<(String, views::palette::Kind)>,
	/// Reads the thumbnails the palette shows beside its resources, off the frame.
	thumbnails: thumbnails::ThumbnailLoader,
	/// The picked assets that still load or bake, off the frame.
	preparing: preparing::Preparing,
	/// The settings the palette asked the game to change, by event, until their systems answer.
	settings: Vec<(ConfigurationEventId, String)>,
	/// The physics world's answers to the carried mesh's ray queries.
	rays: DefaultListener<CreateMessage<RayQueryResponse>>,
	/// The number of the last log record the editor read, so it reads each warning and error once.
	log_seen: u64,
	/// The material graphs and textures open in windows of their own.
	resources: Vec<ResourceWindow>,
	/// Closes resource windows.
	close_windows: DefaultChannel<CloseWindow>,
	/// The camera the editor flies, once it first flew; it stays out of the scene list.
	camera: Option<Handle>,
	/// The editor camera's flight, and the game's camera it took over from, while the game window shows the editor's.
	flight: Option<(interaction::fly::Fly, Handle)>,
	/// How fast the editor's camera flies, as a factor of its starting speed, which a scroll over the scene sets.
	speed: f32,
	/// The editor camera's vertical field of view an Alt+scroll set, or `None` to see as wide as the game's camera.
	fov: Option<math::Degrees>,
	/// The push the fly keys held this frame: right, up, and forward.
	thrust: [f32; 3],
	/// How far the right-button drag moved this frame, in normalized window coordinates, which turns the camera.
	turned: [f32; 2],
	/// Where the right-button drag last was, while it turns the camera.
	look: Option<UiPoint>,
	/// When the editor camera last moved, to move it on by the time since.
	flown: Option<Instant>,
	/// Switches the game window between the game's camera and the editor's.
	window_cameras: DefaultChannel<SetWindowCamera>,
	/// Where resource windows preview meshes and materials, apart from the game's world.
	stage: views::preview::Stage,
	/// Shared font files (with [`kit::theme::VALUE_FONT`] alias) reused by every resource window; see `ui::Fonts`.
	fonts: Vec<(&'static str, Arc<[u8]>)>,
	/// The editor's UI overlay feature, updated when async-loaded fonts arrive.
	overlay: crate::rendering::RenderFeatureId<crate::ui::render_pass::UiOverlay>,
	/// Requested font asset IDs in slot order (0 = label/default, 1 = value).
	font_slots: Vec<&'static str>,
	/// Loaded font bytes by asset ID, assembled in `font_slots` order whenever a font finishes loading.
	loaded_fonts: Vec<(&'static str, Arc<[u8]>)>,
	/// Loads the editor's font assets on the application's loading thread.
	font_loader: crate::rendering::resources::loading::LoaderClient<crate::ui::UiFontLoader>,
	/// Requested `(purpose, asset_id)` icon overrides loaded asynchronously on the loading thread.
	icon_assets: Vec<(&'static str, &'static str)>,
	/// Loads the editor's custom SVG icon assets on the application's loading thread.
	vector_loader: crate::rendering::resources::loading::LoaderClient<crate::ui::UiVectorLoader>,
	/// The icons the editor draws, the game's over the editor's own, which every resource window draws too.
	icons: Box<[(&'static str, crate::ui::Vector)]>,
}

/// Assembles loaded font bytes in `slots` order and appends the [`kit::theme::VALUE_FONT`] alias (slot 1 or slot 0).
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
	let value_slot = slots.get(1).or(slots.first());
	if let Some(value_slot) = value_slot
		&& let Some((_, values)) = loaded.iter().find(|(id, _)| id == value_slot)
	{
		typefaces.push((kit::theme::VALUE_FONT, values.clone()));
	}
	typefaces
}

/// Installs the editor over `app` (starts closed); call after game render passes and before the first window or deferred tasks thread so its pass draws last.
/// `fonts` names label/value font asset IDs and `icons` names `(purpose, asset_id)` SVG overrides; both load asynchronously on the loading thread.
pub fn install(app: &mut GraphicsApplication, viewport: Size, fonts: &[&'static str], icons: Icons<'_>) -> Editor {
	let _span = tracing::debug_span!("Editor::install").entered();
	views::icons::warn_unknown(icons);
	let default_icons = views::icons::merged(&[]);
	let renders = crate::core::standalone::factory();
	// The gizmo draws over the game's frame, and the editor's panels over the gizmo.
	let gizmo_feature = interaction::gizmo::register(app.renderer_mut());
	let overlay = app.setup_ui_render_pass(None, "editor", &renders, &[]);
	// A closed editor costs nothing: its pass forwards the frame unchanged.
	app.inspector()
		.update_configuration("render.pass.editor", ConfigurationValue::from("bypassed"));
	let (actions, layer) = interaction::input::install(app);

	let mut font_loader = app.spawn_ui_font_loader();
	for &font_id in fonts {
		font_loader.request(font_id.to_string());
	}
	let mut vector_loader = app.spawn_ui_vector_loader();
	for &(_, asset_id) in icons {
		vector_loader.request(asset_id.to_string());
	}

	let mut engine = Engine::with_context(Shell::new(viewport, default_icons.clone()));
	engine.set_waker(app.waker().into());
	engine.mount(async |root| shell::shell(root).await);

	Editor {
		engine,
		renders,
		published: None,
		actions,
		layer,
		resolved: Vec::new(),
		windows: app.window_factory().listener(),
		window: None,
		window_features: app.messages().channel(),
		window_pointers: app.messages().channel(),
		window_accessibility: app.messages().channel(),
		accessible: false,
		window_events: app.messages().channel::<Event>().listener(),
		polled: None,
		entities: Vec::new(),
		searched: String::new(),
		picking: None,
		hits: app.world().factory::<ScreenSceneHit>().listener(),
		gizmo: interaction::gizmo::State::default(),
		gizmo_feature,
		drag: None,
		pointer: UiPoint::new(0.0, 0.0),
		held: interaction::bindings::Held::default(),
		closing: false,
		applying: Vec::new(),
		history: interaction::history::History::default(),
		saving: saving::Saving::new(app),
		palette_press: None,
		recent: Vec::new(),
		thumbnails: thumbnails::ThumbnailLoader::default(),
		preparing: preparing::Preparing::default(),
		settings: Vec::new(),
		rays: app.world().factory::<RayQueryResponse>().listener(),
		// What was logged before the editor existed isn't news.
		log_seen: crate::core::log_capture::revision(),
		resources: Vec::new(),
		close_windows: app.messages().channel(),
		camera: None,
		flight: None,
		speed: 1.0,
		fov: None,
		thrust: [0.0; 3],
		turned: [0.0; 2],
		look: None,
		flown: None,
		window_cameras: app.messages().channel(),
		stage: views::preview::Stage::install(app),
		fonts: Vec::new(),
		overlay,
		font_slots: fonts.to_vec(),
		loaded_fonts: Vec::new(),
		font_loader,
		icon_assets: icons.to_vec(),
		vector_loader,
		icons: default_icons,
	}
}

/// Evaluates `engine` when due ([`Engine::next_tick`]) or resized, sending pointer, accessibility, and changed render updates so idle UIs cost nothing.
fn present(
	engine: &mut Engine<Shell>,
	window: Option<Handle>,
	pointers: &DefaultChannel<SetWindowPointer>,
	accessibility: Option<&DefaultChannel<SetWindowAccessibility>>,
	renders: &mut Factory<Render>,
	published: &mut Option<(Size, RenderRevision)>,
	frame_allocator: &bumpalo::Bump,
) {
	let viewport = engine.ctx().viewport;
	let due = engine.next_tick().is_some_and(|tick| tick <= Instant::now());
	if !due && published.is_some_and(|(size, _)| size == viewport) {
		return;
	}
	engine.evaluate(viewport, frame_allocator);
	if let Some(window) = window
		&& let Some(pointer) = engine.take_pointer_change()
	{
		pointers.send(SetWindowPointer::new(window, pointer));
	}
	if let (Some(window), Some(accessibility)) = (window, accessibility)
		&& let Some(update) = engine.accessibility_update(window_transform(engine))
	{
		accessibility.send(SetWindowAccessibility::new(window, update));
	}
	let render = engine.render();
	if published.is_none_or(|(_, revision)| revision != render.revision()) {
		renders.create(render.clone());
	}
	*published = Some((viewport, render.revision()));
}

/// Handles assistive-tech activation (sending the full tree; [`present`] sends diffs after) and action requests.
fn answer_accessibility(
	engine: &mut Engine<Shell>,
	window: Handle,
	event: crate::ghi::platform::window::AccessibilityEvents,
	accessible: &mut bool,
	channel: &DefaultChannel<SetWindowAccessibility>,
) {
	match event {
		crate::ghi::platform::window::AccessibilityEvents::Activated => {
			*accessible = true;
			let tree = engine.accessibility_tree(window_transform(engine));
			channel.send(SetWindowAccessibility::new(window, tree));
		}
		crate::ghi::platform::window::AccessibilityEvents::Action(request) => engine.accessibility_action(request),
	}
}

/// Maps the shell's layout units to its window's pixels.
fn window_transform(engine: &Engine<Shell>) -> crate::ui::accesskit::Affine {
	crate::ui::accesskit::Affine::scale(engine.ctx().scale.into())
}

impl Editor {
	/// Registers a custom [`Panel`] shown in registration order at the bottom of the entity panel while an entity with `T` is selected.
	/// Register its inspector channels via [`DefaultInspector::register_message`](crate::inspector::DefaultInspector::register_message) and [`DefaultInspector::watch_property`](crate::inspector::DefaultInspector::watch_property).
	pub fn panel<T: 'static>(&mut self, title: &'static str, panel: impl AsyncFn(&mut Panel<'_>) + 'static) {
		let panel = Rc::new(panel);
		let mount: shell::Mount = Rc::new(move |ctx, entity| {
			let panel = Rc::clone(&panel);
			Box::pin(async move { panel(&mut Panel::new(ctx, entity)).await })
		});
		self.engine.ctx_mut().panels.push(shell::Registration {
			component: std::any::type_name::<T>(),
			title,
			mount,
		});
	}

	/// Steps editor input, scene polling, gizmo/camera updates, and UI rendering for this tick.
	pub fn frame(&mut self, app: &mut GraphicsApplication) {
		self.adopt_assets(app);
		while let Some(message) = self.windows.read() {
			// The editor frees the cursor of the game's first window.
			if self.window.is_none() {
				self.window = Some((message.handle(), message.data().features()));
				self.engine.ctx_mut().game_camera = message.data().camera().copied();
			}
		}
		// A resource window's native id is known once the renderer opened it, which window events name it by.
		for resource in self.resources.iter_mut().filter(|resource| resource.id.is_none()) {
			resource.id = app.window_id(resource.window);
		}
		let main_window = self.window.and_then(|(window, _)| Some((window, app.window_id(window)?)));
		while let Some(event) = self.window_events.read() {
			if let Event::Accessibility { window: id, event } = event {
				match self.resources.iter_mut().find(|resource| resource.id == Some(id)) {
					Some(resource) => answer_accessibility(
						&mut resource.engine,
						resource.window,
						event,
						&mut resource.accessible,
						&self.window_accessibility,
					),
					None => {
						if let Some((window, _)) = main_window.filter(|(_, main)| *main == id) {
							answer_accessibility(&mut self.engine, window, event, &mut self.accessible, &self.window_accessibility);
						}
					}
				}
				continue;
			}
			let Event::Window { window: id, event } = event else {
				continue;
			};
			let resource = self.resources.iter().position(|resource| resource.id == Some(id));
			// The application closed the window already; the editor lets go of what drew in it.
			if let (Events::Close, Some(index)) = (event, resource) {
				let resource = self.resources.remove(index);
				self.release(&resource);
			}
		}

		self.follow_windows(app);
		self.saving.follow();
		self.finish_save();
		// Post last frame's shell edits before this frame's input so a pointer release ends the gesture after its final edit.
		self.post_edit(app);
		// The list is taken out while it's read, since a toggle needs the whole editor, and put back to keep its storage.
		let mut resolved = std::mem::take(&mut self.resolved);
		std::mem::swap(&mut resolved, &mut self.layer.borrow_mut().resolved);
		let open = self.layer.borrow().open;
		for action in resolved.drain(..) {
			if action.action == self.actions.toggle {
				if action.value == Value::Bool(true) {
					self.toggle(app);
				}
				continue;
			}
			// A closed editor shows nothing, so it ignores the pointer.
			if !open {
				continue;
			}
			// A resource window's input acts on its own engine, which takes the main engine's place while it's handled.
			match self
				.resources
				.iter()
				.position(|resource| Some(resource.window) == action.window)
			{
				Some(index) => {
					std::mem::swap(&mut self.engine, &mut self.resources[index].engine);
					self.act(app, action, false);
					std::mem::swap(&mut self.engine, &mut self.resources[index].engine);
				}
				None => self.act(app, action, true),
			}
		}

		self.resolved = resolved;
		self.sync_open(app);

		let polled = self.poll_scene(app);
		self.find_shown(polled);
		self.adopt_hits();
		self.report_settings(app);
		self.adopt_prepared(app);
		self.toast_log();
		self.move_carry(app);
		self.fly_camera(app);
		if self.engine.ctx().place_gym {
			self.engine.ctx_mut().place_gym = false;
			self.place_from_gym(app);
		}
		self.show_gym();
		self.place_gizmo();
		self.publish_drag();
		// The pass draws what the editor decided this frame, and reports the view it drew through for the next.
		self.gizmo.view = app.renderer_mut().render_feature_mut(self.gizmo_feature).show(&self.gizmo);

		present(
			&mut self.engine,
			self.window.map(|(window, _)| window),
			&self.window_pointers,
			self.accessible.then_some(&self.window_accessibility),
			&mut self.renders,
			&mut self.published,
			app.frame_allocator(),
		);
		self.step_resources(app);
		self.show_thumbnails(app);
	}

	/// Adopts editor fonts and custom SVG icons finished by the loading thread since the previous tick.
	fn adopt_assets(&mut self, app: &mut GraphicsApplication) {
		use crate::rendering::resources::loading::Event as LoadEvent;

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
			self.engine.set_fonts(&self.fonts);
			self.published = None;
			app.renderer_mut()
				.render_feature_mut(self.overlay)
				.set_fonts(&self.fonts);
			for resource in &mut self.resources {
				resource.engine.set_fonts(&self.fonts);
				resource.published = None;
				app.renderer_mut()
					.render_feature_mut(resource.overlay)
					.set_fonts(&self.fonts);
			}
		}

		let mut icons_changed = false;
		let mut merged_icons = None;
		while let Some(event) = self.vector_loader.poll() {
			match event {
				LoadEvent::Ready { key, resident } => {
					for &(purpose, asset_id) in &self.icon_assets {
						if asset_id != key {
							continue;
						}
						let list = merged_icons.get_or_insert_with(|| self.icons.to_vec());
						match list.iter_mut().find(|(name, _)| *name == purpose) {
							Some((_, existing)) => *existing = resident.clone(),
							None => list.push((purpose, resident.clone())),
						}
						icons_changed = true;
					}
				}
				LoadEvent::Failed { error, .. } => log::error!("{error}"),
			}
		}
		if icons_changed && let Some(list) = merged_icons {
			self.icons = list.into_boxed_slice();
			self.engine.ctx_mut().icons = self.icons.clone();
			self.published = None;
			for resource in &mut self.resources {
				resource.engine.ctx_mut().icons = self.icons.clone();
				resource.published = None;
			}
		}
	}

	/// Requests missing thumbnails for every open palette and forwards arrived pixels to each shell (clearing when closed).
	fn show_thumbnails(&mut self, app: &GraphicsApplication) {
		let mut arrived = Vec::new();
		self.thumbnails.receive(|id| arrived.push(id.to_owned()));
		let loader = &mut self.thumbnails;
		let engines = std::iter::once(&mut self.engine).chain(self.resources.iter_mut().map(|resource| &mut resource.engine));
		for engine in engines {
			let Some(palette) = engine.ctx().layers.palette() else {
				if !engine.ctx().thumbnails.is_empty() {
					engine.ctx_mut().thumbnails.clear();
				}
				continue;
			};
			// The IDs are copied out, since handing a shell its thumbnails needs it mutably.
			let ids: Vec<String> = (palette.results.iter())
				.filter(|entry| entry.has_thumbnail())
				.map(|entry| entry.label.clone())
				.collect();
			let mut changed = false;
			for id in ids {
				loader.want(app.inspector(), &id);
				let missing = !engine.ctx().thumbnails.contains_key(&id);
				if (missing || arrived.contains(&id))
					&& let Some(pixels) = loader.pixels(&id)
				{
					engine.ctx_mut().thumbnails.insert(id, pixels.clone());
					changed = true;
				}
			}
			if changed {
				engine.ctx_mut().thumbnail_revision += 1;
			}
		}
	}

	/// Persists edits, updates previews, and presents each resource window; closes any whose layers emptied or when the editor closes.
	fn step_resources(&mut self, app: &mut GraphicsApplication) {
		self.stage.adopt();
		let open = self.engine.ctx().layers.open();
		let mut index = 0;
		while index < self.resources.len() {
			if !open || !self.resources[index].engine.ctx().layers.open() {
				let resource = self.resources.remove(index);
				self.close_windows.send(CloseWindow::new(resource.window));
				self.release(&resource);
				continue;
			}
			// Saving reads the window's own shell, which takes the main engine's place while it's written.
			std::mem::swap(&mut self.engine, &mut self.resources[index].engine);
			self.save_graph(app);
			self.edit_texture(app);
			self.edit_variant(app);
			if let Some(scope) = self.engine.ctx_mut().ask_palette.take() {
				self.open_palette(app, scope);
			}
			std::mem::swap(&mut self.engine, &mut self.resources[index].engine);

			let resource = &mut self.resources[index];
			if resource.engine.ctx().copy.is_some()
				&& let Some(text) = resource.engine.ctx_mut().copy.take()
				&& let Err(error) = app.renderer_mut().set_clipboard_text(&text)
			{
				log::warn!("{error}");
			}
			// Only mutate the shell when preview input or stage state changed, keeping idle reactive components asleep.
			if let Some(slot) = resource.preview {
				let shell = resource.engine.ctx();
				let (turn, zoom) = if shell.turn.is_some() || shell.zoom != 0.0 {
					let shell = resource.engine.ctx_mut();
					(shell.turn.take(), std::mem::take(&mut shell.zoom))
				} else {
					(None, 0.0)
				};
				let shell = resource.engine.ctx();
				self.stage.steer(slot, turn, zoom);
				self.stage.show_level(slot, shell.detail_level);
				let viewport = [shell.viewport.x(), shell.viewport.y()];
				let room = shell::open_room(viewport[0], shell.drawer_shown, shell.drawers);
				// The drawers make room while the subject is zoomed wider than the room between them.
				let width = self.stage.present(slot, viewport, shell.scale, (room[0] + room[1]) * 0.5);
				let open = shell::fits(width, viewport[0], shell.drawers);
				let image = self.stage.image(slot);
				if (open, image) != (shell.drawer_open, shell.preview) {
					let shell = resource.engine.ctx_mut();
					(shell.drawer_open, shell.preview) = (open, image);
				}
			}
			present(
				&mut resource.engine,
				Some(resource.window),
				&self.window_pointers,
				resource.accessible.then_some(&self.window_accessibility),
				&mut resource.renders,
				&mut resource.published,
				app.frame_allocator(),
			);
			index += 1;
		}
	}

	/// Frees the stage slot a closed resource window previewed in, for the next preview.
	fn release(&mut self, resource: &ResourceWindow) {
		if let Some(slot) = resource.preview {
			self.stage.close(slot);
		}
	}

	/// Opens `layer` (and optional preview `subject`) in a dedicated window titled `id`, deduplicating already-open assets.
	fn open_resource(
		&mut self,
		app: &mut GraphicsApplication,
		id: &str,
		layer: Layer,
		subject: Option<views::preview::Subject>,
	) {
		if self.resources.iter().any(|resource| resource.asset == id) {
			return;
		}
		let extent = utils::Extent::rectangle(RESOURCE_WINDOW[0], RESOURCE_WINDOW[1]);
		let window = app
			.window_factory()
			.create(Window::new(id, extent).with_feature(Features::DECORATIONS));
		let renders = crate::core::standalone::factory();
		let overlay = app.setup_ui_render_pass(Some(window), "editor window", &renders, &self.fonts);
		// The window reports its size in pixels once it opens, which replaces this first guess.
		let mut shell = Shell::new(Size::new(RESOURCE_WINDOW[0], RESOURCE_WINDOW[1]), self.icons.clone());
		shell.layers.push(layer);
		let mut engine = Engine::with_context(shell).with_fonts(&self.fonts);
		engine.set_waker(app.waker().into());
		engine.mount(async |root| shell::window(root).await);
		let preview = subject.map(|subject| self.stage.open(app, subject, RESOURCE_WINDOW));
		self.resources.push(ResourceWindow {
			window,
			id: None,
			asset: id.to_owned(),
			engine,
			renders,
			overlay,
			published: None,
			preview,
			accessible: false,
		});
	}

	/// Dispatches one resolved action to `self.engine`; gizmo grabbing and scene picking only apply when `scene` is the main window.
	fn act(&mut self, app: &mut GraphicsApplication, action: ResolvedAction, scene: bool) {
		let handle = action.action;
		let repeat = action.phase == ActionPhase::Repeated;
		if let (Value::Bool(down), Some(key)) = (action.value, self.actions.key(handle)) {
			self.press(app, key, down, repeat, scene);
			return;
		}
		match action.value {
			// The keys and the right-button drag fly the editor's camera while nothing over the scene takes them.
			Value::Vector3(push) if handle == self.actions.fly => {
				if scene && self.flies() {
					self.thrust = [push.x, push.y, push.z];
				}
			}
			Value::Vector2(v) if handle == self.actions.look => {
				let pointer = UiPoint::new(v.x, v.y);
				match action.phase {
					ActionPhase::Started => self.look = (scene && self.flies()).then_some(pointer),
					ActionPhase::Updated => {
						if let Some(last) = self.look.replace(pointer) {
							self.turned[0] += pointer.x - last.x;
							self.turned[1] += pointer.y - last.y;
						}
					}
					ActionPhase::Ended | ActionPhase::Cancelled => self.look = None,
					// A pointer never repeats.
					ActionPhase::Repeated => {}
				}
			}
			Value::Vector2(v) if handle == self.actions.drag => {
				let pointer = UiPoint::new(v.x, v.y);
				if scene {
					// What one press changes, until its release, is one step to undo.
					match action.phase {
						ActionPhase::Started => self.history.begin_gesture(),
						ActionPhase::Ended | ActionPhase::Cancelled => self.history.end_gesture(),
						ActionPhase::Updated | ActionPhase::Repeated => {}
					}
					self.pointer = pointer;
				}
				// A palette or a carried mesh on top of the scene sees the pointer first.
				if self.layer_takes(app, action.phase, pointer) {
					return;
				}
				match action.phase {
					ActionPhase::Started => {
						// Unclaimed presses on the game view grab the gizmo or pick a mesh.
						if !self.engine.pointer_pressed(pointer) && scene && !self.grab(pointer) {
							self.pick(app, pointer);
						}
					}
					ActionPhase::Updated if self.drag.is_some() => self.drag_to(app, pointer),
					ActionPhase::Updated => {
						self.engine.pointer_moved(pointer);
					}
					ActionPhase::Ended | ActionPhase::Cancelled if self.drag.is_some() => self.release_gizmo(),
					ActionPhase::Ended => {
						self.engine.pointer_released(pointer);
					}
					ActionPhase::Cancelled => {
						self.engine.cancel();
					}
					ActionPhase::Repeated => {}
				}
			}
			Value::Vector2(v) if handle == self.actions.pointer => {
				let pointer = UiPoint::new(v.x, v.y);
				self.engine.pointer_moved(pointer);
				if scene {
					self.pointer = pointer;
					self.hover(pointer);
				}
			}
			// Unclaimed scroll over the scene adjusts fly speed, or FOV when Alt is held.
			Value::Float(v) if handle == self.actions.scroll => {
				if scene && v != 0.0 && self.flies() && self.engine.hit(self.pointer).is_none() {
					let gym = matches!(self.engine.ctx().layers.top(), Some(Layer::Gym(_)));
					if self.held.contains(interaction::bindings::Key::Alt) && !gym {
						self.widen(app, v);
					} else {
						self.speed = interaction::fly::throttle(self.speed, v);
					}
				} else {
					self.engine.update_scroll_state(UiVector::new(0.0, v));
				}
			}
			Value::Unicode(character) if handle == self.actions.character => {
				// Typed characters already encode Shift/layout modifiers, so match bindings with empty `Held` before falling back to text input.
				let run = interaction::bindings::Key::typed(character).and_then(|key| {
					interaction::bindings::pressed(&self.situation(scene), interaction::bindings::Held::default(), key, repeat)
				});
				match run {
					Some(run) => {
						self.engine.ctx_mut().finished = true;
						run(self, app);
					}
					None => self.engine.input_character(character),
				}
			}
			Value::Bool(down) if handle == self.actions.backspace => {
				// A repeat presses the held key again, without letting it go first.
				if repeat {
					self.engine.repeat_key(Key::Backspace);
				} else {
					self.engine.update_key_state(Key::Backspace, down);
				}
				if down {
					self.engine.delete_text_backward();
				}
			}
			_ => {}
		}
	}

	/// Opens the editor on the scene when it's closed, or pops every layer when it's open, which closes it.
	fn toggle(&mut self, app: &GraphicsApplication) {
		if !self.engine.ctx_mut().layers.open() {
			self.engine.ctx_mut().layers.push(Layer::Scene);
			return;
		}
		while self.engine.ctx_mut().layers.open() {
			self.pop(app);
		}
	}

	/// Pops the top layer and undoes what it left in the game: a carried mesh or light is removed.
	fn pop(&mut self, app: &GraphicsApplication) {
		match self.engine.ctx_mut().layers.pop() {
			Some(Layer::Carry(carry)) => remove_carried(app, carry),
			// Closing the slot deletes the gym's root, and with it everything the gym spawned.
			Some(Layer::Gym(gym)) => {
				self.stage.close(gym.slot);
				self.engine.ctx_mut().gym_image = None;
			}
			_ => {}
		}
	}

	/// Spawns level `id` on the preview stage as a gym and pushes its overlay layer.
	fn open_gym(&mut self, app: &mut GraphicsApplication, id: &str) {
		let (viewport, scale) = (self.engine.ctx().viewport, self.engine.ctx().scale);
		let [.., width, height] = gym::picture([viewport.x(), viewport.y()]).map(|side| side * scale);
		let opened = app.inspector().read_source_asset(id).and_then(|bytes| {
			let text = String::from_utf8(bytes).map_err(|_| {
				format!(
					"'{id}' isn't text. The most likely cause is a binary file named as a level. Open a `.level` file saved as UTF-8 text."
				)
			})?;
			let source = resource_management::asset::parse_json(&text).map_err(|error| {
				format!(
					"'{id}' isn't JSON5: {error}. The most likely cause is a syntax error in the file. Fix the file's JSON5."
				)
			})?;
			let (slot, spawned, origin) = self.stage.open_level(app, &text, [width as u32, height as u32])?;
			Ok(gym::Gym::new(id, slot, origin, spawned, &source))
		});
		match opened {
			Ok(gym) => {
				self.stage.view(gym.slot, gym.camera());
				self.engine.ctx_mut().layers.push(Layer::Gym(gym));
			}
			Err(error) => log::warn!("The editor couldn't open the gym. {error}"),
		}
	}

	/// The waypoints Cmd+G lists, by name with the views they mark: the gym's while one is open, otherwise the scene's.
	fn waypoints(&self) -> Vec<(String, Transform)> {
		let shell = self.engine.ctx();
		if let Some(gym) = shell.layers.gym() {
			return gym.waypoints();
		}
		let waypoint = std::any::type_name::<crate::gameplay::Waypoint>();
		shell
			.scene
			.iter()
			.filter(|entity| entity.types.contains(&waypoint))
			.map(|entity| (entity.label().to_owned(), entity.transform.clone()))
			.collect()
	}

	/// Teleports the gym or editor camera to waypoint `index` from [`Self::waypoints`].
	fn go_to(&mut self, app: &GraphicsApplication, index: usize) {
		let Some((_, view)) = self.waypoints().into_iter().nth(index) else {
			return;
		};
		if let Some(gym) = self.engine.ctx_mut().layers.gym_mut() {
			let camera = gym.fly_to(&view);
			self.stage.view(gym.slot, camera);
			return;
		}
		self.take_over(app);
		let (Some((fly, _)), Some(camera)) = (&mut self.flight, self.camera) else {
			return;
		};
		*fly = interaction::fly::Fly::from_transform(&view);
		app.world()
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(camera, fly.transform()));
	}

	/// Selects `entity` and glides the editor camera to frame it ([`interaction::fly::subject`]) in sync with the scene highlight ([`views::drawer::following`]).
	fn look_at(&mut self, app: &GraphicsApplication, entity: Handle) {
		let Some(found) = self.engine.ctx().scene.iter().find(|found| found.handle == entity) else {
			return;
		};
		let transform = found.transform.clone();
		let mesh = (found.properties.iter())
			.find(|(name, _)| *name == "mesh")
			.and_then(|(_, mesh)| mesh["resource"].as_str())
			.map(str::to_owned);
		// A mesh that can't be read, or that has no geometry, leaves the entity framed by its origin.
		let bounds = mesh
			.and_then(|id| app.inspector().mesh(&id).ok()?.bounding_box())
			.map(|bounds| {
				let (center, half) = (bounds.center(), bounds.half_extents());
				([center.x(), center.y(), center.z()], [half.x(), half.y(), half.z()])
			});
		self.engine.ctx_mut().selected = Some(entity);
		self.take_over(app);
		let (Some((fly, _)), Some(camera)) = (&mut self.flight, self.camera) else {
			return;
		};
		let (target, distance) = interaction::fly::subject(&transform, bounds);
		let framed = fly.framing(target, distance);
		// Glide in sync with the scene highlight, or jump immediately under reduced motion.
		match app.motion() {
			MotionPreference::Full => fly.glide(&framed),
			MotionPreference::Reduced => *fly = framed,
		}
		app.world()
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(camera, fly.transform()));
	}

	/// Spawns a numbered waypoint, or a camera with the game camera's settings, where the editor's camera stands.
	fn save_view(&mut self, app: &mut GraphicsApplication, as_camera: bool) {
		self.take_over(app);
		let Some((fly, _)) = &self.flight else {
			self.engine.ctx_mut().toasts.post(
				log::Level::Info,
				"There's no view to save. The scene has no camera yet. Place a camera, then save the view.",
			);
			return;
		};
		let view = fly.transform();
		let (name, kind, settings) = if as_camera {
			let scene = &self.engine.ctx().scene;
			let cameras = scene.iter().filter(|entity| entity.camera.is_some()).count();
			let game = self.engine.ctx().game_view();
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
			let name = format!("Waypoint {}", self.waypoints().len() + 1);
			(name, "waypoint", serde_json::json!({}))
		};
		let entity = interaction::carry::level_entity(&name, &view, kind, settings);
		// The handle is cloned so the application's alley can be borrowed for the spawn.
		let inspector = app.inspector().clone();
		match inspector.spawn_level(&interaction::carry::level_source(&entity), app.alley_mut()) {
			Ok(root) => {
				self.adopt_placed(root, level_entity_handle_from_root(root, 0), entity);
				self.engine.ctx_mut().toasts.post(
					log::Level::Info,
					&format!("Marked the view as {name}. Save the level to keep it."),
				);
			}
			Err(error) => log::warn!("The editor couldn't mark the view. {error}"),
		}
	}

	/// Syncs each window's layout size, UI scale, motion preference, and text scale from `app`.
	fn follow_windows(&mut self, app: &GraphicsApplication) {
		let main = self.window.map(|(window, _)| (window, &mut self.engine));
		let resources = self
			.resources
			.iter_mut()
			.map(|resource| (resource.window, &mut resource.engine));
		for (window, engine) in main.into_iter().chain(resources) {
			engine.set_motion(app.motion());
			engine.set_text_scale(app.text_scale());
			let Some(id) = app.window_id(window) else {
				continue;
			};
			let (Some(viewport), Some(scale)) = (app.layout_size(id), app.ui_scale(id)) else {
				continue;
			};
			// Reading first leaves the components that follow the shell asleep when nothing changed.
			if (engine.ctx().viewport, engine.ctx().scale) != (viewport, scale) {
				let shell = engine.ctx_mut();
				(shell.viewport, shell.scale) = (viewport, scale);
			}
		}
	}

	/// Closes the gym and goes back to the levels to browse.
	fn leave_gym(&mut self, app: &GraphicsApplication) {
		self.pop(app);
		self.open_palette(app, views::palette::Scope::Gyms);
	}

	/// Closes the gym and carries what was picked in it into the scene, as the palette carries what it places.
	fn place_from_gym(&mut self, app: &mut GraphicsApplication) {
		let Some(pick) = self.engine.ctx().layers.gym().and_then(|gym| gym.picked.clone()) else {
			self.engine
				.ctx_mut()
				.toasts
				.post(log::Level::Info, "Click a mesh in the gym to pick it first.");
			return;
		};
		self.pop(app);
		match pick.asset {
			gym::Asset::Prefab(id) => {
				self.carry_prefab(app, &id, false);
			}
			gym::Asset::Mesh(settings) => {
				self.carry_spawned(app, &pick.name, None, "mesh", settings, false);
			}
		}
	}

	/// Syncs open/closed state with layers: enables the pass, frees the cursor, and cancels game input when open; restores them and bypasses the pass once the drawer exits.
	fn sync_open(&mut self, app: &mut GraphicsApplication) {
		let open = self.engine.ctx().layers.open();
		// A closed editor's pass draws until the scene drawer has left, and then forwards the frame unchanged.
		if self.closing && self.engine.ctx().drawer_gone {
			self.closing = false;
			app.inspector()
				.update_configuration("render.pass.editor", ConfigurationValue::from("bypassed"));
		}
		if std::mem::replace(&mut self.layer.borrow_mut().open, open) == open {
			return;
		}
		if open {
			tracing::info!("Editor opened");
			self.closing = false;
			app.inspector()
				.update_configuration("render.pass.editor", ConfigurationValue::from("enabled"));
		} else {
			self.closing = true;
		}
		if let Some((window, features)) = self.window {
			let features = if open { features - Features::CAPTURE_CURSOR } else { features };
			self.window_features.send(SetWindowFeatures::new(window, features));
		}
		if open {
			// The editor captures the releases of keys the game holds, so the game's actions end here instead.
			app.actions_mut().1.cancel_seat(SeatHandle::stub());
		} else {
			self.engine.cancel();
			self.release_gizmo();
			self.land();
		}
	}

	/// True when fly keys/look drag should steer the camera (top layer is scene/gym, no Cmd shortcut, and no gizmo drag).
	fn flies(&mut self) -> bool {
		!self.held.contains(interaction::bindings::Key::Cmd)
			&& self.drag.is_none()
			&& matches!(self.engine.ctx().layers.top(), Some(Layer::Scene | Layer::Gym(_)))
	}

	/// Steps the gym or editor camera from this frame's thrust/look input, taking over from the game camera on first move.
	fn fly_camera(&mut self, app: &GraphicsApplication) {
		let now = Instant::now();
		// A long frame, such as the first after a pause, moves the camera no further than a short one.
		let dt = self
			.flown
			.map_or(0.0, |flown| now.duration_since(flown).as_secs_f32())
			.min(0.1);
		self.flown = Some(now);
		let thrust = std::mem::take(&mut self.thrust);
		let turned = std::mem::take(&mut self.turned);
		// A gym on top takes the keys and the drag for its own camera, and leaves the editor's where it is.
		if let Some(gym) = self.engine.ctx_mut().layers.gym_mut() {
			if let Some(transform) = gym.fly(thrust, turned, self.speed, dt) {
				self.stage.view(gym.slot, transform);
			}
			return;
		}
		let steered = thrust != [0.0; 3] || turned != [0.0; 2];
		if steered {
			self.take_over(app);
		}
		let (Some((fly, _)), Some(camera)) = (&mut self.flight, self.camera) else {
			return;
		};
		if !steered && !fly.moving() {
			return;
		}
		fly.turn(turned);
		let transform = fly.step(thrust, self.speed, dt);
		app.world()
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(camera, transform));
	}

	/// Switches the game window to the editor's camera at the game camera's pose so the view doesn't jump.
	fn take_over(&mut self, app: &GraphicsApplication) {
		let Some((window, _)) = self.window else {
			return;
		};
		if self.flight.is_some() {
			return;
		}
		let shell = self.engine.ctx_mut();
		let game = shell
			.game_view()
			.and_then(|entity| Some((entity.handle, entity.transform.clone(), entity.camera.clone()?)));
		let Some((game, view, mut settings)) = game else {
			return;
		};
		if let Some(fov) = self.fov {
			settings.set_fov(fov);
		}
		// The editor's camera is made once and placed again each time it takes over.
		let camera = match self.camera {
			Some(camera) => {
				app.world().factory::<Camera>().derive(camera, settings);
				camera
			}
			None => {
				let camera = app.world().create(settings).handle();
				self.camera = Some(camera);
				camera
			}
		};
		let fly = interaction::fly::Fly::from_transform(&view);
		app.world()
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(camera, fly.transform()));
		self.window_cameras.send(SetWindowCamera::new(window, camera));
		shell.view_camera = Some(camera);
		self.flight = Some((fly, game));
	}

	/// Adjusts the editor camera's FOV by Alt+scroll `delta` without altering the game camera's FOV.
	fn widen(&mut self, app: &GraphicsApplication, delta: f32) {
		self.take_over(app);
		let (Some(camera), Some((_, game))) = (self.camera, &self.flight) else {
			return;
		};
		let shell = self.engine.ctx();
		let Some(mut settings) = shell
			.scene
			.iter()
			.find(|entity| entity.handle == *game)
			.and_then(|e| e.camera.clone())
		else {
			return;
		};
		let fov = interaction::fly::widen(self.fov.unwrap_or(settings.vertical_fov()), delta);
		self.fov = Some(fov);
		settings.set_fov(fov);
		app.world().factory::<Camera>().derive(camera, settings);
	}

	/// Gives the game window its own camera back, so the editor opens on it next time.
	fn land(&mut self) {
		if let Some((_, game)) = self.flight.take()
			&& let Some((window, _)) = self.window
		{
			self.window_cameras.send(SetWindowCamera::new(window, game));
		}
		self.engine.ctx_mut().view_camera = None;
		self.look = None;
	}

	/// Issues a screen pick query at normalized `pointer`; [`Self::adopt_hits`] selects the hit when it arrives.
	fn pick(&mut self, app: &GraphicsApplication, pointer: UiPoint) {
		let shell = self.engine.ctx();
		let Some(camera) = shell.camera() else {
			return;
		};
		// Map pointer [-1, 1] (y-up) to top-left pixel coordinates for the query.
		let pixel = |normalized: f32, extent: f32| ((normalized + 1.0) * 0.5 * extent).clamp(0.0, extent - 1.0) as u32;
		let [width, height] = [shell.viewport.x() * shell.scale, shell.viewport.y() * shell.scale];
		let point = [pixel(pointer.x, width), pixel(-pointer.y, height)];
		self.picking = Some(app.world().create(ScreenSceneQuery::new(camera, point)).handle());
	}

	/// Selects the mesh the last pick found, or clears the selection when it found none.
	fn adopt_hits(&mut self) {
		while let Some(message) = self.hits.read() {
			let hit = message.data();
			if self.picking == Some(hit.query()) {
				self.picking = None;
				self.engine.ctx_mut().selected = hit.entity();
			}
		}
		// A click in a gym picks what the gym entity it landed on places, or nothing on empty space.
		for (query, entity) in self.stage.answered() {
			let layers = &mut self.engine.ctx_mut().layers;
			if layers.gym_mut().is_some_and(|gym| gym.answer_pick(query, entity)) {
				layers.touch();
			}
		}
	}

	/// Gives the gym's panels the pointer first, and picks on the gym's scene with a press they don't take.
	fn point_in_gym(&mut self, phase: ActionPhase, pointer: UiPoint) {
		match phase {
			ActionPhase::Started => {
				if !self.engine.pointer_pressed(pointer) {
					self.pick_in_gym(pointer);
				}
			}
			ActionPhase::Updated => {
				self.engine.pointer_moved(pointer);
			}
			ActionPhase::Ended => {
				self.engine.pointer_released(pointer);
			}
			ActionPhase::Cancelled => {
				self.engine.cancel();
			}
			ActionPhase::Repeated => {}
		}
	}

	/// Asks which entity the gym's camera shows under `pointer`, when it's over the gym's picture.
	fn pick_in_gym(&mut self, pointer: UiPoint) {
		let shell = self.engine.ctx_mut();
		let viewport = [shell.viewport.x(), shell.viewport.y()];
		let Some(point) = gym::picture_point([pointer.x, pointer.y], viewport) else {
			return;
		};
		let pixel = point.map(|side| (side * shell.scale) as u32);
		let Some(gym) = shell.layers.gym_mut() else {
			return;
		};
		gym.ask_pick(&self.stage, pixel);
	}

	/// Keeps the gym's preview slot sized to its picture and publishes its rendered image handle to the shell.
	fn show_gym(&mut self) {
		let shell = self.engine.ctx();
		let Some(gym) = shell.layers.gym() else {
			return;
		};
		let [.., width, height] = gym::picture([shell.viewport.x(), shell.viewport.y()]).map(|side| side * shell.scale);
		self.stage.resize(gym.slot, [width as u32, height as u32]);
		let image = self.stage.image(gym.slot);
		if image != shell.gym_image {
			self.engine.ctx_mut().gym_image = image;
		}
	}

	/// Asks the shell to save the open graph on its next frame, as the Save binding does.
	fn request_graph_save(&mut self) {
		self.engine.ctx_mut().save_graph = true;
	}

	/// Asks the shell to focus the scene search on its next frame, as the search binding does.
	fn request_scene_search(&mut self) {
		self.engine.ctx_mut().search_scene = true;
	}

	/// Moves selection by `step` rows in the scene list with wraparound, or picks an end row if nothing is selected.
	fn step_selection(&mut self, step: isize) {
		let shell = self.engine.ctx_mut();
		let rows = shell.shown.len();
		if rows == 0 {
			return;
		}
		let listed = shell
			.selected
			.and_then(|selected| shell.shown.iter().position(|shown| *shown == selected));
		let row = match listed {
			Some(row) => views::palette::wrapped(row, step, rows),
			None if step < 0 => rows - 1,
			None => 0,
		};
		shell.selected = Some(shell.shown[row]);
	}

	/// Moves the highlight of the palette, or of the setting it found, by `delta` rows.
	fn move_highlight(&mut self, delta: isize) {
		match self.engine.ctx_mut().layers.top_mut() {
			Some(Layer::Palette(palette)) => palette.move_highlight(delta),
			Some(Layer::Setting(setting)) => setting.move_highlight(delta),
			_ => {}
		}
	}

	/// Picks the palette's highlighted entry, as a click on it does.
	fn pick_highlighted(&mut self, app: &mut GraphicsApplication) {
		let entry = self
			.engine
			.ctx_mut()
			.layers
			.palette()
			.and_then(|palette| palette.highlighted().cloned());
		if let Some(entry) = entry {
			self.pick_entry(app, &entry);
		}
	}

	/// Snapshot of active window/layer/drag state used to match key bindings.
	fn situation(&mut self, scene: bool) -> interaction::bindings::Situation<'_> {
		let dragging = self.drag.is_some();
		let shell = self.engine.ctx_mut();
		interaction::bindings::Situation {
			layers: &shell.layers,
			scene,
			dragging,
			tool: shell.tool,
		}
	}

	/// Unified key handler: updates [`Self::held`], forwards Enter/Escape to fields, re-evaluates drag snaps, and runs matching bindings.
	fn press(&mut self, app: &mut GraphicsApplication, key: interaction::bindings::Key, down: bool, repeat: bool, scene: bool) {
		self.held.set(key, down);
		// Mirror held keys into the active engine (main or swapped resource window) so resource panels can read modifiers like Alt.
		let shell = self.engine.ctx_mut();
		shell.held = self.held;
		// Letting go of the modifiers ends the shortcut they started, run or not.
		if self.held.modifiers() == interaction::bindings::Held::default() {
			shell.finished = false;
		}
		let field_key = match key {
			interaction::bindings::Key::Enter => Some(Key::Enter),
			interaction::bindings::Key::Escape => Some(Key::Escape),
			_ => None,
		};
		if let Some(field_key) = field_key {
			self.engine.update_key_state(field_key, down);
		}
		if key.modifier() {
			// The dragged entity moves to the new snap at once, without waiting for the pointer to move.
			let pointer = self.pointer;
			self.drag_to(app, pointer);
			return;
		}
		if !down {
			return;
		}
		let held = self.held;
		if let Some(run) = interaction::bindings::pressed(&self.situation(scene), held, key, repeat) {
			self.engine.ctx_mut().finished = true;
			run(self, app);
		}
	}

	/// Opens, switches, or closes the command palette for `asked` (resolved against the active layer); ignored while carrying or typing.
	fn toggle_palette(&mut self, app: &GraphicsApplication, asked: views::palette::Scope) {
		let layers = &mut self.engine.ctx_mut().layers;
		if matches!(layers.top(), None | Some(Layer::Carry(_) | Layer::Typing)) {
			return;
		}
		let scope = layers.palette_scope(asked);
		// A setting being typed goes back to the palette that found it, which the new palette replaces.
		if matches!(layers.top(), Some(Layer::Setting(_))) {
			layers.pop();
		}
		let same = match layers.top() {
			Some(Layer::Palette(palette)) => {
				let same = palette.scope == scope;
				layers.pop();
				same
			}
			_ => false,
		};
		self.palette_press = None;
		if !same {
			self.open_palette(app, scope);
		}
	}

	/// Routes pointer events to a top carry, gym, or palette/setting layer (drag-out carries, click picks, outside click closes), returning whether consumed.
	fn layer_takes(&mut self, app: &mut GraphicsApplication, phase: ActionPhase, pointer: UiPoint) -> bool {
		let shell = self.engine.ctx_mut();
		match shell.layers.top() {
			Some(Layer::Carry(carry)) => {
				match (phase, carry.held) {
					(ActionPhase::Started, false) | (ActionPhase::Ended, true) => self.place_carry(),
					(ActionPhase::Cancelled, true) => self.pop(app),
					_ => {}
				}
				return true;
			}
			Some(Layer::Gym(_)) => {
				self.point_in_gym(phase, pointer);
				return true;
			}
			Some(Layer::Palette(_) | Layer::Setting(_)) => {}
			_ => return false,
		}
		let viewport = shell.viewport;
		let pixel = [(pointer.x + 1.0) * 0.5 * viewport.x(), (1.0 - pointer.y) * 0.5 * viewport.y()];
		// A setting being typed shows its own rows in the palette's place.
		let entry_at = |layers: &views::layers::Layers, row: usize| match layers.setting() {
			Some(setting) => setting.row(row),
			None => layers.palette().and_then(|palette| palette.result(row)),
		};
		let rows = match (shell.layers.setting(), shell.layers.palette()) {
			(Some(setting), _) => setting.row_count(),
			(None, Some(palette)) => palette.result_count(),
			(None, None) => 0,
		};
		match phase {
			ActionPhase::Started => {
				if !views::palette::contains(viewport, shell.palette_height, pixel) {
					shell.layers.close(|layer| matches!(layer, Layer::Palette(_)));
					// A gym under the palette takes the press, which never reaches the game behind it.
					if matches!(shell.layers.top(), Some(Layer::Gym(_))) {
						self.point_in_gym(phase, pointer);
						return true;
					}
					return false;
				}
				self.palette_press = views::palette::row_at(viewport, rows, pixel);
			}
			ActionPhase::Updated => {
				if let Some(row) = self.palette_press
					&& !views::palette::contains(viewport, shell.palette_height, pixel)
					&& let Some(entry) = entry_at(&shell.layers, row)
				{
					self.palette_press = None;
					// Only placeable entries drag into the scene; graphs and node kinds open/add on click.
					if entry.kind.places() {
						shell.layers.pop();
						self.remember(&entry);
						self.spawn_carry(app, &entry, true);
					}
				}
			}
			ActionPhase::Ended => {
				if let Some(row) = self.palette_press.take()
					&& views::palette::row_at(viewport, rows, pixel) == Some(row)
					&& let Some(entry) = entry_at(&shell.layers, row)
				{
					if let Some(setting) = shell.layers.setting_mut() {
						setting.pick(row);
						self.set_setting(app);
					} else {
						self.pick_entry(app, &entry);
					}
				}
			}
			ActionPhase::Cancelled => self.palette_press = None,
			ActionPhase::Repeated => {}
		}
		true
	}

	/// Returns the world ray under the pointer, through the game camera's view the gizmo was last drawn through.
	fn pointer_ray(&self) -> Option<crate::math::Ray> {
		let (view, _) = self.gizmo.view?;
		Some(view.ray([self.pointer.x, self.pointer.y]))
	}

	/// Returns where a carry starts: the ground under the pointer, or the origin when it points at none.
	fn pointed_ground(&self) -> Point {
		self.pointer_ray()
			.and_then(interaction::carry::ground_point)
			.unwrap_or(Point::origin())
	}

	/// Starts carrying `entry` at the ground under the pointer (`held` if dragged); meshes/lights spawn immediately, prefabs spawn on placement.
	fn spawn_carry(&mut self, app: &mut GraphicsApplication, entry: &views::palette::Entry, held: bool) {
		let (light, kind, settings) = match entry.kind {
			views::palette::Kind::Prefab => {
				self.carry_prefab(app, &entry.label, held);
				return;
			}
			views::palette::Kind::Light(light) => {
				let settings = serde_json::from_str(light.settings).expect(
					"A light's settings failed to parse. The most likely cause is a typo in the editor's light presets. Check `interaction::carry::LIGHTS`.",
				);
				(Some(light), light.kind, settings)
			}
			_ => (None, "mesh", serde_json::json!({ "resource": { "$resource": entry.label } })),
		};
		let root = self.carry_spawned(app, entry.name(), light, kind, settings, held);
		// The renderer draws the mesh once it bakes. Only baking tells whether the file holds one at all.
		if let Some(root) = root
			&& !entry.baked
		{
			self.preparing.place_mesh(app.inspector(), &entry.label, root);
		}
	}

	/// Starts carrying the prefab `id`, and loads it meanwhile, so it's likely ready where it's placed.
	fn carry_prefab(&mut self, app: &GraphicsApplication, id: &str, held: bool) {
		self.preparing.place_prefab(app.inspector(), id);
		let carry = interaction::carry::Carry::prefab(id, self.pointed_ground(), held);
		self.engine.ctx_mut().layers.push(Layer::Carry(carry));
	}

	/// Spawns a carried mesh or light entity under the pointer until placed, and returns its level's root.
	fn carry_spawned(
		&mut self,
		app: &mut GraphicsApplication,
		name: &str,
		light: Option<&'static interaction::carry::Light>,
		kind: &str,
		settings: serde_json::Value,
		held: bool,
	) -> Option<Handle> {
		let position = self.pointed_ground();
		let entity = interaction::carry::level_entity(name, &interaction::carry::placed(position, light), kind, settings);
		// The handle is cloned so the application's alley can be borrowed for the spawn.
		let inspector = app.inspector().clone();
		match inspector.spawn_level(&interaction::carry::level_source(&entity), app.alley_mut()) {
			Ok(root) => {
				let carry = interaction::carry::Carry::spawned(root, entity, position, light, held);
				self.engine.ctx_mut().layers.push(Layer::Carry(carry));
				Some(root)
			}
			Err(error) => {
				log::warn!("The editor couldn't place '{name}'. {error}");
				None
			}
		}
	}

	/// Raycasts the carried entity onto the physics surface or ground plane under the pointer (one in-flight query at a time).
	fn move_carry(&mut self, app: &GraphicsApplication) {
		let ray = self.pointer_ray();
		if !matches!(self.engine.ctx().layers.top(), Some(Layer::Carry(_))) {
			while self.rays.read().is_some() {}
			return;
		}
		let Some(carry) = self.engine.ctx_mut().layers.carry_mut() else {
			return;
		};
		let Some(ray) = ray else {
			return;
		};
		let mut target = None;
		while let Some(answer) = self.rays.read() {
			let answer = answer.data();
			if carry.query == Some(answer.query()) {
				carry.query = None;
				target = Some(
					answer
						.hit()
						.map(|hit| hit.point())
						.or_else(|| interaction::carry::ground_point(ray)),
				);
			}
		}
		if carry.query.is_none() {
			carry.query = Some(app.world().create(RayQuery::new(ray, f32::INFINITY)).handle());
		}
		if let Some(Some(position)) = target
			&& position != carry.position
		{
			carry.position = position;
			// A prefab spawns only where it's placed, so only a spawned mesh or light moves along.
			let interaction::carry::Load::Spawned { entity, .. } = carry.load else {
				return;
			};
			let transform = interaction::carry::placed(position, carry.light);
			let payload = serde_json::to_string(&transform).expect(
				"Transform failed to serialize. The most likely cause is a non-finite component. Check the pointer's ray.",
			);
			if let Err(error) = app
				.inspector()
				.post_message(TRANSFORMATION_UPDATE_MESSAGE_TYPE, entity, &payload)
			{
				log::warn!(
					"The editor couldn't move the carried mesh. {error} Check that the game registers inspector messages."
				);
			}
		}
	}

	/// Posts queued deletions, custom panel messages, and property edits from the shell to the game via the inspector.
	fn post_edit(&mut self, app: &mut GraphicsApplication) {
		// Check read-only first so quiet frames don't wake reactive shell components.
		let shell = self.engine.ctx();
		if shell.delete.is_none() && shell.posts.is_empty() && shell.edit.is_none() {
			return;
		}
		if let Some(handle) = self.engine.ctx_mut().delete.take() {
			if self.saving.holds(handle) {
				self.edit(
					app,
					Operation {
						entity: handle,
						action: Action::Delete,
					},
				);
			} else {
				// Nothing says how to spawn it again, so there's nothing to undo or save.
				self.saving.record_unsavable(handle);
				self.delete(app, handle);
			}
		}
		// The panels' messages are taken out while they're posted, and put back to keep their storage.
		let mut posts = std::mem::take(&mut self.engine.ctx_mut().posts);
		for (entity, message_type, payload) in posts.drain(..) {
			if let Err(error) = app.inspector().post_message(message_type, entity, &payload) {
				log::warn!(
					"A panel's message didn't reach the game. {error} Register it with `DefaultInspector::register_message` before the panel posts it."
				);
			}
		}
		self.engine.ctx_mut().posts = posts;
		let shell = self.engine.ctx_mut();
		let Some((handle, change)) = shell.edit.take() else {
			return;
		};
		let Some(entity) = shell.scene.iter_mut().find(|entity| entity.handle == handle) else {
			return;
		};
		let setting = |kind, from, to| {
			const PLAIN: &str = "The edited value failed to serialize. The most likely cause is a non-finite value. Check the edited field.";
			let [from, to] = [from, to].map(|value: Result<_, serde_json::Error>| value.expect(PLAIN));
			Action::Setting { kind, from, to }
		};
		let action = match change {
			views::fields::Change::Transform(transform) => {
				Action::Transform(interaction::history::Delta::between(&entity.transform, &transform))
			}
			// An entity without a name goes by its type, which is what undoing its first name leaves it with.
			views::fields::Change::Name(name) => {
				setting("name", serde_json::to_value(entity.label()), serde_json::to_value(name))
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
		};
		self.edit(app, Operation { entity: handle, action });
	}

	/// Writes the open material graph to its source asset when requested so it rebakes; invalid graphs report errors on the canvas.
	fn save_graph(&mut self, app: &GraphicsApplication) {
		if !self.engine.ctx().save_graph {
			return;
		}
		let shell = self.engine.ctx_mut();
		if !std::mem::take(&mut shell.save_graph) {
			return;
		}
		let Some(graph) = shell.layers.graph_mut() else {
			return;
		};
		match graph
			.save_text()
			.and_then(|text| app.inspector().write_source_asset(&graph.id, &text))
		{
			Ok(()) => graph.saved(),
			Err(error) => {
				log::warn!("The editor couldn't save material graph '{}'. {error}", graph.id);
				graph.fail(error);
			}
		}
	}

	/// Finalizes and selects a carried mesh/light, or leaves a carried prefab to spawn at its position once it's loaded.
	fn place_carry(&mut self) {
		let layers = &mut self.engine.ctx_mut().layers;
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
				let transform = interaction::carry::placed(carry.position, carry.light);
				source["components"]["transform"] = saving::transform_payload(&transform);
				self.adopt_placed(root, entity, source);
				entity
			}
			interaction::carry::Load::Prefab(id) => {
				self.preparing.put_prefab(&id, carry.position);
				return;
			}
		};
		self.engine.ctx_mut().selected = Some(entity);
	}

	/// Surfaces new warnings/errors as toasts while open, skipping entries logged while closed.
	fn toast_log(&mut self) {
		use crate::core::log_capture::{self, LineKind};
		let open = self.layer.borrow().open;
		// The shell is written only when a toast is posted.
		let engine = &mut self.engine;
		self.log_seen = log_capture::entries_since(self.log_seen, |entry| {
			if let LineKind::Log(level @ (log::Level::Warn | log::Level::Error)) = entry.kind
				&& open
			{
				engine.ctx_mut().toasts.post(level, entry.message());
			}
		});
	}

	/// Stands the gizmo at the selection while the editor is open, in the game camera's view, and hides it otherwise.
	fn place_gizmo(&mut self) {
		let open = self.layer.borrow().open;
		let shell = self.engine.ctx();
		let state = &mut self.gizmo;
		state.target = shell.selection().filter(|_| open).map(|entity| entity.transform.clone());
		state.camera = shell.camera();
		if state.target.is_none() || state.tool != shell.tool {
			state.hovered = None;
		}
		state.tool = shell.tool;
	}

	/// Lights the gizmo part under `pointer`, in normalized window coordinates, unless a part is being dragged.
	fn hover(&mut self, pointer: UiPoint) {
		let shell = self.engine.ctx();
		// Only the scene's own layer shows the gizmo to point at; anything over it takes the pointer.
		if self.drag.is_some() || !matches!(shell.layers.top(), Some(Layer::Scene)) {
			self.gizmo.hovered = None;
			return;
		}
		let target = self.engine.ctx().selection().map(|entity| entity.transform.clone());
		let state = &mut self.gizmo;
		state.hovered = target
			.and_then(|target| state.placement(&target))
			.and_then(|placement| placement.pick(placement.pixel([pointer.x, pointer.y])));
	}

	/// Begins dragging the selection by the gizmo part under `pointer`, and returns whether the pointer was over one.
	fn grab(&mut self, pointer: UiPoint) -> bool {
		let Some(entity) = self.engine.ctx().selection() else {
			return false;
		};
		let state = &mut self.gizmo;
		let target = &entity.transform;
		let Some(drag) = state
			.placement(target)
			.and_then(|placement| placement.grab(target, placement.pixel([pointer.x, pointer.y])))
		else {
			return false;
		};
		state.active = Some(drag.part);
		self.drag = Some((entity.handle, drag));
		true
	}

	/// Applies the active gizmo drag at `pointer` (with snap/carry modifiers) and posts the updated transform.
	fn drag_to(&mut self, app: &mut GraphicsApplication, pointer: UiPoint) {
		let held = self.held;
		let situation = self.situation(true);
		let holding = |binding| interaction::bindings::holding(binding, &situation, held);
		let snap = if holding(&interaction::bindings::SNAP_FINELY) {
			interaction::gizmo::Snap::Fine
		} else if holding(&interaction::bindings::SNAP) {
			interaction::gizmo::Snap::Steps
		} else {
			interaction::gizmo::Snap::Free
		};
		let carry = holding(&interaction::bindings::CARRY);
		let Some((handle, drag)) = &self.drag else {
			return;
		};
		let shell = self.engine.ctx_mut();
		let Some(entity) = shell.scene.iter_mut().find(|entity| entity.handle == *handle) else {
			return;
		};
		let state = &mut self.gizmo;
		let Some(placement) = state.placement(&entity.transform) else {
			return;
		};
		let pixel = placement.pixel([pointer.x, pointer.y]);
		let Some(transform) = drag.transform(&placement, pixel, snap) else {
			return;
		};
		state.stretch = drag.stretch(pixel, snap);
		let operation = Operation {
			entity: *handle,
			action: Action::Transform(interaction::history::Delta::between(&entity.transform, &transform)),
		};
		let moved = transform.get_position() - entity.transform.get_position();
		self.edit(app, operation);
		if carry {
			self.carry_camera(app, moved);
		}
	}

	/// Publishes the gizmo drag pointer to the shell only when changed so the hint bar stays asleep while idle.
	fn publish_drag(&mut self) {
		let dragged = self.drag.is_some().then_some([self.pointer.x, self.pointer.y]);
		if self.engine.ctx().dragged != dragged {
			self.engine.ctx_mut().dragged = dragged;
		}
	}

	/// Shifts the editor camera by `offset` during a carry-drag so the moved entity stays fixed on screen.
	fn carry_camera(&mut self, app: &GraphicsApplication, offset: Vector) {
		if offset == Vector::new(0.0, 0.0, 0.0) {
			return;
		}
		self.take_over(app);
		let (Some((fly, _)), Some(camera)) = (&mut self.flight, self.camera) else {
			return;
		};
		let transform = fly.carry(offset);
		app.world()
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(camera, transform));
	}

	/// Takes in what the editor placed, shown by the spawn at `root`, so it can be undone and saved. `handle` is its
	/// entity, or `root` for a prefab, and `source` the entity as a level file writes it.
	fn adopt_placed(&mut self, root: Handle, handle: Handle, source: serde_json::Value) {
		self.saving.place(root, handle, source);
		self.history.record(Operation {
			entity: handle,
			action: Action::Spawn,
		});
	}

	/// Applies `operation` and records it, so it can be undone.
	fn edit(&mut self, app: &mut GraphicsApplication, operation: Operation) {
		self.history.record(operation.clone());
		self.apply(app, operation);
	}

	/// Undoes or redoes the last history step (cancelling any active drag) and toasts if the stack is empty.
	fn step_history(&mut self, app: &mut GraphicsApplication, redo: bool) {
		// An undo mid-drag would fight the drag, which moves from where it started.
		self.release_gizmo();
		if redo {
			self.applying.extend(self.history.redo());
		} else {
			self.applying.extend(self.history.undo());
		}
		// Every step holds at least one operation, so none means the stack was empty.
		if self.applying.is_empty() {
			let message = if redo {
				"Nothing left to redo."
			} else {
				"Nothing left to undo."
			};
			self.engine.ctx_mut().toasts.post(log::Level::Info, message);
		}
		// One that brings an entity back gives it a new handle, which the operations still to apply must follow.
		while !self.applying.is_empty() {
			let operation = self.applying.remove(0);
			self.apply(app, operation);
		}
	}

	/// Applies `operation` to the cached entity immediately (so UI/gizmo don't lag a poll) and posts it to the game.
	fn apply(&mut self, app: &mut GraphicsApplication, operation: Operation) {
		let handle = operation.entity;
		match operation.action {
			Action::Spawn => return self.restore(app, handle),
			Action::Delete => {
				if let Some(root) = self.saving.delete(handle) {
					// An application without a scene graph deletes only what it's told to, so the root alone wouldn't do.
					self.delete(app, handle);
					if root != handle {
						self.delete(app, root);
					}
				}
				return;
			}
			Action::Transform(_) | Action::Setting { .. } => {}
		}
		let shell = self.engine.ctx_mut();
		let Some(entity) = shell.scene.iter_mut().find(|entity| entity.handle == handle) else {
			log::warn!(
				"The editor couldn't change an entity it no longer lists. The most likely cause is that the game removed it. Undo or redo the next step instead."
			);
			return;
		};
		match post(app, entity, &operation.action) {
			Ok(()) => self.saving.record(operation),
			Err(error) => {
				log::warn!("The editor couldn't change the entity. {error} Check that the game registers inspector messages.")
			}
		}
	}

	/// Deletes the entity `handle` from the game, with everything below it.
	fn delete(&mut self, app: &GraphicsApplication, handle: Handle) {
		// A deleted entity can't be dragged on.
		self.release_gizmo();
		if let Err(error) = app.inspector().post_message(DELETE_MESSAGE_TYPE, handle, "null") {
			log::warn!("The editor couldn't delete the entity. {error} Check that the game registers inspector messages.");
		}
	}

	/// Spawns the deleted entity `handle` again, with those deleted with it, selects it, and makes the history follow
	/// its new handle.
	fn restore(&mut self, app: &mut GraphicsApplication, handle: Handle) {
		// The handle is cloned so the application's alley can be borrowed for the spawn.
		let inspector = app.inspector().clone();
		let spawned = self.saving.source(handle, |id| saving::read_level(&inspector, id)).and_then(|entities| {
			let source = serde_json::json!({ "entities": entities }).to_string();
			inspector.spawn_level(&source, app.alley_mut())
		});
		let root = match spawned {
			Ok(root) => root,
			Err(error) => return self.toast_failure(&format!("The editor couldn't bring the entity back. {error}")),
		};
		let moves = self.saving.restored(handle, root);
		// An application without a scene graph still shows what was below the entity, which spawned again too.
		let deletions = app.world().channel::<DeleteMessage>();
		for (below, _) in moves.iter().skip(1) {
			deletions.send(DeleteMessage::new(*below));
		}
		self.history.readdress(&moves);
		interaction::history::readdress(&mut self.applying, &moves);
		self.engine.ctx_mut().selected = Some(level_entity_handle_from_root(root, 0));
		// The next operation may change the entity, so it's listed before the next poll would.
		self.polled = None;
		self.poll_scene(app);
	}

	/// Ends a gizmo drag, leaving the entity as the last drag motion left it.
	fn release_gizmo(&mut self) {
		self.drag = None;
		let state = &mut self.gizmo;
		state.active = None;
		state.stretch = None;
	}

	/// Polls the scene via the inspector at most every [`SCENE_POLL`]; skipped while closed or dragging so stale polls don't fight a drag.
	fn poll_scene(&mut self, app: &GraphicsApplication) -> bool {
		if !self.layer.borrow().open || self.drag.is_some() {
			return false;
		}
		let now = Instant::now();
		if self.polled.is_some_and(|polled| now.duration_since(polled) < SCENE_POLL) {
			return false;
		}
		self.polled = Some(now);
		self.entities = app.inspector().entities(None, None);
		// The editor's own camera isn't part of the scene.
		if let Some(camera) = self.camera {
			self.entities.retain(|entity| entity.handle() != camera);
		}
		let scene = scene::collect(&self.entities);
		if scene != self.engine.ctx().scene {
			let shell = self.engine.ctx_mut();
			shell.scene_revision += u64::from(scene::relisted(&shell.scene, &scene));
			shell.scene = scene;
		}
		true
	}

	/// Recomputes filtered scene rows when polled or search text changed, bumping `scene_revision` if the list changed.
	fn find_shown(&mut self, polled: bool) {
		let shell = self.engine.ctx();
		if !polled && shell.search == self.searched {
			return;
		}
		self.searched.clone_from(&shell.search);
		let shown = scene::shown(&self.entities, &shell.scene, &shell.search);
		if shown != shell.shown {
			let shell = self.engine.ctx_mut();
			shell.shown = shown;
			shell.scene_revision += 1;
		}
	}
}

/// Applies `action`, a change to a component of `entity`, to the editor's copy, and posts it to the game.
fn post(app: &GraphicsApplication, entity: &mut scene::SceneEntity, action: &Action) -> Result<(), String> {
	const PLAIN: &str = "The entity failed to serialize. The most likely cause is a non-finite value. Check the edited field.";
	let refused = |kind: &str| format!("The most likely cause is that the entity has no `{kind}` that takes the change anymore.");
	let (message_type, payload) = match action {
		Action::Transform(delta) => {
			entity.transform = delta.applied_to(&entity.transform);
			(
				TRANSFORMATION_UPDATE_MESSAGE_TYPE,
				serde_json::to_string(&entity.transform).expect(PLAIN),
			)
		}
		// No message carries a name. The next poll lists the new one.
		Action::Setting { kind: "name", to, .. } => {
			let name = to.as_str().filter(|name| !name.is_empty()).ok_or_else(|| refused("name"))?;
			app.world()
				.factory::<crate::gameplay::Name>()
				.derive(entity.handle, crate::gameplay::Name::new(name.to_owned()));
			return Ok(());
		}
		Action::Setting { kind: "camera", from, to } => {
			let mut payload = serde_json::to_value(&entity.camera).expect(PLAIN);
			interaction::history::change(&mut payload, from, to);
			let camera = serde_json::from_value::<Camera>(payload).map_err(|_| refused("camera"))?;
			let payload = serde_json::to_string(&camera).expect(PLAIN);
			entity.camera = Some(camera);
			(CAMERA_UPDATE_MESSAGE_TYPE, payload)
		}
		Action::Setting { kind, from, to } => {
			let light = entity.light.as_mut().filter(|light| light.kind.property() == *kind);
			let light = light.ok_or_else(|| refused(kind))?;
			let mut payload = light.payload.clone();
			interaction::history::change(&mut payload, from, to);
			*light = light.with_payload(payload).ok_or_else(|| refused(kind))?;
			(light.kind.update_message(), light.payload.to_string())
		}
		Action::Spawn | Action::Delete => return Ok(()),
	};
	app.inspector().post_message(message_type, entity.handle, &payload)
}

/// Removes a carried mesh or light from the scene. A carried prefab hasn't spawned, so it only stops being carried.
fn remove_carried(app: &GraphicsApplication, carry: interaction::carry::Carry) {
	if let interaction::carry::Load::Spawned { root, .. } = carry.load
		&& let Err(error) = app.inspector().post_message(DELETE_MESSAGE_TYPE, root, "null")
	{
		log::warn!("The editor couldn't remove the carried mesh. {error} Check that the game registers inspector messages.");
	}
}

/// Collects command palette entries for `scope` (nodes, settings, explorable resources, commands, or placeable assets).
fn palette_entries(
	app: &GraphicsApplication,
	scope: &views::palette::Scope,
	graph: Option<&str>,
) -> Vec<views::palette::Entry> {
	use views::palette::{Entry, Kind, Scope};
	let settings = || app.inspector().configuration_parameters().into_iter().map(Entry::setting);
	let mut entries = Vec::new();
	match scope {
		Scope::Nodes => {
			if let Some(graph) = graph {
				let assets = assets(app, &["Material"]);
				let materials = create::root_materials(app, &assets);
				entries.extend(materials.filter(|(_, of)| of == graph).map(|(material, _)| Entry {
					detail: "New variant".to_owned(),
					..Entry::asset(material, Kind::Material)
				}));
			}
			let kinds = resource_management::formats::bemx::kinds::KINDS.iter();
			entries.extend(kinds.map(|kind| Entry::new(kind.name, Kind::Node)));
			return entries;
		}
		Scope::Configure => return settings().collect(),
		Scope::Explore => {
			let assets = assets(app, &["Mesh", "Image", "Flipbook", "Material", "Variant"]);
			explorable(app, &assets, &mut entries);
			// Only the explorer opens meshes: everywhere else, a mesh is placed.
			entries.extend(of_class(&assets, "Mesh").map(|asset| Entry::asset(asset, Kind::MeshPreview)));
			return entries;
		}
		Scope::Materials => {
			let assets = assets(app, &["Material"]);
			let materials = create::root_materials(app, &assets);
			return materials.map(|(material, _)| Entry::asset(material, Kind::Material)).collect();
		}
		Scope::Textures(_) => {
			return textures(&assets(app, &["Image", "Flipbook"])).collect();
		}
		Scope::Gyms => {
			return app.inspector().source_assets("level").map_or_else(
				|error| {
					log::warn!("The palette couldn't list the game's levels. {error}");
					Vec::new()
				},
				|levels| levels.into_iter().map(|level| Entry::new(level, Kind::Gym)).collect(),
			);
		}
		Scope::Folders(_) => {
			return app.inspector().source_folders().map_or_else(
				|error| {
					log::warn!("The palette couldn't list the game's folders. {error}");
					Vec::new()
				},
				|folders| folders.into_iter().map(|folder| Entry::new(folder, Kind::Folder)).collect(),
			);
		}
		// The editor lists the waypoints itself, from the scene or the gym.
		Scope::Waypoints | Scope::Entities => return entries,
		Scope::All | Scope::Place => {}
	}
	let assets = assets(
		app,
		match scope {
			Scope::All => &["Mesh", "Prefab", "Image", "Flipbook", "Material", "Variant"],
			_ => &["Mesh", "Prefab"],
		},
	);
	entries.extend(of_class(&assets, "Mesh").map(|asset| Entry::asset(asset, Kind::Mesh)));
	entries.extend(of_class(&assets, "Prefab").map(|asset| Entry::asset(asset, Kind::Prefab)));
	entries.extend(
		interaction::carry::LIGHTS
			.iter()
			.map(|light| Entry::new(light.name, Kind::Light(light))),
	);
	entries.push(Entry::new("Browse gym", Kind::BrowseGym));
	if *scope == Scope::All {
		entries.push(Entry::new("Save view as waypoint", Kind::SaveWaypoint));
		entries.push(Entry::new("Save view as camera", Kind::SaveCamera));
		entries.push(Entry::new("New level", Kind::NewLevel));
		entries.push(Entry::new("New material", Kind::NewMaterial));
		entries.push(Entry::new("New variant", Kind::NewVariant));
		explorable(app, &assets, &mut entries);
		entries.extend(settings());
	}
	entries
}

/// Lists the application's assets of `classes`, baked or not, or none when they can't be listed.
fn assets(app: &GraphicsApplication, classes: &[&str]) -> Vec<Asset> {
	app.inspector().assets(classes).unwrap_or_else(|error| {
		log::warn!("The palette couldn't list the game's assets. {error}");
		Vec::new()
	})
}

/// The `assets` that are, or can bake to, a resource of `class`.
fn of_class<'a>(assets: &'a [Asset], class: &str) -> impl Iterator<Item = &'a Asset> {
	assets.iter().filter(move |asset| asset.classes.iter().any(|of| of == class))
}

/// Appends what the editor opens from source files to `entries`: `.bemx` graphs, and the material variants and textures
/// in `assets`. A build without sources can open none of them, so it adds none.
fn explorable(app: &GraphicsApplication, assets: &[Asset], entries: &mut Vec<views::palette::Entry>) {
	use views::palette::{Entry, Kind};
	match app.inspector().source_assets("bemx") {
		Ok(graphs) => entries.extend(graphs.into_iter().map(|id| Entry::new(id, Kind::Graph))),
		Err(error) => {
			log::warn!("The palette couldn't list the game's material graphs. {error}");
			return;
		}
	}
	entries.extend(create::variants(app, assets).map(|asset| Entry::asset(asset, Kind::Variant)));
	entries.extend(textures(assets));
}

/// The PNG and JPEG images in `assets`, the formats the texture preview reads, but for those inside a model file.
fn textures(assets: &[Asset]) -> impl Iterator<Item = views::palette::Entry> {
	assets
		.iter()
		.filter(|asset| {
			!asset.id.contains('#') && [".png", ".jpg", ".jpeg"].iter().any(|extension| asset.id.ends_with(extension))
		})
		.map(|asset| views::palette::Entry::asset(asset, views::palette::Kind::Texture))
}
