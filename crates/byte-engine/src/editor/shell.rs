//! The editor's window chrome: a floating toolbar, the scene overview on the left, and the properties of the
//! selection on the right, with the game showing through the space between them. The panels are put together from
//! the editor's [kit](crate::editor::kit), in its look.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

mod graph_view;
mod gym_view;
mod hint_bar;
mod level_slider;
mod mesh_view;
mod panels;
mod preview_view;
mod resource_panels;
mod texture_view;
mod toasts;
mod variant_view;

use std::rc::Rc;

pub use panels::{Button, Label, Panel};
pub(crate) use panels::{Mount, Registration};
pub(crate) use resource_panels::{fits, open_room};

use crate::core::handle::Handle;
use crate::editor::interaction::gizmo::Tool;
use crate::editor::kit::theme::{
	ACCENT, ACCENT_LIGHT, AXIS_COLORS, CONTROL_CORNER, DANGER, FIELD_HEIGHT, HEADER_HEIGHT, INSET, MARGIN, MUTED, ROW_GAP,
	ROW_HEIGHT, SQUIRCLE, TEXT, TextRole, VALUE_FONT, hex, solid,
};
use crate::editor::kit::{self, theme};
use crate::editor::scene::SceneEntity;
use crate::editor::views::drawer;
use crate::editor::views::fields::{CAMERA, Change, LIGHT, Setting, TRANSFORM};
use crate::editor::views::icons;
use crate::editor::views::layers::{Layer, Layers};
use crate::editor::views::palette;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::{Events, Key};
use crate::ui::{Anchor, LayoutExtent, Position, Size, Sizing, Transform, UiPoint, Vector, flow};
use crate::ui::{ContainerContext, Context, ElementContext};
use crate::utils::RGBA;
use crate::utils::r#async::select;

/// The `Shell` struct is the state the editor's panels lay out from, which [`Editor::frame`](crate::editor::Editor::frame)
/// updates before each evaluation.
///
/// An application's own panels lay out in an [`EvaluationContext`] over it, through a
/// [`Panel`](crate::editor::Panel); its state is the editor's own.
pub struct Shell {
	/// The window's layout size, its pixels over [`Self::scale`]; see [Scale](/docs/reference/gui#scale).
	pub(crate) viewport: Size,
	/// The window's pixels per layout unit, which sizes what the editor draws in pixels, such as a preview's image.
	pub(crate) scale: f32,
	/// The entities the scene overview lists, as the editor last read them from the inspector.
	pub(crate) scene: Vec<SceneEntity>,
	/// Advanced whenever an entity appears, disappears, or is renamed, so the list knows to rebuild.
	pub(crate) scene_revision: u64,
	/// The entity the properties panel shows, chosen by clicking its row.
	pub(crate) selected: Option<Handle>,
	/// What the search field holds.
	pub(crate) search: String,
	/// Whether a key asked the search field to take text, as a click on it does, until the field takes the focus.
	pub(crate) search_scene: bool,
	/// The entities the overview lists for the search, in order, which [`Editor::frame`](crate::editor::Editor::frame)
	/// finds; a change advances `scene_revision`.
	pub(crate) shown: Vec<Handle>,
	/// The editor's modes, from the scene up: what shows, and what takes input.
	pub(crate) layers: Layers,
	/// What the gizmo does to the selection, as the toolbar picked it.
	pub(crate) tool: Tool,
	/// The last change the properties panel made, and the entity it changed, until the editor posts it to the game.
	pub(crate) edit: Option<(Handle, Change)>,
	/// Whether the canvas asked to save the open graph, until the editor writes it through the inspector.
	pub(crate) save_graph: bool,
	/// The setting the texture's properties panel changed, until the editor writes it to the texture's sidecar.
	pub(crate) texture_edit: Option<resource_management::asset::ImageSetting>,
	/// The editor's own camera, while the game window shows it instead of the game's.
	pub(crate) view_camera: Option<Handle>,
	/// The parameter the variant's panel changed, by name, with its new value, until the editor writes it to the
	/// variant's file.
	pub(crate) variant_edit: Option<(String, serde_json::Value)>,
	/// The palette a panel asked for, such as the textures a variant's parameter can show, until the editor opens it.
	pub(crate) ask_palette: Option<crate::editor::views::palette::Scope>,
	/// The image the gym being browsed is drawn into, once the renderer opened it.
	pub(crate) gym_image: Option<crate::ghi::ImageHandle>,
	/// Whether the gym's Place button was clicked, until the editor carries the pick into the scene.
	pub(crate) place_gym: bool,
	/// The image the window's preview is drawn into, once the renderer opened it.
	pub(crate) preview: Option<crate::ghi::ImageHandle>,
	/// Where a drag over the preview started and where it reached, in arcball coordinates, until the editor turns the
	/// preview's subject by it; see [`crate::editor::views::preview::Framing::turn`].
	pub(crate) turn: Option<([f32; 2], [f32; 2])>,
	/// How many steps the preview was scrolled closer, until the editor moves its camera by them.
	pub(crate) zoom: f32,
	/// Whether the preview window's drawers should show: while what the window shows fits between them.
	pub(crate) drawer_open: bool,
	/// How much of the preview window's drawers show, from 0 hidden to 1 in place, which centers what the window shows
	/// in the room they leave.
	pub(crate) drawer_shown: f32,
	/// The widths of the preview window's left and right drawers, 0 for one it doesn't have, which the room between
	/// them is measured by.
	pub(crate) drawers: [f32; 2],
	/// The detail level the preview draws its mesh at, which the level slider sets, or `None` to select levels by
	/// distance.
	pub(crate) detail_level: Option<u32>,
	/// The entity the properties panel's trash button deleted, until the editor posts the deletion to the game.
	pub(crate) delete: Option<Handle>,
	/// The game's warnings and errors, shown as toasts.
	pub(crate) toasts: crate::editor::views::toasts::Toasts,
	/// The keys held down, as the editor keeps them; Alt turns a click on a material's name into copying its resource
	/// id.
	pub(crate) held: crate::editor::interaction::bindings::Held,
	/// Text a click asked to put on the clipboard, until the editor puts it there.
	pub(crate) copy: Option<String>,
	/// The panels the application registered for its component types, which the entity panel shows at its bottom.
	pub(crate) panels: Vec<panels::Registration>,
	/// The messages the application's panels posted, by entity and type, with their JSON payloads, until the editor
	/// posts them through the inspector.
	pub(crate) posts: Vec<(Handle, &'static str, String)>,
	/// Where the pointer dragging the gizmo is, in normalized window coordinates, or `None` while nothing is dragged.
	/// The editor writes it only when it changes, so the hint bar wakes only then.
	pub(crate) dragged: Option<[f32; 2]>,
	/// Whether a press ran a binding since the last modifiers went down, which finished what they started.
	pub(crate) finished: bool,
	/// The open palette's height, as it last fitted its results, which the editor tests the pointer against; see
	/// [`palette::contains`].
	pub(crate) palette_height: f32,
	/// Whether the scene drawer has left the window, which a closed editor draws until.
	pub(crate) drawer_gone: bool,
	/// The icons the editor draws, by purpose; see [`crate::editor::views::icons`].
	pub(crate) icons: Box<[(&'static str, Vector)]>,
	/// The thumbnails of the resources the open palette's rows show, by ID, which the editor hands over as they're
	/// read; emptied when the palette closes.
	pub(crate) thumbnails: std::collections::HashMap<String, crate::ui::ImageSource>,
	/// Advanced whenever `thumbnails` gains one, so the palette draws its rows again.
	pub(crate) thumbnail_revision: u64,
}

impl Shell {
	pub(crate) fn new(viewport: Size, icons: Box<[(&'static str, Vector)]>) -> Self {
		Self {
			viewport,
			icons,
			scale: 1.0,
			scene: Vec::new(),
			scene_revision: 0,
			selected: None,
			search: String::new(),
			search_scene: false,
			shown: Vec::new(),
			layers: Layers::default(),
			tool: Tool::Move,
			edit: None,
			delete: None,
			save_graph: false,
			texture_edit: None,
			variant_edit: None,
			ask_palette: None,
			gym_image: None,
			place_gym: false,
			view_camera: None,
			preview: None,
			turn: None,
			zoom: 0.0,
			drawer_open: true,
			drawer_shown: 0.0,
			drawers: [0.0; 2],
			detail_level: None,
			toasts: Default::default(),
			held: Default::default(),
			copy: None,
			panels: Vec::new(),
			posts: Vec::new(),
			dragged: None,
			finished: false,
			palette_height: 0.0,
			drawer_gone: true,
			thumbnails: std::collections::HashMap::new(),
			thumbnail_revision: 0,
		}
	}

	/// Deletes the selected entity: drops it from the panel's copy of the scene and the selection at once, and from
	/// the game once the editor posts [`Self::delete`].
	fn delete_selection(&mut self) {
		let Some(selected) = self.selected.take() else {
			return;
		};
		self.scene.retain(|entity| entity.handle != selected);
		self.shown.retain(|handle| *handle != selected);
		self.scene_revision += 1;
		self.delete = Some(selected);
	}

	/// Changes the selected entity through [`Self::edit`], which the editor applies to the panel's copy and posts to
	/// the game.
	fn edit_selection(&mut self, change: Change) {
		if let Some(selected) = self.selected {
			self.edit = Some((selected, change));
		}
	}

	/// The camera the game window shows, the one the editor picks and draws the gizmo through: the editor's own while
	/// it flies, or the game's.
	pub(crate) fn camera(&self) -> Option<Handle> {
		self.view_camera.or_else(|| {
			self.scene
				.iter()
				.find(|entity| entity.camera.is_some())
				.map(|entity| entity.handle)
		})
	}

	/// Which registered panels `entity` shows, one bit per [`Self::panels`] entry: those of the component types it has,
	/// among the first 64 registered.
	fn panels_of(&self, entity: &SceneEntity) -> u64 {
		let types = &entity.types;
		self.panels
			.iter()
			.take(64)
			.enumerate()
			.filter(|(_, panel)| types.contains(&panel.component))
			.fold(0, |shown, (index, _)| shown | 1 << index)
	}

	/// The selected entity, while it is still in the scene.
	pub(crate) fn selection(&self) -> Option<&SceneEntity> {
		let selected = self.selected?;
		self.scene.iter().find(|entity| entity.handle == selected)
	}
}

/// The width of the scene drawer that shows, against the window's left edge.
const SIDEBAR_WIDTH: f32 = 260.0;
const PROPERTIES_WIDTH: f32 = 300.0;
/// The width of what a properties block holds, inside the panel's insets.
pub(crate) const CONTENT_WIDTH: f32 = PROPERTIES_WIDTH - INSET * 2.0;
/// The gap between the blocks of the properties panel.
const BLOCK_GAP: f32 = 12.0;
/// The width of the name before each row of the transform block.
const ROW_LABEL_WIDTH: f32 = 54.0;
const TOOL_WIDTH: f32 = 64.0;
pub(crate) const TOOL_HEIGHT: f32 = 26.0;
const TOOLBAR_HEIGHT: f32 = 40.0;

/// Builds the chrome, then follows the scene, the selection, and whether the editor is open.
pub(crate) async fn shell(root: &mut EvaluationContext<Shell>) {
	let (sidebar, mut content) = sidebar(root).await;
	let (mut outline, mut empty) = scene_list(&mut content).await;
	let mut fields = properties(root).await;
	root.element("toolbar").component(async |ctx| toolbar(ctx).await).await;

	// The gym's panel goes under the palette, which finds the gym's waypoints over it.
	root.element("gym").component(async |ctx| gym_view::gym_view(ctx).await).await;
	root.element("palette").component(async |ctx| palette_view(ctx).await).await;
	root.element("toasts").component(async |ctx| toasts::toasts(ctx).await).await;
	root.element("hints")
		.component(async |ctx| hint_bar::hint_bar(ctx).await)
		.await;

	let mut shown_selection = None;
	// The editor starts closed, with the drawer hidden; the engine moves it whenever the editor opens or closes.
	let drawer_shown = &sidebar.shown;
	let mut gone = true;
	// The loop wakes only when what it shows changes: whether the editor is open, the scene, or the selection, with the
	// panel's settings block and the game's panels it has.
	let mut state = root.proactive(|shell: &Shell| {
		let selection = shell
			.selection()
			.map(|entity| (entity.handle, Part::of(entity), shell.panels_of(entity)));
		// The selected entity's row in the list, which the list's outline slides to.
		let row = shell
			.selected
			.and_then(|selected| shell.shown.iter().position(|shown| *shown == selected));
		// Whether the list is empty, and if so whether a search emptied it.
		let emptied = shell.shown.is_empty().then(|| !shell.search.trim().is_empty());
		(shell.layers.open(), shell.scene_revision, selection, row, emptied)
	});
	loop {
		// What woke the loop.
		enum Woke {
			State,
			Moved,
		}
		let woke = select! {
			_ = state.next() => Woke::State,
			_ = drawer_shown.moved() => Woke::Moved,
		};
		match woke {
			// The drawer left: the editor's render pass can stop drawing.
			Woke::Moved => {
				if drawer_shown.current().await == 0.0 && !gone {
					gone = true;
					root.with(|shell: &mut Shell| shell.drawer_gone = true).await;
				}
			}
			Woke::State => {
				let Some(&(open, revision, selection, row, emptied)) = state.latest() else {
					continue;
				};
				// A drawer turned back partway starts from where it stands.
				sidebar.follow(open).await;
				if open && gone {
					gone = false;
					root.with(|shell: &mut Shell| shell.drawer_gone = false).await;
				}
				let message = match emptied {
					Some(true) => "No matches",
					Some(false) => "No entities",
					None => "",
				};
				empty.update_text(|t| t.content(message)).await;
				let offset = row.map(|row| row as f32 * (ROW_HEIGHT + ROW_GAP as f32));
				outline.follow(offset).await;
				// The panel follows the selection, its name as the list does, and its settings block; the fields
				// follow their values on their own.
				let selection = selection.map(|selection| (selection, revision));
				if selection != shown_selection {
					shown_selection = selection;
					fields.show(root).await;
				}
			}
		}
	}
}

/// Builds a resource window's interface: the material graph's canvas, the texture's preview, the variant's
/// parameters, or the mesh's preview, whichever is at the bottom of its layers, under the palette that opens over it.
pub(crate) async fn window(root: &mut EvaluationContext<Shell>) {
	root.element("graph")
		.component(async |ctx| graph_view::graph_view(ctx).await)
		.await;
	root.element("texture")
		.component(async |ctx| texture_view::texture_view(ctx).await)
		.await;
	root.element("variant")
		.component(async |ctx| variant_view::variant_view(ctx).await)
		.await;
	root.element("mesh")
		.component(async |ctx| mesh_view::mesh_view(ctx).await)
		.await;
	root.element("palette").component(async |ctx| palette_view(ctx).await).await;
	// The views run on their own; the root only keeps them mounted.
	std::future::pending::<()>().await;
}

/// The scene drawer, against the window's left edge and as tall as the window, hidden, and its header; [`scene_list`]
/// fills in the rows under them.
async fn sidebar(root: &mut EvaluationContext<Shell>) -> (kit::Drawer<Shell>, EvaluationContext<Shell>) {
	let (sidebar, mut content) = kit::Drawer::declare(root, "sidebar", kit::Side::Left, SIDEBAR_WIDTH, Sizing::full(), 0.0).await;
	let width = SIDEBAR_WIDTH - INSET * 2.0;
	kit::header(&mut content, "Scene", width).await;
	content
		.element("search")
		.component(async move |ctx| search_field(ctx, width).await)
		.await;
	(sidebar, content)
}

/// Declares the scene list under the sidebar's `content`: one row per entity the search shows, kept in step with the
/// scene by [`EvaluationContext::each`]. Returns the highlight that marks the selected row, and the message that shows
/// while the list is empty.
async fn scene_list(content: &mut EvaluationContext<Shell>) -> (kit::Highlight<Shell>, EvaluationContext<Shell>) {
	let width = SIDEBAR_WIDTH - INSET * 2.0;
	let mut list = content
		.element("list")
		.container(|c| {
			// The list takes the drawer's height under the header and the search field.
			c.width(width.into())
				.height(Sizing::fill())
				// The UI has no scroll container, so rows past the bottom are cut.
				.clip(true)
				.flow(flow::column_with_gap(ROW_GAP))
				.role(crate::ui::Role::List)
				.label("Scene")
		})
		.await;
	let outline = kit::Highlight::declare(&mut list, Position::absolute(0, 0), width, ROW_HEIGHT).await;
	// Out of the list's flow, so it takes no row's place.
	let mut empty_line = list
		.element("empty")
		.container(|c| {
			c.absolute_position(0, 0)
				.width(width.into())
				.height(ROW_HEIGHT.into())
				.flow(flow::centered_row)
		})
		.await;
	let empty = kit::label(&mut empty_line, "text", "", TextRole::Label).await;
	list.each(
		|shell: &Shell| &shell.shown,
		async move |ctx, handle| row(ctx, handle, width).await,
	)
	.await;
	(outline, empty)
}

/// The search field over the scene list, whose text is [`Shell::search`].
///
/// It takes the keyboard's focus only once it's clicked, so until then the keys fly the editor's camera. Enter, Escape,
/// or a press outside the well gives them back and keeps the search.
async fn search_field(ctx: &mut EvaluationContext<Shell>, width: f32) {
	const HINT: &str = "Search by name, or type:Camera";
	let mut field = kit::SearchField::declare(ctx, "well", [width, FIELD_HEIGHT], 8.0, 12.0, HINT).await;
	// A click on the well, or the `/` key through the shell, starts the typing.
	let mut asked = ctx.proactive(|shell: &Shell| shell.search_scene);

	loop {
		select! {
			_ = field.well.on(Events::Actuated) => {},
			wanted = asked.next() => if !*wanted { continue },
		}
		ctx.with(|shell: &mut Shell| {
			shell.search_scene = false;
			typing(shell, true);
		})
		.await;
		field.set_typing(true).await;
		field.input.request_focus().await;
		loop {
			select! {
				edit = field.input.on_text_edit() => {
					let search = ctx
						.with(move |shell: &mut Shell| {
							edit.edit.apply_to(&mut shell.search);
							shell.search.clone()
						})
						.await;
					field.show(&search).await;
				},
				_ = field.input.on_key(Key::Enter) => break,
				_ = field.input.on_key(Key::Escape) => break,
				// A press outside the well takes the focus, which ends the typing.
				_ = field.input.focus_change(true) => break,
			}
		}
		field.input.release_focus().await;
		ctx.with(|shell: &mut Shell| typing(shell, false)).await;
		field.set_typing(false).await;
	}
}

/// Stands the editor's shortcuts down while a field takes typed text, so Escape stops the typing instead of popping a
/// layer; a [`kit::Typing`] hook.
pub(crate) fn typing(shell: &mut Shell, on: bool) {
	if on {
		shell.layers.push(Layer::Typing);
	} else {
		shell.layers.close(|layer| matches!(layer, Layer::Typing));
	}
}

/// The command palette: while it's open, a search field over the meshes it finds, the highlighted one lit.
///
/// The panel is declared each time the palette opens and removed when it closes, so it starts from an empty search.
/// It takes the keyboard's focus while it shows, and its removal takes the focus with it.
async fn palette_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		// Waiting on the layer reads it only when the shell changed, so a closed view asks for no frames.
		let mut open = ctx.proactive(|shell: &Shell| shell.layers.palette().is_some());
		while !*open.next().await {}
		let mut frame = palette_panel(ctx).await;
		frame.remove().await;
	}
}

/// Declares the open palette's panel and keeps it current until the palette closes, then returns it for removal.
///
/// The panel arrives as it opens and leaves once it closes, placed by [`look`] from how much of it shows; it's returned
/// once it has left.
async fn palette_panel(ctx: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let width = palette::WIDTH - palette::INSET * 2.0;
	// The panel grows with its results, and the shell keeps the height it grows to in `Shell::palette_height`.
	let mut height = palette::FIELD_HEIGHT + palette::INSET * 2.0;
	let mut frame = kit::panel(ctx, "frame", 1.0, |c| {
		c.role(crate::ui::Role::Dialog)
			.label("Command palette")
			.position(Position::anchored(Anchor::Center(0.0), Anchor::Start(palette::TOP)))
			.width(palette::WIDTH.into())
			.height(Sizing::fit())
			.padding(palette::INSET, palette::INSET)
			.flow(flow::column_with_gap(palette::GAP as u32))
			.opacity(0.0)
			.transform(look(0.0))
	})
	.await;
	// The scope's prompt fills in the hint with the first results.
	let mut field = kit::SearchField::declare(&mut frame, "well", [width, palette::FIELD_HEIGHT], 10.0, 14.0, "").await;
	// One highlight behind the rows slides to the highlighted one. It's declared before the rows, so they draw over
	// it, and it moves by its transform, so following the highlight never lays the panel out again.
	let rows_top = palette::INSET + palette::FIELD_HEIGHT + palette::GAP;
	let mut marker = kit::Highlight::declare(
		&mut frame,
		Position::absolute(palette::INSET, rows_top),
		width,
		palette::ROW_HEIGHT,
	)
	.await;
	// The panel arrives as the engine moves it, while the loop waits for the rest.
	let frame_id = frame.id();
	let arrival = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(frame_id, |c| c.opacity(v.current).transform(look(v.current)))
		})
		.await;
	arrival
		.update(|arrival| drawer::head(arrival, true, palette::ENTER, palette::EXIT))
		.await;
	field.input.request_focus().await;
	ctx.with(move |shell: &mut Shell| shell.palette_height = height).await;
	// The frame's extent the shell was last told.
	let mut known = LayoutExtent::default();

	let mut rows: Option<EvaluationContext<Shell>> = None;
	let mut shown = None;
	// What the palette shows follows the scope's results and a setting typed over it; it closes once it reads `None`.
	let mut state = ctx.proactive(|shell: &Shell| {
		let layers = &shell.layers;
		let setting = layers.setting().map(|setting| setting.revision);
		layers
			.palette()
			.map(|palette| (palette.revision, layers.revision, setting, shell.thumbnail_revision))
	});
	state.next().await;
	while let Some(Some(revision)) = state.latest().copied() {
		if shown != Some(revision) {
			shown = Some(revision);
			// A shortcut can switch the open palette to another scope, which says what it finds, and a setting opened
			// over it shows its own row and value.
			// Each row's thumbnail is read with the rows, so the rows and their pictures come from one revision.
			let shown_now = ctx
				.with(|shell: &mut Shell| {
					let shown = palette_shown(&shell.layers)?;
					let thumbnails: Vec<_> = (shown.0.iter())
						.map(|entry| {
							shell
								.thumbnails
								.get(&entry.label)
								.filter(|_| entry.kind.has_thumbnail())
								.cloned()
						})
						.collect();
					Some((shown, thumbnails))
				})
				.await;
			let Some(((results, highlight, search, prompt), thumbnails)) = shown_now else {
				break;
			};
			field.set_hint(prompt, &search).await;
			if let Some(mut previous) = rows.take() {
				previous.remove().await;
			}
			// Without results there's no list, so no gap opens under the field.
			if !results.is_empty() {
				let mut list = frame
					.element("rows")
					.container(|c| {
						c.width(width.into())
							.height(Sizing::fit())
							.flow(flow::column)
							.role(crate::ui::Role::List)
							.label("Results")
					})
					.await;
				for (index, (entry, thumbnail)) in results.iter().zip(thumbnails).enumerate() {
					palette_row(&mut list, index, entry, thumbnail, width).await;
				}
				rows = Some(list);
			}
			let offset = (!results.is_empty()).then_some(highlight as f32 * palette::ROW_HEIGHT);
			marker.follow(offset).await;
		}
		select! {
			_ = state.next() => {},
			edit = field.input.on_text_edit() => {
				let text = ctx
					.with(move |shell: &mut Shell| {
						// The field holds the value of a setting being typed, or the palette's search otherwise.
						if let Some(setting) = shell.layers.setting_mut() {
							setting.type_edit(edit.edit);
							Some(setting.value.clone())
						} else {
							shell.layers.palette_mut().map(|palette| palette.edit_search(edit.edit))
						}
					})
					.await;
				// A text field shows only what it's given, so it's given what was typed.
				if let Some(text) = text {
					field.show(&text).await;
				}
			},
			// The palette keeps the keyboard while it's open, so a press elsewhere that takes the focus gives it back.
			_ = field.input.focus_change(true) => field.input.request_focus().await,
			extent = frame.extent_change(known) => {
				known = extent;
				height = extent.size.y();
				ctx.with(move |shell: &mut Shell| shell.palette_height = height).await;
			},
		}
	}
	// The palette closed: the panel leaves from wherever it stands before it's removed.
	arrival
		.update(|arrival| drawer::head(arrival, false, palette::ENTER, palette::EXIT))
		.await;
	arrival.settled().await;
	frame
}

/// The transform that places the palette's panel while `shown` of it shows: it drops in from a little above and grows
/// from a little smaller about its top edge as it arrives, and lifts and shrinks the same way as it leaves.
fn look(shown: f32) -> Transform {
	Transform::identity()
		.translate_y(-10.0 * (1.0 - shown))
		.scale(0.96 + 0.04 * shown)
		.origin(UiPoint::new(0.5, 0.0))
}

/// What the open palette shows: its rows, the highlighted one, the field's text, and what the field says while it's
/// empty. A setting being typed over it shows its own row and value instead.
fn palette_shown(layers: &Layers) -> Option<palette::Shown> {
	match layers.setting() {
		Some(setting) => Some(setting.shown()),
		None => layers.palette().map(palette::State::shown),
	}
}

/// The side of the square a palette row shows its thumbnail or icon in, in pixels.
const ROW_PICTURE: f32 = 24.0;

/// One palette entry: its resource's thumbnail, or an icon tinted by what it is until one arrives, its name, and its
/// full ID when the name shortens it. The panel's highlight lights it from behind.
async fn palette_row(
	parent: &mut EvaluationContext<Shell>,
	index: usize,
	entry: &palette::Entry,
	thumbnail: Option<crate::ui::ImageSource>,
	width: f32,
) {
	let mut row = parent
		.element(format_args!("{index}"))
		.container(|c| {
			c.width(width.into())
				.height(palette::ROW_HEIGHT.into())
				.corner_radius(6.0)
				.corner_exponent(SQUIRCLE)
				.clip(false)
				.padding(12.0, 0.0)
				.flow(flow::centered_row_with_gap(10))
				.role(crate::ui::Role::ListItem)
		})
		.await;
	// Every row keeps the same square, so names line up whether a row shows a picture or an icon.
	let mut picture = row
		.element("picture")
		.container(|c| {
			c.width(ROW_PICTURE.into())
				.height(ROW_PICTURE.into())
				.corner_radius(4.0)
				.corner_exponent(SQUIRCLE)
				.clip(true)
				.flow(flow::center)
		})
		.await;
	if let Some(thumbnail) = thumbnail {
		let side = resource_management::resources::thumbnail::THUMBNAIL_EXTENT;
		picture
			.element("thumbnail")
			.image(side, side, thumbnail, |i| {
				i.width(ROW_PICTURE.into()).height(ROW_PICTURE.into())
			})
			.await;
	} else {
		row_icon(&mut picture, entry.kind).await;
	}
	row.element("name")
		.text(entry.name(), |t| t.font_size(13.0).style([solid(TEXT)]))
		.await;
	// A setting's value, or what it takes while it's edited, says more than its name repeated would.
	let detail = if entry.detail.is_empty() {
		&entry.label
	} else {
		&entry.detail
	};
	if entry.name() != detail {
		row.element("id")
			.text(detail, |t| t.font_size(11.5).font(VALUE_FONT).style([solid(MUTED)]))
			.await;
	}
}

/// Draws the icon of what choosing an entry of `kind` does, or a tinted square when the editor has no icon for it.
async fn row_icon(parent: &mut EvaluationContext<Shell>, kind: palette::Kind) {
	let icon = find_icon(parent, kind.icon()).await;
	kit::badge(parent, icon.as_ref(), 12.0, kind_tint(kind)).await;
}

/// The gradient a palette entry's icon takes, so each kind reads at a glance: meshes and the scene's entities in the
/// accent, as the scene's rows are, indigo prefabs, amber lights, pink materials and their commands, blue textures, gray nodes, teal
/// settings, and violet levels and waypoints.
fn kind_tint(kind: palette::Kind) -> [RGBA; 2] {
	match kind {
		palette::Kind::Mesh | palette::Kind::MeshPreview | palette::Kind::Entity(_) => [ACCENT_LIGHT, ACCENT],
		palette::Kind::Prefab => [hex(0x8A93F0, 1.0), hex(0x5E6AD2, 1.0)],
		palette::Kind::Light(_) => [hex(0xFFD27A, 1.0), hex(0xF5A524, 1.0)],
		palette::Kind::Graph
		| palette::Kind::Variant
		| palette::Kind::Material
		| palette::Kind::NewMaterial
		| palette::Kind::NewVariant => [hex(0xF29BD4, 1.0), hex(0xD9539F, 1.0)],
		palette::Kind::Texture => [hex(0x8CC4FF, 1.0), hex(0x3D8BE0, 1.0)],
		palette::Kind::Node => [hex(0xB9BCC4, 1.0), hex(0x6E737C, 1.0)],
		palette::Kind::Setting(_) => [hex(0x7FE3E0, 1.0), hex(0x2BA8A4, 1.0)],
		palette::Kind::NewLevel
		| palette::Kind::Folder
		| palette::Kind::BrowseGym
		| palette::Kind::Gym
		| palette::Kind::Waypoint(_)
		| palette::Kind::SaveWaypoint => [hex(0xC9A4FF, 1.0), hex(0x8B5CF6, 1.0)],
	}
}

/// One entity's row: it selects the entity when clicked, lifts under the pointer, and follows the entity's name. The
/// list's highlight marks the selected row.
async fn row(ctx: &mut EvaluationContext<Shell>, handle: Handle, width: f32) {
	let mut row = kit::Button::declare(ctx, "row", kit::Look::Quiet(TEXT), kit::Face::Empty, |c| {
		c.width(width.into())
			.height(ROW_HEIGHT.into())
			.clip(false)
			.padding(10.0, 0.0)
			.flow(flow::centered_row_with_gap(8))
	})
	.await;
	let icon = find_icon(ctx, icons::ENTITY).await;
	kit::badge(&mut row.element, icon.as_ref(), 12.0, [ACCENT_LIGHT, ACCENT]).await;
	let mut label = kit::label(&mut row.element, "label", "", TextRole::Body).await;
	let mut kind = kit::label(&mut row.element, "kind", "", TextRole::Detail).await;
	// The scene's revision, which a rename advances, so the row reads its names only when they may have changed.
	let mut revision = ctx.proactive(|shell: &Shell| shell.scene_revision);

	loop {
		select! {
			_ = row.clicked() => {
				ctx.with(move |shell: &mut Shell| shell.selected = Some(handle)).await;
			},
			_ = revision.next() => {
				let names = ctx
					.with(move |shell: &mut Shell| {
						let entity = shell.scene.iter().find(|entity| entity.handle == handle)?;
						Some((entity.label().to_string(), entity.kind.clone()))
					})
					.await;
				if let Some((name, type_name)) = names {
					label.update_text(|t| t.content(&name)).await;
					// The type shows beside the name only when it says something the name doesn't.
					kind.update_text(|t| t.content(if type_name != name { type_name.as_str() } else { "" })).await;
				}
			},
		}
	}
}

/// The `Part` struct names the settings block the panel shows under the selection's transform: a camera's or a
/// light's, with those of the block's settings the entity has, since a light shows its settings as authored.
#[derive(Clone, Copy)]
struct Part {
	handle: Handle,
	title: &'static str,
	settings: &'static [Setting],
	/// One bit per setting in `settings`, set for those the entity has.
	shown: u32,
}

impl Part {
	/// The key the part's settings block is declared under, unique per entity and part.
	fn key(&self) -> String {
		format!("{} {}", self.title, self.handle.id())
	}

	/// The settings block `entity` shows, or `None` for an entity that's neither a camera nor a light.
	fn of(entity: &SceneEntity) -> Option<Self> {
		let (title, settings) = match &entity.light {
			_ if entity.camera.is_some() => ("Camera", &CAMERA[..]),
			Some(light) => (light.kind.title(), &LIGHT[..]),
			None => return None,
		};
		let shown = settings
			.iter()
			.enumerate()
			.filter(|(_, setting)| setting.applies(entity))
			.fold(0, |shown, (index, _)| shown | 1 << index);
		Some(Self {
			handle: entity.handle,
			title,
			settings,
			shown,
		})
	}

	/// The settings the block shows, in order.
	fn settings(&self) -> impl Iterator<Item = &'static Setting> {
		let shown = self.shown;
		self.settings
			.iter()
			.enumerate()
			.filter(move |(index, _)| shown & 1 << index != 0)
			.map(|(_, setting)| setting)
	}
}

/// Two parts are the same block when they're the same kind of block, for the same entity, with the same settings.
impl PartialEq for Part {
	fn eq(&self, other: &Self) -> bool {
		self.handle == other.handle && self.title == other.title && self.shown == other.shown
	}
}

/// The properties panel's parts that follow the selection: the panel, which grows to hold the blocks the selection
/// has, the name, the transform block, and the camera's or light's settings block.
struct Fields {
	/// The panel, which fits the blocks it stacks.
	panel: EvaluationContext<Shell>,
	/// The transform block, while the selection has a transform. Its fields follow the selection on their own.
	transform: Option<EvaluationContext<Shell>>,
	/// The settings block and the part it shows, while the selection is a camera or a light.
	part: Option<(Part, EvaluationContext<Shell>)>,
	/// The application's panel blocks the selection shows, and the entity and registered panels they're for; see
	/// [`Shell::panels_of`].
	panels: ((Option<Handle>, u64), Vec<EvaluationContext<Shell>>),
}

impl Fields {
	/// Shows the selected entity's transform block while it has a transform, its settings block while it's a camera or a light, and the application's panels for its component types.
	async fn show(&mut self, root: &mut EvaluationContext<Shell>) {
		let selection = root
			.with(|shell: &mut Shell| {
				let entity = shell.selection()?;
				let shown = shell.panels_of(entity);
				// Each panel is started with its own function, so the list is read here, while the shell is at hand.
				let panels = shell
					.panels
					.iter()
					.enumerate()
					.filter(|(index, _)| shown & 1 << index != 0)
					.map(|(_, panel)| (panel.title, Rc::clone(&panel.mount)))
					.collect::<Vec<_>>();
				Some((entity.label().to_string(), Part::of(entity), entity.handle, shown, panels))
			})
			.await;
		let (selection, handle, shown_panels, panels) = match selection {
			Some((label, part, handle, shown, panels)) => (Some((label, part)), Some(handle), shown, panels),
			None => (None, None, 0, Vec::new()),
		};

		// The scene holds only entities with a transform, so every selection has one.
		let transform = selection.is_some();
		// A settings block belongs to one entity, so it's declared again for another one.
		let part = selection.and_then(|(_, part)| part);
		let part_changed = self.part.as_ref().map(|(shown, _)| *shown) != part;
		let transform_changed = self.transform.is_some() != transform;
		// A panel belongs to one entity, as a settings block does, so another selection starts it again.
		let panels_changed = part_changed || transform_changed || self.panels.0 != (handle, shown_panels);
		if !part_changed && !transform_changed && !panels_changed {
			return;
		}
		// Blocks stack in the order they're declared, so the blocks under one that changes come off too, to be
		// declared again under it: the panels under the settings block, and both under the transform block.
		for mut block in self.panels.1.drain(..) {
			block.remove().await;
		}
		if (part_changed || transform_changed)
			&& let Some((_, mut block)) = self.part.take()
		{
			block.remove().await;
		}
		if transform_changed {
			match self.transform.take() {
				Some(mut block) => block.remove().await,
				None => self.transform = Some(transform_block(&mut self.panel).await),
			}
		}
		if let Some(part) = part
			&& self.part.is_none()
		{
			self.part = Some((part, settings_block(&mut self.panel, part).await));
		}
		self.panels.0 = (handle, shown_panels);
		if let Some(handle) = handle {
			for (index, (title, mount)) in panels.into_iter().enumerate() {
				self.panels
					.1
					.push(panel_block(&mut self.panel, handle, index, title, mount).await);
			}
		}
	}
}

/// The properties panel: a block for each part of the selected entity, the entity itself with its name, its
/// transform, and its camera's or light's settings.
async fn properties(root: &mut EvaluationContext<Shell>) -> Fields {
	let mut panel_element = kit::panel(root, "properties", 1.0, |c| {
		c.role(crate::ui::Role::Group)
			.label("Properties")
			.position(Position::anchored(Anchor::End(MARGIN), Anchor::Start(MARGIN)))
			.width(PROPERTIES_WIDTH.into())
			// As tall as the blocks the selection has, inset like the other panels' content but with the wider gap
			// that sets the blocks apart.
			.height(Sizing::fit())
			.padding(INSET, INSET)
			.flow(flow::column_with_gap(BLOCK_GAP as u32))
	})
	.await;
	let width = PROPERTIES_WIDTH - INSET * 2.0;

	// The entity block is the one every selection has, so its header holds the trash button; the other blocks come
	// and go with the parts the entity has.
	let (mut entity_block, mut entity_header) = kit::block(&mut panel_element, "entity", "Entity", CONTENT_WIDTH).await;
	entity_block
		.element("name")
		.component(async move |ctx| name_field(ctx, width).await)
		.await;
	entity_header
		.element("delete")
		.component(async move |ctx| delete_button(ctx, width).await)
		.await;

	Fields {
		panel: panel_element,
		transform: None,
		part: None,
		panels: ((None, 0), Vec::new()),
	}
}

/// The transform block: a row of three fields for each of the position, rotation, and scale.
async fn transform_block(blocks: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let width = PROPERTIES_WIDTH - INSET * 2.0;
	let (mut transform_block, _) = kit::block(blocks, "transform", "Transform", width).await;
	// Each row is one sunken well split three ways by two one-pixel dividers.
	let vector_width = width - ROW_LABEL_WIDTH - 6.0;
	let field_width = (vector_width - 2.0) / 3.0;
	for (row, (label, settings)) in TRANSFORM.iter().enumerate() {
		let mut line = transform_block
			.element(("row", row))
			.container(|c| {
				c.width(width.into())
					.height(FIELD_HEIGHT.into())
					.flow(flow::centered_row_with_gap(6))
			})
			.await;
		let mut name = line
			.element("label")
			.container(|c| {
				c.width(ROW_LABEL_WIDTH.into())
					.height(FIELD_HEIGHT.into())
					.flow(flow::centered_row)
			})
			.await;
		kit::label(&mut name, "text", *label, TextRole::Detail).await;
		let mut vector = line
			.element("vector")
			.container(|c| {
				c.width(vector_width.into())
					.height(FIELD_HEIGHT.into())
					.corner_radius(CONTROL_CORNER)
					.corner_exponent(SQUIRCLE)
					// The parts' fills stop at the well's rounded corners.
					.clip(true)
					.flow(flow::centered_row)
					.style(theme::well())
			})
			.await;
		for (index, setting) in settings.iter().enumerate() {
			if index > 0 {
				vector
					.element(("divider", index))
					.container(|c| c.width(1.into()).height(14.into()).style([solid(hex(0xFFFFFF, 0.08))]))
					.await;
			}
			vector
				.element(setting.label)
				.component(async move |ctx| setting_field(ctx, setting, field_width, false).await)
				.await;
		}
	}
	transform_block
}

/// A camera's or light's settings block: the part's settings two to a row.
async fn settings_block(blocks: &mut EvaluationContext<Shell>, part: Part) -> EvaluationContext<Shell> {
	let width = PROPERTIES_WIDTH - INSET * 2.0;
	let key = part.key();
	let (mut block, _) = kit::block(blocks, key.as_str(), part.title, width).await;
	let field_width = (width - 6.0) / 2.0;
	let mut line = None;
	for (index, setting) in part.settings().enumerate() {
		// Every other setting starts a new row.
		if index % 2 == 0 {
			line = Some(
				block
					.element(("row", index / 2))
					.container(|c| c.width(width.into()).height(FIELD_HEIGHT.into()).flow(flow::row_with_gap(6)))
					.await,
			);
		}
		let Some(line) = line.as_mut() else {
			unreachable!("The first setting starts a row.");
		};
		line.element(setting.label)
			.component(async move |ctx| setting_field(ctx, setting, field_width, true).await)
			.await;
	}
	block
}

/// An application's panel block: its title over a column as tall as what the panel adds, where the panel's function
/// runs for `entity` until the block is removed.
async fn panel_block(
	blocks: &mut EvaluationContext<Shell>,
	entity: Handle,
	index: usize,
	title: &str,
	mount: panels::Mount,
) -> EvaluationContext<Shell> {
	let key = format!("panel {index} {}", entity.id());
	let (mut block, _) = kit::block(blocks, key.as_str(), title, CONTENT_WIDTH).await;
	let mut column = block
		.element("column")
		.container(|c| {
			c.width(CONTENT_WIDTH.into())
				.height(Sizing::fit())
				.flow(flow::column_with_gap(6))
		})
		.await;
	column
		.element("panel")
		.component(async move |ctx| mount(ctx, entity).await)
		.await;
	block
}

/// The trash button, which deletes the selected entity from the game; faint while nothing is selected, and red under
/// the pointer.
async fn delete_button(ctx: &mut EvaluationContext<Shell>, width: f32) {
	const SIZE: f32 = 24.0;
	let icon = find_icon(ctx, icons::DELETE_ENTITY)
		.await
		.expect("The editor draws its own icon to delete an entity.");
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Quiet(DANGER), kit::Face::Icon(&icon, 14.0), |c| {
		c.width(SIZE.into())
			.height(SIZE.into())
			.absolute_position(width - SIZE, (HEADER_HEIGHT - SIZE) * 0.5)
			.label("Delete entity")
	})
	.await;
	let mut selected = ctx.proactive(|shell: &Shell| shell.selection().is_some());
	loop {
		// The click is handled after the wait, which holds the button.
		let selected = select! {
			_ = button.clicked() => None,
			selected = selected.next() => Some(*selected),
		};
		match selected {
			None => ctx.with(|shell: &mut Shell| shell.delete_selection()).await,
			Some(selected) => button.set_on(selected).await,
		}
	}
}

/// The editor's icon for `purpose`, or `None` when it has none, so the place draws its own; see
/// [`crate::editor::views::icons`].
pub(crate) async fn find_icon(ctx: &EvaluationContext<Shell>, purpose: &'static str) -> Option<Vector> {
	// Copy out only the one icon, since the shell can't stay borrowed across a declaration.
	ctx.with(move |shell: &mut Shell| icons::find(&shell.icons, purpose).cloned()).await
}

/// The selected entity's name, in a well that takes a new name when clicked, starting from what it shows: the name, or
/// the type of an entity without one. A dash shows without a selection; an empty name changes nothing, since a name
/// can't be empty.
async fn name_field(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut field = kit::Field::declare(ctx, "well", width, true, |c| c.label("Name")).await;
	let mut text = kit::label(&mut field.well, "name", "–", TextRole::Body).await;
	let mut shown = None;
	// What the well shows and typing starts from, and the name it replaces.
	let mut current = ctx.proactive(|shell: &Shell| {
		shell
			.selection()
			.map(|entity| (entity.label().to_owned(), entity.name.clone()))
	});
	loop {
		let clicked = select! {
			_ = field.clicked() => true,
			_ = current.next() => false,
		};
		if clicked {
			let Some((label, name)) = current.latest().cloned().flatten() else {
				continue;
			};
			text.update_text(|t| t.content("")).await;
			let typed = field.type_text(&label, typing).await;
			if let Some(typed) = typed.map(|typed| typed.trim().to_owned()).filter(|typed| !typed.is_empty() && *typed != name) {
				ctx.with(move |shell: &mut Shell| shell.edit_selection(Change::Name(typed))).await;
			}
			shown = None;
		}
		let label = current.latest().cloned().flatten().map(|(label, _)| label);
		if shown != Some(label.clone()) {
			text.update_text(|t| t.content(label.as_deref().unwrap_or("–"))).await;
			shown = Some(label);
		}
	}
}

/// One setting's field for the selected entity: it scrubs the setting while the pointer drags across it, and takes a
/// typed value when clicked without dragging. A transform axis's label takes the axis's color.
///
/// A `framed` field is a well of its own; an unframed one is a part of a well its parent draws, such as one axis of a
/// vector.
async fn setting_field(ctx: &mut EvaluationContext<Shell>, setting: &'static Setting, width: f32, framed: bool) {
	let mut field = kit::Field::declare(ctx, "well", width, framed, |c| c.label(setting.label)).await;
	let label_color = setting.axis().map_or(MUTED, |axis| AXIS_COLORS[axis]);
	field
		.well
		.element("label")
		.text(setting.label, |t| kit::text_style(TextRole::Detail)(t).style([solid(label_color)]))
		.await;
	let mut value = kit::label(&mut field.well, "value", "–", TextRole::Value).await;

	// The selection when the pointer pressed, which a scrub measures from, and the setting's value then.
	let mut pressed: Option<(SceneEntity, Option<f32>)> = None;
	// The value shown, `None` before the first frame; the inner `None` is no selection or an unset value.
	let mut shown: Option<Option<Option<f32>>> = None;
	let mut text = String::new();
	let mut current = ctx.proactive(move |shell: &Shell| shell.selection().map(|entity| setting.value(entity)));
	loop {
		let event = select! {
			event = field.scrub() => Some(event),
			_ = current.next() => None,
		};
		match event {
			Some(kit::Scrub::Pressed) => {
				pressed = ctx
					.with(move |shell: &mut Shell| shell.selection().map(|entity| (entity.clone(), setting.value(entity))))
					.await;
			}
			Some(kit::Scrub::Dragged(across)) => {
				// A value the entity refuses, such as a near plane past the far one, leaves it as it was.
				if let Some((entity, start)) = &pressed
					&& let Some(change) = setting.with(entity, Some(setting.scrubbed(*start, across)))
				{
					ctx.with(move |shell: &mut Shell| shell.edit_selection(change)).await;
				}
			}
			Some(kit::Scrub::Released) => pressed = None,
			Some(kit::Scrub::Clicked) => {
				if pressed.take().is_some() {
					value.update_text(|t| t.content("")).await;
					type_setting(ctx, &mut field, setting).await;
					shown = None;
				}
			}
			None => {}
		}
		// The value is formatted only when it changed.
		let current = current.latest().copied().flatten();
		if shown != Some(current) {
			shown = Some(current);
			match current {
				Some(value) => setting.display(value, &mut text),
				None => text.replace_range(.., "–"),
			}
			value.update_text(|t| t.content(&text)).await;
		}
	}
}

/// Takes a typed value for `setting` in the setting's `field`. Text that isn't a number, or a value the selection
/// refuses, changes nothing.
async fn type_setting(ctx: &mut EvaluationContext<Shell>, field: &mut kit::Field<Shell>, setting: &'static Setting) {
	let Some(value) = field.type_text("", typing).await.and_then(|typed| setting.parse(&typed)) else {
		return;
	};
	ctx.with(move |shell: &mut Shell| {
		if let Some(change) = shell.selection().and_then(|entity| setting.with(entity, value)) {
			shell.edit_selection(change);
		}
	})
	.await;
}

/// The floating toolbar over the game view: the gizmo's tools, the chosen one pressed. It shows only while an entity is
/// selected, since the tools act on the selection: it slides down into place as one is selected, and back up and out
/// once none is, as a drawer does; see [`drawer::head`].
async fn toolbar(ctx: &mut EvaluationContext<Shell>) {
	let mut toolbar = kit::panel(ctx, "toolbar", 0.72, |c| {
		c.role(crate::ui::Role::Toolbar)
			.label("Gizmo tools")
			.position(Position::anchored(Anchor::Center(0.0), Anchor::Start(MARGIN)))
			// As wide as its tools, with the same room beside them as above and below.
			.width(Sizing::fit())
			.height(TOOLBAR_HEIGHT.into())
			.padding((TOOLBAR_HEIGHT - TOOL_HEIGHT) * 0.5, 0.0)
			.flow(flow::centered_row_with_gap(4))
			// Translucent and blurred, so the game shows through it.
			.transform(toolbar_transform(0.0))
			.opacity(0.0)
	})
	.await;
	for tool in Tool::ALL {
		toolbar
			.element(tool.label())
			.component(async move |ctx| tool_button(ctx, tool).await)
			.await;
	}

	// The engine slides the toolbar in as an entity is selected and out once none is.
	let id = toolbar.id();
	let shown = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(id, |c| c.transform(toolbar_transform(v.current)).opacity(v.current))
		})
		.await;
	let mut selected = ctx.proactive(|shell: &Shell| shell.selection().is_some());
	loop {
		// A selection that changes before the toolbar arrives turns it around from where it is.
		let selected = *selected.next().await;
		shown
			.update(|shown| drawer::head(shown, selected, drawer::ENTER, drawer::EXIT))
			.await;
	}
}

/// The transform that shows `shown` of the toolbar, from 0, hidden above the window's top edge, to 1, in place.
fn toolbar_transform(shown: f32) -> Transform {
	// It rises past the margin above it and its own height, its shadow included.
	Transform::identity().translate_y((shown - 1.0) * (MARGIN + TOOLBAR_HEIGHT + 16.0))
}

/// One of the toolbar's tool buttons: pressed while its tool is chosen, and choosing its tool when clicked.
async fn tool_button(ctx: &mut EvaluationContext<Shell>, tool: Tool) {
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Toggle, kit::Face::Label(tool.label()), |c| {
		c.width(TOOL_WIDTH.into()).height(TOOL_HEIGHT.into())
	})
	.await;
	let mut chosen = ctx.proactive(move |shell: &Shell| shell.tool == tool);
	loop {
		// The click is handled after the wait, which holds the button.
		let now = select! {
			_ = button.clicked() => None,
			chosen = chosen.next() => Some(*chosen),
		};
		match now {
			None => ctx.with(move |shell: &mut Shell| shell.tool = tool).await,
			Some(now) => button.set_chosen(now).await,
		}
	}
}

#[cfg(test)]
mod tests {
	/// A material graph's window names each value field after its node and row, since nodes themselves aren't named.
	#[test]
	fn a_graph_window_names_each_value_field_after_its_node_and_row() {
		use crate::editor::views::graph::Graph;
		use crate::editor::views::layers::Layer;
		use crate::simulation::time::MediaTime;
		use crate::ui::accesskit::{Affine, Role};
		use crate::ui::{Engine, Size};

		let size = Size::new(800, 600);
		let allocator = bumpalo::Bump::new();
		let mut shell = super::Shell::new(size, super::icons::merged(&[]));
		let graph = Graph::open("a.bemx", r#"{ nodes: [{ name: "surface", node: "surface", roughness: 0.5 }] }"#).unwrap();
		shell.layers.push(Layer::Graph(graph));
		let mut engine = Engine::with_context(shell);
		engine.mount(async |ctx| super::window(ctx).await);
		for _ in 0..5 {
			engine.advance_clock(MediaTime::from_seconds_f32(0.1));
			engine.evaluate(size, &allocator);
		}
		let tree = engine.accessibility_tree(Affine::IDENTITY);
		let fields: Vec<_> = tree
			.nodes
			.iter()
			.filter(|(_, node)| node.role() == Role::TextInput)
			.map(|(_, node)| node.label().map(str::to_owned))
			.collect();
		assert!(fields.contains(&Some("surface roughness".to_owned())), "{fields:?}");
		assert!(fields.iter().all(Option::is_some), "every value field has a name: {fields:?}");
	}

	/// The open editor names its controls to a screen reader: the scene list and its search field by what they are, and
	/// every button, switch, field, and slider by a label or by the text inside it.
	#[test]
	fn the_open_editor_names_its_controls_to_a_screen_reader() {
		use crate::editor::views::layers::Layer;
		use crate::simulation::time::MediaTime;
		use crate::ui::accesskit::{Affine, Node, NodeId, Role};
		use crate::ui::{Engine, Size};

		let size = Size::new(800, 600);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(super::Shell::new(size, super::icons::merged(&[])));
		engine.mount(async |ctx| super::shell(ctx).await);
		engine.ctx_mut().layers.push(Layer::Scene);
		for _ in 0..20 {
			engine.advance_clock(MediaTime::from_seconds_f32(0.1));
			engine.evaluate(size, &allocator);
		}
		let tree = engine.accessibility_tree(Affine::IDENTITY);
		let nodes: std::collections::HashMap<NodeId, Node> = tree.nodes.into_iter().collect();
		let has = |role: Role, label: &str| nodes.values().any(|node| node.role() == role && node.label() == Some(label));
		assert!(has(Role::List, "Scene"), "the scene list");
		assert!(has(Role::SearchInput, "Search by name, or type:Camera"), "the scene's search field");
		// A name comes from a label, or from a text somewhere inside.
		fn named(nodes: &std::collections::HashMap<NodeId, Node>, node: &Node) -> bool {
			node.label().is_some()
				|| node.value().is_some_and(|value| !value.is_empty())
				|| node.children().iter().any(|child| named(nodes, &nodes[child]))
		}
		let controls = [Role::Button, Role::Switch, Role::TextInput, Role::Slider];
		let unnamed = nodes
			.values()
			.filter(|node| controls.contains(&node.role()) && !named(&nodes, node))
			.count();
		assert!(nodes.values().any(|node| controls.contains(&node.role())), "the open editor shows controls");
		assert_eq!(unnamed, 0, "every control has a name");
	}

	#[test]
	fn the_editor_asks_for_frames_only_while_its_drawer_moves() {
		use crate::editor::views::layers::Layer;
		use crate::simulation::time::MediaTime;
		use crate::ui::{Engine, Size};

		let size = Size::new(800, 600);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(super::Shell::new(size, super::icons::merged(&[])));
		engine.mount(async |ctx| super::shell(ctx).await);
		// Settles the editor one tenth of a second at a time, and returns how many frames it asked for.
		let settle = |engine: &mut Engine<super::Shell>| {
			let mut frames = 0;
			while engine.next_tick().is_some_and(|tick| tick <= std::time::Instant::now()) {
				assert!(frames < 20, "The editor kept asking for frames after its drawer arrived.");
				engine.advance_clock(MediaTime::from_seconds_f32(0.1));
				engine.evaluate(size, &allocator);
				frames += 1;
			}
			frames
		};
		engine.evaluate(size, &allocator);
		settle(&mut engine);
		assert!(engine.ctx().drawer_gone, "A closed editor's drawer isn't gone.");

		engine.ctx_mut().layers.push(Layer::Scene);
		assert!(settle(&mut engine) > 1, "The drawer didn't move in over several frames.");
		assert!(!engine.ctx().drawer_gone, "An open editor's drawer is gone.");

		engine.ctx_mut().layers.pop();
		assert!(settle(&mut engine) > 1, "The drawer didn't move out over several frames.");
		assert!(engine.ctx().drawer_gone, "The drawer isn't gone once it left.");
	}

	#[test]
	fn a_palette_row_draws_its_resources_thumbnail_once_the_shell_has_it() {
		use resource_management::resources::thumbnail::{THUMBNAIL_EXTENT, THUMBNAIL_RGBA_BYTES};

		use crate::editor::views::layers::Layer;
		use crate::editor::views::palette::{Entry, Kind, Scope, State};
		use crate::simulation::time::MediaTime;
		use crate::ui::{Engine, ImageSource, Size};

		let size = Size::new(800, 600);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(super::Shell::new(size, super::icons::merged(&[])));
		engine.mount(async |ctx| super::shell(ctx).await);
		let entries = vec![
			Entry::new("textures/brick.png", Kind::Texture),
			Entry::new("Multiply", Kind::Node),
		];
		engine.ctx_mut().layers.push(Layer::Scene);
		engine
			.ctx_mut()
			.layers
			.push(Layer::Palette(State::new(Scope::Explore, entries, &[])));
		// Lays the editor out until it stops moving, and returns the sizes of the images it draws.
		let images = |engine: &mut Engine<super::Shell>| {
			for _ in 0..20 {
				engine.advance_clock(MediaTime::from_seconds_f32(0.1));
				engine.evaluate(size, &allocator);
			}
			let render = engine.render();
			render
				.images()
				.map(|image| (image.source_width, image.source_height))
				.collect::<Vec<_>>()
		};
		assert!(images(&mut engine).is_empty(), "Without a thumbnail, the row shows its icon.");

		let shell = engine.ctx_mut();
		shell.thumbnails.insert(
			"textures/brick.png".to_owned(),
			ImageSource::from(vec![200; THUMBNAIL_RGBA_BYTES]),
		);
		shell.thumbnail_revision += 1;
		assert_eq!(
			images(&mut engine),
			[(THUMBNAIL_EXTENT, THUMBNAIL_EXTENT)],
			"Only the texture's row shows a picture."
		);
	}

	#[test]
	fn an_entity_shows_the_panels_of_the_components_it_has() {
		use std::rc::Rc;

		use super::panels::Registration;
		use crate::editor::scene::SceneEntity;
		use crate::simulation::space::Transform;

		let registration = |component: &'static str| Registration {
			component,
			title: component,
			mount: Rc::new(|_, _| Box::pin(async {})),
		};
		let mut shell = super::Shell::new(crate::ui::Size::new(800, 600), super::icons::merged(&[]));
		shell.panels = vec![
			registration("game::Npc"),
			registration("game::Door"),
			registration("game::Health"),
		];
		let npc = SceneEntity {
			handle: crate::core::standalone::factory::<u8>().create(0),
			name: String::new(),
			kind: String::new(),
			transform: Transform::identity(),
			camera: None,
			light: None,
			types: vec!["game::Health", "game::Npc"],
			properties: Vec::new(),
		};
		assert_eq!(
			shell.panels_of(&npc),
			0b101,
			"in registration order, whatever order the entity has them in"
		);
		assert_eq!(
			shell.panels_of(&SceneEntity {
				types: Vec::new(),
				..npc
			}),
			0
		);
	}
}
