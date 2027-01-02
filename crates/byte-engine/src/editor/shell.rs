//! Editor window chrome (floating toolbar, scene drawer, and the entity's drawer) built from [kit](crate::editor::kit).

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

mod changes_view;
mod graph_view;
mod docs;
mod gym_view;
mod hint_bar;
pub(crate) mod home;
mod level_slider;
mod light_controls;
mod loading_view;
mod mesh_view;
mod model_parts;
mod model_settings;
mod panels;
mod preview_view;
mod resource_field;
mod resource_panels;
mod scene_list;
mod texture_view;
mod toasts;
mod variant_view;

use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) use loading_view::Dropping;
pub use panels::{Button, Label, Panel};
pub(crate) use panels::{Mount, Registration};
pub(crate) use resource_panels::{fits, open_room};

use resource_field::{ResourceRow, resource_row};
use crate::core::handle::Handle;
use crate::editor::import::Answer;
use crate::editor::interaction::bindings::Key as HeldKey;
use crate::editor::interaction::gizmo::{Snap, SnapConfig, SnapGrid, Tool};
use crate::editor::kit::theme::{
	ACCENT, ACCENT_LIGHT, AXIS_COLORS, CONTROL_CORNER, CORNER, DANGER, FIELD_HEIGHT, INSET, MARGIN, MUTED, ROW_GAP, ROW_HEIGHT,
	SQUIRCLE, TEXT, TextRole, VALUE_FONT, hex, solid,
};
use crate::editor::kit::{self, theme};
use crate::editor::scene::{LightKind, SceneEntity};
use crate::editor::views::drawer;
use crate::editor::views::fields::{CAMERA, Change, LIGHT, Setting, TRANSFORM};
use crate::editor::views::icons;
use crate::editor::views::layers::{Layer, Layers};
use crate::editor::views::palette;
use crate::editor::persistence::Swatch;
use crate::rendering::DetailLevel;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::{Events, Key};
use crate::ui::{Geometry, 
	Anchor, Animation, AnimationHandle, Curve, Depth, Easing, FlowInput, FlowOutput, Id, LayoutExtent, Offset, Position,
	Properties, Scroll, Size, Sizing, Smoothing, Transform, UiPoint, Vector, flow,
};
use crate::utils::RGBA;
use crate::utils::r#async::{FutureExt as _, select};

/// One-shot commands queued by UI components on [`Shell`] for [`Editor`](crate::editor::Editor) to drain each frame.
#[derive(Clone)]
pub(crate) enum ShellAction {
	EditEntities(Vec<(Handle, Change)>),
	DeleteEntities(Vec<Handle>),
	/// Moves the entities to the user's personal file, or back to the shared level.
	KeepEntities(Vec<Handle>, bool),
	PostMessage(Handle, &'static str, String),
	PlaceGym,
	/// Saves what changed in the scene into its level files, once no field takes text.
	SaveLevels,
	/// Saves the open material graph, once no field takes text.
	SaveGraph,
	/// Changes the settings of the window's texture or mesh, once they're baked.
	EditSetting(resource_management::asset::settings::SettingChange),
	/// Writes the changes to the window's settings and bakes its asset with them.
	BakeSettings,
	/// Drops the changes to the window's settings.
	UndoSettings,
	/// Closes the resource window, after asking about changes it would lose.
	Close,
	/// Goes back to the window instead of closing it.
	KeepOpen,
	/// Closes the window without its changes.
	DiscardChanges,
	/// Bakes the window's settings, or saves its graph, and closes it once that's written.
	SaveAndClose,
	/// Makes an asset of each node ticked in the window's model.
	CreateParts,
	/// Makes an asset of the variant that the settings of the window's model hold for the material this names, and draws
	/// with it.
	HoistMaterial(String),
	/// Lists the material variants the window's model can draw with, into its `variants`.
	ListVariants,
	/// Deletes the files the drop that opened the window created, and those the window created since.
	RemoveImport,
	EditVariant(String, serde_json::Value),
	/// Opens the palette, out of the field whose value it picks when there is one.
	OpenPalette(crate::editor::views::palette::Scope, Option<Geometry>),
	/// Opens what this entry names in a window of its own, as picking it in the palette does.
	Open(palette::Entry),
	/// Picks the palette's entry, whose row was clicked.
	PickEntry(palette::Entry),
	/// Places the palette's entry in the scene once the pointer that drags its row leaves the palette.
	DragEntry(palette::Entry),
	/// Opens the level `id` in place of the scene's, after saving the changes to those when `save`.
	OpenLevel {
		id: String,
		save: bool,
	},
	/// Opens a section of the online docs, by its path for [`crate::online_docs_url`].
	OpenDocs(&'static str),
	CopyText(String),
	TurnPreview([f32; 2], [f32; 2]),
	ZoomPreview(f32),
	/// Moves the window's preview with the pointer, by a distance right and down in pixels.
	PanPreview([f32; 2]),
	/// Moves the camera of the window's preview so that the subject fits in the middle of the room between the drawers,
	/// which then show again. The subject stays turned as it is.
	ReframePreview,
	TogglePause,
	StepFrame,
	ToggleSnap,
	ToggleSnapGrid,
	ToggleSpace,
	/// Makes the tool's snapped drags go in steps of this size.
	SetSnapStep(Tool, f32),
	/// Adds or updates a named color swatch in the project's shared editor palette (`.byte-editor/palettes.json`).
	AddSwatch(Swatch),
	/// Removes the swatch at the given index from the project's shared editor palette.
	RemoveSwatch(usize),
}

/// The `LockedNotice` struct holds the reddish glass "Locked" pill that replaces the cursor when clicking a locked
/// entity in the viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LockedNotice {
	/// Monotonic trigger counter so repeated clicks restart the hold timer.
	pub(crate) pulse: u64,
	/// Logical viewport coordinates `[x, y]` where the notice centers, tracking the hidden cursor.
	pub(crate) position: [f32; 2],
	/// Whether the mouse button is still held down on the locked click.
	pub(crate) held: bool,
}

/// Reactive UI state updated each editor frame; custom app panels access it via [`Panel`](crate::editor::Panel) inside [`EvaluationContext`].
pub struct Shell {
	/// The window's layout size, its pixels over [`Self::scale`]; see [Scale](/docs/reference/gui#scale).
	pub(crate) viewport: Size,
	/// The window's pixels per layout unit, which sizes what the editor draws in pixels, such as a preview's image.
	pub(crate) scale: f32,
	/// The entities the scene overview lists, as the editor last read them from the inspector.
	pub(crate) scene: Vec<SceneEntity>,
	/// Advanced whenever an entity appears, disappears, or is renamed, so the list knows to rebuild.
	pub(crate) scene_revision: u64,
	/// The selected entities, in selection order (last is primary), chosen by clicking rows or picking in the scene.
	pub(crate) selected: Vec<Handle>,
	/// Whether the selected keepable entities are all personal, or `None` when none can be, since no file holds them.
	pub(crate) kept: Option<bool>,
	/// Active 3D viewport marquee selection box in logical layout coordinates `[left, top, width, height]`.
	pub(crate) marquee: Option<[f32; 4]>,
	/// The entities only the user sees, which the list marks; changes bump `scene_revision`.
	pub(crate) personal: Vec<Handle>,
	/// Entities locked against viewport picking, marquee selection, transforms, and deletion; still selectable from the outliner.
	pub(crate) locked: utils::hash::HashSet<Handle>,
	/// Whether the pointer is currently over a locked entity in the 3D viewport (shows [`Pointer::NotAllowed`]).
	pub(crate) hovered_locked: bool,
	/// Active "Locked" notice request triggered by clicking a locked entity in the viewport.
	pub(crate) locked_notice: Option<LockedNotice>,
	/// Whether the "Locked" notice is currently visible/animating so the OS cursor stays hidden behind it.
	pub(crate) locked_notice_visible: bool,
	/// What the search field holds: the scene's, or the one over the lists of a mesh's window.
	pub(crate) search: String,
	/// Whether a key asked the search field to take text, as a click on it does, until the field takes the focus.
	pub(crate) search_asked: bool,
	/// Whether the search field takes text, which keeps the scene drawer whole.
	pub(crate) searching: bool,
	/// Whether the pointer is on the scene drawer, which keeps it whole; see [`point`].
	pub(crate) pointed: bool,
	/// How fast held keys fly the camera, in meters per second, for a moment after a scroll changed it.
	pub(crate) fly_speed: Option<f32>,
	/// The selected entity while the search finds it, whose row stays over the list as the list scrolls.
	pub(crate) pinned: Option<Handle>,
	/// Where the scene list's scroll bar starts and ends down the window while it shows, for the row beside it.
	scene_bar: Option<[f32; 2]>,
	/// The other filtered entity handles in display order from [`Editor::frame`](crate::editor::Editor::frame); changes bump `scene_revision`.
	pub(crate) shown: Vec<Handle>,
	/// The rows the scene list draws, which follow `shown` and `pinned`.
	rows: scene_list::Rows,
	/// The editor's modes, from the scene up: what shows, and what takes input.
	pub(crate) layers: Layers,
	/// What the gizmo does to the selection, as the toolbar picked it.
	pub(crate) tool: Tool,
	/// Whether Move and Rotate gizmos use the selection's local axes instead of the world's.
	pub(crate) local: bool,
	/// Whether editing one axis of Scale in the entity drawer scales X, Y, and Z proportionally.
	pub(crate) scale_locked: bool,
	/// Persistent gizmo snap settings (toggle, world-grid mode, and per-tool step preset).
	pub(crate) snap: SnapConfig,
	/// Whether world simulation time is currently paused, synced from [`DefaultInspector::time`].
	pub(crate) paused: bool,
	/// Queued UI→Editor commands drained once per frame.
	pub(crate) pending: smallvec::SmallVec<[ShellAction; 4]>,
	/// The editor's own camera, while the game window shows it instead of the game's.
	pub(crate) view_camera: Option<Handle>,
	/// The camera the game opened its window with, which other cameras in the scene don't replace.
	pub(crate) game_camera: Option<Handle>,
	/// The image the gym being browsed is drawn into, once the renderer opened it.
	pub(crate) gym_image: Option<crate::ghi::ImageHandle>,
	/// The image the window's preview is drawn into, once the renderer opened it.
	pub(crate) preview: Option<crate::ghi::ImageHandle>,
	/// Whether the preview window's drawers should show: while what the window shows fits between them.
	pub(crate) drawer_open: bool,
	/// Preview drawer visibility `[0, 1]` used to center the preview subject in the remaining room.
	pub(crate) drawer_shown: f32,
	/// Left and right preview drawer widths (`0` if absent) used to measure available room.
	pub(crate) drawers: [f32; 2],
	/// What the level slider has the mesh preview draw, or `None` for automatic distance selection.
	pub(crate) detail_level: Option<DetailLevel>,
	/// The game's warnings and errors, shown as toasts.
	pub(crate) toasts: crate::editor::views::toasts::Toasts,
	/// Currently held keys (e.g. Alt+click on a material name copies its resource ID).
	pub(crate) held: crate::editor::interaction::bindings::Held,
	/// The panels the application registered for its component types, which the entity's drawer shows at its bottom.
	pub(crate) panels: Vec<panels::Registration>,
	/// Normalized pointer position while dragging the gizmo (written only on change so the hint bar stays asleep).
	pub(crate) dragged: Option<[f32; 2]>,
	/// What G or R does to the selection so far, such as `Move 1.25 m along X`, and its tool, while one is under way.
	pub(crate) grab: Option<(Tool, String)>,
	/// The name of the asset picked last that still loads or bakes, which the shell says it waits for.
	pub(crate) preparing: Option<String>,
	/// What dropping the files dragged over the window does, while there are any.
	pub(crate) dropping: Option<Dropping>,
	/// The card of each of the open mesh's materials, by the material's name, for files dragged over them.
	pub(crate) cards: Vec<(String, Id)>,
	/// Whether a press ran a binding since the last modifiers went down, which finished what they started.
	pub(crate) finished: bool,
	/// Whether the scene drawer has left the window, which a closed editor draws until.
	pub(crate) drawer_gone: bool,
	/// Whether the main screen's menu has faded, which a closed editor draws until.
	pub(crate) home_gone: bool,
	/// Layout and transition state for the main screen's GPU ASCII background.
	pub(crate) picture: crate::editor::ascii::Picture,
	/// The icons the editor draws, by purpose; see [`crate::editor::views::icons`].
	pub(crate) icons: Box<[(&'static str, Vector)]>,
	/// How many times the game's icons took the place of the editor's own, for what draws them already.
	icons_revision: usize,
	/// Loaded thumbnails for the open palette keyed by resource ID; cleared when the palette closes.
	pub(crate) thumbnails: utils::hash::HashMap<String, crate::ui::ImageSource>,
	/// Advanced whenever `thumbnails` gains one, so the palette draws its rows again.
	pub(crate) thumbnail_revision: u64,
	/// Project-shared named editor color swatches loaded from `.byte-editor/palettes.json`.
	pub(crate) swatches: Vec<Swatch>,
	/// Advanced whenever `swatches` changes so color pickers redraw their swatch strip.
	pub(crate) swatch_revision: u64,
	/// Index into `swatches` currently hovered in the color picker grid, shown in the swatch caption.
	pub(crate) hovered_swatch: Option<usize>,
	/// Whether a light's color picker (its sliders and swatches) is open. The shell keeps it, since switching a light
	/// between Kelvin and RGB declares its settings block again.
	pub(crate) color_picker_open: bool,
}

impl Shell {
	pub(crate) fn new(viewport: Size, icons: Box<[(&'static str, Vector)]>) -> Self {
		Self {
			viewport,
			icons,
			icons_revision: 0,
			scale: 1.0,
			scene: Vec::new(),
			scene_revision: 0,
			selected: Vec::new(),
			kept: None,
			marquee: None,
			personal: Vec::new(),
			locked: utils::hash::HashSet::default(),
			hovered_locked: false,
			locked_notice: None,
			locked_notice_visible: false,
			search: String::new(),
			search_asked: false,
			searching: false,
			pointed: false,
			fly_speed: None,
			pinned: None,
			scene_bar: None,
			shown: Vec::new(),
			rows: scene_list::Rows::default(),
			layers: Layers::default(),
			tool: Tool::Move,
			local: false,
			scale_locked: false,
			snap: SnapConfig::default(),
			paused: false,
			pending: smallvec::SmallVec::new(),
			gym_image: None,
			view_camera: None,
			game_camera: None,
			preview: None,
			drawer_open: true,
			drawer_shown: 0.0,
			drawers: [0.0; 2],
			detail_level: None,
			toasts: Default::default(),
			held: Default::default(),
			panels: Vec::new(),
			dragged: None,
			grab: None,
			preparing: None,
			dropping: None,
			cards: Vec::new(),
			finished: false,
			drawer_gone: true,
			home_gone: true,
			picture: Default::default(),
			thumbnails: utils::hash::HashMap::default(),
			thumbnail_revision: 0,
			swatches: Vec::new(),
			swatch_revision: 0,
			hovered_swatch: None,
			color_picker_open: false,
		}
	}

	/// Queues a one-shot UI→Editor command to be drained on the editor's next pass.
	pub(crate) fn queue(&mut self, action: ShellAction) {
		self.pending.push(action);
	}

	/// Draws `icons`, which the game loaded, from now on, in the rows the scene list shows already too.
	pub(crate) fn set_icons(&mut self, icons: Box<[(&'static str, Vector)]>) {
		self.icons = icons;
		self.icons_revision += 1;
		self.scene_revision += 1;
	}

	/// Removes every unlocked selected entity from local state immediately and queues their deletion for the game.
	pub(crate) fn delete_selection(&mut self) {
		let handles: Vec<_> = self
			.selected
			.iter()
			.copied()
			.filter(|handle| !self.locked.contains(handle))
			.collect();
		if handles.is_empty() {
			return;
		}
		self.selected.retain(|handle| self.locked.contains(handle));
		self.scene.retain(|entity| !handles.contains(&entity.handle));
		if self.pinned.is_some_and(|handle| handles.contains(&handle)) {
			self.pinned = None;
		}
		self.shown.retain(|handle| !handles.contains(handle));
		self.scene_revision += 1;
		self.queue(ShellAction::DeleteEntities(handles));
	}

	/// Queues `edits` for the selected entities to be applied and posted by the editor as one step.
	/// Transform edits on locked entities are ignored so locked geometry cannot be nudged accidentally.
	fn edit_entities(&mut self, mut edits: Vec<(Handle, Change)>) {
		edits.retain(|(handle, change)| !matches!(change, Change::Transform(_)) || !self.locked.contains(handle));
		if !edits.is_empty() {
			self.queue(ShellAction::EditEntities(edits));
		}
	}

	/// Reports whether `handle` is currently locked against viewport selection and transforms.
	pub(crate) fn is_locked(&self, handle: Handle) -> bool {
		self.locked.contains(&handle)
	}

	/// Reports whether every selected entity is locked (and at least one entity is selected).
	pub(crate) fn selection_locked(&self) -> bool {
		!self.selected.is_empty() && self.selected.iter().all(|handle| self.locked.contains(handle))
	}

	/// Reports whether at least one selected entity is unlocked (and can be transformed or deleted).
	pub(crate) fn has_unlocked_selection(&self) -> bool {
		self.selected.iter().any(|handle| !self.locked.contains(handle))
	}

	/// Toggles lock state across the current selection: unlocks all if every selected entity is locked, otherwise locks all.
	pub(crate) fn toggle_lock_selection(&mut self) {
		if self.selected.is_empty() {
			return;
		}
		let unlock = self.selection_locked();
		for &handle in &self.selected {
			if unlock {
				self.locked.remove(&handle);
			} else {
				self.locked.insert(handle);
			}
		}
		self.scene_revision += 1;
	}

	/// The primary (most recently selected) entity handle, if any.
	pub(crate) fn primary(&self) -> Option<Handle> {
		self.selected.last().copied()
	}

	/// Reports whether `handle` is currently selected.
	pub(crate) fn is_selected(&self, handle: Handle) -> bool {
		self.selected.contains(&handle)
	}

	/// Replaces the current selection with `handle`.
	pub(crate) fn select_one(&mut self, handle: Handle) {
		if self.selected.as_slice() != [handle] {
			self.selected.clear();
			self.selected.push(handle);
		}
	}

	/// Clears the current selection.
	pub(crate) fn clear_selection(&mut self) {
		self.selected.clear();
	}

	/// Toggles `handle` in or out of the current selection.
	pub(crate) fn toggle_selection(&mut self, handle: Handle) {
		if let Some(index) = self.selected.iter().position(|other| *other == handle) {
			self.selected.remove(index);
		} else {
			self.selected.push(handle);
		}
	}

	/// Replaces or extends the current selection with `handles`, deduplicated.
	pub(crate) fn select_many(&mut self, handles: impl IntoIterator<Item = Handle>, additive: bool) {
		if !additive {
			self.selected.clear();
		}
		for handle in handles {
			if !self.selected.contains(&handle) {
				self.selected.push(handle);
			}
		}
	}

	/// Selects the contiguous range in the visible scene list from the primary selection to `target`.
	pub(crate) fn select_range(&mut self, target: Handle) {
		let Some(anchor) = self.primary() else {
			self.select_one(target);
			return;
		};
		let order = || self.pinned.into_iter().chain(self.shown.iter().copied());
		let (Some(a), Some(b)) = (
			order().position(|handle| handle == anchor),
			order().position(|handle| handle == target),
		) else {
			self.select_one(target);
			return;
		};
		let (start, end) = if a <= b { (a, b) } else { (b, a) };
		self.selected.clear();
		for handle in order().skip(start).take(end - start + 1) {
			if handle != target && !self.selected.contains(&handle) {
				self.selected.push(handle);
			}
		}
		// Keep `target` as the primary (last) handle in the selection.
		self.selected.push(target);
	}

	/// Iterates over every selected entity still present in the scene, in selection order.
	pub(crate) fn selected_entities(&self) -> impl Iterator<Item = &SceneEntity> + Clone {
		self.selected
			.iter()
			.filter_map(|handle| self.scene.iter().find(|entity| entity.handle == *handle))
	}

	/// Iterates over every unlocked selected entity still present in the scene, in selection order.
	pub(crate) fn unlocked_selected_entities(&self) -> impl Iterator<Item = &SceneEntity> + Clone {
		self.selected_entities()
			.filter(|entity| !self.locked.contains(&entity.handle))
	}

	/// Number of selected entities currently present in the scene.
	pub(crate) fn selection_count(&self) -> usize {
		self.selected_entities().count()
	}

	/// World transform at which the gizmo stands for the unlocked subset of the selection: exact transform for one
	/// entity, centroid for multiple, or `None` when every selected entity is locked.
	pub(crate) fn unlocked_selection_pivot(&self) -> Option<crate::simulation::space::Transform> {
		let mut entities = self.unlocked_selected_entities();
		let first = entities.next()?;
		let Some(second) = entities.next() else {
			return Some(first.transform.clone());
		};
		let mut sum = first.transform.get_position().into_maths() + second.transform.get_position().into_maths();
		let mut count = 2.0_f32;
		for entity in entities {
			sum += entity.transform.get_position().into_maths();
			count += 1.0;
		}
		Some(crate::simulation::space::Transform::from_position(
			crate::math::Point::from_maths(sum / count),
		))
	}

	/// Active viewport camera for picking and gizmo rendering: the editor's fly camera if active, else the game's.
	pub(crate) fn camera(&self) -> Option<Handle> {
		self.view_camera.or_else(|| self.game_view().map(|entity| entity.handle))
	}

	/// The camera the game shows: its window's, or else the first of the scene.
	pub(crate) fn game_view(&self) -> Option<&SceneEntity> {
		let mut cameras = self.scene.iter().filter(|entity| entity.camera.is_some());
		let first = cameras.clone().next();
		cameras.find(|entity| Some(entity.handle) == self.game_camera).or(first)
	}

	/// Bitmask of the first 64 [`Self::panels`] whose component type `entity` possesses.
	fn panels_of(&self, entity: &SceneEntity) -> u64 {
		let types = &entity.types;
		self.panels
			.iter()
			.take(64)
			.enumerate()
			.filter(|(_, panel)| types.contains(&panel.component))
			.fold(0, |shown, (index, _)| shown | 1 << index)
	}

	/// Whether the scene drawer shows only its icons, to leave room for the selected entity's drawer: while an entity is
	/// selected, and nobody points at the list or searches it.
	fn slim(&self) -> bool {
		self.selection().is_some() && !self.pointed && !self.searching
	}

	/// The tool in effect: the one of the grab under way, otherwise the one the toolbar picked.
	pub(crate) fn active_tool(&self) -> Tool {
		self.grab.as_ref().map_or(self.tool, |(tool, _)| *tool)
	}

	/// The primary selected entity, while it is still in the scene.
	pub(crate) fn selection(&self) -> Option<&SceneEntity> {
		self.selected
			.iter()
			.rev()
			.find_map(|handle| self.scene.iter().find(|entity| entity.handle == *handle))
	}
}

/// The width of the scene drawer while it's whole, and of the entity's drawer beside it while it's slim. As they're
/// equal, the two trade places in the same room: whichever is covered shows [`SLIM_WIDTH`] of itself.
const PANEL_WIDTH: f32 = 300.0;
/// The width of the scene drawer while it shows only its icons: between the insets, what shows of a row is a square.
const SLIM_WIDTH: f32 = ROW_HEIGHT + INSET * 2.0;
/// The room at the sides of a row of the scene list, which puts its icon in the middle of the row's square.
const ROW_PADDING: f32 = (ROW_HEIGHT - ICON_SIZE) * 0.5;
/// The room between a row's icon and its name: the search field's between its icon and its text, so the names line up
/// with the text under them.
const ICON_GAP: u32 = ROW_PADDING as u32;
/// How much of the window's left the scene drawer and the entity's cover together, whether or not an entity is selected.
pub(crate) const DRAWERS_WIDTH: f32 = SLIM_WIDTH + PANEL_WIDTH;
/// The width of what either drawer holds, inside its insets.
pub(crate) const CONTENT_WIDTH: f32 = PANEL_WIDTH - INSET * 2.0;
/// The width of the rows in the blocks of the entity's drawer.
const ROWS_WIDTH: f32 = kit::rows_width(CONTENT_WIDTH);
/// How far down the scene drawer its list starts, level with the name at the top of the entity's drawer.
const LIST_TOP: f32 = INSET;
/// The height of the sheet at the bottom of the scene drawer that holds its search field.
const SEARCH_HEIGHT: f32 = FIELD_HEIGHT + INSET * 2.0;
/// The size of the button that deletes the selected entity.
const DELETE_SIZE: f32 = 24.0;
/// The width of the name before each row of the transform block, with the gap after it.
const ROW_LABEL_WIDTH: f32 = 54.0;
/// The width of a small key joined to its field, such as the one that locks a uniform scale.
const FIELD_KEY_WIDTH: f32 = 20.0;
/// The size of the icon on a list's row.
const ICON_SIZE: f32 = 14.0;
const TOOL_WIDTH: f32 = 64.0;
pub(crate) const TOOL_HEIGHT: f32 = 26.0;
/// The room around the tools in a toolbar, and what its corners' radius is over theirs, so the corners are concentric.
const TOOLBAR_INSET: f32 = 4.0;
const TOOLBAR_HEIGHT: f32 = TOOL_HEIGHT + TOOLBAR_INSET * 2.0;
/// The width of one of the gizmo toolbar's buttons, which fill it edge to edge.
const TOOL_TAB_WIDTH: f32 = 88.0;
/// The size of the gizmo toolbar without its name: its tools side by side, over the pane the chosen one opens into.
const TOOLS_WIDTH: f32 = TOOL_TAB_WIDTH * Tool::ALL.len() as f32;
const TOOLS_HEIGHT: f32 = TOOLBAR_HEIGHT + OPTIONS_HEIGHT;
/// Gap between buttons in the gizmo toolbar's options pane.
const OPTION_GAP: f32 = 4.0;
/// Width of each of the four controls (`Snap`, step, `World`/`Local`, `Rel`/`Grid`) inside the options pane.
const OPTION_WIDTH: f32 = (TOOLS_WIDTH - TOOLBAR_INSET * 2.0 - OPTION_GAP * 3.0) / 4.0;
/// The height of a button in the gizmo toolbar's pane, which leaves room under its label for [`toggle_bars`].
const OPTION_HEIGHT: f32 = 34.0;
/// The height of the gizmo toolbar's pane, with the same room around its buttons as a toolbar has.
const OPTIONS_HEIGHT: f32 = OPTION_HEIGHT + TOOLBAR_INSET * 2.0;
/// The radius of the corners of a line that goes around a control as a tab: the control's, whose edge is half a unit
/// outside the line's middle.
const SEAM_RADIUS: f32 = CONTROL_CORNER - 0.5;
/// How far from the corner a cubic's control points sit to draw a [`SQUIRCLE`]'s: it puts the cubic's middle on the
/// superellipse's, `1 - 2^(-1/4)` of the radius in from both sides.
const SEAM_HANDLE: f32 = SEAM_RADIUS * 0.0909;

/// Builds the chrome, then follows the scene, the selection, and whether the editor is open.
pub(crate) async fn shell(root: &mut EvaluationContext<Shell>) {
	// Under the drawers and toolbars so the marquee box floats over only the 3D viewport.
	root.element("marquee")
		.component(async |ctx| marquee_overlay(ctx).await)
		.await;
	// Above everything so the reddish glass "Locked" pill stands in for the hidden cursor.
	root.element("locked_notice")
		.component(async |ctx| locked_notice_overlay(ctx).await)
		.await;
	// The scene drawer goes over the entity's.
	let (entity, mut fields) = entity_drawer(root).await;
	let (mut sidebar, mut content) = sidebar(root).await;
	let (mut list, mut empty) = scene_list::scene_list(&mut content).await;
	// Declared after the list and before the lines where the drawers meet, so it lies over the one and under the others.
	let search = search_sheet(&mut sidebar.frame, "Search by name, or type:Camera", theme::sheet()).await;
	kit::shade_end(&mut list, search.shadow.id()).await;
	let (mut recess, mut seam, seam_line) = seam(&mut sidebar.frame).await;
	let recess_id = recess.id();
	// The line where the drawers meet while the list shows no selected entity, and so no seam is drawn.
	let mut divider = sidebar
		.frame
		.element("divider")
		.container(|c| {
			c.absolute_position(kit::TUCK - 1.0, 0.0)
				.width(1.into())
				.height(Sizing::full())
				.hit_testable(false)
				.style([solid(hex(0x000000, 0.5))])
				.transform(Transform::identity().translate_x(PANEL_WIDTH))
		})
		.await;
	let divider_id = divider.id();
	sidebar.frame.element("point").component(async |ctx| point(ctx).await).await;

	// How far the scene drawer is open, from 0, slim, to 1, whole. Only what shows moves; the list is laid out whole.
	let (frame_id, content_id, shadow) = (sidebar.frame.id(), content.id(), search.shadow.id());
	let whole = root
		.animation(drawer::shown(1.0), move |frame, v| {
			let width = SLIM_WIDTH + (PANEL_WIDTH - SLIM_WIDTH) * v.current;
			let inner = width - INSET * 2.0;
			frame.update_container(frame_id, |c| c.display_width((kit::TUCK + width).into()));
			for id in [content_id, search.well] {
				frame.update_container(id, |c| c.display_width(inner.into()));
			}
			frame.update_curve(seam_line, |c| seam_outline(c, width));
			frame.update_container(recess_id, |c| seam_recess_place(c, width));
			frame.update_container(divider_id, |c| c.transform(Transform::identity().translate_x(width)));
			for id in [search.room, shadow, search.sheet] {
				frame.update_container(id, |c| c.display_width(width.into()));
			}
		})
		.await;
	root.element("toolbar").component(async |ctx| toolbar(ctx).await).await;
	root.element("playback").component(async |ctx| playback(ctx).await).await;
	root.element("home").component(async |ctx| home::home(ctx).await).await;

	root.element("gym").component(async |ctx| gym_view::gym_view(ctx).await).await;
	root.element("toasts").component(async |ctx| toasts::toasts(ctx).await).await;
	root.element("status")
		.component(async |ctx| hint_bar::status(ctx).await)
		.await;
	root.element("hints")
		.component(async |ctx| hint_bar::hint_bar(ctx).await)
		.await;
	// Over everything but the toasts, which it covers while files are dragged over the window.
	root.element("palette").component(async |ctx| palette_view(ctx).await).await;

	// The editor starts closed, with the drawer hidden; the engine moves it whenever the editor opens or closes.
	let mut gone = true;
	// Wake only when open state, selection, its panels, or whether it's listed changes.
	let mut state = root.proactive(|shell: &Shell| {
		let count = shell.selection_count();
		let single = (count == 1)
			.then(|| shell.selection().map(|entity| (entity.handle, shell.panels_of(entity))))
			.flatten();
		let part = Part::of_selection(shell);
		// Whether the selected entity's row shows over the list, which the seam then goes around.
		let listed = shell.pinned.is_some();
		// Whether the list is empty, and if so whether a search emptied it.
		let emptied = (shell.shown.is_empty() && !listed).then(|| !shell.search.trim().is_empty());
		(
			shell.layers.editing(),
			(count > 0, single, part, shell.kept.is_some()),
			listed,
			emptied,
			shell.slim(),
		)
	});
	// A search lists its best match first, so it brings the list's top back in view.
	let mut searched = root.proactive(|shell: &Shell| shell.search.clone());
	loop {
		let changed = select! {
			_ = state.next() => true,
			_ = sidebar.shown.moved() => false,
			_ = searched.next() => {
				list.scroll_to(Offset::default()).await;
				false
			},
		};
		if changed && let Some(&(open, _, listed, emptied, slim)) = state.latest() {
			// A drawer turned back partway starts from where it stands.
			sidebar.follow(open).await;
			entity.follow(open).await;
			divider.update_container(|c| c.opacity(if listed { 0.0 } else { 1.0 })).await;
			for part in [&mut recess, &mut seam] {
				part.update_container(|c| c.opacity(if listed { 1.0 } else { 0.0 })).await;
			}
			whole
				.update(|whole| drawer::head(whole, !slim, drawer::GROW, drawer::SHRINK))
				.await;
			// The pointer hits what's laid out, not what shows, so the slim drawer leaves the entity's its clicks at once.
			let width = if slim { SLIM_WIDTH } else { PANEL_WIDTH };
			sidebar.frame.update_container(|c| c.width((kit::TUCK + width).into())).await;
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
			fields.show(root).await;
		}
		// The drawers left together: the editor's render pass can stop drawing.
		if !gone && sidebar.gone().await {
			gone = true;
			root.with(|shell: &mut Shell| shell.drawer_gone = true).await;
		}
	}
}

/// Mounts a resource window's views (graph, texture, variant, mesh) under the shared command palette.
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
	root.element("loading")
		.component(async |ctx| loading_view::loading_view(ctx).await)
		.await;
	root.element("palette").component(async |ctx| palette_view(ctx).await).await;
	root.element("unsaved")
		.component(async |ctx| changes_view::unsaved_view(ctx).await)
		.await;
	// What the window's own changes run into is said here, not behind it.
	root.element("toasts")
		.component(async |ctx| toasts::toasts(ctx).await)
		.await;
	// The views run on their own; the root answers what the user asks of the window itself.
	loop {
		root.on(Events::CloseRequested).await;
		root.with(|shell: &mut Shell| shell.queue(ShellAction::Close)).await;
	}
}

/// Translucent accent-tinted rectangle drawn over the 3D viewport while dragging a marquee box selection.
async fn marquee_overlay(ctx: &mut EvaluationContext<Shell>) {
	let mut box_el = ctx
		.element("box")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width(0.0.into())
				.height(0.0.into())
				.corner_radius(2.0)
				.corner_exponent(SQUIRCLE)
				.hit_testable(false)
				.opacity(0.0)
				.style(theme::row(true, false))
		})
		.await;
	let mut marquee = ctx.proactive(|shell: &Shell| shell.marquee);
	loop {
		let rect = *marquee.next().await;
		match rect {
			Some([left, top, width, height]) => {
				box_el
					.update_container(|c| {
						c.absolute_position(left, top)
							.width(width.into())
							.height(height.into())
							.opacity(1.0)
					})
					.await;
			}
			None => {
				box_el.update_container(|c| c.opacity(0.0)).await;
			}
		}
	}
}

/// Floating reddish glass pill saying "Locked" that scales in from the cursor hotspot on click, follows the hidden
/// cursor while held, and scales back out on release, or once a quick click left time to read it, so the system cursor
/// returns cleanly.
async fn locked_notice_overlay(ctx: &mut EvaluationContext<Shell>) {
	const WIDTH: f32 = 64.0;
	const HEIGHT: f32 = 24.0;
	/// How long it shows after the press at least, so a quick click leaves time to read it.
	const SHORTEST: std::time::Duration = std::time::Duration::from_millis(300);

	let scale_transform = |shown: f32| {
		let scale = 0.15 + 0.85 * shown;
		Transform::identity().scale(scale).origin(UiPoint::new(0.5, 0.5))
	};
	let mut pill = ctx
		.element("pill")
		.container(|c| {
			c.depth(Depth::absolute(theme::TOAST_DEPTH + 1))
				.absolute_position(0.0, 0.0)
				.width(WIDTH.into())
				.height(HEIGHT.into())
				.corner_radius(HEIGHT * 0.5)
				.corner_exponent(SQUIRCLE)
				.flow(flow::center)
				.hit_testable(false)
				.opacity(0.0)
				.transform(scale_transform(0.0))
				.style(theme::locked_glass())
		})
		.await;
	pill.element("label")
		.text("Locked", |t| kit::text_style(TextRole::Body)(t).style([solid(TEXT)]))
		.await;

	let pill_id = pill.id();
	let shown = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(pill_id, |c| {
				c.opacity(v.current).transform(scale_transform(v.current))
			});
		})
		.await;

	let mut notice = ctx.proactive(|shell: &Shell| shell.locked_notice);
	let mut active_pulse: Option<u64> = None;
	let mut pressed_at = Instant::now();
	let mut showing = false;
	let mut waiting_hide = false;
	// When it leaves, once the button is released. It's a time rather than a wait, since each move of the pointer changes the
	// notice, and a wait started over by every move would never end while the pointer moves.
	let mut hides_at: Option<Instant> = None;

	loop {
		let left = hides_at
			.filter(|_| showing && !waiting_hide)
			.map(|at| at.saturating_duration_since(Instant::now()));
		enum Step {
			Changed(Option<LockedNotice>),
			HoldExpired,
			Settled,
		}
		let step = select! {
			next = notice.next() => Step::Changed(*next),
			_ = when(left.map(|left| ctx.wait(left))).fuse() => Step::HoldExpired,
			_ = when(waiting_hide.then(|| shown.settled())).fuse() => Step::Settled,
		};

		match step {
			Step::Changed(Some(next)) => {
				pill.update_container(|c| {
					c.absolute_position(next.position[0] - WIDTH * 0.5, next.position[1] - HEIGHT * 0.5)
				})
				.await;
				if active_pulse != Some(next.pulse) {
					active_pulse = Some(next.pulse);
					pressed_at = Instant::now();
					showing = true;
					waiting_hide = false;
					hides_at = None;
					ctx.with(|shell: &mut Shell| shell.locked_notice_visible = true).await;
					shown
						.update(|s| drawer::head(s, true, drawer::ENTER, drawer::EXIT))
						.await;
				}
				if !next.held {
					hides_at.get_or_insert(pressed_at + SHORTEST);
				}
			}
			Step::Changed(None) => {
				if showing && !waiting_hide {
					waiting_hide = true;
					shown
						.update(|s| drawer::head(s, false, drawer::ENTER, drawer::EXIT))
						.await;
				}
			}
			Step::HoldExpired => {
				waiting_hide = true;
				shown
					.update(|s| drawer::head(s, false, drawer::ENTER, drawer::EXIT))
					.await;
			}
			Step::Settled => {
				showing = false;
				waiting_hide = false;
				ctx.with(|shell: &mut Shell| {
					shell.locked_notice_visible = false;
					if shell.locked_notice.is_some_and(|n| Some(n.pulse) == active_pulse) {
						shell.locked_notice = None;
					}
				})
				.await;
			}
		}
	}
}

/// Declares the left scene drawer (starts hidden) and returns it with its content, which [`scene_list`] fills
/// in.
async fn sidebar(root: &mut EvaluationContext<Shell>) -> (kit::Drawer<Shell>, EvaluationContext<Shell>) {
	let (mut sidebar, mut content) =
		kit::Drawer::declare(root, "sidebar", kit::Side::Left, PANEL_WIDTH, Sizing::full(), 0.0).await;
	sidebar.frame.update_container(|c| c.style(theme::shelf())).await;
	// The clip cuts the rows off where the slim drawer ends.
	content
		.update_container(|c| c.clip(true).flow(flow::column))
		.await;
	(sidebar, content)
}

/// Opens the scene drawer whole while the pointer is on it, whose element `ctx` declares under; see [`Shell::slim`].
async fn point(ctx: &mut EvaluationContext<Shell>) {
	/// How often a pointer that arrived with a button held is checked for letting go.
	const HELD: Duration = Duration::from_millis(50);

	loop {
		ctx.on(Events::PointerEntered).await;
		// A held button is a drag that crosses the drawer, such as one of the gizmo, which leaves it slim.
		let mut left = false;
		while !left && ctx.pointer().await.pressed {
			left = select! {
				_ = ctx.on(Events::PointerExited) => true,
				_ = ctx.wait(HELD) => false,
			};
		}
		if left {
			continue;
		}
		ctx.with(|shell: &mut Shell| shell.pointed = true).await;
		ctx.on(Events::PointerExited).await;
		ctx.with(|shell: &mut Shell| shell.pointed = false).await;
	}
}

/// How tall the seam is: beyond any window, so it never follows the window's height.
const SEAM_HEIGHT: f32 = 8192.0;

/// Declares the line where the entity's drawer meets the scene drawer `frame`, around the selected row over the list.
/// Returns the row's recess, the line's container, and the id of its curve; see [`seam_recess_place`] and
/// [`seam_outline`].
///
/// The two are apart because the list paints between them: over the recess, and under the line.
async fn seam(frame: &mut EvaluationContext<Shell>) -> (EvaluationContext<Shell>, EvaluationContext<Shell>, Id) {
	let mut recess = frame
		.element("recess")
		.container(|c| {
			let c = c
				.absolute_position(kit::TUCK + INSET, LIST_TOP)
				.width((PANEL_WIDTH - INSET).into())
				.height(ROW_HEIGHT.into())
				.clip(true)
				// Square on the right, where it opens.
				.corner_radii([CONTROL_CORNER, 0.0, 0.0, CONTROL_CORNER])
				.corner_exponent(SQUIRCLE)
				.hit_testable(false)
				.opacity(0.0)
				// Under the drawer's content, so the row's icon and name draw over it.
				.depth(crate::ui::Depth::Relative(-1));
			seam_recess_place(c, PANEL_WIDTH)
		})
		.await;
	// The shade is wider than the recess ever is, so the clip cuts its right edge off and leaves that side open.
	recess
		.element("shade")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width((PANEL_WIDTH + CORNER * 2.0).into())
				.height(ROW_HEIGHT.into())
				.corner_radius(CONTROL_CORNER)
				.corner_exponent(SQUIRCLE)
				.hit_testable(false)
				.style(theme::recess())
		})
		.await;
	let mut seam = frame
		.element("seam")
		.container(|c| {
			c.absolute_position(kit::TUCK + INSET, 0.0)
				.width((PANEL_WIDTH - INSET).into())
				.height(SEAM_HEIGHT.into())
				.clip(false)
				.hit_testable(false)
				.opacity(0.0)
		})
		.await;
	let line = seam
		.element("line")
		.curve(|c| seam_outline(c.style([theme::selection_edge()]), PANEL_WIDTH))
		.await
		.id();
	(recess, seam, line)
}

/// Fits the selected row's recess inside the seam of a scene drawer that shows `width` of itself.
fn seam_recess_place(
	recess: Properties<crate::ui::Container>,
	width: f32,
) -> Properties<crate::ui::Container> {
	let across = width - INSET;
	recess.display_width(across.into()).style([theme::opening(across)])
}

/// Routes the seam of a scene drawer that shows `width` of itself: down the drawers' shared edge, except around the
/// selected row, whose outline flares into it as a browser's tab does.
fn seam_outline(curve: Properties<Curve>, width: f32) -> Properties<Curve> {
	const R: f32 = SEAM_RADIUS;
	const K: f32 = SEAM_HANDLE;
	// The line's middle runs half a unit inside the row, which puts the one-unit line on whole units.
	const TOP: f32 = LIST_TOP + 0.5;
	const BOTTOM: f32 = LIST_TOP + ROW_HEIGHT - 0.5;
	let left = 0.5;
	let edge = width - INSET - 0.5;
	curve
		.clear_segments()
		.line((edge, 0.0), (edge, TOP - R))
		.cubic((edge, TOP - R), (edge, TOP - K), (edge - K, TOP), (edge - R, TOP))
		.line((edge - R, TOP), (left + R, TOP))
		.cubic((left + R, TOP), (left + K, TOP), (left, TOP + K), (left, TOP + R))
		.line((left, TOP + R), (left, BOTTOM - R))
		.cubic((left, BOTTOM - R), (left, BOTTOM - K), (left + K, BOTTOM), (left + R, BOTTOM))
		.line((left + R, BOTTOM), (edge - R, BOTTOM))
		.cubic((edge - R, BOTTOM), (edge - K, BOTTOM), (edge, BOTTOM + K), (edge, BOTTOM + R))
		.line((edge, BOTTOM + R), (edge, SEAM_HEIGHT))
}

/// The `SearchSheet` struct names the parts of a left drawer's search, for the scene drawer to narrow with itself and for a
/// list to shade its end with.
struct SearchSheet {
	/// The drawer's box, which cuts the shadow off at the drawer's sides.
	room: Id,
	/// What the sheet throws on the list, which shows while the list goes on under it.
	shadow: EvaluationContext<Shell>,
	sheet: Id,
	/// The well of the search field.
	well: Id,
}

/// Declares the field of [`Shell::search`] on a sheet in `style` that lies over the end of a list, across the bottom of the
/// left drawer `frame`. The field says `hint` while it's empty.
///
/// The list ends where the sheet begins, [`SEARCH_HEIGHT`] over the drawer's bottom; shade it with [`kit::shade_end`].
async fn search_sheet(frame: &mut EvaluationContext<Shell>, hint: &str, style: [crate::ui::ConcreteLayer; 2]) -> SearchSheet {
	/// The box of the sheet and of its shadow. Its top corners go around the field's, and its bottom right one is the
	/// drawer's.
	fn place(c: Properties<crate::ui::Container>) -> Properties<crate::ui::Container> {
		c.position(Position::anchored(Anchor::Start(0.0), Anchor::End(0.0)))
			.width(PANEL_WIDTH.into())
			.height(SEARCH_HEIGHT.into())
			.corner_radii([CORNER, CORNER, CORNER, 0.0])
			.corner_exponent(SQUIRCLE)
	}

	let mut room = frame
		.element("search")
		.container(|c| c.absolute_position(kit::TUCK, 0.0).width(PANEL_WIDTH.into()).height(Sizing::full()))
		.await;
	let shadow = room
		.element("shadow")
		.container(|c| place(c).opacity(0.0).style(theme::sheet_shadow()))
		.await;
	let mut sheet = room
		.element("sheet")
		.container(|c| {
			place(c)
				.padding(INSET, INSET)
				.flow(flow::column)
				.hit_testable(true)
				.style(style)
		})
		.await;
	let size = [CONTENT_WIDTH, FIELD_HEIGHT];
	let magnifier = find_icon(&mut sheet, icons::SEARCH_SCENE).await;
	let mark = Some((&magnifier, ICON_SIZE));
	let field = kit::SearchField::declare(&mut sheet, "search", size, ROW_PADDING, 12.0, hint, mark).await;
	let well = field.well.id();
	sheet
		.element("searching")
		.component(async move |ctx| search_field(ctx, field).await)
		.await;
	SearchSheet {
		room: room.id(),
		shadow,
		sheet: sheet.id(),
		well,
	}
}

/// Search field for [`Shell::search`]; only grabs keyboard focus when clicked or `/` is pressed so keys fly the camera otherwise.
/// While it holds a search, a button at its end clears it.
async fn search_field(ctx: &mut EvaluationContext<Shell>, mut field: kit::SearchField<Shell>) {
	// A click on the well, or the `/` key through the shell, starts the typing.
	let mut asked = ctx.proactive(|shell: &Shell| shell.search_asked);
	let mut search = ctx.proactive(|shell: &Shell| shell.search.clone());
	let mut clear: Option<kit::Button<Shell>> = None;
	let mut typing_now = false;
	// A drawer declared again, as a mesh's is when its window resizes, drops a field that may have been taking text.
	ctx.with(|shell: &mut Shell| {
		if std::mem::take(&mut shell.searching) {
			typing(shell, false);
		}
	})
	.await;

	loop {
		enum Step {
			Start,
			Edit(crate::ui::TextEdit),
			Clear,
			Changed,
			Stop,
		}
		let step = select! {
			_ = when(clear.as_mut().map(|clear| clear.clicked())).fuse() => Step::Clear,
			_ = field.well.on(Events::Actuated) => Step::Start,
			wanted = asked.next() => if *wanted { Step::Start } else { continue },
			edit = field.input.on_text_edit() => Step::Edit(edit.edit),
			_ = search.next() => Step::Changed,
			_ = field.input.on_key(Key::Enter) => Step::Stop,
			_ = field.input.on_key(Key::Escape) => Step::Stop,
			// A press outside the well takes the focus, which ends the typing.
			_ = when(typing_now.then(|| field.input.focus_change(true))).fuse() => Step::Stop,
		};
		match step {
			Step::Start if !typing_now => {
				typing_now = true;
				ctx.with(|shell: &mut Shell| {
					shell.search_asked = false;
					shell.searching = true;
					typing(shell, true);
				})
				.await;
				field.set_typing(true).await;
				field.input.request_focus().await;
			}
			Step::Stop if typing_now => {
				typing_now = false;
				field.input.release_focus().await;
				ctx.with(|shell: &mut Shell| {
					shell.searching = false;
					typing(shell, false);
				})
				.await;
				field.set_typing(false).await;
			}
			Step::Start | Step::Stop => {}
			Step::Edit(edit) => ctx.with(move |shell: &mut Shell| edit.apply_to(&mut shell.search)).await,
			Step::Clear => ctx.with(|shell: &mut Shell| shell.search.clear()).await,
			Step::Changed => {
				let text = search.latest().cloned().unwrap_or_default();
				field.show(&text).await;
				if text.is_empty() {
					if let Some(mut clear) = clear.take() {
						clear.element.remove().await;
					}
				} else if clear.is_none() {
					let cross = find_icon(ctx, icons::CLEAR_SEARCH).await;
					let look = kit::Look::Quiet(TEXT);
					let button = kit::Button::declare(&mut field.well, "clear", look, kit::Face::Icon(&cross, 10.0), |c| {
						c.width(20.into())
							.height(20.into())
							.position(Position::anchored(Anchor::End(4.0), Anchor::Center(0.0)))
							.label("Clear search")
					});
					clear = Some(button.await);
				}
			}
		}
	}
}

/// [`kit::Typing`] hook pushing/popping [`Layer::Typing`] so shortcuts like Escape stop typing instead of popping layers.
pub(crate) fn typing(shell: &mut Shell, on: bool) {
	if on {
		shell.layers.push(Layer::Typing);
	} else {
		shell.layers.stop_typing();
	}
}

/// Command palette overlay, which files dragged over the window open too; mounted fresh on open and removed on close so
/// search and focus reset cleanly.
async fn palette_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		// Waiting on the layer reads it only when the shell changed, so a closed view asks for no frames.
		let mut open = ctx.proactive(|shell: &Shell| shell.dropping.is_some() || shell.layers.palette().is_some());
		while !*open.next().await {}
		let mut frame = palette_panel(ctx).await;
		frame.remove().await;
	}
}

/// The height of a page that only says what's loading.
const LOADING_HEIGHT: f32 = 184.0;

/// The `Page` struct is one step of the palette: the field with what it finds, or what's loading. It slides in at the
/// palette's side as the one before slides out at the other.
struct Page {
	element: EvaluationContext<Shell>,
	/// How many of the palette's widths the page is from its place.
	slide: AnimationHandle<Shell, f32, Easing>,
	/// The field and its results; `None` for a page that asks nothing.
	search: Option<Search>,
}

/// The `Search` struct is a [`Page`]'s field, with the rows of what it finds.
struct Search {
	field: kit::SearchField<Shell>,
	marker: kit::Highlight<Shell>,
	rows: Option<EvaluationContext<Shell>>,
}

impl Page {
	/// Declares page number `index` in `track`, which slides in `from` that many of its widths away.
	///
	/// A `loading` page stands in the track's middle, whatever its size, and takes no part in how tall it fits.
	async fn declare(track: &mut EvaluationContext<Shell>, index: usize, loading: bool, from: f32) -> Self {
		let mut element = track
			.element(("page", index))
			.container(|c| {
				let c = c.width(palette::WIDTH.into()).clip(false).transform(slid(from));
				if loading {
					c.height(LOADING_HEIGHT.into())
						.position(Position::anchored(Anchor::Center(0.0), Anchor::Center(0.0)))
				} else {
					c.height(Sizing::fit())
						.padding(palette::INSET, palette::INSET)
						.flow(flow::column_with_gap(palette::GAP as u32))
				}
			})
			.await;
		let search = if loading {
			element
				.element("loading")
				.component(async |ctx| loading_view::loading(ctx).await)
				.await;
			None
		} else {
			Some(Search::declare(&mut element).await)
		};
		let id = element.id();
		let slide = track
			.animation(
				Animation::new(from, crate::ui::ease_out_cubic(palette::SLIDE)),
				move |frame, v| frame.update_container(id, |c| c.transform(slid(v.current)).opacity(1.0 - v.current.abs())),
			)
			.await;
		slide.set_target(0.0).await;
		Self { element, slide, search }
	}
}

/// The `Room` enum is how much of the window the palette's one panel takes. It resizes from the one to the other.
#[derive(Clone, Copy, PartialEq)]
enum Room {
	/// As much as its page needs.
	Page,
	/// All of it, or the card `over` which the files are dragged, as the area to drop them on; `taken` says whether a drop
	/// adds something.
	DropArea { taken: bool, over: Option<Geometry> },
	/// As much as the window that takes the palette's place, in that window's color.
	ResourceWindow,
}

/// How the palette's panel stands: its width, height, place from the top, place across from the window's middle, and
/// corner radius, and from 0 to 1 how much it has of the color of the window that takes its place, and how much it's the
/// drop area; and that area's color.
type Shape = ([f32; 7], RGBA);

/// The panel around a page `height` tall.
fn page_shape(height: f32) -> Shape {
	([palette::WIDTH, height, palette::TOP, 0.0, CORNER, 0.0, 0.0], ACCENT)
}

/// The panel right over `field`, in a window `width` wide.
fn field_shape(field: Geometry, width: f32) -> Shape {
	let across = field.x() + (field.width() - width) * 0.5;
	(
		[field.width(), field.height(), field.y(), across, CONTROL_CORNER, 0.0, 0.0],
		ACCENT,
	)
}

/// The least height of the area to drop files on, which holds what it says.
const DROP_HEIGHT: f32 = 148.0;

/// The panel as the area to drop files on, in a window of the size `viewport`: over the card at `over`, or all of it.
fn drop_shape(over: Option<Geometry>, viewport: Size, taken: bool) -> Shape {
	let accent = if taken { ACCENT } else { DANGER };
	let Some(card) = over else {
		let [width, height] = [viewport.x(), viewport.y()].map(|side| side - MARGIN * 2.0);
		return ([width, height, MARGIN, 0.0, CORNER, 0.0, 1.0], accent);
	};
	let (mut shape, _) = field_shape(card, viewport.x());
	let height = card.height().clamp(DROP_HEIGHT, viewport.y() - MARGIN * 2.0);
	shape[1] = height;
	// A card at the bottom of its list is moved up as far as it needs to fit.
	shape[2] = card.y().min(viewport.y() - MARGIN - height).max(MARGIN);
	shape[6] = 1.0;
	(shape, accent)
}

/// Heads `shape` to `target`: over the time of a slide between pages, or, to or from filling the window, over a longer one.
fn reshape(shape: &mut Animation<Shape, Easing>, target: Shape) {
	if shape.target() == target {
		return;
	}
	let across = [shape.current(), target].iter().any(|([.., mat, area], _)| mat + area > 0.0);
	shape.set_motion(match across {
		// From rest it gathers speed. Turned to another target on its way, it goes on without stopping first.
		true if shape.is_settled() => crate::ui::ease_in_out(palette::GROW.as_secs_f32()),
		true => crate::ui::ease_out_cubic(palette::GROW.as_secs_f32()),
		false => crate::ui::ease_out_cubic(palette::SLIDE),
	});
	shape.set_target(target);
}

/// Where a page draws while it's `from` of the palette's widths from its place.
fn slid(from: f32) -> Transform {
	Transform::identity().translate_x(from * palette::WIDTH)
}

impl Search {
	async fn declare(page: &mut EvaluationContext<Shell>) -> Self {
		let width = palette::WIDTH - palette::INSET * 2.0;
		// The scope's prompt fills in the hint with the first results.
		let mut field = kit::SearchField::declare(page, "well", [width, palette::FIELD_HEIGHT], 10.0, 14.0, "", None).await;
		// Declared before rows so it draws behind them, animated by transform to avoid relayout.
		let rows_top = palette::INSET + palette::FIELD_HEIGHT + palette::GAP;
		let marker = kit::Highlight::declare(page, Position::absolute(palette::INSET, rows_top), width, palette::ROW_HEIGHT).await;
		field.input.request_focus().await;
		Self {
			field,
			marker,
			rows: None,
		}
	}

	/// Shows what the open palette finds, read from the shell at once, so the rows and their pictures agree.
	async fn show(&mut self, page: &mut EvaluationContext<Shell>) {
		let width = palette::WIDTH - palette::INSET * 2.0;
		let shown = page
			.with(|shell: &mut Shell| {
				let shown = palette_shown(&shell.layers)?;
				let thumbnails: Vec<_> = (shown.0.iter())
					.map(|entry| shell.thumbnails.get(&entry.label).filter(|_| entry.has_thumbnail()).cloned())
					.collect();
				// A setting typed over the palette lists its own few values.
				let palette = shell.layers.palette().filter(|_| shell.layers.setting().is_none());
				Some((shown, thumbnails, palette.and_then(|palette| palette.scrolled())))
			})
			.await;
		let Some(((results, highlight, search, prompt), thumbnails, scrolled)) = shown else {
			return;
		};
		self.field.set_hint(&prompt, &search).await;
		if let Some(mut previous) = self.rows.take() {
			previous.remove().await;
		}
		let offset = (!results.is_empty()).then_some(highlight as f32 * palette::ROW_HEIGHT);
		// Without results there's no list, so no gap opens under the field.
		if !results.is_empty() {
			let mut list = page
				.element("rows")
				.container(|c| {
					c.width(width.into())
						.height(Sizing::fit())
						.flow(flow::column)
						.role(crate::ui::Role::List)
						.label("Results")
				})
				.await;
			for (index, (entry, thumbnail)) in results.into_iter().zip(thumbnails).enumerate() {
				palette_row(&mut list, index, entry, thumbnail, width).await;
			}
			// How far the rows are down all that's found.
			if let Some([start, share]) = scrolled {
				let height = palette::MAX_ROWS as f32 * palette::ROW_HEIGHT;
				// The bar of a very long list stays long enough to see, and moves over what it leaves.
				let bar = (share * height).max(20.0);
				let top = start / (1.0 - share) * (height - bar);
				list.element("bar")
					.container(|c| {
						c.absolute_position(width - 3.0, top)
							.width(3.0.into())
							.height(bar.into())
							.corner_radius(1.5)
							.style([solid(MUTED)])
					})
					.await;
			}
			self.rows = Some(list);
		}
		self.marker.follow(offset).await;
	}
}

/// Declares the palette's panel, and shows in it what the open palette does, a [`Page`] at a time, until it closes. The
/// panel has left when this returns it, to be removed.
///
/// Files dragged over the window are one of its pages, for which it fills the window as the area to drop them on. So a drop
/// is a step like the others, which the same panel resizes and slides to.
///
/// A palette that picks a field's value grows out of that field, and shrinks back into it, so it shows what it's for.
async fn palette_panel(ctx: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let field = ctx
		.with(|shell: &mut Shell| {
			let field = shell.layers.palette()?.from?;
			Some(field_shape(field, shell.viewport.x()))
		})
		.await;
	// Over its field it's in place from its first frame, which draws before any animation moves it.
	let start = if field.is_some() { 1.0 } else { 0.0 };
	let ([width, height, top, across, corner, ..], _) = field.unwrap_or(page_shape(0.0));
	let height = if field.is_some() { height.into() } else { Sizing::fit() };
	let mut frame = kit::panel(ctx, "frame", |c| {
		c.role(crate::ui::Role::Dialog)
			.label("Command palette")
			.position(Position::anchored(Anchor::Center(across), Anchor::Start(top)))
			.corner_radius(corner)
			.size(Sizing::fit())
			.opacity(start)
			.transform(look(start, Edge::Top))
	})
	.await;
	// The pages lie over each other in the track, each centered across it, and it clips the ones on their way. It fits
	// them, and is seen at a height that moves from one page's to the next as they slide.
	let mut track = frame
		.element("track")
		.container(|c| {
			c.width(width.into())
				.height(height)
				.opacity(1.0 - start)
				.corner_radius(corner)
				.corner_exponent(SQUIRCLE)
				.clip(true)
				.flow(|input: FlowInput| {
					let left = input.cursor().x() + (input.parent_size().x() - input.child_size().x()) * 0.5;
					FlowOutput::new(Offset::new(left, input.cursor().y()), input.cursor())
				})
		})
		.await;
	// The color of the window that takes the palette's place, which it takes on as it grows.
	let mat = track
		.element("mat")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.size(Sizing::full())
				.opacity(0.0)
				.style([solid(resource_panels::BASE_COLOR)])
		})
		.await;
	// The panel arrives as the engine moves it, while the loop waits for the rest.
	let (frame_id, track_id, mat_id) = (frame.id(), track.id(), mat.id());
	let arrival = ctx
		.animation(drawer::shown(start), move |frame, v| {
			frame.update_container(frame_id, |c| c.opacity(v.current).transform(look(v.current, Edge::Top)))
		})
		.await;
	arrival
		.update(|arrival| drawer::head(arrival, true, palette::ENTER, palette::EXIT))
		.await;
	let shape = ctx
		.animation(
			Animation::new(page_shape(0.0), crate::ui::ease_out_cubic(palette::SLIDE)),
			move |frame, v| {
				let ([width, height, top, across, corner, mat, area], accent) = v.current;
				frame.update_container(track_id, |c| {
					c.width(width.into()).height(height.into()).corner_radius(corner)
				});
				frame.update_container(frame_id, |c| {
					let c = c
						.position(Position::anchored(Anchor::Center(across), Anchor::Start(top)))
						.corner_radius(corner);
					// At rest it blurs nothing behind it.
					if area > 0.0 {
						c.style(theme::drop_area(area, accent))
					} else {
						c.style(theme::panel())
					}
				});
				frame.update_container(mat_id, |c| c.opacity(mat));
			},
		)
		.await;
	// What a panel over its field holds shows as it grows, since the field is too small for it.
	let holds = ctx
		.animation(
			Animation::new(1.0, crate::ui::ease_out_cubic(palette::SLIDE)),
			move |frame, v| frame.update_container(track_id, |c| c.opacity(v.current)),
		)
		.await;
	if field.is_some() {
		holds.snap(0.0).await;
		holds.set_target(1.0).await;
	}
	// Only the height the panel is seen at moves between two pages that ask. Its layout stays, so the slide blurs.
	let seen = ctx
		.animation(
			Animation::new(0.0, crate::ui::ease_out_cubic(palette::SLIDE)),
			move |frame, v| {
				for id in [frame_id, track_id] {
					frame.update_container(id, |c| c.display_height(v.current.into()));
				}
			},
		)
		.await;

	let mut pages = 0;
	// How far the wheel turned toward the next row.
	let mut turned = 0.0;
	// The page that shows, by its scope's, and the one sliding out.
	let mut current: Option<(u8, Page)> = None;
	let mut leaving: Option<Page> = None;
	// Whether the track fits its pages on its own, rather than having the size `shape` gives it.
	let mut fits = true;
	// Whether the panel is seen at the height `seen` gives it, rather than at its own.
	let mut resizes = false;
	let mut shown = None;
	// The page's extent the shell was last told.
	let mut known = LayoutExtent::default();
	// What the palette shows follows the scope's results and a setting typed over it; it closes once it reads `None`.
	let mut state = ctx.proactive(|shell: &Shell| {
		let layers = &shell.layers;
		let setting = layers.setting().map(|setting| setting.revision);
		let palette = layers.palette();
		let revision = (palette.map(|palette| palette.revision), layers.revision, setting, shell.thumbnail_revision);
		if let Some(dropping) = &shell.dropping {
			return Some((
				palette::LOADING_PAGES[0],
				Room::DropArea {
					taken: dropping.taken,
					over: dropping.card.as_ref().map(|(_, card)| *card),
				},
				revision,
				shell.viewport,
			));
		}
		let grows = layers.import().is_some_and(|import| matches!(import.step, palette::Step::Opening { .. }));
		let room = if grows { Room::ResourceWindow } else { Room::Page };
		palette.map(|palette| (palette.scope.page(), room, revision, shell.viewport))
	});
	state.next().await;
	while let Some(Some((kind, room, revision, viewport))) = state.latest().copied() {
		let opens = current.is_none();
		let loading = palette::LOADING_PAGES.contains(&kind);
		if current.as_ref().is_none_or(|(shown, _)| *shown != kind) {
			if loading && room == Room::Page && current.is_some() {
				// The next step waits for work that started already. When that ends before the slide to it would begin,
				// the palette goes straight on to what it was for.
				select! {
					_ = state.next() => continue,
					_ = ctx.wait(loading_view::GRACE) => {},
				}
			}
			let before = current.take();
			// Dragging other files over an open palette is a step back too.
			let from = match &before {
				None => 0.0,
				Some((from, _)) if palette::Scope::goes_back(*from, kind) => -1.0,
				Some(_) if matches!(room, Room::DropArea { .. }) => -1.0,
				Some(_) => 1.0,
			};
			if let Some((_, page)) = before {
				// The panel leaves the height it's seen at for the next page's, which that page's extent tells.
				if fits {
					let height = if resizes { seen.current().await } else { known.size.y() };
					resizes = !loading && room == Room::Page;
					if resizes {
						// The track fits the next page too from this frame on, so the height is set before it's drawn.
						seen.snap(height).await;
						show_height(&mut frame, &mut track, height.into()).await;
					} else {
						shape.snap(page_shape(height)).await;
						show_height(&mut frame, &mut track, Sizing::full()).await;
						fits = false;
					}
				}
				page.slide.set_target(-from).await;
				if let Some(mut gone) = leaving.replace(page) {
					gone.element.remove().await;
				}
			}
			current = Some((kind, Page::declare(&mut track, pages, loading, from).await));
			pages += 1;
			known = LayoutExtent::default();
			shown = None;
		}
		let Some((_, page)) = &mut current else {
			break;
		};
		// Where the panel heads at once; around a page that asks, it waits for the page's extent.
		let target = match room {
			Room::DropArea { taken, over } => Some(drop_shape(over, viewport, taken)),
			Room::ResourceWindow => {
				let [width, height] = crate::editor::RESOURCE_WINDOW.map(|side| side as f32);
				let (width, height) = (width.min(viewport.x()), height.min(viewport.y()));
				Some(([width, height, (viewport.y() - height) * 0.5, 0.0, CORNER, 1.0, 0.0], ACCENT))
			}
			Room::Page if loading => Some(page_shape(LOADING_HEIGHT)),
			// From its field, it grows to the page once that's laid out.
			Room::Page if opens => field,
			Room::Page => None,
		};
		if let Some(target) = target {
			if opens {
				shape.snap(target).await;
			} else {
				shape.update(|shape| reshape(shape, target)).await;
			}
			fits = false;
		}
		if shown != Some(revision) {
			shown = Some(revision);
			if let Some(search) = &mut page.search {
				search.show(&mut page.element).await;
			}
		}
		let (edit, unfocused) = match &mut page.search {
			Some(Search { field, .. }) => (Some(field.input.on_text_edit()), Some(field.input.focus_change(true))),
			None => (None, None),
		};
		let settles = leaving.is_none() && page.search.is_some() && known != LayoutExtent::default();
		select! {
			_ = state.next() => {},
			edit = when(edit).fuse() => {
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
				if let (Some(text), Some(search)) = (text, &mut page.search) {
					search.field.show(&text).await;
				}
			},
			// The palette keeps the keyboard while it's open, so a press elsewhere that takes the focus gives it back.
			_ = when(unfocused).fuse() => {
				if let Some(search) = &mut page.search {
					search.field.input.request_focus().await;
				}
			},
			extent = page.element.extent_change(known) => {
				known = extent;
				let height = extent.size.y();
				if resizes {
					seen.set_target(height).await;
				} else if !fits && page.search.is_some() {
					shape.update(|shape| reshape(shape, page_shape(height))).await;
				}
			},
			event = page.element.on(Events::Scrolled) => {
				turned += event.delta.map_or(0.0, |delta| delta.y);
				let rows = (turned / palette::ROW_HEIGHT).trunc();
				turned -= rows * palette::ROW_HEIGHT;
				if rows != 0.0 {
					ctx.with(move |shell: &mut Shell| {
						if let Some(palette) = shell.layers.palette_mut() {
							palette.scroll(-rows as isize);
						}
					})
					.await;
				}
			},
			_ = when(leaving.as_ref().map(|page| page.slide.settled())).fuse() => {
				if let Some(mut gone) = leaving.take() {
					gone.element.remove().await;
				}
			},
			// Around a page that asks, the panel then follows what the page finds.
			_ = when((settles && !fits).then(|| shape.settled())).fuse() => {
				track.update_container(|c| c.height(Sizing::fit())).await;
				fits = true;
			},
			_ = when((settles && resizes).then(|| seen.settled())).fuse() => {
				show_height(&mut frame, &mut track, Sizing::full()).await;
				resizes = false;
			},
		}
	}
	// The palette closed: the panel goes back into its field, or leaves from wherever it stands, before it's removed.
	if let Some(field) = field {
		if fits {
			shape.snap(page_shape(known.size.y())).await;
			show_height(&mut frame, &mut track, Sizing::full()).await;
		}
		holds
			.update(|holds| holds.set_motion(crate::ui::ease_out_cubic(palette::SHRINK)))
			.await;
		holds.set_target(0.0).await;
		shape
			.update(move |shape| {
				shape.set_motion(crate::ui::ease_out_cubic(palette::SHRINK));
				shape.set_target(field);
			})
			.await;
		shape.settled().await;
		return frame;
	}
	arrival
		.update(|arrival| drawer::head(arrival, false, palette::ENTER, palette::EXIT))
		.await;
	arrival.settled().await;
	frame
}

/// Shows the palette's panel and the track in it at `height`, whatever they take in the layout.
async fn show_height(frame: &mut EvaluationContext<Shell>, track: &mut EvaluationContext<Shell>, height: Sizing) {
	for element in [frame, track] {
		element.update_container(|c| c.display_height(height)).await;
	}
}

/// Waits for `future`, or forever when there's none.
async fn when<F: Future>(future: Option<F>) -> F::Output {
	match future {
		Some(future) => future.await,
		None => std::future::pending().await,
	}
}

/// The `Edge` enum is the side of the window a floating surface arrives from; see [`look`].
#[derive(Clone, Copy)]
enum Edge {
	Top,
	Bottom,
}

/// Where a floating surface, such as the palette or the hint bar, draws while `shown`, from 0, hidden, to 1, in place,
/// animates it in from `edge`: a short slide and a slight growth, so they all move alike.
fn look(shown: f32, edge: Edge) -> Transform {
	let (side, origin) = match edge {
		Edge::Top => (-1.0, 0.0),
		Edge::Bottom => (1.0, 1.0),
	};
	Transform::identity()
		.translate_y(side * 10.0 * (1.0 - shown))
		.scale(0.96 + 0.04 * shown)
		.origin(UiPoint::new(0.5, origin))
}

/// Active palette rows/prompt, or the active setting editor's rows when editing a setting over the palette.
fn palette_shown(layers: &Layers) -> Option<palette::Shown> {
	match layers.setting() {
		Some(setting) => Some(setting.shown()),
		None => layers.palette().map(palette::State::shown),
	}
}

/// The side of the square a palette row shows its thumbnail or icon in, in pixels.
const ROW_PICTURE: f32 = 24.0;

/// Renders one palette row with its thumbnail (or tinted icon), name, optional detail/ID, and shortcut. A click picks
/// its `entry`, and a drag can place it.
async fn palette_row(
	parent: &mut EvaluationContext<Shell>,
	index: usize,
	entry: palette::Entry,
	thumbnail: Option<crate::ui::ImageSource>,
	width: f32,
) {
	let mut row = parent
		.element(format_args!("{index}"))
		.container(|c| {
			c.width(width.into())
				.height(palette::ROW_HEIGHT.into())
				.corner_radius(CONTROL_CORNER)
				.corner_exponent(SQUIRCLE)
				.clip(false)
				.padding(12.0, 0.0)
				.flow(flow::centered_row_with_gap(10))
				.hit_testable(true)
				.draggable(true)
				.role(crate::ui::Role::ListItem)
		})
		.await;
	// Every row keeps the same square, so names line up whether a row shows a picture or an icon.
	let mut picture = row
		.element("picture")
		.container(|c| {
			c.width(ROW_PICTURE.into())
				.height(ROW_PICTURE.into())
				.corner_radius(6.0)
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
	if !entry.baked {
		row.element("unbaked")
			.text("Not baked yet", |t| t.font_size(11.5).style([solid(ACCENT_LIGHT)]))
			.await;
	}
	// The keys that do the same without the palette, at the row's end, so the user learns them.
	if let Some(binding) = crate::editor::interaction::bindings::of_command(entry.kind) {
		row.element("room")
			.container(|c| c.width(Sizing::fill()).height(1.0.into()))
			.await;
		hint_bar::keys(&mut row, binding).await;
	}
	row.element("pointer")
		.component(async move |ctx| {
			loop {
				let action = select! {
					_ = ctx.on(Events::Actuated) => ShellAction::PickEntry(entry.clone()),
					_ = ctx.on(Events::Dragged) => ShellAction::DragEntry(entry.clone()),
				};
				ctx.with(move |shell: &mut Shell| shell.queue(action)).await;
			}
		})
		.await;
}

/// Draws the icon of what choosing an entry of `kind` does.
async fn row_icon(parent: &mut EvaluationContext<Shell>, kind: palette::Kind) {
	let icon = find_icon(parent, kind.icon()).await;
	kit::badge(parent, &icon, ICON_SIZE, kind_tint(kind)).await;
}

/// Color-coded icon gradient per [`palette::Kind`] so entry categories read at a glance.
fn kind_tint(kind: palette::Kind) -> [RGBA; 2] {
	match kind {
		palette::Kind::Mesh
		| palette::Kind::MeshPreview
		| palette::Kind::Inspect
		| palette::Kind::Place
		| palette::Kind::Focus
		| palette::Kind::FindEntity => [ACCENT_LIGHT, ACCENT],
		palette::Kind::Entity(_, icon) => entity_tint(icon),
		palette::Kind::Prefab => [hex(0x8A93F0, 1.0), hex(0x5E6AD2, 1.0)],
		palette::Kind::Decal => [hex(0x6EE7B7, 1.0), hex(0x10B981, 1.0)],
		palette::Kind::Light(_) => [hex(0xFFD27A, 1.0), hex(0xF5A524, 1.0)],
		palette::Kind::Graph
		| palette::Kind::Variant
		| palette::Kind::Material
		| palette::Kind::NewMaterial
		| palette::Kind::NewVariant => [hex(0xF29BD4, 1.0), hex(0xD9539F, 1.0)],
		palette::Kind::Texture => [hex(0x8CC4FF, 1.0), hex(0x3D8BE0, 1.0)],
		palette::Kind::Node => [hex(0xBDBDBD, 1.0), hex(0x707070, 1.0)],
		palette::Kind::Setting(_)
		| palette::Kind::Helper(_)
		| palette::Kind::TogglePause
		| palette::Kind::StepFrame
		| palette::Kind::ToggleSnap
		| palette::Kind::ToggleSnapGrid => [hex(0x7FE3E0, 1.0), hex(0x2BA8A4, 1.0)],
		palette::Kind::MainScreen => [ACCENT_LIGHT, ACCENT],
		palette::Kind::Import(Answer::Replace | Answer::Failures | Answer::Failed(_)) => [hex(0xFF9BA0, 1.0), DANGER],
		palette::Kind::Import(Answer::Start(_) | Answer::Update) => [ACCENT_LIGHT, ACCENT],
		palette::Kind::Import(Answer::Ask) => [hex(0xFFD27A, 1.0), hex(0xF5A524, 1.0)],
		palette::Kind::Import(Answer::Slot(_) | Answer::Use(_) | Answer::Fit(_)) => [hex(0x8CC4FF, 1.0), hex(0x3D8BE0, 1.0)],
		palette::Kind::Import(Answer::Back | Answer::Unused) => [hex(0xBDBDBD, 1.0), hex(0x707070, 1.0)],
		palette::Kind::Create(icons::NEW_MATERIAL | icons::NEW_VARIANT) => [hex(0xF29BD4, 1.0), hex(0xD9539F, 1.0)],
		palette::Kind::ImportAsset
		| palette::Kind::Reimport
		| palette::Kind::Rename
		| palette::Kind::NewName
		| palette::Kind::NewLevel
		| palette::Kind::OpenLevel
		| palette::Kind::Level
		| palette::Kind::Create(_)
		| palette::Kind::Folder
		| palette::Kind::Import(_)
		| palette::Kind::BrowseGym
		| palette::Kind::Gym
		| palette::Kind::Waypoint(_)
		| palette::Kind::SaveWaypoint { .. }
		| palette::Kind::SaveCamera => [hex(0xC9A4FF, 1.0), hex(0x8B5CF6, 1.0)],
	}
}

/// The colors, top to bottom, of the icon for `purpose` on an entity's row, so its kind reads at a glance.
fn entity_tint(purpose: &str) -> [RGBA; 2] {
	match purpose {
		icons::CAMERA_ENTITY => [hex(0x8CC4FF, 1.0), hex(0x3D8BE0, 1.0)],
		icons::LIGHT_ENTITY => [hex(0xFFE08A, 1.0), hex(0xF5A524, 1.0)],
		icons::DECAL_ENTITY => [hex(0x6EE7B7, 1.0), hex(0x10B981, 1.0)],
		icons::MESH_ENTITY => [ACCENT_LIGHT, ACCENT],
		_ => [hex(0xBDBDBD, 1.0), hex(0x707070, 1.0)],
	}
}

/// Scene list row button, as wide as its parent, that selects `handle` on click (supporting Cmd+click toggle and
/// Shift+click range selection) and updates its name/type on `scene_revision`. A `pinned` one draws over the list.
async fn row(ctx: &mut EvaluationContext<Shell>, handle: Handle, pinned: bool) {
	// The pinned row opens into the entity's drawer with the seam recess behind it, so it stays quiet; list rows
	// highlight in the accent while selected in a multi-selection.
	let look = if pinned { kit::Look::Quiet(TEXT) } else { kit::Look::Row };
	let mut row = kit::Button::declare(ctx, "row", look, kit::Face::Empty, |c| {
		c.width(Sizing::full())
			.height(ROW_HEIGHT.into())
			.clip(false)
			.padding(ROW_PADDING, 0.0)
			.flow(flow::centered_row_with_gap(ICON_GAP))
			.opacity(0.0)
			.position(if pinned {
				Position::absolute(0.0, 0.0)
			} else {
				Position::Flow
			})
	})
	.await;
	row.element
		.element("travel")
		.component(async move |ctx| {
			if pinned {
				scene_list::travel_over(ctx, handle).await
			} else {
				scene_list::come_and_go(ctx, handle).await
			}
		})
		.await;
	let mut mark = row
		.element
		.element("mark")
		.container(|c| c.width(ICON_SIZE.into()).height(ICON_SIZE.into()).flow(flow::row))
		.await;
	// The pinned row is over the list, so the bar is never beside it, only near.
	let clear = move |shell: &Shell| shell.scene_bar.filter(|_| shell.pinned != Some(handle));
	kit::make_way(&mut row.element, clear).await;
	// The mark's icon, by its purpose and the icons it's from.
	let mut marked: Option<((&'static str, usize), EvaluationContext<Shell>)> = None;
	let mut label = kit::label(&mut row.element, "label", "", TextRole::Body).await;
	// The type is at the row's end, so types line up in a column of their own.
	row.element
		.element("room")
		.container(|c| c.width(Sizing::fill()).height(1.0.into()).hit_testable(false))
		.await;
	let mut kind = kit::label(&mut row.element, "kind", "", TextRole::Detail).await;
	// The gap before this keeps the type clear of the scroll bar.
	row.element
		.element("end")
		.container(|c| c.width(0.0.into()).height(1.0.into()).hit_testable(false))
		.await;
	// The scene's revision, which a rename advances, so the row reads its names only when they may have changed.
	let mut revision = ctx.proactive(|shell: &Shell| shell.scene_revision);
	let mut selected = ctx.proactive(move |shell: &Shell| shell.is_selected(handle));

	loop {
		select! {
			_ = row.clicked() => {
				ctx.with(move |shell: &mut Shell| {
					if shell.held.contains(HeldKey::Cmd) {
						shell.toggle_selection(handle);
					} else if shell.held.contains(HeldKey::Shift) {
						shell.select_range(handle);
					} else {
						shell.select_one(handle);
					}
				})
				.await;
			},
			_ = selected.next() => {},
			_ = revision.next() => {
				let names = ctx
					.with(move |shell: &mut Shell| {
						let entity = shell.scene.iter().find(|entity| entity.handle == handle)?;
						let personal = shell.personal.contains(&handle);
						let locked = shell.is_locked(handle);
						let color = if entity.name.is_empty() { MUTED } else { TEXT };
						let icon = (entity.icon(), shell.icons_revision);
						Some((entity.label().to_string(), color, entity.kind.clone(), icon, personal, locked))
					})
					.await;
				if let Some((name, color, type_name, mark_icon, personal, locked)) = names {
					if marked.as_ref().is_none_or(|(shown, _)| *shown != mark_icon) {
						if let Some((_, mut old)) = marked.take() {
							old.remove().await;
						}
						let (purpose, _) = mark_icon;
						let icon = find_icon(ctx, purpose).await;
						let mut place = mark.element(mark_icon).container(|c| c.flow(flow::row)).await;
						kit::badge(&mut place, &icon, ICON_SIZE, entity_tint(purpose)).await;
						marked = Some((mark_icon, place));
					}
					label.update_text(|t| t.content(&name).style([solid(color)])).await;
					// The type shows only when it says something the name doesn't.
					let type_name = if type_name != name { type_name.as_str() } else { "" };
					let mut detail = String::new();
					for part in [
						locked.then_some("Locked"),
						personal.then_some("Only you"),
						(!type_name.is_empty()).then_some(type_name),
					]
					.into_iter()
					.flatten()
					{
						if !detail.is_empty() {
							detail.push_str(" · ");
						}
						detail.push_str(part);
					}
					kind.update_text(|t| t.content(&detail)).await;
				}
			},
		}
		// After the wait, which holds the button.
		row.set_chosen(selected.latest() == Some(&true)).await;
	}
}

/// Identifies a camera or light settings block and bitmask of authored settings for one or multiple selected entities.
#[derive(Clone, Copy)]
struct Part {
	/// Single selected entity handle, or `None` for a multi-entity shared settings block.
	handle: Option<Handle>,
	title: &'static str,
	settings: &'static [Setting],
	/// One bit per setting in `settings`, set for those every selected entity has.
	shown: u32,
	/// Whether this block edits light entities (enables color picker and unit switcher).
	is_light: bool,
	/// Whether all selected lights accept IES profiles (point and cone lights only).
	allows_ies: bool,
	/// Whether all selected lights currently use an IES profile.
	is_ies: bool,
	/// Whether this block edits decal entities (enables the decal material picker).
	is_decal: bool,
}

impl Part {
	/// The key the part's settings block is declared under, unique per entity (or multi-selection) and part.
	fn key(&self) -> String {
		match self.handle {
			Some(handle) => format!("{} {}", self.title, handle.id()),
			None => format!("{} multi", self.title),
		}
	}

	/// The settings block `entity` shows, or `None` for an entity that's neither a camera, light, nor decal.
	fn of(entity: &SceneEntity) -> Option<Self> {
		let (title, settings, is_light, allows_ies, is_ies, is_decal) = match &entity.light {
			_ if entity.camera.is_some() => ("Camera", &CAMERA[..], false, false, false, false),
			Some(light) => (
				light.kind.title(),
				&LIGHT[..],
				true,
				light.kind != LightKind::Directional,
				crate::editor::views::fields::IntensityUnit::of(light)
					== Some(crate::editor::views::fields::IntensityUnit::Ies),
				false,
			),
			None if entity.decal.is_some() => ("Decal", &[][..], false, false, false, true),
			None => return None,
		};
		let shown = settings
			.iter()
			.enumerate()
			.filter(|(_, setting)| setting.applies(entity))
			.fold(0, |shown, (index, _)| shown | 1 << index);
		Some(Self {
			handle: Some(entity.handle),
			title,
			settings,
			shown,
			is_light,
			allows_ies,
			is_ies,
			is_decal,
		})
	}

	/// The shared camera, light, or decal settings block for `shell`'s selection, or `None` when empty or incompatible.
	fn of_selection(shell: &Shell) -> Option<Self> {
		let mut entities = shell.selected_entities();
		let first = entities.next()?;
		let Some(second) = entities.next() else {
			return Self::of(first);
		};
		let rest = std::iter::once(first).chain(std::iter::once(second)).chain(entities);
		let (title, settings, is_light, allows_ies, is_ies, is_decal) = if rest.clone().all(|entity| entity.camera.is_some()) {
			("Camera", &CAMERA[..], false, false, false, false)
		} else if rest.clone().all(|entity| entity.light.is_some()) {
			let first_kind = first.light.as_ref()?.kind;
			let title = if rest
				.clone()
				.all(|entity| entity.light.as_ref().is_some_and(|light| light.kind == first_kind))
			{
				first_kind.title()
			} else {
				"Lights"
			};
			let allows_ies = rest
				.clone()
				.all(|entity| entity.light.as_ref().is_some_and(|light| light.kind != LightKind::Directional));
			let is_ies = rest.clone().all(|entity| {
				entity.light.as_ref().is_some_and(|light| {
					crate::editor::views::fields::IntensityUnit::of(light)
						== Some(crate::editor::views::fields::IntensityUnit::Ies)
				})
			});
			(title, &LIGHT[..], true, allows_ies, is_ies, false)
		} else if rest.clone().all(|entity| entity.decal.is_some()) {
			("Decal", &[][..], false, false, false, true)
		} else {
			return None;
		};
		let shown = settings
			.iter()
			.enumerate()
			.filter(|(_, setting)| rest.clone().all(|entity| setting.applies(entity)))
			.fold(0, |shown, (index, _)| shown | 1 << index);
		(shown != 0 || is_light || is_decal).then_some(Self {
			handle: None,
			title,
			settings,
			shown,
			is_light,
			allows_ies,
			is_ies,
			is_decal,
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
		self.handle == other.handle
			&& self.title == other.title
			&& self.shown == other.shown
			&& self.is_light == other.is_light
			&& self.allows_ies == other.allows_ies
			&& self.is_ies == other.is_ies
			&& self.is_decal == other.is_decal
	}
}

/// Manages what the entity's drawer shows: the entity's name, transform, camera/light settings, and app panels, or
/// nothing while no entity is selected.
struct Fields {
	/// The place of the title, over the blocks, which keeps its room while there's no title.
	head: EvaluationContext<Shell>,
	/// The column under the title that stacks the blocks, and scrolls once they don't fit.
	blocks: EvaluationContext<Shell>,
	/// The title and the transform block, while an entity is selected. Their fields follow the selection on their own.
	entity: Option<[EvaluationContext<Shell>; 2]>,
	/// The block that says who sees the entity, while it's in a file; see [`Shell::kept`].
	kept: Option<EvaluationContext<Shell>>,
	/// The block that names the mesh, while every selected entity draws one.
	mesh: Option<EvaluationContext<Shell>>,
	/// The settings block and the part it shows, while the selection is a camera or a light.
	part: Option<(Part, EvaluationContext<Shell>)>,
	/// Mounted app panel blocks keyed by `(entity, panels_of_mask)`; see [`Shell::panels_of`].
	panels: ((Option<Handle>, u64), Vec<EvaluationContext<Shell>>),
}

impl Fields {
	/// Shows the selected entity's (or multi-selection's) title and transform block, its settings block while all
	/// selected are cameras or lights, and the application's panels when a single entity is selected.
	async fn show(&mut self, root: &mut EvaluationContext<Shell>) {
		let selection = root
			.with(|shell: &mut Shell| {
				let count = shell.selection_count();
				if count == 0 {
					return None;
				}
				let part = Part::of_selection(shell);
				let (handle, shown, panels) = if count == 1
					&& let Some(entity) = shell.selection()
				{
					let shown = shell.panels_of(entity);
					// Each panel is started with its own function, so the list is read here, while the shell is at hand.
					let panels = shell
						.panels
						.iter()
						.enumerate()
						.filter(|(index, _)| shown & 1 << index != 0)
						.map(|(_, panel)| (panel.title, Arc::clone(&panel.mount)))
						.collect::<Vec<_>>();
					(Some(entity.handle), shown, panels)
				} else {
					(None, 0, Vec::new())
				};
				let mesh = shell.selected_entities().all(|entity| entity.property("mesh").is_some());
				Some((shell.kept.is_some(), mesh, part, handle, shown, panels))
			})
			.await;
		let (selection, handle, shown_panels, panels) = match selection {
			Some((kept, mesh, part, handle, shown, panels)) => (Some((kept, mesh, part)), handle, shown, panels),
			None => (None, None, 0, Vec::new()),
		};

		let selected = selection.is_some();
		// A settings block belongs to one entity, so it's declared again for another one.
		let (kept, mesh, part) = selection.unwrap_or_default();
		// The blocks under a changed one are declared again too.
		let kept_changed = self.kept.is_some() != kept;
		let mesh_changed = kept_changed || self.mesh.is_some() != mesh;
		let part_changed = mesh_changed || self.part.as_ref().map(|(shown, _)| *shown) != part;
		let selected_changed = self.entity.is_some() != selected;
		// A panel belongs to one entity, as a settings block does, so another selection starts it again.
		let panels_changed = part_changed || selected_changed || self.panels.0 != (handle, shown_panels);
		if !part_changed && !selected_changed && !panels_changed {
			return;
		}
		// Another entity's settings start from the top.
		if self.panels.0.0 != handle {
			self.blocks.scroll_to(Offset::default()).await;
		}
		// Blocks stack in declaration order, so tear down and rebuild any blocks below a changed one.
		for mut block in self.panels.1.drain(..) {
			block.remove().await;
		}
		if (part_changed || selected_changed)
			&& let Some((_, mut block)) = self.part.take()
		{
			block.remove().await;
		}
		if (mesh_changed || selected_changed)
			&& let Some(mut block) = self.mesh.take()
		{
			block.remove().await;
		}
		if selected_changed {
			match self.entity.take() {
				Some(blocks) => {
					for mut block in blocks {
						block.remove().await;
					}
				}
				// The scene holds only entities with a transform, so every selection has one.
				None => self.entity = Some([title(&mut self.head).await, transform_block(&mut self.blocks).await]),
			}
		}
		if kept_changed || selected_changed {
			if let Some(mut block) = self.kept.take() {
				block.remove().await;
			}
			if kept {
				self.kept = Some(kept_block(&mut self.blocks).await);
			}
		}
		if mesh && self.mesh.is_none() {
			self.mesh = Some(mesh_block(&mut self.blocks).await);
		}
		if let Some(part) = part
			&& self.part.is_none()
		{
			self.part = Some((part, settings_block(&mut self.blocks, part).await));
		}
		self.panels.0 = (handle, shown_panels);
		if let Some(handle) = handle {
			for (index, (title, mount)) in panels.into_iter().enumerate() {
				self.panels
					.1
					.push(panel_block(&mut self.blocks, handle, index, title, mount).await);
			}
		}
	}
}

/// Declares the drawer under the scene drawer, which shows the selected entity and stays, empty, while there's none, so
/// selecting never changes how much of the scene shows. Returns it with [`Fields`], which fills it in.
async fn entity_drawer(root: &mut EvaluationContext<Shell>) -> (kit::Drawer<Shell>, Fields) {
	// It runs on under the slim scene drawer, so the two panels' fills run into each other and only the seam divides them.
	let (mut entity, mut content) =
		kit::Drawer::declare(root, "entity", kit::Side::Left, DRAWERS_WIDTH, Sizing::full(), 0.0).await;
	entity
		.frame
		.update_container(|c| c.role(crate::ui::Role::Group).label("Properties"))
		.await;
	content
		.update_container(|c| {
			// Past the part under the scene drawer.
			c.transform(Transform::identity().translate_x(SLIM_WIDTH))
		})
		.await;

	let head = content
		.element("head")
		.container(|c| c.width(CONTENT_WIDTH.into()).height(ROW_HEIGHT.into()).clip(false))
		.await;
	// Apart from the title, so the name stays beside the selected row while the blocks scroll.
	let mut blocks = content
		.element("blocks")
		.container(|c| {
			// Over the inset on the right too, which holds the scroll bar and the blocks' shadows.
			c.width((CONTENT_WIDTH + INSET).into())
				.height(Sizing::fill())
				.clip(true)
				.scroll(Scroll::y())
				.flow(flow::column_with_gap(theme::SECTION_GAP))
		})
		.await;
	// The bar fits in the inset, beside the blocks, so none makes way.
	kit::scroll_bar(&mut blocks, |_, _| {}).await;

	let fields = Fields {
		head,
		blocks,
		entity: None,
		kept: None,
		mesh: None,
		part: None,
		panels: ((None, 0), Vec::new()),
	};
	(entity, fields)
}

/// The top row of the entity's drawer: the entity's name, its lock toggle, and its delete button.
async fn title(panel: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let mut title = panel
		.element("title")
		.container(|c| {
			c.width(CONTENT_WIDTH.into())
				// As tall as a row of the scene list, so the name stays level with the selected row.
				.height(ROW_HEIGHT.into())
				.flow(flow::centered_row_with_gap(6))
		})
		.await;
	title
		.element("name")
		.component(async |ctx| name_field(ctx, CONTENT_WIDTH - DELETE_SIZE * 2.0 - 12.0).await)
		.await;
	title.element("lock").component(async |ctx| lock_button(ctx).await).await;
	title.element("delete").component(async |ctx| delete_button(ctx).await).await;
	title
}

/// The transform block: a row of three fields for each of the position, rotation, and scale.
async fn transform_block(blocks: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let width = ROWS_WIDTH;
	let mut block = docs::section(blocks, "transform", "Transform", None, CONTENT_WIDTH).await;
	// Each row is one sunken well split three ways by two one-pixel dividers.
	let vector_width = width - ROW_LABEL_WIDTH;
	let field_width = vector_width / 3.0;
	for (row, (label, settings)) in TRANSFORM.iter().enumerate() {
		let mut place = block
			.rows
			.element(("row", row))
			.container(|c| c.width(width.into()).height(FIELD_HEIGHT.into()))
			.await;
		let is_scale = settings[0].is_scale();
		let label_width = if is_scale {
			ROW_LABEL_WIDTH - FIELD_KEY_WIDTH
		} else {
			ROW_LABEL_WIDTH
		};
		let mut line = docs::labelled_row(&mut place, label, settings[0].docs(), [width, FIELD_HEIGHT], label_width).await;
		// The key takes its room from the label, so the axes line up with those of the rows above.
		let mut vector = kit::group(&mut line, "vector", width - label_width).await;
		if is_scale {
			vector
				.element("lock")
				.component(async |ctx| scale_lock_button(ctx).await)
				.await;
		}
		for setting in settings.iter() {
			vector
				.element(setting.label)
				.component(async move |ctx| setting_field(ctx, setting, field_width).await)
				.await;
		}
	}
	block.element
}

/// The block that says who sees the selected entity, with the switch that moves it between the shared level and the
/// user's own file.
async fn kept_block(blocks: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	const PAGE: &str = "reference/editor/personal-entities#moving-between-files";
	let mut block = docs::section(blocks, "kept", "Visibility", None, CONTENT_WIDTH).await;
	let label_width = ROWS_WIDTH - kit::SWITCH[0];
	let mut line = docs::labelled_row(
		&mut block.rows,
		"Only for me",
		PAGE,
		[ROWS_WIDTH, kit::SWITCH[1]],
		label_width,
	)
	.await;
	line.element("kept")
		.component(async |ctx| {
			let mut switch = kit::Switch::declare(ctx, "switch", |c| c.label("Only for me")).await;
			let mut kept = ctx.proactive(|shell: &Shell| shell.kept == Some(true));
			loop {
				// The switch turns once the entity moved, which a refused move doesn't.
				let shown = select! {
					_ = switch.clicked() => None,
					kept = kept.next() => Some(*kept),
				};
				match shown {
					Some(kept) => switch.set_on(kept).await,
					None => {
						ctx.with(|shell: &mut Shell| {
							if let Some(kept) = shell.kept
								&& !shell.selected.is_empty()
							{
								let handles = shell.selected.clone();
								shell.queue(ShellAction::KeepEntities(handles, !kept));
							}
						})
						.await;
					}
				}
			}
		})
		.await;
	block.element
}

/// A camera's, light's, or decal's settings block: a row for each setting, its name and then its field.
async fn settings_block(blocks: &mut EvaluationContext<Shell>, part: Part) -> EvaluationContext<Shell> {
	const LABEL_WIDTH: f32 = ROWS_WIDTH - model_settings::CONTROL_WIDTH;
	let key = part.key();
	let mut block = docs::section(blocks, key.as_str(), part.title, None, CONTENT_WIDTH).await;
	if part.is_light {
		light_controls::declare(&mut block.rows, ROWS_WIDTH, part.allows_ies, part.is_ies).await;
	}
	if part.is_decal {
		block
			.rows
			.element("decal_material")
			.component(async |ctx| {
				resource_row(
					ctx,
					DECAL_MATERIAL,
					|shell| shared(shell.selected_entities().map(|entity| entity.decal.as_deref())),
					|shell| (!shell.selection_locked()).then_some(palette::Scope::DecalMaterial),
				)
				.await
			})
			.await;
	}
	for setting in part.settings().filter(|setting| !part.is_light || !setting.is_light_color()) {
		block
			.rows
			.element(setting.label)
			.component(async move |ctx| {
				let size = [ROWS_WIDTH, FIELD_HEIGHT];
				let mut line = docs::labelled_row(ctx, setting.label, setting.docs(), size, LABEL_WIDTH).await;
				setting_field(&mut line, setting, model_settings::CONTROL_WIDTH).await
			})
			.await;
	}
	block.element
}

/// The selected decals' material, which a click swaps on all of them that aren't locked.
const DECAL_MATERIAL: ResourceRow = ResourceRow {
	label: "Material",
	named: docs::Named::Setting,
	page: "use/decals#write-a-decal-material",
	field: "Decal material",
	width: ROWS_WIDTH,
	field_width: model_settings::CONTROL_WIDTH,
	kind: palette::Kind::Variant,
	missing: |_| "–",
};

/// The mesh the selected entities draw, which a click swaps on all of them that aren't locked. Only the code that
/// generated a mesh can make it again, so one without a file stays.
const MESH: ResourceRow = ResourceRow {
	label: "Mesh",
	named: docs::Named::Setting,
	page: "reference/assets/levels#kinds",
	field: "Mesh",
	width: ROWS_WIDTH,
	field_width: model_settings::CONTROL_WIDTH,
	kind: palette::Kind::MeshPreview,
	missing: |shell| {
		if shell.selected_entities().all(|entity| entity.mesh().is_none()) {
			"Generated"
		} else {
			"–"
		}
	},
};

/// Declares the block that names the mesh the selected entities draw.
async fn mesh_block(blocks: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let mut block = docs::section(blocks, "mesh", "Mesh", None, CONTENT_WIDTH).await;
	block
		.rows
		.element("mesh")
		.component(async |ctx| {
			resource_row(
				ctx,
				MESH,
				|shell| shared(shell.selected_entities().map(SceneEntity::mesh)),
				|shell| {
					let changes = shell.unlocked_selected_entities().any(|entity| entity.mesh().is_some());
					changes.then_some(palette::Scope::EntityMesh)
				},
			)
			.await
		})
		.await;
	block.element
}

/// What all of `assets` are, or `None` when they differ or there are none.
fn shared<'a>(mut assets: impl Iterator<Item = Option<&'a str>>) -> Option<&'a str> {
	let first = assets.next()??;
	assets.all(|asset| asset == Some(first)).then_some(first)
}

/// Mounts a titled app-registered panel block running `mount` for `entity` until removed.
async fn panel_block(
	blocks: &mut EvaluationContext<Shell>,
	entity: Handle,
	index: usize,
	title: &str,
	mount: panels::Mount,
) -> EvaluationContext<Shell> {
	let key = format!("panel {index} {}", entity.id());
	let mut block = docs::section(blocks, key.as_str(), title, None, CONTENT_WIDTH).await;
	block
		.rows
		.element("panel")
		.component(async move |ctx| mount(ctx, entity).await)
		.await;
	block.element
}

/// Padlock toggle locking or unlocking the selected entity(ies) against viewport clicks, marquee selection, and transforms.
async fn lock_button(ctx: &mut EvaluationContext<Shell>) {
	let icon = find_icon(ctx, icons::LOCK_ENTITY).await;
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Toggle, kit::Face::Icon(&icon, 14.0), |c| {
		c.width(DELETE_SIZE.into())
			.height(DELETE_SIZE.into())
			.label("Lock entity")
	})
	.await;
	let mut state = ctx.proactive(|shell: &Shell| (shell.selection().is_some(), shell.selection_locked()));
	loop {
		let now = select! {
			_ = button.clicked() => None,
			state = state.next() => Some(*state),
		};
		match now {
			None => ctx.with(|shell: &mut Shell| shell.toggle_lock_selection()).await,
			Some((selected, locked)) => {
				button.set_on(selected).await;
				button.set_chosen(locked).await;
			}
		}
	}
}

/// Trash button deleting the unlocked selected entities; dimmed when nothing unlocked is selected.
async fn delete_button(ctx: &mut EvaluationContext<Shell>) {
	let icon = find_icon(ctx, icons::DELETE_ENTITY).await;
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Danger, kit::Face::Icon(&icon, 14.0), |c| {
		c.width(DELETE_SIZE.into()).height(DELETE_SIZE.into()).label("Delete entity")
	})
	.await;
	let mut deletable = ctx.proactive(|shell: &Shell| shell.has_unlocked_selection());
	loop {
		// The click is handled after the wait, which holds the button.
		let deletable = select! {
			_ = button.clicked() => None,
			deletable = deletable.next() => Some(*deletable),
		};
		match deletable {
			None => ctx.with(|shell: &mut Shell| shell.delete_selection()).await,
			Some(deletable) => button.set_on(deletable).await,
		}
	}
}

/// Looks up the editor icon for `purpose`; see [`crate::editor::views::icons`].
pub(crate) async fn find_icon(ctx: &EvaluationContext<Shell>, purpose: &'static str) -> Vector {
	// Copy out only the one icon, since the shell can't stay borrowed across a declaration.
	ctx.with(move |shell: &mut Shell| icons::find(&shell.icons, purpose).clone())
		.await
}

/// Editable entity name field (shows `–` with no selection, `{count} entities` for multi-selection; ignores empty submissions).
async fn name_field(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut field = kit::Field::declare(ctx, "well", width, true, TextRole::Body, None, |c| c.label("Name")).await;
	// Single selected entity (`Ok`), or multi-selection count (`Err(count)`), or `None` when empty.
	let mut current = ctx.proactive(|shell: &Shell| {
		let count = shell.selection_count();
		match count {
			0 => None,
			1 => shell.selection().map(|entity| Ok((entity.handle, entity.name.clone()))),
			many => Some(Err(many)),
		}
	});
	loop {
		let clicked = select! {
			_ = field.clicked() => true,
			_ = current.next() => false,
		};
		let state = current.latest().cloned().flatten();
		if !clicked {
			match &state {
				Some(Ok((_, name))) if name.is_empty() => field.show(super::scene::UNNAMED, MUTED).await,
				Some(Ok((_, name))) => field.show(name, TEXT).await,
				Some(Err(count)) => field.show(&format!("{count} entities"), MUTED).await,
				None => field.show("–", TEXT).await,
			}
			continue;
		}
		let Some(Ok((entity, name))) = state else {
			continue;
		};
		if let Some(typed) = field
			.type_text(typing)
			.await
			.map(|typed| typed.trim().to_owned())
			.filter(|typed| !typed.is_empty() && *typed != name)
		{
			// The entity that was clicked, since the press that ended the typing may have picked another.
			ctx.with(move |shell: &mut Shell| {
				shell.edit_entities(vec![(entity, Change::Name(typed))]);
			})
			.await;
		}
	}
}

/// Returns the common value of `setting` across all selected entities, or `None` when nothing is selected or selected
/// entities have differing values (shown as `–`).
fn shared_value(shell: &Shell, setting: &'static Setting) -> Option<Option<f32>> {
	let mut entities = shell.selected_entities();
	let first = setting.value(entities.next()?);
	for entity in entities {
		let other = setting.value(entity);
		let same = match (first, other) {
			(Some(a), Some(b)) => (a - b).abs() < 1e-3,
			(None, None) => true,
			_ => false,
		};
		if !same {
			return None;
		}
	}
	Some(first)
}

/// The field of `setting`, which takes a typed value or a drag. One axis of a vector shares its row's well with the
/// others, so it says which it is in there; any other field has a well of its own, and its name beside it.
pub(super) async fn setting_field(ctx: &mut EvaluationContext<Shell>, setting: &'static Setting, width: f32) {
	let caption = setting.axis().map(|axis| (setting.label, AXIS_COLORS[axis]));
	setting_field_with_caption(ctx, setting, width, caption).await;
}

/// Like [`setting_field`], with an explicit inline caption (such as `R`, `G`, `B` inside a shared color well).
pub(super) async fn setting_field_with_caption(
	ctx: &mut EvaluationContext<Shell>,
	setting: &'static Setting,
	width: f32,
	caption: Option<(&'static str, crate::utils::RGBA)>,
) {
	let framed = caption.is_none();
	let mut field = kit::Field::declare(ctx, "well", width, framed, TextRole::Value, caption, |c| {
		c.label(setting.label)
	})
	.await;

	field.set_scrubbing(true).await;

	// The selected entities when the pointer pressed, which a scrub measures from, and each entity's value then.
	let mut pressed: Vec<(SceneEntity, Option<f32>)> = Vec::new();
	// The value shown, `None` before the first frame; the inner `None` is no selection or mixed values.
	let mut shown: Option<Option<Option<f32>>> = None;
	let mut text = String::new();
	let mut current = ctx.proactive(move |shell: &Shell| shared_value(shell, setting));
	let mut linking = ctx.proactive(docs::linking);
	loop {
		let event = select! {
			event = field.scrub() => Some(event),
			_ = current.next() => None,
			linking = linking.next() => {
				// The name beside a field is a link of its own.
				field.set_linking(*linking && !framed).await;
				None
			},
		};
		match event {
			Some(kit::Scrub::Linked) => {
				ctx.with(|shell: &mut Shell| shell.queue(ShellAction::OpenDocs(setting.docs()))).await;
			}
			Some(kit::Scrub::Pressed) => {
				pressed = ctx
					.with(move |shell: &mut Shell| {
						shell
							.selected_entities()
							.map(|entity| (entity.clone(), setting.value(entity)))
							.collect()
					})
					.await;
			}
			Some(kit::Scrub::Dragged(across)) => {
				// A value an entity refuses, such as a near plane past the far one, leaves it as it was.
				if !pressed.is_empty() {
					let edits_ref = &pressed;
					ctx.with(move |shell: &mut Shell| {
						let uniform = shell.scale_locked;
						let edits: Vec<_> = edits_ref
							.iter()
							.filter_map(|(entity, start)| {
								let next = Some(setting.scrubbed(*start, across));
								Some((entity.handle, setting_change(setting, entity, next, uniform)?))
							})
							.collect();
						shell.edit_entities(edits);
					})
					.await;
				}
			}
			Some(kit::Scrub::Released) => pressed.clear(),
			Some(kit::Scrub::Clicked) => {
				if !pressed.is_empty() {
					let handles: Vec<_> = pressed.drain(..).map(|(entity, _)| entity.handle).collect();
					type_setting(ctx, &mut field, setting, handles).await;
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
			field.show(&text, TEXT).await;
		}
	}
}

/// Reads a typed value into `setting` of every entity in `entities`, ignoring unparseable or rejected inputs.
async fn type_setting(
	ctx: &mut EvaluationContext<Shell>,
	field: &mut kit::Field<Shell>,
	setting: &'static Setting,
	entities: Vec<Handle>,
) {
	let Some(value) = field.type_text(typing).await.and_then(|typed| setting.parse(&typed)) else {
		return;
	};
	// The entities that were clicked, as they are now, since the press that ended the typing may have picked others.
	ctx.with(move |shell: &mut Shell| {
		let uniform = shell.scale_locked;
		let edits: Vec<_> = entities
			.into_iter()
			.filter_map(|handle| {
				let current = shell.scene.iter().find(|scene| scene.handle == handle)?;
				Some((handle, setting_change(setting, current, value, uniform)?))
			})
			.collect();
		shell.edit_entities(edits);
	})
	.await;
}

/// Computes the entity change for `setting`, applying proportional uniform scaling when `scale_locked` is enabled.
fn setting_change(setting: &Setting, entity: &SceneEntity, value: Option<f32>, scale_locked: bool) -> Option<Change> {
	if scale_locked && setting.is_scale() {
		setting.with_uniform_scale(entity, value)
	} else {
		setting.with(entity, value)
	}
}

/// Toggle button on the Scale row locking uniform proportional scaling across X, Y, and Z.
async fn scale_lock_button(ctx: &mut EvaluationContext<Shell>) {
	let icon = find_icon(ctx, icons::LOCK_SCALE).await;
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Toggle, kit::Face::Icon(&icon, 10.0), |c| {
		kit::group_key(c, FIELD_KEY_WIDTH).label("Lock uniform scale")
	})
	.await;
	let mut locked = ctx.proactive(|shell: &Shell| shell.scale_locked);
	loop {
		let now = select! {
			_ = button.clicked() => None,
			locked = locked.next() => Some(*locked),
		};
		match now {
			None => ctx.with(|shell: &mut Shell| shell.scale_locked = !shell.scale_locked).await,
			Some(on) => button.set_chosen(on).await,
		}
	}
}

/// Floating gizmo toolbar that slides in while an entity is selected and out otherwise; see [`drawer::head`]. Its name
/// stands at its left; its tools are tabs, and the chosen one opens into the pane under them, which holds its snapping.
async fn toolbar(ctx: &mut EvaluationContext<Shell>) {
	let mut toolbar = kit::glass(ctx, "toolbar", |c| {
		c.role(crate::ui::Role::Toolbar)
			.label("Gizmo tools")
			// Centered in what the drawers leave of the window, since both are open while an entity is selected.
			.position(Position::anchored(Anchor::Center(DRAWERS_WIDTH * 0.5), Anchor::Start(MARGIN)))
			.width((kit::NAME_WIDTH + TOOLS_WIDTH).into())
			.height(TOOLS_HEIGHT.into())
			.corner_radius(CONTROL_CORNER + TOOLBAR_INSET)
			.transform(toolbar_transform(0.0, TOOLS_HEIGHT))
			.opacity(0.0)
	})
	.await;
	// Cuts what the toolbar holds to its corners, which the toolbar itself can't do without cutting its shadow.
	let mut inside = toolbar
		.element("inside")
		.container(|c| {
			c.size(Sizing::full())
				.corner_radius(CONTROL_CORNER + TOOLBAR_INSET)
				.corner_exponent(SQUIRCLE)
				.clip(true)
				.flow(flow::row)
		})
		.await;
	kit::bar_name(&mut inside, "Gizmo").await;
	let mut body = inside
		.element("body")
		.container(|c| c.width(TOOLS_WIDTH.into()).height(Sizing::full()).flow(flow::column))
		.await;
	let follow = tool_tab(&mut body).await;
	let mut tools = body
		.element("tools")
		.container(|c| c.width(Sizing::full()).height(TOOLBAR_HEIGHT.into()).flow(flow::row))
		.await;
	for tool in Tool::ALL {
		tools
			.element(tool.label())
			.component(async move |ctx| tool_button(ctx, tool).await)
			.await;
	}
	let mut options = body
		.element("options")
		.container(|c| {
			c.width(Sizing::full())
				.height(OPTIONS_HEIGHT.into())
				.padding(TOOLBAR_INSET, 0.0)
				.flow(flow::centered_row_with_gap(OPTION_GAP as u32))
		})
		.await;
	options
		.element("snap_toggle")
		.component(async |ctx| snap_toggle_button(ctx).await)
		.await;
	options
		.element("snap_step")
		.component(async |ctx| snap_step_field(ctx).await)
		.await;
	options
		.element("space_toggle")
		.component(async |ctx| space_toggle_button(ctx).await)
		.await;
	options
		.element("snap_grid")
		.component(async |ctx| snap_grid_button(ctx).await)
		.await;

	// The engine slides the toolbar in as an entity is selected and out once none is.
	let id = toolbar.id();
	let shown = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(id, |c| c.transform(toolbar_transform(v.current, TOOLS_HEIGHT)).opacity(v.current))
		})
		.await;
	let mut selected = ctx.proactive(|shell: &Shell| shell.layers.editing() && shell.selection().is_some());
	let mut tool = ctx.proactive(Shell::active_tool);
	loop {
		select! {
			// A selection that changes before the toolbar arrives turns it around from where it is.
			selected = selected.next() => {
				let selected = *selected;
				shown
					.update(|shown| drawer::head(shown, selected, drawer::ENTER, drawer::EXIT))
					.await;
			}
			tool = tool.next() => follow.set_target(tool_sides(*tool)).await,
		}
	}
}

/// How far the left and right sides of `tool`'s tab stand from the left of the toolbar's body. The first tool's left side
/// and the last one's right side stand far enough past the body that it cuts off their corners and flares, so the tab
/// ends straight at the toolbar's edge.
fn tool_sides(tool: Tool) -> [f32; 2] {
	let place = Tool::ALL.iter().position(|&other| other == tool).unwrap_or(0);
	let left = place as f32 * TOOL_TAB_WIDTH;
	let right = left + TOOL_TAB_WIDTH;
	[
		if place == 0 { -CONTROL_CORNER } else { left },
		if place + 1 == Tool::ALL.len() { TOOLS_WIDTH + CONTROL_CORNER } else { right },
	]
}

/// Declares the chosen tool's tab in the toolbar's `body`, the pane it opens into, and the line around both, and
/// returns the tab's sides, as [`tool_sides`] gives them, which slide it to the tool picked next.
async fn tool_tab(body: &mut EvaluationContext<Shell>) -> AnimationHandle<Shell, [f32; 2], Smoothing> {
	fn place(tab: Properties<crate::ui::Container>, [left, right]: [f32; 2]) -> Properties<crate::ui::Container> {
		tab.display_width((right - left).into())
			.transform(Transform::identity().translate_x(left))
	}

	let start = tool_sides(Tool::default());
	// One layer behind the buttons, out of their flow.
	let mut layer = body
		.element("tabs")
		.container(|c| c.absolute_position(0.0, 0.0).size(Sizing::full()).hit_testable(false))
		.await;
	let tab = layer
		.element("tab")
		.container(|c| {
			let c = c
				.absolute_position(0.0, 0.0)
				.width(TOOL_TAB_WIDTH.into())
				.height(TOOLBAR_HEIGHT.into())
				// Square at the bottom, where it opens into the pane.
				.corner_radii([CONTROL_CORNER, CONTROL_CORNER, 0.0, 0.0])
				.corner_exponent(SQUIRCLE)
				.hit_testable(false)
				.style([theme::glass_tab()]);
			place(c, start)
		})
		.await
		.id();
	layer
		.element("pane")
		.container(|c| {
			c.absolute_position(0.0, TOOLBAR_HEIGHT)
				.width(Sizing::full())
				.height(OPTIONS_HEIGHT.into())
				.hit_testable(false)
				.style([theme::glass_tab()])
		})
		.await;
	let line = layer
		.element("line")
		.curve(|c| tool_outline(c.style([theme::selection_edge()]), start))
		.await
		.id();
	body.animation(Animation::new(start, drawer::following()), move |frame, v| {
		frame.update_container(tab, |c| place(c, v.current));
		frame.update_curve(line, |c| tool_outline(c, v.current));
	})
	.await
}

/// Routes the line over the toolbar's pane, except where the tab between `left` and `right` opens into it: around the
/// tab, whose outline flares into the line as the selected row's does in [`seam_outline`].
fn tool_outline(curve: Properties<Curve>, [left, right]: [f32; 2]) -> Properties<Curve> {
	// The line's middle runs half a unit inside the tab, which puts the one-unit line on whole units.
	const TOP: f32 = 0.5;
	const BOTTOM: f32 = TOOLBAR_HEIGHT + 0.5;
	let (left, right) = (left + 0.5, right - 0.5);
	let (r, k) = (SEAM_RADIUS, SEAM_HANDLE);
	// The body cuts off what runs past it, on the side of a tab that ends at its edge.
	curve
		.clear_segments()
		.line(((left - r).min(0.0), BOTTOM), (left - r, BOTTOM))
		.cubic((left - r, BOTTOM), (left - k, BOTTOM), (left, BOTTOM - k), (left, BOTTOM - r))
		.line((left, BOTTOM - r), (left, TOP + r))
		.cubic((left, TOP + r), (left, TOP + k), (left + k, TOP), (left + r, TOP))
		.line((left + r, TOP), (right - r, TOP))
		.cubic((right - r, TOP), (right - k, TOP), (right, TOP + k), (right, TOP + r))
		.line((right, TOP + r), (right, BOTTOM - r))
		.cubic((right, BOTTOM - r), (right, BOTTOM - k), (right + k, BOTTOM), (right + r, BOTTOM))
		.line((right + r, BOTTOM), ((right + r).max(TOOLS_WIDTH), BOTTOM))
}

/// The transform that shows `shown` of a toolbar `height` tall, from 0, hidden above the window's top edge, to 1, in
/// place.
fn toolbar_transform(shown: f32, height: f32) -> Transform {
	// It rises past the margin above it and its own height, its shadow included.
	Transform::identity().translate_y((shown - 1.0) * (MARGIN + height + 16.0))
}

/// Floating simulation playback bar (Play/Pause toggle and Step 1 frame) visible while editing the scene.
async fn playback(ctx: &mut EvaluationContext<Shell>) {
	let mut bar = kit::glass(ctx, "playback", |c| {
		c.role(crate::ui::Role::Toolbar)
			.label("Simulation playback")
			.position(Position::anchored(Anchor::End(MARGIN), Anchor::Start(MARGIN)))
			.width(Sizing::fit())
			.height(TOOLBAR_HEIGHT.into())
			.corner_radius(CONTROL_CORNER + TOOLBAR_INSET)
			.padding(TOOLBAR_INSET, 0.0)
			.flow(flow::centered_row_with_gap(4))
			.transform(toolbar_transform(0.0, TOOLBAR_HEIGHT))
			.opacity(0.0)
	})
	.await;
	bar.element("play_pause")
		.component(async |ctx| play_pause_button(ctx).await)
		.await;
	bar.element("step")
		.component(async |ctx| step_button(ctx).await)
		.await;

	let id = bar.id();
	let shown = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(id, |c| c.transform(toolbar_transform(v.current, TOOLBAR_HEIGHT)).opacity(v.current))
		})
		.await;
	let mut editing = ctx.proactive(|shell: &Shell| shell.layers.editing());
	loop {
		let editing = *editing.next().await;
		shown
			.update(|shown| drawer::head(shown, editing, drawer::ENTER, drawer::EXIT))
			.await;
	}
}

/// Play/Pause toggle button inside [`playback`]: highlighted while simulation time is running.
async fn play_pause_button(ctx: &mut EvaluationContext<Shell>) {
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Toggle, kit::Face::Label("Play"), |c| {
		c.width(TOOL_WIDTH.into()).height(TOOL_HEIGHT.into())
	})
	.await;
	let mut paused = ctx.proactive(|shell: &Shell| shell.paused);
	loop {
		let now = select! {
			_ = button.clicked() => None,
			paused = paused.next() => Some(*paused),
		};
		match now {
			None => ctx.with(|shell: &mut Shell| shell.queue(ShellAction::TogglePause)).await,
			Some(is_paused) => {
				button.set_label(if is_paused { "Play" } else { "Pause" }).await;
				button.set_chosen(!is_paused).await;
			}
		}
	}
}

/// Single-step button inside [`playback`] advancing world simulation by one frame while paused.
async fn step_button(ctx: &mut EvaluationContext<Shell>) {
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Raised, kit::Face::Label("Step"), |c| {
		c.width(TOOL_WIDTH.into()).height(TOOL_HEIGHT.into())
	})
	.await;
	loop {
		button.clicked().await;
		ctx.with(|shell: &mut Shell| shell.queue(ShellAction::StepFrame)).await;
	}
}

/// Toggle button inside [`toolbar`] enabling or disabling persistent gizmo snapping. It shows whether a drag snaps right
/// now, so holding Cmd, which inverts the setting, inverts the button too until it's let go.
async fn snap_toggle_button(ctx: &mut EvaluationContext<Shell>) {
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Toggle, kit::Face::Label("Snap"), |c| {
		c.width(OPTION_WIDTH.into()).height(OPTION_HEIGHT.into())
	})
	.await;
	let mut bars = toggle_bars(&mut button.element).await;
	let mut enabled = ctx.proactive(|shell: &Shell| {
		let held = |key| shell.held.contains(key);
		shell.snap.resolve(held(HeldKey::Cmd), held(HeldKey::Shift)) != Snap::Free
	});
	loop {
		let now = select! {
			_ = button.clicked() => None,
			enabled = enabled.next() => Some(*enabled),
		};
		match now {
			None => ctx.with(|shell: &mut Shell| shell.queue(ShellAction::ToggleSnap)).await,
			Some(on) => {
				button.set_chosen(on).await;
				for (bar, lit) in bars.iter_mut().zip([!on, on]) {
					bar.update_container(|c| c.opacity(if lit { 1.0 } else { UNLIT })).await;
				}
			}
		}
	}
}

/// How much of a [`toggle_bars`] bar shows while it isn't the lit one.
const UNLIT: f32 = 0.22;

/// Declares the two bars along the bottom of `button` that mark it as a toggle, and returns them, unlit: the red one,
/// which lights while it's off, then the green one, which lights while it's on.
async fn toggle_bars(button: &mut EvaluationContext<Shell>) -> [EvaluationContext<Shell>; 2] {
	fn bar(color: RGBA) -> impl crate::ui::Setup<crate::ui::Container> {
		move |c: Properties<'_, crate::ui::Container>| {
			c.width(14.into())
				.height(3.into())
				.corner_radius(1.5)
				.corner_exponent(SQUIRCLE)
				.hit_testable(false)
				.opacity(UNLIT)
				.style([solid(color)])
		}
	}

	let mut bars = button
		.element("bars")
		.container(|c| {
			c.position(Position::anchored(Anchor::Center(0.0), Anchor::End(4.0)))
				.width(Sizing::fit())
				.height(3.into())
				.flow(flow::row_with_gap(4))
				.hit_testable(false)
		})
		.await;
	[
		bars.element("off").container(bar(theme::DANGER)).await,
		bars.element("on").container(bar(theme::ACCENT)).await,
	]
}

/// Field inside [`toolbar`] showing the active tool's snap step, which a drag or a typed one changes.
async fn snap_step_field(ctx: &mut EvaluationContext<Shell>) {
	let mut field = kit::Field::declare(ctx, "well", OPTION_WIDTH, true, TextRole::Value, None, |c| {
		// As tall as the keys beside it.
		c.height(OPTION_HEIGHT.into()).label("Snap step")
	})
	.await;
	field.set_scrubbing(true).await;
	// The tool whose step the pointer pressed, and the step then, which a drag measures from.
	let mut pressed = None;
	let mut current = ctx.proactive(|shell: &Shell| (shell.active_tool(), shell.snap));
	loop {
		let event = select! {
			event = field.scrub() => Some(event),
			_ = current.next() => None,
		};
		match event {
			Some(kit::Scrub::Pressed) => {
				pressed = Some(
					ctx.with(|shell: &mut Shell| (shell.active_tool(), shell.snap.step(shell.active_tool())))
						.await,
				);
			}
			Some(kit::Scrub::Dragged(across)) => {
				if let Some((tool, start)) = pressed {
					let step = SnapConfig::dragged_step(tool, start, across);
					ctx.with(move |shell: &mut Shell| shell.queue(ShellAction::SetSnapStep(tool, step)))
						.await;
				}
			}
			Some(kit::Scrub::Released) => pressed = None,
			Some(kit::Scrub::Clicked) => {
				if let Some((tool, _)) = pressed.take()
					&& let Some(typed) = field.type_text(typing).await
					&& let Some(step) = SnapConfig::parse_step(tool, &typed)
				{
					ctx.with(move |shell: &mut Shell| shell.queue(ShellAction::SetSnapStep(tool, step)))
						.await;
				}
			}
			Some(kit::Scrub::Linked) => {}
			None => {
				if let Some(&(tool, snap)) = current.latest() {
					field.show(&snap.step_label(tool), TEXT).await;
				}
			}
		}
	}
}

/// Toggle button inside [`toolbar`] switching Move and Rotate gizmos between World and Local axes.
/// Hidden while Scale is active, since Scale always operates along the selection's local axes.
async fn space_toggle_button(ctx: &mut EvaluationContext<Shell>) {
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Toggle, kit::Face::Label("World"), |c| {
		c.width(OPTION_WIDTH.into()).height(OPTION_HEIGHT.into())
	})
	.await;
	let mut space = ctx.proactive(|shell: &Shell| (shell.local, shell.active_tool() != Tool::Scale));
	loop {
		let now = select! {
			_ = button.clicked() => None,
			space = space.next() => Some(*space),
		};
		match now {
			None => ctx.with(|shell: &mut Shell| shell.queue(ShellAction::ToggleSpace)).await,
			Some((local, shown)) => {
				button.set_label(if local { "Local" } else { "World" }).await;
				button.set_chosen(local).await;
				button
					.element
					.update_container(|c| c.opacity(if shown { 1.0 } else { 0.0 }).hit_testable(shown))
					.await;
			}
		}
	}
}

/// Toggle button inside [`toolbar`] switching Move snapping between absolute world grid (`Grid`) and relative steps
/// (`Rel`). Only the Move tool's pane shows it, since the other tools have no grid.
async fn snap_grid_button(ctx: &mut EvaluationContext<Shell>) {
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Toggle, kit::Face::Label("Rel"), |c| {
		c.width(OPTION_WIDTH.into()).height(OPTION_HEIGHT.into())
	})
	.await;
	let mut grid = ctx.proactive(|shell: &Shell| (shell.snap.grid, shell.active_tool() == Tool::Move));
	loop {
		let now = select! {
			_ = button.clicked() => None,
			grid = grid.next() => Some(*grid),
		};
		match now {
			None => ctx.with(|shell: &mut Shell| shell.queue(ShellAction::ToggleSnapGrid)).await,
			Some((grid, shown)) => {
				let label = match grid {
					SnapGrid::Relative => "Rel",
					SnapGrid::World => "Grid",
				};
				button.set_label(label).await;
				button.set_chosen(grid == SnapGrid::World).await;
				button
					.element
					.update_container(|c| c.opacity(if shown { 1.0 } else { 0.0 }).hit_testable(shown))
					.await;
			}
		}
	}
}

/// One of the toolbar's tool buttons: a tab, open while its tool is chosen, that chooses its tool when clicked.
async fn tool_button(ctx: &mut EvaluationContext<Shell>, tool: Tool) {
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Tab, kit::Face::Label(tool.label()), |c| {
		c.width(TOOL_TAB_WIDTH.into()).height(TOOLBAR_HEIGHT.into())
	})
	.await;
	let mut chosen = ctx.proactive(move |shell: &Shell| shell.active_tool() == tool);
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
		let mut shell = super::Shell::new(size, super::icons::defaults());
		let graph = Graph::open(
			"a.bemx",
			r#"{ nodes: [{ name: "surface", node: "surface", roughness: 0.5 }] }"#,
		)
		.unwrap();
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

	/// Verifies the open editor exposes accessible names on the scene list, search field, and all controls.
	#[test]
	fn the_open_editor_names_its_controls_to_a_screen_reader() {
		use crate::editor::views::layers::Layer;
		use crate::simulation::time::MediaTime;
		use crate::ui::accesskit::{Affine, Node, NodeId, Role};
		use crate::ui::{Engine, Size};

		let size = Size::new(800, 600);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(super::Shell::new(size, super::icons::defaults()));
		engine.mount(async |ctx| super::shell(ctx).await);
		engine.ctx_mut().layers.push(Layer::Scene);
		for _ in 0..20 {
			engine.advance_clock(MediaTime::from_seconds_f32(0.1));
			engine.evaluate(size, &allocator);
		}
		let tree = engine.accessibility_tree(Affine::IDENTITY);
		let nodes: utils::hash::HashMap<NodeId, Node> = tree.nodes.into_iter().collect();
		let has = |role: Role, label: &str| nodes.values().any(|node| node.role() == role && node.label() == Some(label));
		assert!(has(Role::List, "Scene"), "the scene list");
		assert!(
			has(Role::SearchInput, "Search by name, or type:Camera"),
			"the scene's search field"
		);
		// A name comes from a label, or from a text somewhere inside.
		fn named(nodes: &utils::hash::HashMap<NodeId, Node>, node: &Node) -> bool {
			node.label().is_some()
				|| node.value().is_some_and(|value| !value.is_empty())
				|| node.children().iter().any(|child| named(nodes, &nodes[child]))
		}
		let controls = [Role::Button, Role::Switch, Role::TextInput, Role::Slider];
		let unnamed = nodes
			.values()
			.filter(|node| controls.contains(&node.role()) && !named(&nodes, node))
			.count();
		assert!(
			nodes.values().any(|node| controls.contains(&node.role())),
			"the open editor shows controls"
		);
		assert_eq!(unnamed, 0, "every control has a name");
	}

	#[test]
	fn the_editor_asks_for_frames_only_while_its_drawer_moves() {
		use crate::editor::views::layers::Layer;
		use crate::simulation::time::MediaTime;
		use crate::ui::{Engine, Size};

		let size = Size::new(800, 600);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(super::Shell::new(size, super::icons::defaults()));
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
	fn the_entitys_drawer_keeps_its_place_whatever_is_selected_and_shows_only_the_selected_entity() {
		use crate::editor::scene::SceneEntity;
		use crate::editor::views::layers::Layer;
		use crate::simulation::space::Transform;
		use crate::simulation::time::MediaTime;
		use crate::ui::accesskit::{Affine, Role};
		use crate::ui::{Engine, Size};

		let size = Size::new(800, 600);
		let allocator = bumpalo::Bump::new();
		let mut shell = super::Shell::new(size, super::icons::defaults());
		let handle = crate::core::standalone::factory::<u8>().create(0);
		shell.scene.push(SceneEntity {
			handle,
			name: "crate".to_owned(),
			kind: String::new(),
			transform: Transform::identity(),
			camera: None,
			light: None,
			decal: None,
			types: Vec::new(),
			properties: Vec::new(),
		});
		shell.shown.push(handle);
		shell.scene_revision = 1;
		shell.layers.push(Layer::Scene);
		let mut engine = Engine::with_context(shell);
		engine.mount(async |ctx| super::shell(ctx).await);
		// Lays the editor out until it stops moving, and returns where the entity's drawer ends, and whether it
		// offers to delete an entity.
		let settle = |engine: &mut Engine<super::Shell>| {
			for _ in 0..20 {
				engine.advance_clock(MediaTime::from_seconds_f32(0.1));
				engine.evaluate(size, &allocator);
			}
			let tree = engine.accessibility_tree(Affine::IDENTITY);
			let drawer = tree
				.nodes
				.iter()
				.find(|(_, node)| node.role() == Role::Group && node.label() == Some("Properties"))
				.and_then(|(_, node)| node.bounds())
				.map(|bounds| bounds.x1);
			let filled = tree.nodes.iter().any(|(_, node)| node.label() == Some("Delete entity"));
			(drawer, filled)
		};
		let edge = Some(f64::from(super::DRAWERS_WIDTH));
		assert_eq!(
			settle(&mut engine),
			(edge, false),
			"It's there, empty, before anything is selected."
		);

		engine.ctx_mut().select_one(handle);
		assert_eq!(
			settle(&mut engine),
			(edge, true),
			"It shows the selected entity in the same place."
		);

		engine.ctx_mut().clear_selection();
		assert_eq!(
			settle(&mut engine),
			(edge, false),
			"It empties and stays once nothing is selected."
		);

		engine.ctx_mut().select_one(handle);
		settle(&mut engine);
		engine.ctx_mut().layers.pop();
		let (drawer, _) = settle(&mut engine);
		assert!(drawer.is_none_or(|right| right <= 0.0), "It leaves as the editor closes.");
		assert!(
			engine.ctx().drawer_gone,
			"An editor closed over a selection still stops drawing."
		);
	}

	#[test]
	fn a_search_has_a_button_that_clears_it() {
		use crate::editor::views::layers::Layer;
		use crate::simulation::time::MediaTime;
		use crate::ui::{Engine, Size, UiPoint};

		let size = Size::new(800, 600);
		let allocator = bumpalo::Bump::new();
		let mut shell = super::Shell::new(size, super::icons::defaults());
		shell.layers.push(Layer::Scene);
		let mut engine = Engine::with_context(shell);
		engine.mount(async |ctx| super::shell(ctx).await);
		let settle = |engine: &mut Engine<super::Shell>| {
			for _ in 0..25 {
				engine.advance_clock(MediaTime::from_seconds_f32(0.05));
				engine.evaluate(size, &allocator);
			}
		};
		// Where the button is at the end of the field, which covers it only while there's a search to clear.
		let [x, y] = [super::INSET + super::CONTENT_WIDTH - 14.0, 600.0 - super::SEARCH_HEIGHT * 0.5];
		let at = UiPoint::new(x * 2.0 / size.x() - 1.0, 1.0 - y * 2.0 / size.y());
		settle(&mut engine);
		let well = engine.hit(at).expect("the search field is there");
		engine.ctx_mut().search = "camera".to_owned();
		settle(&mut engine);
		assert_ne!(engine.hit(at), Some(well), "the button is over the field");
		engine.pointer_moved(at);
		engine.pointer_pressed(at);
		engine.pointer_released(at);
		settle(&mut engine);
		assert_eq!(engine.ctx().search, "");
		assert_eq!(engine.hit(at), Some(well), "the button left with the search");
	}

	#[test]
	fn the_scene_list_turns_slim_beside_a_selection_and_opens_while_the_pointer_is_on_it() {
		use crate::editor::scene::SceneEntity;
		use crate::editor::views::layers::Layer;
		use crate::simulation::space::Transform;
		use crate::simulation::time::MediaTime;
		use crate::ui::{Engine, Size, UiPoint};

		let size = Size::new(800, 600);
		let allocator = bumpalo::Bump::new();
		let mut shell = super::Shell::new(size, super::icons::defaults());
		let factory = crate::core::standalone::factory::<u8>();
		let [first, second] = [0, 1].map(|index| factory.create(index));
		for (handle, name) in [(first, "crate"), (second, "lamp")] {
			shell.scene.push(SceneEntity {
				handle,
				name: name.to_owned(),
				kind: String::new(),
				transform: Transform::identity(),
				camera: None,
				light: None,
				decal: None,
				types: Vec::new(),
				properties: Vec::new(),
			});
			shell.shown.push(handle);
		}
		shell.scene_revision = 1;
		shell.layers.push(Layer::Scene);
		let mut engine = Engine::with_context(shell);
		engine.mount(async |ctx| super::shell(ctx).await);
		let settle = |engine: &mut Engine<super::Shell>| {
			// The list's delays run on real time, and its motion on the clock.
			for _ in 0..25 {
				std::thread::sleep(std::time::Duration::from_millis(15));
				engine.advance_clock(MediaTime::from_seconds_f32(0.05));
				engine.evaluate(size, &allocator);
			}
		};
		// A place in the window, in layout units, as the engine takes the pointer's.
		let at = |x: f32, y: f32| UiPoint::new(x * 2.0 / size.x() - 1.0, 1.0 - y * 2.0 / size.y());
		let (scene, icon) = (at(700.0, 500.0), at(14.0, 21.0));
		// On the second row's name, which only the whole list shows, over the entity's drawer.
		let name = at(200.0, 49.0);
		let click = |engine: &mut Engine<super::Shell>, place: UiPoint| {
			engine.pointer_moved(place);
			engine.evaluate(size, &allocator);
			engine.pointer_pressed(place);
			engine.evaluate(size, &allocator);
			engine.pointer_released(place);
			engine.evaluate(size, &allocator);
		};

		engine.pointer_moved(scene);
		settle(&mut engine);
		click(&mut engine, at(200.0, 21.0));
		settle(&mut engine);
		assert_eq!(engine.ctx().selected, vec![first]);
		assert!(
			!engine.ctx().slim(),
			"A pick made as the pointer arrives leaves the whole list open."
		);

		engine.pointer_moved(scene);
		settle(&mut engine);
		click(&mut engine, name);
		assert_eq!(
			engine.ctx().selected,
			vec![first],
			"The slim list leaves the drawer its clicks."
		);

		// A button held since before the list crosses it without opening it.
		engine.pointer_moved(scene);
		engine.pointer_pressed(scene);
		engine.evaluate(size, &allocator);
		engine.pointer_moved(icon);
		settle(&mut engine);
		assert!(engine.ctx().slim(), "A drag across the list leaves it slim.");
		engine.pointer_moved(scene);
		engine.pointer_released(scene);
		settle(&mut engine);

		// The list opens and closes with the pointer within a few frames, without waiting on a clock.
		engine.pointer_moved(icon);
		(0..3).for_each(|_| drop(engine.evaluate(size, &allocator)));
		assert!(!engine.ctx().slim(), "It opens as soon as the pointer is on it.");
		settle(&mut engine);
		click(&mut engine, name);
		assert_eq!(engine.ctx().selected, vec![second], "Once it's open, it takes a pick.");
		settle(&mut engine);
		assert!(!engine.ctx().slim(), "It stays open while the pointer is on it.");

		engine.pointer_moved(scene);
		(0..3).for_each(|_| drop(engine.evaluate(size, &allocator)));
		assert!(engine.ctx().slim(), "It turns slim again as soon as the pointer is gone.");

		engine.ctx_mut().search_asked = true;
		settle(&mut engine);
		assert!(!engine.ctx().slim(), "It opens to be searched.");
	}

	#[test]
	fn the_gizmo_toolbars_snapping_sits_under_the_tools_and_follows_the_chosen_one() {
		use crate::editor::interaction::bindings::{Held, Key};
		use crate::editor::scene::SceneEntity;
		use crate::editor::views::layers::Layer;
		use crate::simulation::space::Transform;
		use crate::simulation::time::MediaTime;
		use crate::ui::accesskit::{Affine, Toggled};
		use crate::ui::{Engine, Size, UiPoint};

		let size = Size::new(1200, 600);
		let allocator = bumpalo::Bump::new();
		let mut shell = super::Shell::new(size, super::icons::defaults());
		let handle = crate::core::standalone::factory::<u8>().create(0);
		shell.scene.push(SceneEntity {
			handle,
			name: "crate".to_owned(),
			kind: String::new(),
			transform: Transform::identity(),
			camera: None,
			light: None,
			decal: None,
			types: Vec::new(),
			properties: Vec::new(),
		});
		shell.scene_revision = 1;
		shell.select_one(handle);
		shell.layers.push(Layer::Scene);
		let mut engine = Engine::with_context(shell);
		engine.mount(async |ctx| super::shell(ctx).await);
		let settle = |engine: &mut Engine<super::Shell>| {
			for _ in 0..40 {
				engine.advance_clock(MediaTime::from_seconds_f32(0.05));
				engine.evaluate(size, &allocator);
			}
		};
		// The middle of the button labeled `label`.
		let middle = |engine: &mut Engine<super::Shell>, label: &str| {
			let tree = engine.accessibility_tree(Affine::IDENTITY);
			let bounds = tree
				.nodes
				.iter()
				.find(|(_, node)| [node.label(), node.value()].contains(&Some(label)))
				.and_then(|(_, node)| node.bounds());
			bounds.map(|b| ((b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5))
		};
		let click = |engine: &mut Engine<super::Shell>, (x, y): (f64, f64)| {
			let point = UiPoint::new(x as f32 * 2.0 / size.x() - 1.0, 1.0 - y as f32 * 2.0 / size.y());
			engine.pointer_moved(point);
			engine.evaluate(size, &allocator);
			engine.pointer_pressed(point);
			engine.pointer_released(point);
			settle(engine);
		};

		let snapping = |engine: &mut Engine<super::Shell>| {
			settle(engine);
			let tree = engine.accessibility_tree(Affine::IDENTITY);
			// The button takes its name from the text it holds.
			let named = |node: &crate::ui::accesskit::Node| [node.label(), node.value()].contains(&Some("Snap"));
			let (text, _) = tree.nodes.iter().find(|(_, node)| named(node))?;
			let mut buttons = tree.nodes.iter().filter(|(_, node)| node.children().contains(text));
			buttons.find_map(|(_, node)| node.toggled())
		};

		settle(&mut engine);
		assert_eq!(snapping(&mut engine), Some(Toggled::False));
		engine.ctx_mut().held = Held::of(&[Key::Cmd]);
		assert_eq!(snapping(&mut engine), Some(Toggled::True), "Cmd snaps while it's held");
		engine.ctx_mut().snap.enabled = true;
		assert_eq!(snapping(&mut engine), Some(Toggled::False), "and frees a drag that would snap");
		engine.ctx_mut().held = Held::default();
		assert_eq!(snapping(&mut engine), Some(Toggled::True));

		let [tool, rotate, snap, grid] =
			["Move", "Rotate", "Snap", "Rel"].map(|label| middle(&mut engine, label).expect("the toolbar shows it"));
		assert_eq!(tool.1, rotate.1);
		assert!(snap.1 >= tool.1 + f64::from(super::TOOL_HEIGHT), "the snapping is under the tools");
		click(&mut engine, grid);
		assert_eq!(engine.ctx().pending.len(), 1, "Move's pane switches the grid");

		click(&mut engine, rotate);
		assert_eq!(engine.ctx().tool, super::Tool::Rotate);
		let step = engine.ctx().snap.step_label(super::Tool::Rotate);
		assert!(middle(&mut engine, &step).is_some());
		click(&mut engine, grid);
		assert_eq!(engine.ctx().pending.len(), 1, "Rotate has no grid to switch");
	}

	#[test]
	fn the_scene_list_and_the_entitys_drawer_scroll_under_the_selected_row_and_the_title() {
		use crate::editor::scene::SceneEntity;
		use crate::editor::views::layers::Layer;
		use crate::rendering::Camera;
		use crate::simulation::space::Transform;
		use crate::simulation::time::MediaTime;
		use crate::ui::accesskit::Affine;
		use crate::ui::{Engine, Size, UiPoint, UiVector};

		// Shorter than either panel's content.
		let size = Size::new(800, 200);
		let allocator = bumpalo::Bump::new();
		let mut shell = super::Shell::new(size, super::icons::defaults());
		let factory = crate::core::standalone::factory::<u8>();
		let handles: Vec<_> = (0..40).map(|index| factory.create(index)).collect();
		for (index, &handle) in handles.iter().enumerate() {
			shell.scene.push(SceneEntity {
				handle,
				name: format!("camera {index}"),
				kind: String::new(),
				transform: Transform::identity(),
				camera: Some(Camera::default()),
				light: None,
				decal: None,
				types: Vec::new(),
				properties: Vec::new(),
			});
			shell.shown.push(handle);
		}
		shell.scene_revision = 1;
		shell.layers.push(Layer::Scene);
		let mut engine = Engine::with_context(shell);
		engine.mount(async |ctx| super::shell(ctx).await);
		let settle = |engine: &mut Engine<super::Shell>| {
			for _ in 0..40 {
				engine.advance_clock(MediaTime::from_seconds_f32(0.05));
				engine.evaluate(size, &allocator);
			}
		};
		let at = |x: f32, y: f32| UiPoint::new(x * 2.0 / size.x() - 1.0, 1.0 - y * 2.0 / size.y());
		// How far down the window the element labeled `label` starts.
		let top = |engine: &mut Engine<super::Shell>, label: &str| {
			let tree = engine.accessibility_tree(Affine::IDENTITY);
			tree.nodes
				.iter()
				.find(|(_, node)| [node.label(), node.value()].contains(&Some(label)))
				.and_then(|(_, node)| node.bounds())
				.map(|bounds| bounds.y0)
		};
		let scroll = |engine: &mut Engine<super::Shell>, place: UiPoint, by: f32| {
			engine.pointer_moved(place);
			settle(engine);
			engine.update_scroll_state(UiVector::new(0.0, by));
			settle(engine);
		};

		settle(&mut engine);
		let first = top(&mut engine, "camera 0").expect("The first row shows.");
		let list = at(150.0, 60.0);
		// How wide the row under `place` draws with the pointer on it.
		let lit_width = |engine: &mut Engine<super::Shell>, place: UiPoint| {
			engine.pointer_moved(place);
			settle(engine);
			let row = engine.hit(place).and_then(|id| engine.geometry(id)).expect("A row is there.");
			row.display.width()
		};
		let (beside, below) = (at(150.0, 21.0), at(150.0, 100.0));
		assert!(
			lit_width(&mut engine, beside) < super::CONTENT_WIDTH,
			"The row beside the bar makes way."
		);
		assert_eq!(lit_width(&mut engine, below), super::CONTENT_WIDTH, "The bar isn't beside it.");
		let shown = std::mem::take(&mut engine.ctx_mut().shown);
		engine.ctx_mut().shown.extend_from_slice(&shown[..3]);
		assert_eq!(lit_width(&mut engine, beside), super::CONTENT_WIDTH, "There's no bar.");
		engine.ctx_mut().shown = shown;
		settle(&mut engine);
		// The rows keep moving between two renders while the bar and the lit row follow, so they draw with motion blur.
		engine.pointer_moved(beside);
		settle(&mut engine);
		engine.render();
		for by in [-10.0, -10.0, 10.0, 10.0] {
			engine.update_scroll_state(UiVector::new(0.0, by));
			engine.advance_clock(MediaTime::from_seconds_f32(0.016));
			engine.evaluate(size, &allocator);
			let render = engine.render();
			assert!(
				render.texts().any(|text| render.motion(&text.placement).is_some()),
				"A scrolled frame moves the names."
			);
		}
		scroll(&mut engine, list, -56.0);
		assert_eq!(
			top(&mut engine, "camera 2"),
			Some(first),
			"The wheel moves the list by two rows."
		);

		// A click on the row now at the top picks the one that scrolled there.
		let row = at(150.0, 21.0);
		engine.pointer_pressed(row);
		engine.evaluate(size, &allocator);
		engine.pointer_released(row);
		settle(&mut engine);
		assert_eq!(engine.ctx().selected, vec![handles[2]]);
		// The editor pins what's selected, as `EditorState::find_shown` does.
		let shell = engine.ctx_mut();
		shell.shown.retain(|&handle| handle != handles[2]);
		shell.pinned = Some(handles[2]);
		settle(&mut engine);
		assert_eq!(top(&mut engine, "camera 2"), Some(first), "The selected row is at the top.");
		let next = top(&mut engine, "camera 9");
		scroll(&mut engine, list, -56.0);
		assert_ne!(top(&mut engine, "camera 9"), next, "The others scroll.");
		assert_eq!(
			top(&mut engine, "camera 2"),
			Some(first),
			"The selected row stays at the top."
		);

		// Beside the slim list, the wheel scrolls the properties and leaves the name in place.
		let properties = at(250.0, 120.0);
		engine.pointer_moved(at(700.0, 100.0));
		settle(&mut engine);
		assert!(engine.ctx().slim(), "The list turns slim once the pointer leaves it.");
		engine.pointer_moved(properties);
		settle(&mut engine);
		let delete = top(&mut engine, "Delete entity").expect("The drawer shows the entity.");
		let hit = |engine: &Engine<super::Shell>| {
			engine
				.hit(properties)
				.and_then(|id| engine.geometry(id))
				.map(|g| g.logical.y())
		};
		let before = hit(&engine);
		scroll(&mut engine, properties, -40.0);
		assert_ne!(hit(&engine), before, "The wheel moves the properties.");
		assert_eq!(top(&mut engine, "Delete entity"), Some(delete), "The title stays.");
		assert_eq!(top(&mut engine, "camera 2"), Some(first), "The selected row stays.");
	}

	#[test]
	fn one_panel_goes_from_the_drop_area_through_the_steps_of_an_import_without_a_jump() {
		use crate::editor::views::layers::Layer;
		use crate::editor::views::palette::{Import, Scope, State, Step};
		use crate::simulation::time::MediaTime;
		use crate::ui::{Engine, Size};

		let size = Size::new(1280, 800);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(super::Shell::new(size, super::icons::defaults()));
		engine.mount(async |ctx| super::shell(ctx).await);
		engine.ctx_mut().layers.push(Layer::Scene);
		let files = vec![std::path::PathBuf::from("kit.glb")];
		// Runs a second, and returns the panel's place and size in every frame of it.
		let run = |engine: &mut Engine<super::Shell>| -> Vec<[f32; 4]> {
			let mut frames = Vec::new();
			for _ in 0..100 {
				engine.advance_clock(MediaTime::from_millis(10));
				engine.evaluate(size, &allocator);
				if let Some(panel) = engine.find(["palette", "frame"]) {
					let panel = panel.display;
					frames.push([panel.x(), panel.y(), panel.width(), panel.height()]);
				}
			}
			frames
		};
		let ask = |engine: &mut Engine<super::Shell>, step: Step| {
			let import = Import {
				folders: vec!["/".to_owned(), "props/".to_owned()],
				step,
				..Import::new(None, files.clone())
			};
			let entries = crate::editor::import::choices(&import);
			let layers = &mut engine.ctx_mut().layers;
			layers.close(|layer| matches!(layer, Layer::Palette(_)));
			layers.push(Layer::Palette(State::new(Scope::Import(import), entries, &[])));
		};
		let steady = |frames: &[[f32; 4]]| {
			for pair in frames.windows(2) {
				let most = (0..4).map(|side| (pair[1][side] - pair[0][side]).abs()).fold(0.0, f32::max);
				assert!(most < 60.0, "the panel jumps by {most}: {pair:?}");
			}
		};
		let near = |panel: [f32; 4], place: [f32; 4]| {
			let off = (0..4).map(|side| (panel[side] - place[side]).abs()).fold(0.0, f32::max);
			assert!(off < 0.5, "{panel:?} isn't at {place:?}");
		};

		engine.ctx_mut().dropping = Some(crate::editor::import::dropping(&files, false));
		let area = *run(&mut engine).last().expect("files over the window open the panel");
		let margin = super::MARGIN;
		near(area, [margin, margin, 1280.0 - margin * 2.0, 800.0 - margin * 2.0]);

		// The files are read before the panel has moved far, so it heads to the question with the reading skipped.
		engine.ctx_mut().dropping = None;
		ask(&mut engine, Step::Reading);
		let mut frames = vec![area];
		engine.advance_clock(MediaTime::from_millis(10));
		engine.evaluate(size, &allocator);
		ask(&mut engine, Step::Folder);
		frames.extend(run(&mut engine));
		steady(&frames);
		let [left, top, width, height] = frames[frames.len() - 1];
		let left_of = |width: f32| (1280.0 - width) * 0.5;
		near([left, top, width, 0.0], [left_of(super::palette::WIDTH), super::palette::TOP, super::palette::WIDTH, 0.0]);
		assert!(height > super::palette::FIELD_HEIGHT + super::palette::ROW_HEIGHT * 2.0, "both folders show");
		let page: [crate::ui::ElementKey; 4] = ["palette".into(), "frame".into(), "track".into(), ("page", 1usize).into()];
		let page = engine.find(page).expect("the second page asks for the folder").display;
		near([page.x(), page.y(), page.width(), page.height()], [left, top, width, height]);

		// Other files dragged over it take the same panel back to the area, and it returns once they leave.
		engine.ctx_mut().dropping = Some(crate::editor::import::dropping(&[], false));
		let frames = run(&mut engine);
		steady(&frames);
		near(frames[frames.len() - 1], area);
		engine.ctx_mut().dropping = None;
		let frames = run(&mut engine);
		steady(&frames);
		near(frames[frames.len() - 1], [left, top, width, height]);
	}

	#[test]
	fn a_palette_grows_out_of_the_field_it_picks_for_and_shrinks_back_into_it() {
		use crate::editor::views::layers::Layer;
		use crate::editor::views::palette::{self, Entry, Kind, Scope, State};
		use crate::simulation::time::MediaTime;
		use crate::ui::{Engine, Geometry, Location3, Size};

		let size = Size::new(1280, 800);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(super::Shell::new(size, super::icons::defaults()));
		engine.mount(async |ctx| super::shell(ctx).await);
		engine.ctx_mut().layers.push(Layer::Scene);
		let field = [60.0, 400.0, 140.0, 26.0];
		// Runs a second, and returns the panel's place and size in every frame that shows it.
		let run = |engine: &mut Engine<super::Shell>| -> Vec<[f32; 4]> {
			let mut frames = Vec::new();
			for _ in 0..100 {
				engine.advance_clock(MediaTime::from_millis(10));
				engine.evaluate(size, &allocator);
				if let Some(panel) = engine.find(["palette", "frame"]) {
					let panel = panel.display;
					frames.push([panel.x(), panel.y(), panel.width(), panel.height()]);
				}
			}
			frames
		};
		// The panel's own corners and edges round to a pixel.
		let near = |panel: [f32; 4], place: [f32; 4], most: f32| {
			let off = (0..4).map(|side| (panel[side] - place[side]).abs()).fold(0.0, f32::max);
			assert!(off < most, "{panel:?} isn't at {place:?}");
		};

		let mut state = State::new(Scope::EntityMesh, vec![Entry::new("Rock.glb", Kind::Mesh)], &[]);
		state.from = Some(Geometry::new(Location3::new(field[0], field[1], 0), Size::new(140, 26)));
		engine.ctx_mut().layers.push(Layer::Palette(state));
		let opening = run(&mut engine);
		near(opening[0], field, 0.5);
		let [left, top, width, _] = opening[opening.len() - 1];
		near(
			[left, top, width, 0.0],
			[(1280.0 - palette::WIDTH) * 0.5, palette::TOP, palette::WIDTH, 0.0],
			0.5,
		);

		engine.ctx_mut().layers.pop();
		let closing = run(&mut engine);
		near(closing[closing.len() - 1], field, 2.0);
		assert!(engine.find(["palette", "frame"]).is_none(), "the panel left");
	}

	/// The switch resizes the panel around pages of different heights, which only blurs while no layout replays.
	#[test]
	fn the_palette_blurs_from_the_first_step_between_its_pages_and_never_jumps_in_height() {
		use crate::editor::views::layers::Layer;
		use crate::editor::views::palette::{Entry, Kind, Scope, State};
		use crate::simulation::time::MediaTime;
		use crate::ui::{Engine, Size};

		let size = Size::new(1200, 800);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(super::Shell::new(size, super::icons::defaults()));
		engine.mount(async |ctx| super::shell(ctx).await);
		let step = |engine: &mut Engine<super::Shell>, seconds: f32| {
			engine.advance_clock(MediaTime::from_seconds_f32(seconds));
			engine.evaluate(size, &allocator);
		};
		// The height of the palette's panel, and whether it and a page in it move. What first shows has no way to blur along.
		let panel = |engine: &mut Engine<super::Shell>| {
			let render = engine.render();
			let panel = render
				.elements()
				.find(|element| element.placement.size.x() == super::palette::WIDTH && !element.style.layers().is_empty())
				.expect("the palette shows");
			let mut pages = render.texts().filter(|text| {
				let position = text.placement.position;
				(120.0..160.0).contains(&position.y()) && (300.0..900.0).contains(&position.x())
			});
			let moves = render.motion(&panel.placement).is_some() && pages.any(|text| render.motion(&text.placement).is_some());
			(panel.placement.size.y(), moves)
		};
		let entries = (0..8).map(|index| Entry::new(format!("meshes/{index}.glb"), Kind::MeshPreview));
		engine.ctx_mut().layers.push(Layer::Scene);
		engine
			.ctx_mut()
			.layers
			.push(Layer::Palette(State::new(Scope::All, entries.collect(), &[])));
		(0..40).for_each(|_| step(&mut engine, 0.05));
		let (tall, _) = panel(&mut engine);

		let choices = vec![Entry::new("Inspect", Kind::Inspect), Entry::new("Place", Kind::Place)];
		let scope = Scope::Mesh {
			id: "meshes/0.glb".into(),
			baked: true,
		};
		engine.ctx_mut().layers.push(Layer::Palette(State::new(scope, choices, &[])));
		let switch = |engine: &mut Engine<super::Shell>, mut height: f32| {
			step(engine, 0.008);
			assert_eq!(panel(engine).0, height, "the panel starts from the height it had");
			let shrinks = height == tall;
			for frame in 0..10 {
				step(engine, 0.008);
				let (next, moves) = panel(engine);
				assert!(moves, "frame {frame} draws still");
				assert!(
					(next < height) == shrinks && (next - height).abs() < 40.0,
					"{height} to {next}"
				);
				height = next;
			}
			(0..40).for_each(|_| step(engine, 0.05));
			panel(engine).0
		};
		let short = switch(&mut engine, tall);
		assert!(short < tall);
		engine.ctx_mut().layers.pop();
		assert_eq!(switch(&mut engine, short), tall, "the panel fits the page it goes back to");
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
		let mut engine = Engine::with_context(super::Shell::new(size, super::icons::defaults()));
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
		use std::sync::Arc;

		use super::panels::Registration;
		use crate::editor::scene::SceneEntity;
		use crate::simulation::space::Transform;

		let registration = |component: &'static str| Registration {
			component,
			title: component,
			mount: Arc::new(|_, _| Box::pin(async {})),
		};
		let mut shell = super::Shell::new(crate::ui::Size::new(800, 600), super::icons::defaults());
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
			decal: None,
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

	#[test]
	fn shell_selection_supports_toggle_range_and_centroid_pivot() {
		use crate::core::handle::Handle;
		use crate::editor::scene::SceneEntity;
		use crate::math::Point;
		use crate::simulation::space::Transform;

		let mut shell = super::Shell::new(crate::ui::Size::new(800, 600), super::icons::defaults());
		let handles = [Handle::new(), Handle::new(), Handle::new()];
		for (index, &handle) in handles.iter().enumerate() {
			shell.scene.push(SceneEntity {
				handle,
				name: format!("Prop {index}"),
				kind: "Mesh".to_owned(),
				transform: Transform::from_position(Point::new(index as f32 * 2.0, 0.0, 0.0)),
				camera: None,
				light: None,
				decal: None,
				types: Vec::new(),
				properties: Vec::new(),
			});
		}
		shell.shown = handles.to_vec();

		// Select first, then Shift-range to third selects all three.
		shell.select_one(handles[0]);
		shell.select_range(handles[2]);
		assert_eq!(shell.selected, vec![handles[0], handles[1], handles[2]]);
		assert_eq!(shell.selection_count(), 3);
		assert_eq!(
			shell.unlocked_selection_pivot().map(|t| t.get_position()),
			Some(Point::new(2.0, 0.0, 0.0)),
			"centroid of (0,0,0), (2,0,0), (4,0,0) is (2,0,0)"
		);

		// Cmd+click toggle removes middle entity; pivot stays centered on the remaining pair.
		shell.toggle_selection(handles[1]);
		assert_eq!(shell.selected, vec![handles[0], handles[2]]);
		assert_eq!(
			shell.unlocked_selection_pivot().map(|t| t.get_position()),
			Some(Point::new(2.0, 0.0, 0.0))
		);

		// Delete selection removes every selected entity and queues one batch DeleteEntities action.
		shell.delete_selection();
		assert!(shell.selected.is_empty());
		assert_eq!(shell.scene.len(), 1);
		assert_eq!(shell.scene[0].handle, handles[1]);
		assert!(matches!(
			shell.pending.as_slice(),
			[super::ShellAction::DeleteEntities(deleted)] if deleted == &[handles[0], handles[2]]
		));
	}
}
