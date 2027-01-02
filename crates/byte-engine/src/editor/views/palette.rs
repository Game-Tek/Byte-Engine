//! The command palette: a floating search over what the editor can do, as VS Code's is.
//!
//! Each shortcut opens it on a [`Scope`]: K or P on everything, Cmd+A on what can be placed in the scene, Cmd+E on the
//! resources to explore, Cmd+. on the game's runtime settings, and any of them on the node kinds while a material graph
//! is open. The Browse gym command opens it on the levels, and picking one opens it as a gym to pick an asset from;
//! see [`crate::editor::gym`]. Cmd+G opens it on the waypoints to go to, the gym's while one is open. A variant's texture parameter opens it on the textures, and picking one gives the
//! parameter that texture.
//! A placeable [`Entry`] is dragged into the scene or pinned to the pointer until a click places it; a
//! material graph opens on the canvas, a texture in a preview panel, and a node kind is added to the open graph. A setting opens a [`Setting`] over the palette, which shows its value in
//! the search field, where a typed value replaces it.
//!
//! This module holds what the palette shows and where it is on screen. The palette is a layer of the editor's
//! [`Layers`](crate::editor::views::layers::Layers), which the shell draws it from; the editor turns presses, keys, and
//! typing into changes of it, and acting on the chosen entry is the editor's job.

use std::borrow::Cow;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use resource_management::asset::handler::implementations::models::gltf::MESH_FILE_ASSET_TYPE;
use resource_management::asset::import::{is_model, is_texture};
use resource_management::asset::rename::{new_id, split_name};
use serde::{Deserialize, Serialize};

use crate::configuration::{Accepts, Parameter};
use crate::core::handle::Handle;
use crate::editor::import;
use crate::editor::interaction::carry::Light;
use crate::editor::interaction::gizmo::SnapGrid;
use crate::editor::views::icons;
use crate::inspector::fuzzy_find;
use crate::ui::{Geometry, TextEdit};

/// The palette's width, in pixels.
pub(crate) const WIDTH: f32 = 520.0;
/// The gap between the window's top edge and the palette.
pub(crate) const TOP: f32 = 120.0;
/// The gap between the panel's edge and its content.
pub(crate) const INSET: f32 = 8.0;
/// The search field's height.
pub(crate) const FIELD_HEIGHT: f32 = 32.0;
/// The gap between the field and the first row.
pub(crate) const GAP: f32 = 6.0;
/// One result's height.
pub(crate) const ROW_HEIGHT: f32 = 30.0;
/// The most results the palette shows at once.
pub(crate) const MAX_ROWS: usize = 8;

/// The `Scope` enum is which of the palette's versions is open, picked by the shortcut that opened it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum Scope {
	/// Everything the palette finds, opened with K or P.
	#[default]
	All,
	/// What can be placed in the scene, opened with Cmd+A.
	Place,
	/// The resources to open and look at, material graphs, variants, meshes, and textures, opened with Cmd+E.
	Explore,
	/// The game's runtime settings, opened with Cmd+.
	Configure,
	/// The node kinds to add to the open material graph.
	Nodes,
	/// The root materials a new variant can specialize, opened by the New variant command.
	Materials,
	/// The root materials a variant can specialize instead, opened by clicking its parent. It's the open variant, or the one
	/// that the open mesh's settings hold at this path.
	Parent(Vec<String>),
	/// The folders what's being created can go in, opened by the New level, New material, and New variant commands.
	Folders(Create),
	/// The name of what's being created in the folder picked for it, which the search field holds.
	Name { what: Create, folder: String },
	/// The assets to give another name, opened by the Rename an asset command.
	Rename,
	/// The new name of the asset this names, which the search field holds.
	NewName(String),
	/// The steps of adding dropped or picked files, which the palette slides through.
	Import(Import),
	/// The textures a `Texture2D` parameter can show, opened by clicking its value. It's the one of the open variant that
	/// this names, or the one that the open mesh's settings hold at this path.
	Textures(Vec<String>),
	/// The `Decal`-domain materials the selected decal entity (or entities) can project, opened from the entity drawer.
	DecalMaterial,
	/// The meshes the selected entities can draw instead, opened by clicking the mesh in the entity drawer.
	EntityMesh,
	/// The levels to open, opened by the Open level command.
	Levels,
	/// The levels to browse as a gym, opened by the Browse gym command.
	Gyms,
	/// The waypoints of the scene, or of the gym being browsed, to go to, opened with Cmd+G.
	Waypoints,
	/// The scene's entities, by name, to look at, opened with Cmd+F.
	Entities,
	/// What to do with the mesh `id`, opened over the palette it was picked in.
	Mesh { id: String, baked: bool },
}

/// The `Create` enum is what the palette creates, once it knows the folder and the name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Create {
	/// An empty level.
	Level,
	/// A root material with an empty graph of its own.
	Material,
	/// A variant of the root material this names, which starts with the material's values.
	Variant(String),
}

/// The `Import` struct is how far adding dropped files has come, which the palette shows from the drop until they're
/// baked, or until the window that shows the file takes its place.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Import {
	/// The variant's window the files were dropped on, whose palette shows it, or `None` for the main one.
	pub(crate) window: Option<Handle>,
	/// The material of that window's mesh whose card they were dropped on, which takes the textures. Without one, each of
	/// the mesh's materials takes those named after it.
	pub(crate) material: Option<String>,
	/// What the user dropped or picked.
	pub(crate) dropped: Vec<PathBuf>,
	/// Every file in it, once it's read.
	pub(crate) files: Vec<PathBuf>,
	/// The assets it makes, with the user's choices.
	pub(crate) assets: Vec<import::PreviewAsset>,
	/// The one model that was dropped, with the files that belong to it and on its own, when it has any. The user picks
	/// which of the two [`Self::assets`] holds.
	pub(crate) related: Option<[import::PreviewAsset; 2]>,
	/// What can't be added, with the reason.
	pub(crate) failed: Vec<(PathBuf, String)>,
	/// The folders they can go in, which are listed while the files are read, so the step that asks waits for nothing.
	pub(crate) folders: Vec<String>,
	/// The folder they go in.
	pub(crate) folder: String,
	pub(crate) then: import::Then,
	/// The asset its source is read again for.
	pub(crate) reimport: Option<String>,
	/// What's been added so far, kept while the user is asked about the rest.
	pub(crate) added: Vec<import::Added>,
	pub(crate) step: Step,
}

/// The `Step` enum is one step of an [`Import`]. Assets and slots are named by their indices.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Step {
	/// The files are read and checked.
	Reading,
	/// The user picks whether the files that belong to the dropped model come with it.
	Related,
	/// The user adds them as they are, or picks what to look at first.
	Overview,
	/// The choices one asset offers.
	Asset(usize),
	/// The name an asset gets, which the search field holds.
	Name(usize),
	/// The images one texture can draw with. `asked` when only the user can tell, so the next question follows.
	Slot { asset: usize, slot: usize, asked: bool },
	/// The detail levels of an asset.
	Levels(usize),
	/// The files no asset uses.
	Unused,
	/// What can't be added.
	Failed,
	/// The user picks the folder they go in.
	Folder,
	/// They're copied.
	Adding,
	/// The user picks what to do about the assets `waiting`, whose files `taken` are there with other contents.
	Taken { waiting: Vec<usize>, taken: Vec<String> },
	/// The added assets bake.
	Baking(Vec<String>),
	/// The user picks which of the added assets goes in the scene.
	Place(Vec<Entry>),
	/// The user picks whether the variant they were dropped on takes the added textures, and which.
	Update(Vec<import::Fit>),
	/// The added asset `id` bakes, and the palette grows, from `since` on, to the size of the window that shows it.
	Opening { id: String, since: Instant },
}

impl Create {
	/// What choosing the entry that creates it does.
	pub(crate) fn kind(&self) -> Kind {
		Kind::Create(match self {
			Self::Level => icons::NEW_LEVEL,
			Self::Material => icons::NEW_MATERIAL,
			Self::Variant(_) => icons::NEW_VARIANT,
		})
	}

	/// The entry that creates it in `folder` under the typed `name`, which gets a number when one of `taken` has it.
	fn entry(&self, folder: &str, name: &str, taken: &[Entry]) -> Entry {
		let id = self.id(folder, name, taken.iter().map(|entry| entry.label.as_str()));
		let numbered = !name.trim().is_empty() && id != self.id(folder, name, std::iter::empty());
		Entry {
			detail: if numbered { "That name is taken" } else { "" }.to_owned(),
			..Entry::new(id, self.kind())
		}
	}
}

/// The [pages](Scope::page) that only say what's going on. The first also says what a drop does, while files are dragged
/// over the window.
pub(crate) const LOADING_PAGES: [u8; 2] = [1, 3];
/// How long the palette takes to slide from one step of an import to the next, in seconds.
pub(crate) const SLIDE: f32 = 0.32;
/// How long it takes to grow to the size of the window that takes its place, or to shrink from the drop area.
pub(crate) const GROW: Duration = Duration::from_millis(450);

impl Scope {
	/// Which of the palette's pages shows the scope. The palette slides to another page and changes in place on one.
	pub(crate) fn page(&self) -> u8 {
		match self {
			Self::Import(import) => match import.step {
				Step::Reading => 1,
				Step::Related => 16,
				Step::Overview => 7,
				Step::Asset(_) => 8,
				Step::Slot { .. } => 9,
				Step::Levels(_) => 10,
				Step::Unused => 11,
				Step::Place(_) => 12,
				Step::Failed => 13,
				Step::Name(_) => 14,
				Step::Update(_) => 15,
				Step::Folder => 2,
				// These are one wait to the user.
				Step::Adding | Step::Baking(_) | Step::Opening { .. } => 3,
				Step::Taken { .. } => 4,
			},
			Self::Name { .. } | Self::NewName(_) => 5,
			Self::Mesh { .. } => 6,
			_ => 0,
		}
	}

	/// Whether going from page `from` to page `to` is a step back, so the palette slides the other way.
	pub(crate) fn goes_back(from: u8, to: u8) -> bool {
		match from {
			// What to do with a mesh goes back to the search.
			6 => true,
			7 => to == 16,
			2 | 8 | 11 | 13 => to == 7,
			9 | 10 | 14 => matches!(to, 7 | 8),
			_ => false,
		}
	}

	/// What the search field says while it's empty.
	pub(crate) fn prompt(&self) -> Cow<'static, str> {
		Cow::Borrowed(match self {
			Self::Mesh { id, .. } => return Cow::Owned(format!("Inspect {0}, or place it in the scene", entity_name(id))),
			Self::Import(import) => return Cow::Owned(import.prompt()),
			Self::NewName(id) => return Cow::Owned(format!("Type a new name for {}", split_name(id).1)),
			Self::Rename => "Find the asset to rename",
			Self::All => "Find something to place, a resource to open, or a setting",
			Self::Place => "Find a mesh, prefab, decal, or light to place",
			Self::Explore => "Find a material, variant, or texture to open",
			Self::Configure => "Find a setting to show or change",
			Self::Nodes => "Find a node to add",
			Self::Materials => "Find the material the new variant specializes",
			Self::Parent(_) => "Find the material the variant specializes",
			Self::Folders(Create::Level) => "Find the folder the new level goes in, or type a new one",
			Self::Folders(Create::Material) => "Find the folder the new material goes in, or type a new one",
			Self::Folders(Create::Variant(_)) => "Find the folder the new variant goes in, or type a new one",
			Self::Name { what: Create::Level, .. } => "Name the new level",
			Self::Name { what: Create::Material, .. } => "Name the new material",
			Self::Name { what: Create::Variant(_), .. } => "Name the new variant",
			Self::Textures(_) => "Find the texture the parameter shows",
			Self::DecalMaterial => "Find a decal material",
			Self::EntityMesh => "Find the mesh to draw",
			Self::Levels => "Find the level to open",
			Self::Gyms => "Find the level to pick an asset from",
			Self::Waypoints => "Find the waypoint to go to",
			Self::Entities => "Find an entity to look at",
		})
	}

	/// What the search field holds as the scope opens: the name there is, where it asks for another one.
	fn typed(&self) -> String {
		match self {
			Self::NewName(id) => split_name(id).1.to_owned(),
			Self::Import(import) => import.typed(),
			_ => String::new(),
		}
	}

	/// The one result of a scope that asks for a name, which the typed `name` makes. `taken` are the sources whose names
	/// it can't have.
	fn named(&self, name: &str, taken: &[Entry]) -> Option<Entry> {
		match self {
			Self::Name { what, folder } => Some(what.entry(folder, name, taken)),
			Self::NewName(id) => Some(crate::editor::create::renamed(id, name, taken)),
			Self::Import(import) => import.named(name),
			_ => None,
		}
	}

	/// Whether the scope finds folders, which a search can also name a new one of.
	fn finds_folders(&self) -> bool {
		match self {
			Self::Folders(_) => true,
			Self::Import(import) => import.step == Step::Folder,
			_ => false,
		}
	}
}

/// The `Entry` struct is one thing the palette finds: what its row says, which the search matches, and what it is.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Entry {
	/// A resource's or source's ID, a node kind's name, a light's name, or a setting's name.
	pub(crate) label: String,
	pub(crate) kind: Kind,
	/// What the row says after the name, such as a setting's value; empty for most entries.
	pub(crate) detail: String,
	/// Whether what the entry names is ready to use. An asset that isn't bakes the first time it's opened or placed, so
	/// its row says so and shows no thumbnail, which would bake it.
	pub(crate) baked: bool,
}

/// Scene helper visibility toggles exposed in the command palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HelperToggle {
	All,
	Cameras,
	Lights,
	Decals,
	Particles,
	Fields,
	Waypoints,
	Extents,
}

impl HelperToggle {
	pub(crate) const ALL: [Self; 8] = [
		Self::All,
		Self::Cameras,
		Self::Lights,
		Self::Decals,
		Self::Particles,
		Self::Fields,
		Self::Waypoints,
		Self::Extents,
	];

	pub(crate) fn label(self) -> &'static str {
		match self {
			Self::All => "Helpers: Show scene helpers",
			Self::Cameras => "Helpers: Cameras",
			Self::Lights => "Helpers: Lights",
			Self::Decals => "Helpers: Decals",
			Self::Particles => "Helpers: Particle emitters",
			Self::Fields => "Helpers: Vector fields",
			Self::Waypoints => "Helpers: Waypoints",
			Self::Extents => "Helpers: Show full extents",
		}
	}

	pub(crate) fn is_on(self, visible: bool, settings: crate::inspector::HelperSettings) -> bool {
		match self {
			Self::All => visible,
			Self::Cameras => settings.show_cameras(),
			Self::Lights => {
				settings.show_point_lights() || settings.show_cone_lights() || settings.show_directional_lights()
			}
			Self::Decals => settings.show_decals(),
			Self::Particles => settings.show_particles(),
			Self::Fields => settings.show_fields(),
			Self::Waypoints => settings.show_waypoints(),
			Self::Extents => settings.extents,
		}
	}
}

/// The `Reach` enum ranks the palette's entries by how specific what they act on is, so what the user is working on comes
/// first. Its levels go from the most specific to the least. To rank commands on something else, such as the window they
/// open over, add its level here and return it from [`Kind::reach`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Reach {
	/// The selected entity. These entries are listed only while there is one.
	Selection,
	/// Anything else, which the search alone ranks.
	Everything,
}

/// The `Kind` enum is what choosing an entry does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
	/// Places the mesh resource the label names.
	Mesh,
	/// Places the prefab the label names.
	Prefab,
	/// Places a decal using the material resource the label names.
	Decal,
	/// Places a light of this kind.
	Light(&'static Light),
	/// Opens the material graph source the label names on the canvas.
	Graph,
	/// Previews the texture source image the label names.
	Texture,
	/// Previews the stored mesh the label names, which the explorer opens instead of placing it.
	MeshPreview,
	/// Previews the mesh a [`Scope::Mesh`] asks about.
	Inspect,
	/// Places the mesh a [`Scope::Mesh`] asks about.
	Place,
	/// Opens the material variant the label names, to change its parameters.
	Variant,
	/// Adds a node of the kind the label names to the open graph.
	Node,
	/// Shows the runtime setting the label names, which takes these values, to change it.
	Setting(Accepts),
	/// Opens the editor's main screen.
	MainScreen,
	/// Asks for a file in the system's file dialog, to add it as if it was dropped.
	ImportAsset,
	Reimport,
	/// Lists the assets to give another name.
	Rename,
	/// Gives the asset a [`Scope::NewName`] asks about the ID the label names.
	NewName,
	/// Lists the folders a new level can go in.
	NewLevel,
	/// Lists the levels to open.
	OpenLevel,
	/// Opens the level the label names in place of the scene's.
	Level,
	/// Lists the folders a new material can go in.
	NewMaterial,
	/// Lists the root materials a new variant can specialize.
	NewVariant,
	/// Lists the folders a new variant of the root material the label names can go in.
	Material,
	/// Puts what's being created, or the dropped files, into the folder the label names, creating the folder when it
	/// doesn't exist.
	Folder,
	/// Creates the asset the label names, whose icon is drawn for this purpose.
	Create(&'static str),
	/// Answers what an import asks.
	Import(import::Answer),
	/// Lists the levels to browse as a gym.
	BrowseGym,
	/// Opens the level the label names as a gym, to pick an asset from.
	Gym,
	/// Moves the camera to the waypoint at this index of the waypoints the palette listed.
	Waypoint(usize),
	/// Places a waypoint where the camera stands, looking where it looks. Only the user sees a `personal` one; see
	/// [personal entities](/docs/reference/editor/personal-entities).
	SaveWaypoint { personal: bool },
	/// Places a camera where the camera stands, looking where it looks.
	SaveCamera,
	/// Selects this entity of the scene and turns the camera's view onto it. Its row shows this icon, the one that marks
	/// the entity in the scene list.
	Entity(Handle, &'static str),
	/// Moves the camera until the selected entity fills its view. Listed only while one is selected.
	Focus,
	/// Lists the scene's entities to pick the one to focus. It acts on no entity yet, so [`Self::Focus`] ranks above it.
	FindEntity,
	/// Toggles scene helper visibility in the editor viewport.
	Helper(HelperToggle),
	/// Pauses or resumes world simulation time.
	TogglePause,
	/// Advances world simulation time by one frame while paused.
	StepFrame,
	/// Toggles persistent gizmo snapping on or off.
	ToggleSnap,
	/// Toggles Move gizmo snapping between absolute world grid and relative drag increments.
	ToggleSnapGrid,
}

impl Kind {
	/// The purpose the entry's icon is drawn for, by what choosing the entry does; see [`crate::editor::views::icons`].
	pub(crate) fn icon(self) -> &'static str {
		use crate::editor::views::icons::*;
		match self {
			Self::Mesh | Self::Place => PLACE_MESH,
			Self::Prefab => PLACE_PREFAB,
			Self::Decal => PLACE_DECAL,
			Self::Light(light) => light.icon,
			Self::Graph => OPEN_GRAPH,
			Self::Texture => PREVIEW_TEXTURE,
			Self::MeshPreview | Self::Inspect => PREVIEW_MESH,
			Self::Variant => OPEN_VARIANT,
			Self::Node => ADD_NODE,
			Self::Setting(_) => OPEN_SETTING,
			Self::MainScreen => MAIN_SCREEN,
			Self::ImportAsset | Self::Reimport => IMPORT_ASSET,
			Self::Rename | Self::NewName => RENAME_ASSET,
			Self::NewLevel => NEW_LEVEL,
			Self::OpenLevel => OPEN_LEVELS,
			Self::Level => OPEN_LEVEL,
			Self::NewMaterial => NEW_MATERIAL,
			Self::NewVariant => NEW_VARIANT,
			Self::Material => PICK_ROOT_MATERIAL,
			Self::Folder => PICK_FOLDER,
			Self::Create(icon) => icon,
			Self::Import(answer) => answer.icon(),
			Self::BrowseGym => BROWSE_GYMS,
			Self::Gym => OPEN_GYM,
			Self::Waypoint(_) => GO_TO_WAYPOINT,
			Self::SaveWaypoint { .. } | Self::SaveCamera => SAVE_WAYPOINT,
			Self::Entity(_, icon) => icon,
			Self::FindEntity => FIND_ENTITY,
			Self::Focus => FOCUS_ENTITY,
			Self::Helper(_) | Self::TogglePause | Self::StepFrame | Self::ToggleSnap | Self::ToggleSnapGrid => {
				OPEN_SETTING
			}
		}
	}

	/// What choosing the entry does, by the name the palette's history keeps: its icon's purpose, except that all entities
	/// share one, so an entity that becomes a light is still the one that was used, and so do a mesh that's placed and one
	/// that's inspected, so every palette that lists the mesh knows it was used.
	fn action(self) -> &'static str {
		match self {
			Self::Entity(..) => icons::FIND_ENTITY,
			Self::MeshPreview => icons::PLACE_MESH,
			_ => self.icon(),
		}
	}

	/// What choosing the entry acts on, which ranks it; see [`Reach`].
	fn reach(self) -> Reach {
		match self {
			Self::Focus => Reach::Selection,
			_ => Reach::Everything,
		}
	}

	/// Whether choosing the entry places something in the scene.
	pub(crate) fn places(self) -> bool {
		matches!(self, Self::Mesh | Self::Prefab | Self::Decal | Self::Light(_))
	}

	/// Whether choosing the entry acts in the scene, which then has to show, so the main screen closes.
	pub(crate) fn shows_scene(self) -> bool {
		self.places()
			|| matches!(
				self,
				Self::Gym
					| Self::Level
					| Self::Waypoint(_)
					| Self::SaveWaypoint { .. }
					| Self::SaveCamera
					| Self::Entity(..)
					| Self::Focus
					| Self::TogglePause
					| Self::StepFrame
					| Self::ToggleSnap
					| Self::ToggleSnapGrid
			)
	}
}

impl Entry {
	pub(crate) fn new(label: impl Into<String>, kind: Kind) -> Self {
		Self {
			label: label.into(),
			kind,
			detail: String::new(),
			baked: true,
		}
	}

	/// The entries that focus an entity of the scene: the selected one, when one is `selected`, and one to find first.
	pub(crate) fn focus(selected: bool) -> impl Iterator<Item = Self> {
		let selection = selected.then(|| Self::new("Focus selection", Kind::Focus));
		selection.into_iter().chain([Self::new("Focus an entity", Kind::FindEntity)])
	}

	/// The entry of an `asset` the inspector listed, which does what `kind` says.
	pub(crate) fn asset(asset: &resource_management::asset::Asset, kind: Kind) -> Self {
		Self {
			baked: asset.baked,
			..Self::new(asset.id.as_str(), kind)
		}
	}

	/// The level the entry ranks at in the results of `search`, and whether it comes after the others there, as a
	/// [source](Self::is_source) does. An entry keeps its place ahead only while each word of the search starts one of its
	/// label's, as every search does while it's empty. Otherwise letters scattered over the label, such as `fen` in
	/// `Focus selection`, would put it above what the search names, such as `fence.glb`.
	fn rank(&self, search: &str) -> (Reach, bool) {
		let starts = |typed: &str| {
			let mut words = self.label.split(|character: char| !character.is_alphanumeric());
			words.any(|word| word.get(..typed.len()).is_some_and(|start| start.eq_ignore_ascii_case(typed)))
		};
		if search.split_whitespace().all(starts) {
			(self.kind.reach(), self.is_source())
		} else {
			(Reach::Everything, true)
		}
	}

	/// Whether the entry names a file to bake, such as an FBX, rather than what the project draws with: a baked resource,
	/// or an asset the engine defines.
	fn is_source(&self) -> bool {
		!self.baked && (is_model(self.label.as_ref()) || is_texture(self.label.as_ref()))
	}

	/// Whether the entry names a baked image, material variant, root material, or mesh, whose row shows its
	/// [thumbnail](/docs/reference/assets#thumbnails) once one is read.
	pub(crate) fn has_thumbnail(&self) -> bool {
		self.baked
			&& matches!(
				self.kind,
				Kind::Mesh | Kind::MeshPreview | Kind::Decal | Kind::Texture | Kind::Variant | Kind::Material
			)
	}

	/// The entry of a runtime setting, which shows its value.
	pub(crate) fn setting(parameter: Parameter) -> Self {
		Self {
			detail: parameter.value.to_string(),
			label: parameter.name,
			kind: Kind::Setting(parameter.accepts),
			baked: true,
		}
	}

	/// The entry for a scene helper visibility toggle, showing `"On"` or `"Off"`.
	pub(crate) fn helper(toggle: HelperToggle, on: bool) -> Self {
		Self {
			detail: if on { "On" } else { "Off" }.to_owned(),
			label: toggle.label().to_owned(),
			kind: Kind::Helper(toggle),
			baked: true,
		}
	}

	/// The entry for toggling world simulation pause, showing `"Paused"` or `"Running"`.
	pub(crate) fn toggle_pause(paused: bool) -> Self {
		Self {
			detail: if paused { "Paused" } else { "Running" }.to_owned(),
			label: if paused {
				"Play simulation"
			} else {
				"Pause simulation"
			}
			.to_owned(),
			kind: Kind::TogglePause,
			baked: true,
		}
	}

	/// The entry for toggling persistent gizmo snapping.
	pub(crate) fn toggle_snap(on: bool) -> Self {
		Self {
			detail: if on { "On" } else { "Off" }.to_owned(),
			label: "Gizmo snap".to_owned(),
			kind: Kind::ToggleSnap,
			baked: true,
		}
	}

	/// The entry for toggling Move gizmo snapping between absolute world grid and relative steps.
	pub(crate) fn toggle_snap_grid(grid: SnapGrid) -> Self {
		Self {
			detail: match grid {
				SnapGrid::Relative => "Relative",
				SnapGrid::World => "Grid",
			}
			.to_owned(),
			label: "Gizmo snap: world grid".to_owned(),
			kind: Kind::ToggleSnapGrid,
			baked: true,
		}
	}

	/// The name the row leads with: a resource's file name without its extension, or the whole label otherwise. An entity
	/// without a name has an empty label, which no search finds, and its row says that it's unnamed.
	pub(crate) fn name(&self) -> &str {
		match self.kind {
			Kind::Entity(..) | Kind::Waypoint(_) if self.label.is_empty() => crate::editor::scene::UNNAMED,
			Kind::Mesh
			| Kind::MeshPreview
			| Kind::Prefab
			| Kind::Decal
			| Kind::Graph
			| Kind::Texture
			| Kind::Variant
			| Kind::Material
			| Kind::Create(_)
			| Kind::NewName
			| Kind::Level
			| Kind::Gym => entity_name(&self.label),
			Kind::Light(_)
			| Kind::Inspect
			| Kind::Place
			| Kind::Node
			| Kind::Setting(_)
			| Kind::MainScreen
			| Kind::Reimport
			| Kind::Rename
			| Kind::ImportAsset
			| Kind::NewLevel
			| Kind::OpenLevel
			| Kind::NewMaterial
			| Kind::NewVariant
			| Kind::Folder
			| Kind::Import(_)
			| Kind::BrowseGym
			| Kind::Waypoint(_)
			| Kind::SaveWaypoint { .. }
			| Kind::SaveCamera
			| Kind::Entity(..)
			| Kind::Focus
			| Kind::FindEntity
			| Kind::Helper(_)
			| Kind::TogglePause
			| Kind::StepFrame
			| Kind::ToggleSnap
			| Kind::ToggleSnapGrid => &self.label,
		}
	}
}

/// The `Recent` struct is an entry the palette was used for, by what still names it in the next run, which
/// [`PersistentState`](crate::editor::persistence::PersistentState) keeps it for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Recent {
	label: String,
	/// What choosing the entry does, see [`Kind::action`].
	action: String,
	/// The entity the entry stands for, which tells it from others of its name until the application closes.
	#[serde(skip)]
	entity: Option<Handle>,
}

impl Recent {
	pub(crate) fn new(entry: &Entry) -> Self {
		Self {
			label: entry.label.clone(),
			action: entry.kind.action().to_owned(),
			entity: match entry.kind {
				Kind::Entity(entity, _) => Some(entity),
				_ => None,
			},
		}
	}

	/// Follows an asset that was renamed; see [`new_id`].
	pub(crate) fn rename(&mut self, moved: &[(String, String)]) {
		if let Some(label) = new_id("", &self.label, moved) {
			self.label = label;
		}
	}

	/// Whether `entry` is the one that was used.
	pub(crate) fn names(&self, entry: &Entry) -> bool {
		self.label == entry.label
			&& self.action == entry.kind.action()
			&& match (self.entity, entry.kind) {
				(Some(used), Kind::Entity(entity, _)) => used == entity,
				_ => true,
			}
	}
}

/// The `State` struct is what the palette shows, which the editor changes and the shell draws.
#[derive(Default)]
pub(crate) struct State {
	/// Which version of the palette is open.
	pub(crate) scope: Scope,
	/// What the search field holds.
	pub(crate) search: String,
	/// Everything the open scope finds, gathered when it opened.
	pub(crate) entries: Vec<Entry>,
	/// The entries used most recently, newest first, as indices into `entries`; an empty search lists them first.
	recent: Vec<usize>,
	/// Everything the search finds, best first, as indices into `entries`, where one past the last is `new_folder`.
	found: Vec<usize>,
	/// The folder the search names that doesn't exist yet.
	new_folder: Option<Entry>,
	/// How many of `found` are scrolled out above the rows.
	first: usize,
	/// The rows on screen: at most [`MAX_ROWS`] of `found`, from `first` on.
	pub(crate) results: Vec<Entry>,
	/// The row Enter picks, among `results`.
	pub(crate) highlight: usize,
	/// Advanced whenever the results or the highlight change, so the shell redraws the rows.
	pub(crate) revision: u64,
	/// The field it opened from to pick another value for, which the palette grows out of and shrinks back into.
	pub(crate) from: Option<Geometry>,
}

/// What the palette shows: its rows, the highlighted one, the field's text, and what the field says while it's empty.
pub(crate) type Shown = (Vec<Entry>, usize, String, Cow<'static, str>);

impl State {
	/// Returns what the palette shows; see [`Shown`].
	pub(crate) fn shown(&self) -> Shown {
		(self.results.clone(), self.highlight, self.search.clone(), self.scope.prompt())
	}

	/// Applies a keystroke to the search, finds its results again, and returns the search's new text.
	pub(crate) fn edit_search(&mut self, edit: TextEdit) -> String {
		edit.apply_to(&mut self.search);
		self.find();
		self.search.clone()
	}

	/// The palette's `scope` over `entries`, with an empty search, which lists those of `recent` it finds first. Only a
	/// scope that asks for another name starts with the one there is.
	/// `recent` is what was used most recently in any scope, newest first.
	pub(crate) fn new(scope: Scope, entries: Vec<Entry>, recent: &[Recent]) -> Self {
		let mut state = Self {
			search: scope.typed(),
			scope,
			..Self::default()
		};
		state.replace_entries(entries, recent);
		state
	}

	/// Replaces the palette's entries once an async asset listing arrives, preserving the current search query.
	pub(crate) fn replace_entries(&mut self, entries: Vec<Entry>, recent: &[Recent]) {
		self.entries = entries;
		self.recent.clear();
		// Only what this scope finds is listed: a recent mesh isn't a setting's recent.
		for used in recent {
			// Entities from an earlier run can share a name, and each stands for another one of it.
			let entry = (self.entries.iter().enumerate())
				.position(|(index, entry)| used.names(entry) && !self.recent.contains(&index));
			self.recent.extend(entry);
		}
		self.find();
	}

	/// Finds the results for the search, as the console finds entities by name, and highlights the best one. An
	/// empty search lists the recently used entries first, in the order they were used, then the rest. Entries that act
	/// on something more specific, see [`Reach`], come first among the search's results, and first among the rest of an
	/// empty search's. Files that still have to bake come after what the project already draws with.
	///
	/// The history always wins over [`Reach`]: an entry used last leads an empty search even when another, such as
	/// `Focus selection`, acts on the selection. [`Reach`] only favors entries while searching, and among the entries
	/// the history doesn't order.
	pub(crate) fn find(&mut self) {
		self.highlight = 0;
		self.first = 0;
		self.revision += 1;
		self.new_folder = None;
		if let Some(named) = self.scope.named(&self.search, &self.entries) {
			self.results = vec![named];
			self.found.clear();
			return;
		}
		let rank = |index: &usize| self.entries[*index].rank(&self.search);
		self.found = if self.search.trim().is_empty() {
			// The history must always be respected: what was used leads in the order it was used, whatever its reach.
			// Only the entries it doesn't name are ranked by reach.
			let mut rest: Vec<usize> = (0..self.entries.len()).filter(|index| !self.recent.contains(index)).collect();
			rest.sort_by_key(rank);
			self.recent.iter().copied().chain(rest).collect()
		} else {
			let labels: Vec<&str> = self.entries.iter().map(|entry| entry.label.as_str()).collect();
			let mut found = fuzzy_find(&labels, &self.search);
			// The sort is stable, so entries of one level keep the order the search gave them.
			found.sort_by_key(rank);
			found
		};
		if self.scope.finds_folders()
			&& let Some(folder) = typed_folder(&self.search)
			&& !self.entries.iter().any(|entry| entry.label == folder)
		{
			// A folder that doesn't exist yet is offered too; writing the level creates it. It leads while what's
			// typed can't still grow into a listed folder's name, so Enter takes it, and trails the matches otherwise.
			let leads = !self
				.entries
				.iter()
				.any(|entry| entry.label.starts_with(folder.trim_end_matches('/')));
			let entry = Entry {
				detail: "New folder".to_owned(),
				..Entry::new(folder, Kind::Folder)
			};
			let at = if leads { 0 } else { self.found.len().min(MAX_ROWS - 1) };
			self.found.insert(at, self.entries.len());
			self.new_folder = Some(entry);
		}
		self.show_rows();
	}

	/// Puts the found entries from `first` on in the rows.
	fn show_rows(&mut self) {
		let rows = self.found.iter().skip(self.first).take(MAX_ROWS);
		self.results = rows
			.filter_map(|index| self.entries.get(*index).or(self.new_folder.as_ref()).cloned())
			.collect();
	}

	/// Moves the highlight by `step` results, turning around past the first and the last, and scrolls to it.
	pub(crate) fn move_highlight(&mut self, step: isize) {
		self.reveal(wrapped(self.first + self.highlight, step, self.found.len()));
	}

	/// Highlights the result that does what `kind` says, if there is one.
	pub(crate) fn point_at(&mut self, kind: Kind) {
		let does = |index: &usize| self.entries.get(*index).is_some_and(|entry| entry.kind == kind);
		if let Some(at) = self.found.iter().position(does) {
			self.reveal(at);
		}
	}

	/// Highlights the result `at`, scrolled just far enough to see it.
	fn reveal(&mut self, at: usize) {
		let first = self.first.clamp((at + 1).saturating_sub(MAX_ROWS), at);
		if first != self.first {
			self.first = first;
			self.show_rows();
		}
		self.highlight = at - first;
		self.revision += 1;
	}

	/// Scrolls by `rows`. The highlight stays on its result while that's on screen.
	pub(crate) fn scroll(&mut self, rows: isize) {
		let first = self
			.first
			.saturating_add_signed(rows)
			.min(self.found.len().saturating_sub(MAX_ROWS));
		if first == self.first {
			return;
		}
		let at = (self.first + self.highlight).clamp(first, first + MAX_ROWS - 1);
		self.first = first;
		self.highlight = at - first;
		self.show_rows();
		self.revision += 1;
	}

	/// Where the rows start in all that's found, and how much of it they are, from 0 to 1; `None` while they're all of it.
	pub(crate) fn scrolled(&self) -> Option<[f32; 2]> {
		let found = self.found.len() as f32;
		(self.found.len() > MAX_ROWS).then_some([self.first as f32 / found, MAX_ROWS as f32 / found])
	}

	/// The entry that places what `entry` stands for in the scene, or `None` when it can't be placed. A mesh can, even
	/// where the palette opens it instead.
	pub(crate) fn placed(&self, entry: &Entry) -> Option<Entry> {
		let mesh = |id: &str, baked| Entry {
			baked,
			..Entry::new(id, Kind::Mesh)
		};
		match (&self.scope, entry.kind) {
			(Scope::Mesh { id, baked }, _) => Some(mesh(id, *baked)),
			(_, Kind::MeshPreview) => Some(mesh(&entry.label, entry.baked)),
			(_, kind) => kind.places().then(|| entry.clone()),
		}
	}

	/// The highlighted result, if there is any.
	pub(crate) fn highlighted(&self) -> Option<&Entry> {
		self.results.get(self.highlight)
	}
}

/// The row `step` rows from `row` in a list of `len` rows, going on from the other end past either one; 0 for an
/// empty list.
pub(crate) fn wrapped(row: usize, step: isize, len: usize) -> usize {
	if len == 0 {
		return 0;
	}
	// A list in memory holds fewer rows than `isize::MAX`.
	(row as isize + step).rem_euclid(len as isize) as usize
}

/// The folder ID that `search` names, such as `levels/maps/` for ` /levels/maps `, or `None` when it names none:
/// when it's empty or the asset folder itself, or has an empty, `.`, or `..` part.
fn typed_folder(search: &str) -> Option<String> {
	let path = search.trim().trim_matches('/');
	let valid = !path.is_empty()
		&& path
			.split('/')
			.all(|part| !part.trim().is_empty() && part != "." && part != "..");
	valid.then(|| format!("{path}/"))
}

/// The `Setting` struct is a runtime setting being given a new value, over the palette that found it: the field
/// holds the value, and the rows below it list the values a setting with a closed set takes, or say what an open one
/// takes. Enter sets the highlighted value, or the typed one.
pub(crate) struct Setting {
	/// The setting's full name.
	pub(crate) name: String,
	/// What the field holds: the setting's value when it opened, then what's typed.
	pub(crate) value: String,
	/// The rows under the field: the values that start with what's typed, for a setting that takes a closed set of
	/// words, or one row saying what the setting takes otherwise.
	pub(crate) rows: Vec<Entry>,
	/// The listed value Enter picks, among `rows`; `None` when the setting takes typed values.
	pub(crate) highlight: Option<usize>,
	/// Advanced whenever the rows or the highlight change, so the shell redraws them.
	pub(crate) revision: u64,
	accepts: Accepts,
	/// Whether anything was typed yet; until then, the value shows as if selected, and typing replaces it.
	typed: bool,
}

impl Setting {
	/// Returns what the palette shows while the setting is typed: its rows, the highlighted one, the value, and what
	/// the field says while it's empty; see [`Shown`].
	pub(crate) fn shown(&self) -> Shown {
		let prompt = if self.highlight.is_some() {
			"Type or pick a value"
		} else {
			"Type a new value"
		};
		(self.rows.clone(), self.highlight.unwrap_or(0), self.value.clone(), prompt.into())
	}

	/// Takes the setting's full name with the value Enter sets it to, read as the console reads a `set`, so `true`,
	/// `2`, and `off` reach the setting as their own kinds.
	pub(crate) fn take_choice(&mut self) -> (String, crate::configuration::ConfigurationValue) {
		let value = crate::configuration::ConfigurationValue::from_typed(self.chosen());
		(std::mem::take(&mut self.name), value)
	}

	/// The setting `entry` names, its value typed in to be replaced and its current value highlighted when it takes a
	/// closed set, or `None` when the entry isn't a setting.
	pub(crate) fn new(entry: &Entry) -> Option<Self> {
		let Kind::Setting(accepts) = entry.kind else {
			return None;
		};
		let mut setting = Self {
			name: entry.label.clone(),
			value: entry.detail.clone(),
			rows: Vec::new(),
			highlight: None,
			revision: 0,
			accepts,
			typed: false,
		};
		setting.list();
		// The value it opened with is the one highlighted, so Enter alone keeps it.
		let current = setting
			.rows
			.iter()
			.position(|row| row.label.eq_ignore_ascii_case(&setting.value));
		setting.highlight = setting.highlight.and(current.or(Some(0)));
		Some(setting)
	}

	/// Applies a keystroke to the value. The first one replaces the value it opened with, as typing over a selection
	/// does: a character starts a new value, and erasing clears it. A closed set lists the values that start with it.
	pub(crate) fn type_edit(&mut self, edit: TextEdit) {
		if !std::mem::replace(&mut self.typed, true) {
			self.value.clear();
		}
		if !matches!(edit, TextEdit::Deleted(_)) || !self.value.is_empty() {
			edit.apply_to(&mut self.value);
		}
		self.list();
	}

	/// Moves the highlight by `step` listed values, turning around past the first and the last.
	pub(crate) fn move_highlight(&mut self, step: isize) {
		if let Some(highlight) = &mut self.highlight {
			*highlight = wrapped(*highlight, step, self.rows.len());
			self.revision += 1;
		}
	}

	/// Picks the listed value `entry`, as a click on its row does.
	pub(crate) fn pick(&mut self, entry: &Entry) {
		if self.highlight.is_some() {
			self.highlight = self.rows.iter().position(|row| row == entry).or(self.highlight);
		}
	}

	/// The value Enter sets: the highlighted listed value, or what's typed when none is listed.
	pub(crate) fn chosen(&self) -> &str {
		match self.highlight.and_then(|row| self.rows.get(row)) {
			Some(row) => &row.label,
			None => self.value.trim(),
		}
	}

	/// Lists the rows for the field's value: the closed set's words that start with it, the first highlighted, or the
	/// row that says what an open setting takes.
	fn list(&mut self) {
		self.revision += 1;
		let words = match self.accepts {
			// Only a setting whose every value is a word has a closed set; one that also takes numbers is typed.
			Accepts::Bool | Accepts::Choice { .. } => self.accepts.words(),
			_ => {
				self.rows = vec![Entry {
					detail: format!("takes {}", self.accepts.describe()),
					..Entry::new(self.name.clone(), Kind::Setting(self.accepts))
				}];
				return;
			}
		};
		// Before anything is typed, every value is listed; the field then holds the value it opened with.
		let prefix = if self.typed {
			self.value.trim().to_ascii_lowercase()
		} else {
			String::new()
		};
		self.rows = words
			.iter()
			.filter(|word| word.to_ascii_lowercase().starts_with(&prefix))
			.map(|word| Entry::new(*word, Kind::Setting(self.accepts)))
			.collect();
		self.highlight = Some(0);
	}
}

/// How long the palette takes to come in, and to go out, in seconds.
pub(crate) const ENTER: f32 = 0.15;
pub(crate) const EXIT: f32 = 0.09;
/// How long the palette takes to shrink back into the field it opened from, in seconds.
pub(crate) const SHRINK: f32 = 0.2;

/// The name a resource's entity gets: its file name without its extension, such as `MotusMan_v55` or, for a mesh part,
/// `Chair`.
pub(crate) fn entity_name(resource: &str) -> &str {
	let file = resource.rsplit('/').next().unwrap_or(resource);
	// A mesh part's extension is two words, and its name is its node's.
	let stem = file.strip_suffix(MESH_FILE_ASSET_TYPE).and_then(|file| file.strip_suffix('.'));
	stem.unwrap_or_else(|| file.rsplit_once('.').map_or(file, |(stem, _)| stem))
}

/// The name a field shows for a resource: its file's name alone, as in [`entity_name`]. An image inside a model, which
/// has no name of its own, shows its number, and anything else in one says which model and where in it.
pub(crate) fn resource_name(id: &str) -> Cow<'_, str> {
	match id.split_once('#') {
		Some((_, inside)) if inside.starts_with("images/") => format!("Image {}", &inside["images/".len()..]).into(),
		Some((model, _)) => id[model.rfind('/').map_or(0, |slash| slash + 1)..].into(),
		None => entity_name(id).into(),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_resource_shows_its_files_name_or_its_place_in_a_model() {
		assert_eq!(resource_name("ground/Ground_4K_AO.jpg"), "Ground_4K_AO");
		assert_eq!(resource_name("props/rock.glb#images/0"), "Image 0");
		assert_eq!(
			resource_name("props/rock.glb#materials/Moss.material"),
			"rock.glb#materials/Moss.material"
		);
	}

	fn palette(resources: &[&str]) -> State {
		State::new(
			Scope::Place,
			resources.iter().map(|id| Entry::new(*id, Kind::Mesh)).collect(),
			&[],
		)
	}

	fn labels(state: &State) -> Vec<&str> {
		state.results.iter().map(|entry| entry.label.as_str()).collect()
	}

	#[test]
	fn what_has_no_name_is_listed_but_not_searched() {
		let waypoint = |name: &str, index| Entry::new(name, Kind::Waypoint(index));
		let mut state = State::new(Scope::Waypoints, vec![waypoint("", 0), waypoint("gate", 1)], &[]);
		assert_eq!(state.results[0].name(), "Unnamed");
		assert_eq!(state.results.len(), 2);
		state.search = "unnamed".to_owned();
		state.find();
		assert_eq!(labels(&state), [""; 0]);
	}

	#[test]
	fn the_search_finds_resources_best_first_and_highlights_the_best() {
		let mut state = palette(&["props/barrel.glb", "props/crate.glb", "crate.glb"]);
		assert_eq!(state.results.len(), 3);

		state.search = "crate".to_string();
		state.find();
		assert_eq!(labels(&state), ["crate.glb", "props/crate.glb"]);
		assert_eq!(state.highlighted().map(|entry| entry.label.as_str()), Some("crate.glb"));

		// The highlight turns around past the first and the last result.
		let label = |state: &State| state.highlighted().map(|entry| entry.label.clone());
		state.move_highlight(-1);
		assert_eq!(
			label(&state).as_deref(),
			Some("props/crate.glb"),
			"up from the first goes to the last"
		);
		state.move_highlight(1);
		assert_eq!(
			label(&state).as_deref(),
			Some("crate.glb"),
			"down from the last goes to the first"
		);
	}

	#[test]
	fn a_long_list_scrolls_with_the_highlight_and_the_wheel() {
		let names: Vec<String> = (0..12).map(|index| format!("{index:02}.glb")).collect();
		let mut state = palette(&names.iter().map(String::as_str).collect::<Vec<_>>());
		let shown = |state: &State| (state.results[0].label.clone(), state.highlighted().unwrap().label.clone());
		assert_eq!(state.results.len(), MAX_ROWS);
		assert_eq!(state.scrolled(), Some([0.0, MAX_ROWS as f32 / 12.0]));
		state.move_highlight(MAX_ROWS as isize);
		assert_eq!(shown(&state), ("01.glb".to_owned(), "08.glb".to_owned()));
		state.move_highlight(4);
		assert_eq!(
			shown(&state),
			("00.glb".to_owned(), "00.glb".to_owned()),
			"it turns around past the last"
		);

		// The wheel stops at the ends, and takes the highlight along once its row would leave.
		state.scroll(100);
		assert_eq!(shown(&state), ("04.glb".to_owned(), "04.glb".to_owned()));
		state.scroll(-100);
		assert_eq!(shown(&state), ("00.glb".to_owned(), "04.glb".to_owned()));
		state.search = "03".to_owned();
		state.find();
		assert_eq!((state.scrolled(), state.results.len()), (None, 1));
	}

	#[test]
	fn only_a_baked_asset_asks_for_a_thumbnail() {
		let entry = |baked, kind| {
			let asset = resource_management::asset::Asset {
				id: "crate.glb".to_owned(),
				classes: vec!["Mesh".to_owned()],
				baked,
			};
			Entry::asset(&asset, kind)
		};
		assert!(entry(true, Kind::Mesh).has_thumbnail());
		assert!(!entry(false, Kind::Mesh).has_thumbnail());
		assert!(!entry(true, Kind::Prefab).has_thumbnail());
	}

	#[test]
	fn an_empty_search_lists_the_scopes_recently_used_entries_first() {
		let entries = ["a.glb", "b.glb", "c.glb"].map(|id| Entry::new(id, Kind::Mesh)).to_vec();
		// A setting used last belongs to another scope, so it isn't listed here.
		let recent = [
			Entry::new("render.lod.bias", Kind::Setting(crate::configuration::Accepts::Bool)),
			Entry::new("c.glb", Kind::Mesh),
			Entry::new("b.glb", Kind::Mesh),
		]
		.map(|entry| Recent::new(&entry));
		let mut state = State::new(Scope::Place, entries, &recent);
		assert_eq!(labels(&state), ["c.glb", "b.glb", "a.glb"]);

		state.search = "a".to_string();
		state.find();
		assert_eq!(labels(&state), ["a.glb"], "a search finds by name alone");
	}

	#[test]
	fn what_acts_on_the_selection_leads_unless_the_search_names_something_else() {
		let entries: Vec<Entry> = [Entry::new("fence.glb", Kind::Mesh), Entry::new("focus.png", Kind::Texture)]
			.into_iter()
			.chain(Entry::focus(true))
			.collect();
		let recent: Vec<Recent> = entries
			.iter()
			.filter(|entry| entry.kind != Kind::Focus)
			.map(Recent::new)
			.collect();
		let mut state = State::new(Scope::All, entries, &recent);
		let mut first = |search: &str| {
			state.search = search.to_owned();
			state.find();
			state.results[0].label.clone()
		};
		for search in ["focus", "foc", "sel", "focus sel"] {
			assert_eq!(first(search), "Focus selection", "'{search}'");
		}
		assert_eq!(first("fen"), "fence.glb", "its letters are only scattered over the command");
		assert_eq!(first("focus en"), "Focus an entity");
	}

	#[test]
	fn what_the_project_draws_with_comes_before_the_files_it_bakes_from() {
		let entry = |label: &str, baked| Entry {
			baked,
			..Entry::new(label, Kind::Mesh)
		};
		let entries = vec![
			entry("barrel.fbx", false),
			entry("old/props/barrel.glb", true),
			entry("props/Barrel.mesh.bead", false),
			entry("bar/real.glb", true),
		];
		let mut state = State::new(Scope::Place, entries.clone(), &[]);
		assert_eq!(labels(&state).last(), Some(&"barrel.fbx"));
		state.search = "barrel".to_owned();
		state.find();
		assert_eq!(
			labels(&state)[2..],
			["barrel.fbx", "bar/real.glb"],
			"a baked mesh whose letters only happen to fit doesn't pass the file the search names"
		);

		let recent = [Recent::new(&entries[0])];
		let state = State::new(Scope::Place, entries, &recent);
		assert_eq!(labels(&state)[0], "barrel.fbx", "the history still leads");
	}

	#[test]
	fn an_empty_search_keeps_the_history_ahead_of_what_acts_on_the_selection() {
		let entries: Vec<Entry> = [Entry::new("fence.glb", Kind::Mesh), Entry::new("focus.png", Kind::Texture)]
			.into_iter()
			.chain(Entry::focus(true))
			.collect();
		let labels_of = |recent: &[Recent]| -> Vec<String> {
			let state = State::new(Scope::All, entries.clone(), recent);
			labels(&state).into_iter().map(str::to_owned).collect()
		};
		assert_eq!(
			labels_of(&[]),
			["Focus selection", "fence.glb", "focus.png", "Focus an entity"],
			"without a history, what acts on the selection leads"
		);
		let recent = [Recent::new(&entries[1])];
		assert_eq!(
			labels_of(&recent),
			["focus.png", "Focus selection", "fence.glb", "Focus an entity"],
			"the entry used last leads, and the selection's comes first among the rest"
		);
	}

	#[test]
	fn a_picked_setting_puts_its_value_in_the_field_and_says_what_it_takes() {
		let bias = Parameter {
			name: "render.lod.bias".to_string(),
			accepts: Accepts::Number { min: 0.0 },
			value: crate::configuration::ConfigurationValue::Float(1.5),
		};
		let state = State::new(Scope::Configure, vec![Entry::setting(bias)], &[]);
		assert_eq!(state.results[0].detail, "1.5");

		let setting = Setting::new(state.highlighted().unwrap()).unwrap();
		assert_eq!(setting.value, "1.5");
		assert_eq!(setting.rows[0].label, "render.lod.bias");
		assert_eq!(setting.rows[0].detail, "takes a number of 0 or more");
		assert_eq!(setting.highlight, None, "a number is typed, not picked");
		assert!(Setting::new(&Entry::new("crate.glb", Kind::Mesh)).is_none());
	}

	#[test]
	fn typing_over_a_setting_replaces_its_value_then_edits_what_was_typed() {
		let entry = Entry::setting(Parameter {
			name: "render.lod.bias".to_string(),
			accepts: Accepts::Number { min: 0.0 },
			value: crate::configuration::ConfigurationValue::Float(1.5),
		});
		let mut setting = Setting::new(&entry).unwrap();
		setting.type_edit(TextEdit::Inserted('3'));
		setting.type_edit(TextEdit::Inserted('2'));
		assert_eq!(setting.value, "32");
		setting.type_edit(TextEdit::Deleted('2'));
		assert_eq!(setting.value, "3");

		let mut erased = Setting::new(&entry).unwrap();
		erased.type_edit(TextEdit::Deleted('5'));
		assert_eq!(erased.value, "", "erasing first clears the value");
		assert_eq!(setting.chosen(), "3");
	}

	#[test]
	fn a_closed_set_lists_its_values_from_the_current_one_and_typing_narrows_them() {
		let entry = Entry::setting(Parameter {
			name: "render.gi.technique".to_string(),
			accepts: Accepts::Choice { words: &["ssgi", "surfels", "probes"] },
			value: "probes".into(),
		});
		let mut setting = Setting::new(&entry).unwrap();
		let labels = |setting: &Setting| setting.rows.iter().map(|row| row.label.clone()).collect::<Vec<_>>();
		assert_eq!(labels(&setting), ["ssgi", "surfels", "probes"]);
		assert_eq!(setting.chosen(), "probes", "Enter alone keeps the current value");

		setting.move_highlight(-1);
		assert_eq!(setting.chosen(), "surfels");
		setting.move_highlight(2);
		assert_eq!(setting.chosen(), "ssgi", "down from the last goes to the first");
		setting.move_highlight(1);

		setting.type_edit(TextEdit::Inserted('s'));
		assert_eq!(labels(&setting), ["ssgi", "surfels"]);
		setting.type_edit(TextEdit::Inserted('u'));
		assert_eq!(setting.chosen(), "surfels");

		let mut setting = Setting::new(&entry).unwrap();
		let first = setting.rows[0].clone();
		setting.pick(&first);
		assert_eq!(setting.chosen(), "ssgi", "a click picks its row");
	}

	#[test]
	fn a_typed_folder_that_isnt_listed_is_offered_as_a_new_one() {
		let folders = ["/", "levels/", "textures/"]
			.map(|folder| Entry::new(folder, Kind::Folder))
			.to_vec();
		let mut state = State::new(Scope::Folders(Create::Level), folders, &[]);
		let typed = |state: &mut State, search: &str| {
			state.search = search.to_owned();
			state.find();
			state
				.results
				.iter()
				.map(|entry| (entry.label.clone(), entry.detail.clone()))
				.collect::<Vec<_>>()
		};
		let new = |label: &str| (label.to_owned(), "New folder".to_owned());

		// A name no listed folder starts with leads, so Enter creates it.
		assert_eq!(typed(&mut state, "/maps/arena"), [new("maps/arena/")]);
		// One that could still become a listed folder trails the matches.
		assert_eq!(typed(&mut state, "lev").first().map(|row| row.0.as_str()), Some("levels/"));
		assert_eq!(typed(&mut state, "lev").last(), Some(&new("lev/")));
		// A listed folder, the asset folder, and paths that leave it aren't offered.
		for search in ["levels", "levels/", "/", "../maps", "a//b"] {
			assert!(!typed(&mut state, search).iter().any(|row| row.1 == "New folder"), "{search}");
		}
	}
}
