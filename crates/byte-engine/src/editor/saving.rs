//! Saves what the editor changed into the `.level` files the scene was spawned from.
//!
//! What's unsaved is the sum of every [`Operation`] the editor applied since the last save, edits, undos, and redos
//! alike, so nothing but the editor's own changes reaches a file. A save adds each entity's sum to what its file holds,
//! off the frame. The rules are specified in
//! [History management](/docs/reference/editor/history-management#saving).
//!
//! A shared level can have a personal file beside it, whose entities only this user sees; see
//! [Personal entities](/docs/reference/editor/personal-entities). It's one more level to save into, whose entities the
//! editor spawns itself, with [`Saving::show`], and which all belong to groups.

use std::path::{Path, PathBuf};
use std::thread::JoinHandle;

use resource_management::asset::handler::implementations::models::level::{
	ENTITY_REFERENCE,
	edit::{ComponentEdit, LevelText},
};
use resource_management::asset::rename::with_new_ids;
use serde::Deserialize as _;
use serde_json::{Map, Value};

use super::interaction::history::{Action, Delta, Operation, add_to_step, change, readdress, rename_assets, rename_in};
use super::*;
use crate::gameplay::level::LevelOrigin;
use crate::inspector::DefaultInspector;

/// How far a number of a transform may drift from its file's before a save writes it. Adding a change and its undo
/// leaves less than this.
const TOLERANCE: f64 = 1e-4;

/// The `Saving` struct keeps what the editor changed since the last save, and the levels it can save it into.
#[derive(Default)]
pub(super) struct Saving {
	/// While a save is under way, its thread changes a copy, which then takes this one's place. So everything that
	/// changes the scene waits for the save first, with [`Self::settle`].
	scene: SavedScene,
	/// The directory that holds the personal files.
	personal: PathBuf,
	/// The roots of the spawns that showed personal files, each with how many entities it spawned, until they're deleted.
	roots: Vec<(Handle, u32)>,
	/// The sum of the operations applied since the last save, one per component.
	unsaved: Vec<Operation>,
	/// The entities with a change since the last save that no level file can take.
	unsavable: Vec<Handle>,
	/// The save under way.
	writing: Option<JoinHandle<Saved>>,
	/// How the last save ended, until the editor says so.
	outcome: Option<Outcome>,
	/// The number that the IDs of the last copy end with; see [`Self::name_copy`].
	copies: u32,
}

/// The `Copied` struct is an entity and those below it, taken to make more of. Next, give each copy
/// [IDs of its own](Saving::name_copy), spawn a level of its `sources`, and [place](Saving::place) it.
pub(super) struct Copied {
	/// The entities it was taken from, parents first.
	pub(super) entities: Vec<Handle>,
	/// Each of them as a level writes it, unsaved changes included.
	pub(super) sources: Vec<Value>,
}

/// The `Saved` struct is what a save's thread hands back.
struct Saved {
	scene: SavedScene,
	/// The operations of the levels that couldn't be saved.
	unsaved: Vec<Operation>,
	outcome: Outcome,
}

/// The `Outcome` struct is what the editor tells the user about a save.
#[derive(Debug, Default, PartialEq)]
struct Outcome {
	/// The levels written.
	saved: Vec<String>,
	/// Why each level that wasn't written couldn't be.
	failed: Vec<String>,
	/// The entities with a change no file can take.
	unsavable: Vec<Handle>,
}

/// The `SavedScene` struct relates the entities in the scene to the files that place them.
#[derive(Clone, Default)]
struct SavedScene {
	/// The levels the game spawned from files, in the order they first spawned.
	levels: Vec<EditedLevel>,
	/// What the editor placed, deleted, or brought back, in that order.
	groups: Vec<Group>,
}

/// The `LevelFile` struct names a file that the editor saves entities into.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct LevelFile {
	/// The shared level's ID, which its personal file goes by too.
	id: String,
	/// Whether it's the user's own file rather than the shared one.
	personal: bool,
}

impl std::fmt::Display for LevelFile {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str(if self.personal { "your personal entities of " } else { "" })?;
		f.write_str(&self.id)
	}
}

/// The `EditedLevel` struct is a `.level` file that entities of the scene came from.
///
/// Its entities go by *place*: their position in the file, counted as if saves only ever added entities. A place stays
/// right when a save removes others.
#[derive(Clone)]
struct EditedLevel {
	file: LevelFile,
	/// The spawns the game made of it. A personal file has none: its entities are all in groups.
	spawns: Vec<Spawn>,
	/// Which [`Showing`] put a personal file's entities in the scene, while they're to be there.
	shown: Option<u64>,
	/// How many places there are, once the file was read.
	places: Option<usize>,
	/// The places of the entities that saves removed, in order.
	removed: Vec<usize>,
}

/// The `Spawn` struct is one spawn of an edited level.
#[derive(Clone)]
struct Spawn {
	root: Handle,
	origin: LevelOrigin,
	/// Whether the game hasn't deleted it.
	live: bool,
	/// The place of each entity by spawn index, once the file was read.
	order: Option<Vec<usize>>,
}

/// The `Group` struct is an entity the editor placed, deleted, or brought back, with the entities below it.
#[derive(Clone)]
struct Group {
	/// The level that holds it, or that the next save adds it to; none when no level could take it.
	level: Option<usize>,
	/// The root of the spawn that holds only this group; none while it's part of a larger spawn.
	root: Option<Handle>,
	/// For a prefab the editor placed, how many entities the prefab holds, which take the handles after the root.
	parts: u32,
	/// The entity, then those below it, parents first.
	members: Vec<Member>,
	/// Which entity of which of the level's spawns it is, until the file was read for the members.
	unread: Option<(usize, u32)>,
	deleted: bool,
}

/// The `Member` struct is one entity of a [`Group`].
#[derive(Clone)]
struct Member {
	/// The entity, or for a prefab the editor placed, its spawn's root, since no one entity moves it.
	handle: Handle,
	/// The entity as a level file writes it, without its unsaved changes.
	source: Value,
	/// Its place in the file; none while the file doesn't hold it.
	place: Option<usize>,
	/// The levels it left for the group's, with its place in each, until a save removes it from them.
	left: Vec<(usize, usize)>,
}

/// The `Showing` struct is a personal file's entities to spawn. Next, request a level of its `sources`, and hand the
/// root to [`Saving::shown`].
pub(super) struct Showing {
	/// The shared level's ID, for messages.
	pub(super) id: String,
	/// Tells this request from later ones for the same file.
	pub(super) token: u64,
	/// The entities as a level writes them, parents first.
	pub(super) sources: Vec<Value>,
	/// The handle the editor knows each entity by until it spawns.
	pub(super) entities: Vec<Handle>,
}

/// The `Found` enum says how the scene knows an entity.
#[derive(Clone, Copy)]
enum Found {
	/// A member of a group.
	Member { group: usize, member: usize },
	/// The entity at a spawn index of a level's spawn.
	Spawned { level: usize, spawn: usize, index: u32 },
}

const CHANGED_OUTSIDE: &str = "The most likely cause is that the file changed outside the editor, or that its bake merges it or cuts it into cells, so its entities aren't the scene's. Undo the outside change, or restart the application to load it.";

/// Why an entity can't change files on its own.
const SPLIT: &str = "The most likely cause is that the entity and one that stays refer to each other, such as a hinge and its bodies. Take the reference out of the level first.";

impl Saving {
	/// Returns a `Saving` that keeps personal files in the directory `personal`.
	pub(super) fn new(personal: PathBuf) -> Self {
		let mut saving = Self::default();
		saving.personal = personal;
		saving
	}

	/// Returns what reads a level's file, shared ones through `inspector`, for [`Self::keep`] and [`Self::source`].
	pub(super) fn reader<'a>(
		&self,
		inspector: &'a DefaultInspector,
	) -> impl Fn(&LevelFile) -> Result<String, String> + use<'a> {
		let personal = self.personal.clone();
		move |file| read_level(inspector, &personal, file)
	}

	/// Reconciles live level origins reported by `DefaultInspector::level_origins`, adding newly spawned `.level`
	/// files and marking deleted spawns as no longer live. Works even when attached mid-run.
	pub(super) fn sync_origins(&mut self, live_origins: &[(Handle, LevelOrigin)]) {
		if self.writing.is_some() {
			return;
		}
		for (root, origin) in live_origins {
			// Levels made in memory, such as those the editor places meshes with, have no file. Neither has a level's cell.
			if !origin.id.ends_with(".level") {
				continue;
			}
			let already_tracked = self
				.scene
				.levels
				.iter()
				.flat_map(|level| &level.spawns)
				.any(|spawn| spawn.root == *root);
			if !already_tracked {
				self.scene.add_spawn(*root, origin.clone());
			}
		}
		for spawn in self.scene.levels.iter_mut().flat_map(|level| &mut level.spawns) {
			spawn.live = live_origins.iter().any(|(root, _)| *root == spawn.root);
		}
		// A prefab the editor placed goes by its root, which says how many entities it has.
		for group in &mut self.scene.groups {
			if let Some((_, origin)) = live_origins.iter().find(|(root, _)| *root == group.members[0].handle) {
				group.parts = origin.entities;
			}
		}
	}

	/// Returns what's to spawn so that the scene shows the personal entities of a shared level that stands in it, or
	/// `None` when none is missing. Call it again until it returns `None`, with a new `token` each time.
	pub(super) fn show(&mut self, token: u64) -> Option<Result<Showing, String>> {
		if self.is_saving() {
			return None;
		}
		let scene = &mut self.scene;
		let shared = (0..scene.levels.len()).find(|&level| {
			let shown = |own: usize| scene.levels[own].shown.is_some();
			!scene.levels[level].file.personal && scene.stands(level) && !scene.paired(level, true).is_some_and(shown)
		})?;
		let level = scene.pair(shared, true);
		// A file that fails counts as shown, so it's reported once each time the editor opens.
		scene.levels[level].shown = Some(token);
		let read = |file: &LevelFile| read_personal(&self.personal, file);
		Some(scene.load_personal(level, read).and_then(|()| {
			let (mut sources, mut entities) = (Vec::new(), Vec::new());
			for group in scene
				.groups
				.iter()
				.filter(|group| group.level == Some(level) && !group.deleted)
			{
				sources.extend(group.sources(&self.unsaved)?);
				entities.extend(group.members.iter().map(|member| member.handle));
			}
			Ok(Showing {
				id: scene.levels[level].file.id.clone(),
				token,
				sources,
				entities,
			})
		}))
	}

	/// Takes back a [`Showing`] that couldn't be requested, so [`Self::show`] returns it again.
	pub(super) fn postpone(&mut self, token: u64) {
		for level in self.scene.levels.iter_mut().filter(|level| level.shown == Some(token)) {
			level.shown = None;
		}
	}

	/// Notes that the `entities` of the [`Showing`] `token` spawned under `root`. Returns the old and new handle of
	/// each. Next, delete the entities in the second list, which aren't to be in the scene anymore: those deleted
	/// meanwhile, or all of them when the editor closed or the level left.
	pub(super) fn shown(&mut self, token: u64, entities: &[Handle], root: Handle) -> (Vec<(Handle, Handle)>, Vec<Handle>) {
		self.settle();
		let new = (0..).map(|index| level_entity_handle_from_root(root, index));
		if !self.scene.levels.iter().any(|level| level.shown == Some(token)) {
			// An application without a scene graph keeps the entities of a deleted root, so each goes by itself.
			return (Vec::new(), new.take(entities.len()).chain([root]).collect());
		}
		let moves: Vec<_> = entities.iter().copied().zip(new).collect();
		let mut gone = Vec::new();
		for group in &mut self.scene.groups {
			let mut moved = false;
			for member in &mut group.members {
				if let Some((_, new)) = moves.iter().find(|(old, _)| *old == member.handle) {
					member.handle = *new;
					moved = true;
				}
			}
			if moved {
				// It's part of the larger spawn now, a prefab's instance included.
				(group.root, group.parts) = (None, 0);
				if group.deleted {
					gone.push(group.members[0].handle);
				}
			}
		}
		readdress(&mut self.unsaved, &moves);
		self.roots.push((root, entities.len() as u32));
		(moves, gone)
	}

	/// Returns the entities to delete from the scene so that it no longer shows personal ones: those of every shared
	/// level when `all`, otherwise only of those that left the scene. They come back with [`Self::show`]. The roots of
	/// spawns that have no entity left in the scene are among them.
	pub(super) fn hide(&mut self, all: bool) -> Vec<Handle> {
		if self.is_saving() {
			return Vec::new();
		}
		let scene = &mut self.scene;
		let mut hidden = Vec::new();
		for level in 0..scene.levels.len() {
			let stands = scene.paired(level, false).is_some_and(|shared| scene.stands(shared));
			if scene.levels[level].shown.is_none() || (stands && !all) {
				continue;
			}
			scene.levels[level].shown = None;
			// Each goes by itself rather than with its spawn's root: one that's shared now may be of the same spawn,
			// and one that was shared before is of the level's.
			let groups = scene
				.groups
				.iter()
				.filter(|group| group.level == Some(level) && !group.deleted);
			// Those below an entity go too, since an application without a scene graph keeps them.
			for group in groups {
				let members = group.members.iter().map(|member| member.handle);
				hidden.extend(group.root);
				hidden.extend(members.filter(|entity| Some(*entity) != group.root));
			}
		}
		// A root goes last, once nothing that stays in the scene is of its spawn.
		self.roots.retain(|&(root, entities)| {
			let stays = (scene.groups.iter().filter(|group| !group.deleted))
				.flat_map(|group| &group.members)
				.any(|member| {
					!hidden.contains(&member.handle)
						&& (0..entities).any(|index| level_entity_handle_from_root(root, index) == member.handle)
				});
			if !stays {
				hidden.push(root);
			}
			stays
		});
		hidden
	}

	/// The entities of the scene that are personal, those of placed prefabs included, for the list to mark.
	pub(super) fn personal(&self) -> impl Iterator<Item = Handle> {
		let personal =
			|group: &&Group| !group.deleted && group.level.is_some_and(|level| self.scene.levels[level].file.personal);
		self.scene.groups.iter().filter(personal).flat_map(|group| {
			let parts = (0..group.parts).map(|part| level_entity_handle_from_root(group.members[0].handle, part));
			group.members.iter().map(|member| member.handle).chain(parts)
		})
	}

	/// Whether `entity` is personal, or `None` when it's in no file, so it can't become so.
	pub(super) fn keeps(&self, entity: Handle) -> Option<bool> {
		let level = match self.scene.find(self.scene.whole(entity))? {
			Found::Member { group, .. } => self.scene.groups[group].level?,
			Found::Spawned { level, .. } => level,
		};
		Some(self.scene.levels[level].file.personal)
	}

	/// The entity that changes files when `entity` does: the prefab the editor placed it with, or itself.
	pub(super) fn whole(&self, entity: Handle) -> Handle {
		self.scene.whole(entity)
	}

	/// Moves `entity` and those below it to the user's `personal` file, or back to the shared level. The next save
	/// writes it. Reads the file they leave with `read`.
	pub(super) fn keep(
		&mut self,
		entity: Handle,
		personal: bool,
		read: impl Fn(&LevelFile) -> Result<String, String>,
	) -> Result<(), String> {
		self.settle();
		// A move that fails partway leaves the scene as it was.
		let mut next = self.scene.clone();
		next.keep(entity, personal, read)?;
		self.scene = next;
		Ok(())
	}

	/// Whether there's a current level, which takes what the editor places.
	pub(super) fn has_current(&self) -> bool {
		self.scene.current().is_some()
	}

	/// Whether a save would have anything to do.
	pub(super) fn has_changes(&self) -> bool {
		let differs = |level| self.scene.groups.iter().any(|group| group.differs(level));
		!self.unsaved.is_empty() || (0..self.scene.levels.len()).any(differs)
	}

	/// Notes that the spawn at `root` takes the place of the scene's shared levels, and returns the entities to delete
	/// for that: the roots of their other spawns, and what the editor placed into them. [`Self::hide`] returns their
	/// personal ones next.
	pub(super) fn leave(&mut self, root: Handle) -> Vec<Handle> {
		self.settle();
		let mut gone = Vec::new();
		let scene = &mut self.scene;
		for group in scene.groups.iter().filter(|group| !group.deleted) {
			// What's still part of a level's spawn goes with its root.
			if group.level.is_some_and(|level| !scene.levels[level].file.personal)
				&& let Some(placed) = group.root
			{
				// Those below an entity go too, since an application without a scene graph keeps them.
				let members = group.members.iter().map(|member| member.handle);
				gone.extend(members.filter(|entity| *entity != placed).chain([placed]));
			}
		}
		for spawn in scene.levels.iter_mut().flat_map(|level| &mut level.spawns) {
			if spawn.live && spawn.root != root {
				spawn.live = false;
				gone.push(spawn.root);
			}
		}
		gone
	}

	/// Returns whether a background save is currently running.
	pub(super) fn is_saving(&self) -> bool {
		self.writing.is_some()
	}

	/// Adds `operation`, which the editor applied, to what's unsaved. Entities come and go through [`Self::place`],
	/// [`Self::delete`], and [`Self::restored`] instead.
	pub(super) fn record(&mut self, operation: Operation) {
		add_to_step(&mut self.unsaved, operation);
	}

	/// Notes that `entity` has a change no level file can take, so the next save says so.
	pub(super) fn record_unsavable(&mut self, entity: Handle) {
		if !self.unsavable.contains(&entity) {
			self.unsavable.push(entity);
		}
	}

	/// Whether the editor can bring `entity` back after deleting it.
	pub(super) fn holds(&mut self, entity: Handle) -> bool {
		self.settle();
		self.scene.find(entity).is_some()
	}

	/// Adds what the editor placed, shown by the spawn at `root`, to the current level: the first one still spawned.
	/// `handle` is the spawned entity, or `root` for a prefab, and `sources` that entity and those below it, as a level
	/// file writes them in the order they spawned. A `personal` one goes into the user's file for that level.
	pub(super) fn place(&mut self, root: Handle, handle: Handle, sources: Vec<Value>, personal: bool) {
		self.settle();
		let members = (0..).zip(sources).map(|(index, source)| Member {
			handle: if index == 0 {
				handle
			} else {
				level_entity_handle_from_root(root, index)
			},
			source,
			place: None,
			left: Vec::new(),
		});
		let current = self.scene.current();
		let level = current.map(|level| self.scene.pair(level, personal));
		self.scene.groups.push(Group {
			level,
			root: Some(root),
			parts: 0,
			members: members.collect(),
			unread: None,
			deleted: false,
		});
	}

	/// Returns `entity`, which stays in the scene, and those below it, to make a copy of. Reads its level's file with
	/// `read`. Fails for an entity that refers to one outside of them, whose copy couldn't spawn.
	pub(super) fn copy(
		&mut self,
		entity: Handle,
		read: impl Fn(&LevelFile) -> Result<String, String>,
	) -> Result<Copied, String> {
		const HOMELESS: &str = "The most likely cause is that no level file places it. Place it with the editor instead.";
		const REFERS: &str = "The most likely cause is that it refers to an entity above it, such as a hinge to its bodies. Duplicate the topmost of them, which takes along what's below it.";
		self.settle();
		// Only what left its level has its source at hand, so a copy of the scene lets the entity leave.
		let mut scene = self.scene.clone();
		scene.detach(entity).ok_or(HOMELESS)?;
		let sources = scene.source(entity, &self.unsaved, read)?;
		let ids: Vec<_> = sources.iter().filter_map(|source| source.get("id")).collect();
		if sources.iter().any(|source| refers_outside(source, &ids)) {
			return Err(REFERS.to_owned());
		}
		let group = scene.led_by(entity).ok_or(HOMELESS)?;
		let entities = group.members.iter().map(|member| member.handle).collect();
		Ok(Copied { entities, sources })
	}

	/// Gives the `sources` of a copy IDs that nothing has in the file that takes it, the user's own when `personal`, such
	/// as `door_2` for `door`. References among them follow.
	pub(super) fn name_copy(
		&mut self,
		sources: &mut [Value],
		personal: bool,
		read: impl Fn(&LevelFile) -> Result<String, String>,
	) -> Result<(), String> {
		let id = |source: &Value| source.get("id").and_then(Value::as_str).map(str::to_owned);
		let ids: Vec<String> = sources.iter().filter_map(id).collect();
		if ids.is_empty() {
			return Ok(());
		}
		self.settle();
		let text = match self.scene.current() {
			Some(level) => {
				let level = self.scene.pair(level, personal);
				read(&self.scene.levels[level].file)?
			}
			None => String::new(),
		};
		// The number only goes up, so copies that haven't spawned yet keep theirs.
		let suffix = loop {
			self.copies += 1;
			let suffix = format!("_{}", self.copies + 1);
			let taken = |id: &String| {
				let id = format!("{id}{suffix}");
				let members = self.scene.groups.iter().flat_map(|group| &group.members);
				text.contains(&id) || members.into_iter().any(|member| member.source["id"] == id)
			};
			if !ids.iter().any(taken) {
				break suffix;
			}
		};
		for source in sources {
			for field in ["id", "parent"] {
				if let Some(Value::String(id)) = source.get_mut(field) {
					id.push_str(&suffix);
				}
			}
			extend_references(source, &suffix);
		}
		Ok(())
	}

	/// Forgets what [`Self::place`] added for the spawn at `root`, which turned out not to be one.
	pub(super) fn forget(&mut self, root: Handle) {
		self.settle();
		self.scene.groups.retain(|group| group.root != Some(root));
	}

	/// Notes that the editor deletes `entity`, and returns the handle to delete in the game, or `None` when the entity
	/// isn't one that a file or the editor placed. Next, bring it back with [`Self::source`] and [`Self::restored`].
	pub(super) fn delete(&mut self, entity: Handle) -> Option<Handle> {
		self.settle();
		self.scene.delete(entity)
	}

	/// Returns the deleted `entity` and those below it as a level writes them, unsaved changes included, parents first,
	/// so a level of them spawns them in that order. Reads the file with `read` when no save did since the deletion.
	pub(super) fn source(
		&mut self,
		entity: Handle,
		read: impl Fn(&LevelFile) -> Result<String, String>,
	) -> Result<Vec<Value>, String> {
		self.settle();
		self.scene.source(entity, &self.unsaved, read)
	}

	/// Notes that the deleted `entity` spawned again under `root`, as [`Self::source`] gave it. Returns the old and new
	/// handle of it and of each entity below it.
	pub(super) fn restored(&mut self, entity: Handle, root: Handle) -> Vec<(Handle, Handle)> {
		self.settle();
		let moves = self.scene.restored(entity, root);
		readdress(&mut self.unsaved, &moves);
		moves
	}

	/// Makes what the editor is yet to save, and the personal files, name the assets that `moved` by their new IDs. The
	/// shared levels name them so already. Fails with why a personal file still has an old one.
	pub(super) fn rename_assets(&mut self, moved: &[(String, String)]) -> Result<(), String> {
		self.settle();
		let members = self.scene.groups.iter_mut().flat_map(|group| &mut group.members);
		members.for_each(|member| rename_in(&mut member.source, moved));
		rename_assets(&mut self.unsaved, moved);
		// The level files may be gone from the scene, or not be in it yet, so the directory tells which there are.
		let mut folders = vec![self.personal.clone()];
		while let Some(folder) = folders.pop() {
			for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
				let path = entry.path();
				if path.is_dir() {
					folders.push(path);
				} else if path.extension().is_some_and(|extension| extension == "level")
					&& let Ok(text) = std::fs::read_to_string(&path)
					&& let Some(text) = with_new_ids("", &text, moved)
				{
					utils::file::write_atomically(&path, text.as_bytes()).map_err(|error| {
						format!(
							"The personal level '{}' still uses the asset's old name: {error}. The most likely cause is a file without write permission. Change the name in the file by hand.",
							path.display()
						)
					})?;
				}
			}
		}
		Ok(())
	}

	/// Waits for the save under way, and takes in how it ended.
	fn settle(&mut self) {
		let Some(writing) = self.writing.take() else {
			return;
		};
		let Ok(saved) = writing.join() else {
			self.outcome = Some(Outcome {
				failed: vec!["Saving failed, and its changes are lost. The most likely cause is a bug that the log reports as a panic. Report the bug, and restart the application to save again.".to_owned()],
				..Outcome::default()
			});
			return;
		};
		self.scene = saved.scene;
		// What the editor applied since comes after what the save held.
		let since = std::mem::replace(&mut self.unsaved, saved.unsaved);
		for operation in since {
			add_to_step(&mut self.unsaved, operation);
		}
		self.outcome = Some(saved.outcome);
	}
}

impl Drop for Saving {
	/// Waits for the save under way, so closing the application right after a save doesn't lose it.
	fn drop(&mut self) {
		self.settle();
	}
}

impl Group {
	/// Its entities as a level that holds only them writes them, `unsaved` changes included, parents first.
	fn sources(&self, unsaved: &[Operation]) -> Result<Vec<Value>, String> {
		let mut sources = Vec::with_capacity(self.members.len());
		for member in &self.members {
			let mut source = member.source.clone();
			for operation in unsaved.iter().filter(|operation| operation.entity == member.handle) {
				apply(&mut source, &operation.action)?;
			}
			sources.push(source);
		}
		// It spawns on its own, so its parent isn't there. The member keeps it for the file.
		if let Some(fields) = sources.first_mut().and_then(Value::as_object_mut) {
			fields.remove("parent");
		}
		Ok(sources)
	}

	/// Whether the next save has to add this group to the file at `level`, or remove some of it from there.
	fn differs(&self, level: usize) -> bool {
		let held = self.members.first().is_some_and(|member| member.place.is_some());
		(self.level == Some(level) && (self.unread.is_some() || held == self.deleted))
			|| self.members.iter().any(|member| member.leaves(self.deleted, level))
	}
}

impl Member {
	/// Whether a save can remove the entity from the file at `level`, which it left. Until the file it went to holds
	/// it, a failed save would lose it.
	fn leaves(&self, deleted: bool, level: usize) -> bool {
		(deleted || self.place.is_some()) && self.left.iter().any(|(left, _)| *left == level)
	}
}

impl SavedScene {
	fn add_spawn(&mut self, root: Handle, origin: LevelOrigin) {
		let level = self.level(LevelFile {
			id: origin.id.clone(),
			personal: false,
		});
		self.levels[level].spawns.push(Spawn {
			root,
			origin,
			live: true,
			order: None,
		});
	}

	/// The level that `file` is, which this adds when nothing came from it yet.
	fn level(&mut self, file: LevelFile) -> usize {
		let known = self.levels.iter().position(|level| level.file == file);
		known.unwrap_or_else(|| {
			self.levels.push(EditedLevel {
				file,
				spawns: Vec::new(),
				shown: None,
				places: None,
				removed: Vec::new(),
			});
			self.levels.len() - 1
		})
	}

	/// The shared level that `level` is or belongs to, or its `personal` file, if anything came from it yet.
	fn paired(&self, level: usize, personal: bool) -> Option<usize> {
		let id = &self.levels[level].file.id;
		(self.levels.iter()).position(|level| level.file.personal == personal && level.file.id == *id)
	}

	/// See [`Self::paired`]. Adds the level when nothing came from it yet.
	fn pair(&mut self, level: usize, personal: bool) -> usize {
		self.paired(level, personal).unwrap_or_else(|| {
			let id = self.levels[level].file.id.clone();
			self.level(LevelFile { id, personal })
		})
	}

	/// Whether the scene holds the shared level where its file puts it.
	fn stands(&self, level: usize) -> bool {
		self.levels[level].spawns.iter().any(|spawn| spawn.live && at_origin(spawn))
	}

	/// The level that takes what the editor places.
	fn current(&self) -> Option<usize> {
		(0..self.levels.len()).find(|&level| self.stands(level))
	}

	/// See [`Saving::whole`].
	fn whole(&self, entity: Handle) -> Handle {
		let holds = |group: &&Group| {
			let index = entity.id().checked_sub(group.members[0].handle.id() + 1);
			index.is_some_and(|index| index < group.parts)
		};
		self.groups.iter().find(holds).map_or(entity, |group| group.members[0].handle)
	}

	/// Reads a personal file into groups, one for each entity without a parent and those below it, unless that was done
	/// before. They have handles of their own until they spawn.
	fn load_personal(&mut self, level: usize, read: impl Fn(&LevelFile) -> Result<String, String>) -> Result<(), String> {
		if self.levels[level].places.is_some() {
			return Ok(());
		}
		let source = read(&self.levels[level].file)?;
		let text = LevelText::new(&source)?;
		let mut groups = Vec::new();
		for position in 0..text.entity_count() {
			if text.entity(position)?.get("parent").is_some() {
				continue;
			}
			let family = text.family(position)?.into_iter().map(|position| {
				Ok(Member {
					handle: Handle::new(),
					source: text.entity(position)?,
					place: Some(position),
					left: Vec::new(),
				})
			});
			groups.push(Group {
				level: Some(level),
				root: None,
				parts: 0,
				members: family.collect::<Result<_, String>>()?,
				unread: None,
				deleted: false,
			});
		}
		self.levels[level].places = Some(text.entity_count());
		// What was placed since the application started comes after what the file held.
		self.groups.splice(0..0, groups);
		Ok(())
	}

	/// See [`Saving::keep`].
	fn keep(
		&mut self,
		entity: Handle,
		personal: bool,
		read: impl Fn(&LevelFile) -> Result<String, String>,
	) -> Result<(), String> {
		const HOMELESS: &str = "The most likely cause is that no level file places it, such as an entity that game code creates. Place it with the editor instead.";
		let group = self.detach(entity).ok_or(HOMELESS)?;
		let from = self.groups[group].level.ok_or(HOMELESS)?;
		let to = self.pair(from, personal);
		if from == to {
			return Ok(());
		}
		// Leaving two files at once would add it back to one that still holds it.
		if (self.groups[group].members.iter()).any(|member| member.place.is_some() && !member.left.is_empty()) {
			return Err(
				"The most likely cause is that the last save couldn't remove it from the file it was in. Save again first."
					.to_owned(),
			);
		}
		if self.groups[group].unread.is_some() || self.groups[group].members.iter().any(|member| member.place.is_some()) {
			let source = read(&self.levels[from].file)?;
			let text = LevelText::new(&source)?;
			self.read(from, &text)?;
			// The entities that stay must not refer to those that go, which taking them out of the text checks.
			let removed = &self.levels[from].removed;
			let places = self.groups[group].members.iter().filter_map(|member| member.place);
			let positions: Vec<_> = places.map(|place| position(removed, place)).collect();
			text.with(&[], &positions, &[]).map_err(|_| SPLIT)?;
		}
		let members = &self.groups[group].members;
		// The entity went before its file was read, such as with its parent.
		if members.is_empty() || self.groups[group].unread.is_some() {
			return Err(HOMELESS.to_owned());
		}
		let ids: Vec<_> = members.iter().filter_map(|member| member.source.get("id")).collect();
		if members.iter().any(|member| refers_outside(&member.source, &ids)) {
			return Err(SPLIT.to_owned());
		}
		// Every entity of a personal file is known here. A save checks those of a shared one.
		let mut others = (self.groups.iter()).filter(|group| group.level == Some(to) && !group.deleted);
		if others.any(|group| (group.members.iter()).any(|member| member.source.get("id").is_some_and(|id| ids.contains(&id))))
		{
			return Err("The most likely cause is that another entity there has the same `id`. Change one of the two in its level file.".to_owned());
		}

		let moved = &mut self.groups[group];
		moved.level = Some(to);
		for member in &mut moved.members {
			match member.place.take() {
				Some(place) => member.left.push((from, place)),
				// No save came since it left, so it takes its place there again.
				None => {
					if let Some(back) = member.left.iter().position(|(level, _)| *level == to) {
						member.place = Some(member.left.remove(back).1);
					}
				}
			}
		}
		self.rejoin(group);
		Ok(())
	}

	/// Puts a `group` that came back to its level under what it was part of, so deleting that takes it along.
	fn rejoin(&mut self, group: usize) {
		let Group {
			level,
			root: None,
			members,
			..
		} = &self.groups[group]
		else {
			return;
		};
		let level = *level;
		let member = &members[0];
		// The level's own spawn still has it at this place.
		let spawned = level.zip(member.place).is_some_and(|(level, place)| {
			self.levels[level].spawns.iter().any(|spawn| {
				let index = spawn.origin.entity(spawn.root, member.handle);
				let order = spawn.order.as_ref().zip(index);
				spawn.live && order.is_some_and(|(order, index)| order[index as usize] == place)
			})
		});
		if spawned && members.iter().all(|member| member.left.is_empty()) {
			self.groups.remove(group);
			return;
		}
		let Some(parent) = member.source.get("parent") else {
			return;
		};
		let holds = |other: &Group| {
			other.level == level && !other.deleted && other.members.iter().any(|member| member.source.get("id") == Some(parent))
		};
		if let Some(other) = self.groups.iter().position(holds) {
			let members = std::mem::take(&mut self.groups[group].members);
			self.groups[other].members.extend(members);
			self.groups.remove(group);
		}
	}

	fn find(&self, entity: Handle) -> Option<Found> {
		for (group, held) in self.groups.iter().enumerate() {
			if let Some(member) = held.members.iter().position(|member| member.handle == entity) {
				return Some(Found::Member { group, member });
			}
		}
		self.levels.iter().enumerate().find_map(|(level, held)| {
			let mut spawns = held.spawns.iter().enumerate().filter(|(_, spawn)| at_origin(spawn));
			spawns.find_map(|(spawn, held)| {
				let index = held.origin.entity(held.root, entity)?;
				Some(Found::Spawned { level, spawn, index })
			})
		})
	}

	/// The group that `entity` leads.
	fn led_by(&mut self, entity: Handle) -> Option<&mut Group> {
		self.groups.iter_mut().find(|group| group.members[0].handle == entity)
	}

	/// See [`Saving::delete`].
	fn delete(&mut self, entity: Handle) -> Option<Handle> {
		let group = self.detach(entity)?;
		let group = &mut self.groups[group];
		group.deleted = true;
		Some(group.root.unwrap_or(entity))
	}

	/// The group that `entity` leads, which this makes of it and those below it when it's part of something larger.
	fn detach(&mut self, entity: Handle) -> Option<usize> {
		let (level, members, unread) = match self.find(entity)? {
			Found::Member { group, member: 0 } => return Some(group),
			// The entity leaves its group with the entities below it.
			Found::Member { group, member } => {
				let Group { level, members, .. } = &mut self.groups[group];
				let mut below = vec![members.remove(member)];
				let mut index = member;
				// Parents come first, so one pass finds every depth.
				while let Some(next) = members.get(index) {
					let parent = next.source.get("parent");
					if parent.is_some() && below.iter().any(|above| above.source.get("id") == parent) {
						below.push(members.remove(index));
					} else {
						index += 1;
					}
				}
				(*level, below, None)
			}
			Found::Spawned { level, spawn, index } => {
				let member = Member {
					handle: entity,
					source: Value::Null,
					place: None,
					left: Vec::new(),
				};
				(Some(level), vec![member], Some((spawn, index)))
			}
		};
		self.groups.push(Group {
			level,
			root: None,
			parts: 0,
			members,
			unread,
			deleted: false,
		});
		Some(self.groups.len() - 1)
	}

	/// See [`Saving::source`].
	fn source(
		&mut self,
		entity: Handle,
		unsaved: &[Operation],
		read: impl Fn(&LevelFile) -> Result<String, String>,
	) -> Result<Vec<Value>, String> {
		const GONE: &str = "The most likely cause is that its level's file no longer holds it. Place it again.";
		if let Some(Group {
			unread: Some(_),
			level: Some(level),
			..
		}) = self.led_by(entity)
		{
			let level = *level;
			let source = read(&self.levels[level].file)?;
			self.read(level, &LevelText::new(&source)?)?;
		}
		let group = self.led_by(entity).filter(|group| group.unread.is_none()).ok_or(GONE)?;
		group.sources(unsaved)
	}

	/// See [`Saving::restored`].
	fn restored(&mut self, entity: Handle, root: Handle) -> Vec<(Handle, Handle)> {
		let Some(group) = self.led_by(entity) else {
			return Vec::new();
		};
		// A placed prefab goes by its root.
		let by_root = group.root == Some(entity);
		group.root = Some(root);
		group.deleted = false;
		let mut moves = Vec::with_capacity(group.members.len());
		for (index, member) in (0..).zip(&mut group.members) {
			let new = if by_root {
				root
			} else {
				level_entity_handle_from_root(root, index)
			};
			moves.push((std::mem::replace(&mut member.handle, new), new));
		}
		moves
	}

	/// Learns from the level's `text` where its spawns' entities are in it, and what its deleted entities hold.
	fn read(&mut self, level: usize, text: &LevelText) -> Result<(), String> {
		let edited = &mut self.levels[level];
		let count = text.entity_count();
		let places = *edited.places.get_or_insert(count);
		if places - edited.removed.len() != count {
			return Err(CHANGED_OUTSIDE.to_owned());
		}
		for spawn in &mut edited.spawns {
			// A spawn with another count can't be told apart in the file, so it keeps no order, and changes to it fail.
			if spawn.order.is_none() && spawn.origin.entities as usize == count {
				let order = text.spawn_order()?;
				spawn.order = Some(order.into_iter().map(|position| place(&edited.removed, position)).collect());
			}
		}
		for index in 0..self.groups.len() {
			let group = &self.groups[index];
			let (Some((spawn, entity)), true) = (group.unread, group.level == Some(level)) else {
				continue;
			};
			let edited = &self.levels[level];
			let Spawn { root, order, .. } = &edited.spawns[spawn];
			let order = order.as_ref().ok_or(CHANGED_OUTSIDE)?;
			let entity = order[entity as usize];
			// What an earlier deletion took, or left in a group of its own, isn't this one's.
			let taken = |place: usize| {
				let holds = |group: &Group, member: &Member| {
					(group.level == Some(level) && member.place == Some(place)) || member.left.contains(&(level, place))
				};
				edited.removed.contains(&place)
					|| (self.groups.iter()).any(|group| group.members.iter().any(|member| holds(group, member)))
			};
			if taken(entity) {
				continue;
			}
			let mut members = Vec::new();
			for position in text.family(position(&edited.removed, entity))? {
				let place = place(&edited.removed, position);
				let index = order.iter().position(|&held| held == place);
				if let Some(index) = index.filter(|_| !taken(place)) {
					members.push(Member {
						handle: level_entity_handle_from_root(*root, index as u32),
						source: text.entity(position)?,
						place: Some(place),
						left: Vec::new(),
					});
				}
			}
			let group = &mut self.groups[index];
			group.members = members;
			group.unread = None;
		}
		Ok(())
	}

	/// Saves `operations`, what's applied since the last save, and what came and went since, into the files that
	/// `read` returns the text of and `write` replaces. A level that fails keeps its operations unsaved.
	fn save(
		mut self,
		operations: Vec<Operation>,
		mut unsavable: Vec<Handle>,
		read: impl Fn(&LevelFile) -> Result<String, String>,
		write: impl Fn(&LevelFile, &str) -> Result<(), String>,
	) -> Saved {
		let mut by_level = vec![Vec::new(); self.levels.len()];
		for operation in operations {
			match self.find(operation.entity) {
				Some(Found::Spawned { level, .. }) => by_level[level].push(operation),
				Some(Found::Member { group, member }) => match self.groups[group].level {
					Some(level) => by_level[level].push(operation),
					// No file takes it, but bringing it back after a deletion does.
					None => {
						if apply(&mut self.groups[group].members[member].source, &operation.action).is_err() {
							unsavable.push(operation.entity);
						}
					}
				},
				None => unsavable.push(operation.entity),
			}
		}
		let homeless = self.groups.iter().filter(|group| group.level.is_none() && !group.deleted);
		unsavable.extend(homeless.map(|group| group.members[0].handle));
		unsavable.sort_by_key(|entity| entity.id());
		unsavable.dedup();

		let mut unsaved = Vec::new();
		let mut outcome = Outcome {
			unsavable,
			..Outcome::default()
		};
		// Entities that change files are added to one before they're removed from the other, so an error between the two
		// can't lose them. The first pass adds, and the second removes what the first came too early for.
		let mut failed = vec![false; self.levels.len()];
		for level in (0..self.levels.len()).chain(0..self.levels.len()) {
			let operations = std::mem::take(&mut by_level[level]);
			if failed[level] || (operations.is_empty() && !self.groups.iter().any(|group| group.differs(level))) {
				continue;
			}
			// A save that fails partway leaves the scene as it was.
			let mut next = self.clone();
			let name = self.levels[level].file.to_string();
			match next.save_level(level, &operations, &read, &write) {
				Ok(written) => {
					self = next;
					if written && !outcome.saved.contains(&name) {
						outcome.saved.push(name);
					}
				}
				Err(error) => {
					outcome.failed.push(format!("The editor couldn't save {name}. {error}"));
					failed[level] = true;
					unsaved.extend(operations);
				}
			}
		}
		Saved {
			scene: self,
			unsaved,
			outcome,
		}
	}

	/// Saves `operations` and the groups of one level into its file. Returns whether that changed the file.
	fn save_level(
		&mut self,
		level: usize,
		operations: &[Operation],
		read: impl Fn(&LevelFile) -> Result<String, String>,
		write: impl Fn(&LevelFile, &str) -> Result<(), String>,
	) -> Result<bool, String> {
		let file = self.levels[level].file.clone();
		let source = read(&file)?;
		let text = LevelText::new(&source)?;
		self.read(level, &text)?;

		let removed = self.levels[level].removed.clone();
		let mut edits = Vec::<ComponentEdit>::new();
		for Operation { entity, action } in operations {
			let place = match self.find(*entity) {
				Some(Found::Member { group, member }) => {
					let group = &mut self.groups[group];
					let member = &mut group.members[member];
					if group.unread.is_none() {
						apply(&mut member.source, action)?;
					}
					member.place.filter(|_| !group.deleted)
				}
				Some(Found::Spawned { spawn, index, .. }) => {
					let order = self.levels[level].spawns[spawn].order.as_ref().ok_or(CHANGED_OUTSIDE)?;
					Some(order[index as usize])
				}
				None => None,
			};
			let (Some(place), Some(kind)) = (place, component(action)) else {
				continue;
			};
			if removed.contains(&place) {
				continue;
			}
			let entity = position(&removed, place);
			// Two spawns of one level can both have changed the entity, so a second change goes on top of the first.
			let earlier = edits.iter_mut().find(|edit| edit.entity == entity && edit.kind == kind);
			let authored = match &earlier {
				Some(earlier) => Some(earlier.payload.clone()),
				None => text.component(entity, kind)?,
			};
			let Some(payload) = changed(authored.as_ref(), action)? else {
				continue;
			};
			match earlier {
				Some(earlier) => earlier.payload = payload,
				None => edits.push(ComponentEdit {
					entity,
					kind: kind.to_owned(),
					payload,
				}),
			}
		}

		let (mut gone, mut added) = (Vec::new(), Vec::new());
		let places = self.levels[level].places.get_or_insert(text.entity_count());
		for group in &mut self.groups {
			for member in &mut group.members {
				if member.leaves(group.deleted, level) {
					gone.extend(member.left.extract_if(.., |(left, _)| *left == level).map(|(_, place)| place));
				}
				if group.level != Some(level) {
					continue;
				}
				if group.deleted {
					gone.extend(member.place.take());
				} else if member.place.is_none() {
					added.push(member.source.clone());
					member.place = Some(*places);
					*places += 1;
				}
			}
		}
		if edits.is_empty() && gone.is_empty() && added.is_empty() {
			return Ok(false);
		}
		// A parent that a save removed isn't there to belong to.
		let parents: Vec<_> = added.iter().filter_map(|entity| entity.get("id")).cloned().collect();
		if let Some(id) = parents.iter().filter_map(Value::as_str).find(|id| text.holds_id(id)) {
			return Err(format!(
				"The most likely cause is that another entity of the file has the `id` '{id}' of one that the save adds. Change one of the two."
			));
		}
		for entity in added.iter_mut().filter_map(Value::as_object_mut) {
			let held = |parent: &Value| parents.contains(parent) || parent.as_str().is_some_and(|id| text.holds_id(id));
			if entity.get("parent").is_some_and(|parent| !held(parent)) {
				entity.remove("parent");
			}
		}
		let positions: Vec<_> = gone.iter().map(|&place| position(&removed, place)).collect();
		write(&file, &text.with(&edits, &positions, &added)?)?;
		let removed = &mut self.levels[level].removed;
		removed.extend(gone);
		removed.sort_unstable();
		Ok(true)
	}
}

/// The place of the entity at `position` in the file, after saves removed the places `removed`, which are in order.
fn place(removed: &[usize], position: usize) -> usize {
	removed
		.iter()
		.fold(position, |place, &removed| place + usize::from(removed <= place))
}

/// The position in the file of the entity at `place`, after saves removed the places `removed`, which are in order.
fn position(removed: &[usize], place: usize) -> usize {
	place - removed.partition_point(|&removed| removed < place)
}

/// Whether the spawn's entities stand where its file says, so what moves one moves its file's transform alike.
fn at_origin(spawn: &Spawn) -> bool {
	spawn.origin.transform == Transform::identity()
}

/// Whether `value` holds an entity reference to an entity whose id isn't among `ids`, at any depth.
fn refers_outside(value: &Value, ids: &[&Value]) -> bool {
	match value {
		Value::Array(values) => values.iter().any(|value| refers_outside(value, ids)),
		Value::Object(fields) => {
			fields.get(ENTITY_REFERENCE).is_some_and(|id| !ids.contains(&id))
				|| fields.values().any(|value| refers_outside(value, ids))
		}
		_ => false,
	}
}

/// Adds `suffix` to the ID in each entity reference that `value` holds, at any depth.
fn extend_references(value: &mut Value, suffix: &str) {
	match value {
		Value::Array(values) => values.iter_mut().for_each(|value| extend_references(value, suffix)),
		Value::Object(fields) => {
			if let Some(Value::String(id)) = fields.get_mut(ENTITY_REFERENCE) {
				id.push_str(suffix);
			}
			fields.values_mut().for_each(|value| extend_references(value, suffix));
		}
		_ => {}
	}
}

/// The kind of the component `action` changes, or `None` when it changes none.
fn component(action: &Action) -> Option<&'static str> {
	match action {
		Action::Transform(_) => Some("transform"),
		Action::Setting { kind, .. } => Some(kind),
		Action::Spawn | Action::Delete | Action::Keep { .. } => None,
	}
}

/// Applies `action` to `entity`, an entity as a level file writes it.
fn apply(entity: &mut Value, action: &Action) -> Result<(), String> {
	if let Some(kind) = component(action)
		&& let Some(payload) = changed(entity.pointer(&format!("/components/{kind}")), action)?
	{
		entity["components"][kind] = payload;
	}
	Ok(())
}

/// Returns the payload `authored` of a component after `action`, or `None` when that changes nothing. What stays the
/// same keeps what was authored.
fn changed(authored: Option<&Value>, action: &Action) -> Result<Option<Value>, String> {
	match action {
		Action::Transform(delta) => moved(authored, *delta),
		Action::Setting { from, to, .. } => {
			let [from, to] = [from, to].map(|payload| shortened(payload.clone()));
			let mut payload = authored.unwrap_or(&from).clone();
			change(&mut payload, &from, &to);
			// A setting without a value is one the file doesn't have.
			if let Some(fields) = payload.as_object_mut() {
				let authored = |name: &str| authored.and_then(|authored| authored.get(name));
				fields.retain(|name, value| !value.is_null() || authored(name).is_some_and(Value::is_null));
			}
			Ok((from != to && Some(&payload) != authored).then_some(payload))
		}
		Action::Spawn | Action::Delete | Action::Keep { .. } => Ok(None),
	}
}

/// Returns `value` with each number written as people would: components hold `f32`s, whose `f64`s show digits nobody
/// set.
pub(super) fn shortened(value: Value) -> Value {
	match value {
		Value::Number(number) if number.is_f64() => number.as_f64().map(short).into(),
		Value::Array(values) => values.into_iter().map(shortened).collect(),
		Value::Object(fields) => fields.into_iter().map(|(name, value)| (name, shortened(value))).collect(),
		value => value,
	}
}

/// The `f64` with the shortest text that reads back as the `f32` in `number`.
fn short(number: f64) -> f64 {
	(number as f32).to_string().parse().unwrap_or(number)
}

/// Returns the `transform` payload `authored`, or the identity's, moved by `delta`, or `None` when that changes
/// nothing. Fields that stay the same keep what was authored.
fn moved(authored: Option<&Value>, delta: Delta) -> Result<Option<Value>, String> {
	let mut fields = authored.and_then(Value::as_object).cloned().unwrap_or_default();
	let from = Transform::deserialize(&Value::Object(fields.clone())).map_err(|error| {
		format!("The most likely cause is a `transform` the file holds that isn't valid: {error}. Fix it in the file.")
	})?;
	Ok(write_fields(&mut fields, &from, &delta.applied_to(&from)).then_some(Value::Object(fields)))
}

/// Returns `transform` as a level file writes it, without the fields that are the identity's.
pub(super) fn transform_payload(transform: &Transform) -> Value {
	let mut fields = Map::new();
	write_fields(&mut fields, &Transform::identity(), transform);
	Value::Object(fields)
}

/// Writes each field of `to` that differs from `from`'s into `fields`, and returns whether any did.
fn write_fields(fields: &mut Map<String, Value>, from: &Transform, to: &Transform) -> bool {
	const PLAIN: &str = "A transform serializes to objects of number arrays.";
	let [from, to] = [from, to].map(|transform| serde_json::to_value(transform).expect(PLAIN));
	let mut changed = false;
	for (name, to) in to.as_object().expect(PLAIN) {
		let numbers = |value: &Value| -> Vec<f64> { value.as_array().expect(PLAIN).iter().filter_map(Value::as_f64).collect() };
		let (from, to) = (numbers(&from[name]), numbers(to));
		let near = |sign: f64| from.iter().zip(&to).all(|(from, to)| (from - sign * to).abs() < TOLERANCE);
		// A quaternion and its negation are the same rotation.
		if near(1.0) || (name == "orientation" && near(-1.0)) {
			continue;
		}
		changed = true;
		fields.insert(name.clone(), to.into_iter().map(short).collect());
	}
	changed
}

impl EditorState {
	/// Starts saving what the editor changed into the levels it belongs to, on a thread of its own.
	pub(super) fn save_levels(&mut self, engine: &mut Engine<Shell>) {
		// A save under way holds changes this one would have to build on, and a rename changes the same files.
		if self.saving.writing.is_some() || self.preparing.renames() {
			engine
				.ctx_mut()
				.toasts
				.post(log::Level::Info, "Still saving. Save again once it's done.");
			return;
		}
		let inspector = self.inspector.clone();
		let scene = self.saving.scene.clone();
		let operations = std::mem::take(&mut self.saving.unsaved);
		let unsavable = std::mem::take(&mut self.saving.unsavable);
		let personal = self.saving.personal.clone();
		let write = move || {
			scene.save(
				operations,
				unsavable,
				|file| read_level(&inspector, &personal, file),
				|file, text| match file.personal {
					true => write_personal(&personal, file, text),
					false => inspector.write_source_asset(&file.id, text),
				},
			)
		};
		let thread = std::thread::Builder::new()
			.name("Editor save".to_owned())
			.spawn(write)
			.expect(
				"The editor couldn't start a thread to save. The most likely cause is a system out of threads. Close other applications.",
			);
		self.saving.writing = Some(thread);
	}
}

impl EditorRuntime {
	/// Takes in a save that finished since the last tick, and says in toasts which levels it wrote, which failed, and
	/// how many entities have changes no file can take.
	pub(super) fn finish_save(&mut self) {
		if self.state.saving.writing.as_ref().is_some_and(JoinHandle::is_finished) {
			self.state.saving.settle();
		}
		let Some(Outcome {
			saved,
			failed,
			unsavable,
		}) = self.state.saving.outcome.take()
		else {
			return;
		};
		for failure in &failed {
			toast_failure(&mut self.ui.engine, failure);
		}
		if !unsavable.is_empty() {
			toast_failure(
				&mut self.ui.engine,
				&format!(
					"Changes to {} entities weren't saved. The most likely cause is that no level file places them, such as a camera that game code creates or an entity of a prefab. Write them into the level file or the code by hand.",
					unsavable.len()
				),
			);
		}
		if !saved.is_empty() {
			let saved = format!("Saved {}.", saved.join(", "));
			self.ui.engine.ctx_mut().toasts.post(views::toasts::Tone::Done, &saved);
		} else if failed.is_empty() && unsavable.is_empty() {
			self.ui.engine.ctx_mut().toasts.post(log::Level::Info, "Nothing to save.");
		}
		// A failure left changes that opening a level would leave behind, and its toast says what to do.
		if let Some(id) = self.state.opening.take()
			&& failed.is_empty()
		{
			self.state.open_level(&mut self.ui.engine, &id);
		}
	}
}

/// Returns the text of the level `file`, whose personal files are in the directory `personal`.
fn read_level(inspector: &DefaultInspector, personal: &Path, file: &LevelFile) -> Result<String, String> {
	if file.personal {
		return read_personal(personal, file);
	}
	String::from_utf8(inspector.read_source_asset(&file.id)?)
		.map_err(|_| "The most likely cause is that the file isn't UTF-8 text. Save it as UTF-8.".to_owned())
}

/// Returns the path of a personal file in the directory `personal`, which an ID can't lead out of.
fn personal_path(personal: &Path, file: &LevelFile) -> Result<PathBuf, String> {
	let inside = (Path::new(&file.id).components()).all(|part| matches!(part, std::path::Component::Normal(_)));
	inside.then(|| personal.join(&file.id)).ok_or_else(|| {
		format!(
			"The most likely cause is that the level's ID '{}' isn't a path inside the assets folder. Move the level there.",
			file.id
		)
	})
}

/// Returns the text of a personal file, which is an empty level until a save creates it.
fn read_personal(personal: &Path, file: &LevelFile) -> Result<String, String> {
	let path = personal_path(personal, file)?;
	match std::fs::read_to_string(&path) {
		Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok("{\n\tentities: [],\n}\n".to_owned()),
		read => read.map_err(|error| {
			format!(
				"The file '{}' couldn't be read: {error}. The most likely cause is missing read permission, or text that isn't UTF-8. Give the application read access to the file, or save it as UTF-8. See {}",
				path.display(),
				crate::online_docs_url("reference/editor/personal-entities#invalid-files")
			)
		}),
	}
}

fn write_personal(personal: &Path, file: &LevelFile, text: &str) -> Result<(), String> {
	let path = personal_path(personal, file)?;
	utils::file::write_atomically(&path, text.as_bytes()).map_err(|error| {
		format!(
			"The file '{}' couldn't be written: {error}. The most likely cause is a directory without write permission. Give the application write access to the directory. See {}",
			path.display(),
			crate::online_docs_url("reference/editor/personal-entities#files")
		)
	})
}

#[cfg(test)]
mod tests {
	use std::cell::RefCell;

	use serde_json::json;

	use super::*;

	/// The scene holds this level, with `post` spawned first though the file holds it last.
	const LEVEL: &str = "{\n\tentities: [\n\t\t{ parent: \"post\", components: { transform: { position: [1, 0, 0] } } }, // sign\n\t\t{ id: \"post\" },\n\t],\n}\n";

	/// A lamp, and a switch below a box, which spawn in the file's order.
	const ROOM: &str = "{ entities: [\n\t{ components: { point_light: { color: { kelvin: 3000 }, blinds: 0.5 } } },\n\t{ id: 'box', components: { name: 'Box' } },\n\t{ id: 'switch', parent: 'box' },\n\t{},\n] }";

	/// The `Rig` struct is a level file, and the editor's scene that a spawn of it is in.
	struct Rig {
		saving: Saving,
		file: RefCell<String>,
		/// The personal file of the level.
		own: RefCell<String>,
		/// Whether writes to the personal file fail.
		locked: bool,
		root: Handle,
	}

	impl Rig {
		fn new(file: &str, transform: Transform) -> Self {
			let mut saving = Saving::default();
			let entities = LevelText::new(file).unwrap().entity_count() as u32;
			let root = Handle::run(entities + 1);
			let origin = LevelOrigin {
				id: "test.level".to_owned(),
				entities,
				transform,
			};
			saving.sync_origins(&[(root, origin)]);
			Self {
				saving,
				file: RefCell::new(file.to_owned()),
				own: RefCell::new("{ entities: [] }".to_owned()),
				locked: false,
				root,
			}
		}

		fn read(&self, file: &LevelFile) -> Result<String, String> {
			Ok(if file.personal { &self.own } else { &self.file }.borrow().clone())
		}

		/// Moves `entity` to the personal file, or back.
		fn keep(&mut self, entity: Handle, personal: bool) -> Result<(), String> {
			let texts = [self.file.borrow().clone(), self.own.borrow().clone()];
			self.saving
				.keep(entity, personal, |file| Ok(texts[usize::from(file.personal)].clone()))
		}

		/// The ids of the entities in the shared file and in the personal one.
		fn ids(&self) -> [Vec<String>; 2] {
			[&self.file, &self.own].map(|file| {
				let file = file.borrow();
				let text = LevelText::new(&file).unwrap();
				let id = |entity| text.entity(entity).unwrap()["id"].as_str().unwrap_or("-").to_owned();
				(0..text.entity_count()).map(id).collect()
			})
		}

		fn entity(&self, index: u32) -> Handle {
			level_entity_handle_from_root(self.root, index)
		}

		/// Saves as the save's thread and the frame after it do, and checks that the file still bakes.
		fn save(&mut self) -> Outcome {
			let scene = std::mem::take(&mut self.saving.scene);
			let operations = std::mem::take(&mut self.saving.unsaved);
			let unsavable = std::mem::take(&mut self.saving.unsavable);
			let write = |file: &LevelFile, text: &str| {
				if file.personal && self.locked {
					return Err("It's locked.".to_owned());
				}
				if file.personal { &self.own } else { &self.file }.replace(text.to_owned());
				Ok(())
			};
			let saved = scene.save(operations, unsavable, |file| self.read(file), write);
			self.saving.scene = saved.scene;
			self.saving.unsaved = saved.unsaved;
			LevelText::new(&self.file.borrow()).unwrap().spawn_order().unwrap();
			saved.outcome
		}

		/// Brings `entity` back under a new root, as the editor does, and returns its new handle.
		fn restore(&mut self, entity: Handle) -> (Vec<Value>, Vec<(Handle, Handle)>) {
			let source = self.saving.source(entity, |_| Ok(self.file.borrow().clone())).unwrap();
			let root = Handle::run(source.len() as u32 + 1);
			(source, self.saving.restored(entity, root))
		}

		fn entities(&self) -> Vec<Value> {
			let file = self.file.borrow();
			let text = LevelText::new(&file).unwrap();
			(0..text.entity_count()).map(|entity| text.entity(entity).unwrap()).collect()
		}

		fn wrote(&mut self) {
			let outcome = self.save();
			assert_eq!((outcome.saved.len(), outcome.failed.len()), (1, 0), "{outcome:?}");
		}
	}

	fn moved_by(entity: Handle, offset: [f32; 3]) -> Operation {
		let [x, y, z] = offset;
		Operation {
			entity,
			action: Action::Transform(Delta::between(
				&Transform::identity(),
				&Transform::from_position(Point::new(x, y, z)),
			)),
		}
	}

	#[test]
	fn a_save_adds_what_the_editor_did_to_the_entity_its_file_holds() {
		let mut rig = Rig::new(LEVEL, Transform::identity());
		let sign = rig.entity(1);
		rig.saving.record(moved_by(sign, [0.1, 0.0, 0.0]));
		rig.saving.record(moved_by(sign, [0.0, 2.0, 0.0]));
		rig.wrote();
		assert_eq!(
			*rig.file.borrow(),
			LEVEL.replace("{ position: [1, 0, 0] }", r#"{ "position": [1.1, 2.0, 0.0] }"#)
		);

		// Undoing past the save takes the file back; a change and its undo between saves leave it alone.
		rig.saving.record(-moved_by(sign, [0.0, 2.0, 0.0]));
		rig.wrote();
		assert!(rig.file.borrow().contains(r#"{ "position": [1.1, 0.0, 0.0] }"#));
		let before = rig.file.borrow().clone();
		rig.saving.record(moved_by(sign, [0.3, 0.7, 0.0]));
		rig.saving.record(-moved_by(sign, [0.3, 0.7, 0.0]));
		assert_eq!(rig.save(), Outcome::default());
		assert_eq!(*rig.file.borrow(), before);
	}

	#[test]
	fn names_and_settings_change_only_what_the_edit_did() {
		let mut rig = Rig::new(ROOM, Transform::identity());
		let light =
			|kelvin: f32, far: Option<f32>| json!({ "color": { "kelvin": kelvin }, "blinds": 0.5f32, "shadow_far": far });
		let lamp = Operation {
			entity: rig.entity(0),
			action: Action::Setting {
				kind: "point_light",
				from: light(3000.0, None),
				to: light(4000.5, Some(0.3)),
			},
		};
		let name = Operation {
			entity: rig.entity(1),
			action: Action::Setting {
				kind: "name",
				from: json!("Box"),
				to: json!("Crate"),
			},
		};
		rig.saving.record(lamp.clone());
		rig.saving.record(name);
		rig.wrote();
		let expected = json!({ "color": { "kelvin": 4000.5 }, "blinds": 0.5, "shadow_far": 0.3 });
		assert_eq!(rig.entities()[0]["components"]["point_light"], expected);
		assert_eq!(rig.entities()[1]["components"]["name"], "Crate");

		rig.saving.record(-lamp);
		rig.wrote();
		assert_eq!(
			rig.entities()[0]["components"]["point_light"],
			json!({ "color": { "kelvin": 3000.0 }, "blinds": 0.5 }),
			"an unset field leaves the file"
		);
	}

	#[test]
	fn a_deleted_entity_leaves_the_file_with_those_below_it() {
		let mut rig = Rig::new(ROOM, Transform::identity());
		let (block, last) = (rig.entity(1), rig.entity(3));
		assert_eq!(rig.saving.delete(block), Some(block));
		rig.wrote();
		assert_eq!(rig.entities().len(), 2);
		// The scene still finds the entity that moved up in the file.
		rig.saving.record(moved_by(last, [1.0, 0.0, 0.0]));
		rig.wrote();
		assert_eq!(
			rig.entities()[1]["components"]["transform"]["position"],
			json!([1.0, 0.0, 0.0])
		);

		// Bringing it back after the save adds it, and the one below it, at the end.
		let (source, moves) = rig.restore(block);
		assert_eq!((source.len(), moves[0].0), (2, block));
		rig.wrote();
		let ids: Vec<_> = rig.entities().iter().map(|entity| entity.get("id").cloned()).collect();
		assert_eq!(ids, [None, None, Some(json!("box")), Some(json!("switch"))]);
		assert_eq!(rig.save(), Outcome::default());
	}

	#[test]
	fn an_entity_brought_back_before_a_save_keeps_its_place_and_its_changes() {
		let mut rig = Rig::new(ROOM, Transform::identity());
		let (block, switch) = (rig.entity(1), rig.entity(2));
		rig.saving.record(moved_by(switch, [0.0, 3.0, 0.0]));
		rig.saving.delete(block);
		let (source, moves) = rig.restore(block);
		assert_eq!(source[1]["components"]["transform"]["position"], json!([0.0, 3.0, 0.0]));
		rig.saving.record(moved_by(moves[1].1, [0.0, 1.0, 0.0]));
		rig.wrote();
		let entities = rig.entities();
		assert_eq!((entities.len(), &entities[2]["id"]), (4, &json!("switch")));
		assert_eq!(entities[2]["components"]["transform"]["position"], json!([0.0, 4.0, 0.0]));
	}

	#[test]
	fn deletions_come_back_one_by_one_in_the_order_undo_takes_them() {
		let mut rig = Rig::new(ROOM, Transform::identity());
		let (block, switch) = (rig.entity(1), rig.entity(2));
		rig.saving.delete(switch);
		rig.saving.delete(block);
		rig.wrote();
		assert_eq!(rig.entities().len(), 2);
		assert_eq!(rig.restore(block).0.len(), 1, "the switch was deleted before it");
		let (source, _) = rig.restore(switch);
		assert_eq!(source, [json!({ "id": "switch" })], "it spawns without its parent");
		rig.wrote();
		assert!(rig.entities().contains(&json!({ "id": "switch", "parent": "box" })));

		// Deleting what came back takes it out again.
		let again = rig.saving.scene.groups[0].members[0].handle;
		assert!(rig.saving.delete(again).is_some());
		rig.wrote();
		assert_eq!(rig.entities().len(), 3);
	}

	#[test]
	fn a_placed_entity_is_added_where_it_stands_and_then_changed_in_place() {
		let mut rig = Rig::new(LEVEL, Transform::identity());
		let root = Handle::run(2);
		let entity = level_entity_handle_from_root(root, 0);
		rig.saving.place(
			root,
			entity,
			vec![json!({ "components": { "name": "crate", "transform": {} } })],
			false,
		);
		rig.saving.record(moved_by(entity, [5.0, 0.0, 0.0]));
		rig.wrote();
		rig.saving.record(moved_by(entity, [1.0, 0.0, 0.0]));
		rig.wrote();
		assert_eq!(rig.entities().len(), 3, "it's added once");
		assert_eq!(
			rig.entities()[2],
			json!({ "components": { "name": "crate", "transform": { "position": [6.0, 0.0, 0.0] } } })
		);
		assert!(
			rig.file.borrow().starts_with(&LEVEL[..LEVEL.len() - 5]),
			"the rest keeps its text"
		);
	}

	#[test]
	fn a_placed_entity_deleted_before_a_save_never_reaches_the_file() {
		let mut rig = Rig::new(LEVEL, Transform::identity());
		let root = Handle::run(2);
		let entity = level_entity_handle_from_root(root, 0);
		rig.saving.place(root, entity, vec![json!({ "components": {} })], false);
		rig.saving.record(moved_by(entity, [1.0, 0.0, 0.0]));
		assert_eq!(rig.saving.delete(entity), Some(root));
		assert_eq!(rig.save(), Outcome::default());
		assert_eq!(*rig.file.borrow(), LEVEL);
		// It comes back where it stood.
		let (source, _) = rig.restore(entity);
		assert_eq!(source[0]["components"]["transform"]["position"], json!([1.0, 0.0, 0.0]));
	}

	#[test]
	fn a_failed_save_keeps_the_changes_for_the_next_one() {
		let mut rig = Rig::new(ROOM, Transform::identity());
		let (lamp, block) = (rig.entity(0), rig.entity(1));
		rig.saving.record(moved_by(lamp, [1.0, 0.0, 0.0]));
		rig.saving.delete(block);
		let file = rig.file.replace("{ entities: [] }".to_owned());
		assert_eq!(rig.save().failed.len(), 1);
		assert_eq!(*rig.file.borrow(), "{ entities: [] }");
		rig.file.replace(file);
		rig.saving.record(moved_by(lamp, [1.0, 0.0, 0.0]));
		rig.wrote();
		assert_eq!(rig.entities().len(), 2);
		assert_eq!(
			rig.entities()[0]["components"]["transform"]["position"],
			json!([2.0, 0.0, 0.0])
		);
	}

	#[test]
	fn what_no_file_can_take_is_reported_and_not_saved() {
		// The level stands away from where its file puts it, so its transforms aren't the file's.
		let mut rig = Rig::new(LEVEL, Transform::from_position(Point::new(9.0, 0.0, 0.0)));
		let entity = rig.entity(0);
		let root = Handle::run(2);
		let placed = level_entity_handle_from_root(root, 0);
		rig.saving.record(moved_by(entity, [1.0, 0.0, 0.0]));
		rig.saving.place(root, placed, vec![json!({})], false);
		assert_eq!(rig.saving.delete(entity), None);
		let outcome = rig.save();
		assert_eq!(outcome.unsavable, [entity, placed]);
		assert!(outcome.saved.is_empty());
	}

	#[test]
	fn an_entity_kept_for_oneself_changes_files_with_those_below_it() {
		let mut rig = Rig::new(ROOM, Transform::identity());
		let (block, switch) = (rig.entity(1), rig.entity(2));
		rig.saving.record(moved_by(switch, [0.0, 3.0, 0.0]));
		rig.keep(block, true).unwrap();
		assert_eq!(
			[block, switch, rig.entity(0)].map(|entity| rig.saving.keeps(entity)),
			[Some(true), Some(true), Some(false)]
		);
		assert_eq!(rig.save().saved.len(), 2);
		assert_eq!(rig.ids(), [vec!["-", "-"], vec!["box", "switch"]]);
		assert!(rig.own.borrow().contains("3.0"), "unsaved changes go along");

		// Changes reach the file it's in now, and it goes back the same way.
		rig.saving.record(moved_by(block, [7.0, 0.0, 0.0]));
		assert_eq!(rig.save().saved, ["your personal entities of test.level"]);
		assert!(rig.own.borrow().contains("7.0"));
		rig.keep(block, false).unwrap();
		assert_eq!(rig.save().saved.len(), 2);
		assert_eq!(rig.ids(), [vec!["-", "-", "box", "switch"], vec![]]);
		assert_eq!(rig.save(), Outcome::default());
	}

	#[test]
	fn an_entity_taken_back_before_a_save_changes_neither_file() {
		let mut rig = Rig::new(ROOM, Transform::identity());
		let (block, switch) = (rig.entity(1), rig.entity(2));
		for entity in [block, switch] {
			rig.keep(entity, true).unwrap();
			rig.keep(entity, false).unwrap();
			assert_eq!(rig.save(), Outcome::default());
			assert_eq!(*rig.file.borrow(), ROOM);
		}
		// What it was part of still takes it along.
		rig.saving.delete(block);
		rig.wrote();
		assert_eq!(rig.ids()[0], ["-", "-"]);
	}

	#[test]
	fn a_file_that_cant_take_an_entity_leaves_it_in_the_other() {
		let mut rig = Rig::new(ROOM, Transform::identity());
		rig.keep(rig.entity(1), true).unwrap();
		rig.locked = true;
		assert_eq!(rig.save().failed.len(), 1);
		assert_eq!(*rig.file.borrow(), ROOM);
		rig.locked = false;
		assert_eq!(rig.save().saved.len(), 2);
		assert_eq!(rig.ids(), [vec!["-", "-"], vec!["box", "switch"]]);
	}

	#[test]
	fn an_entity_deleted_after_it_changed_files_is_in_neither() {
		let mut rig = Rig::new(ROOM, Transform::identity());
		let block = rig.entity(1);
		rig.keep(block, true).unwrap();
		rig.saving.delete(block);
		rig.wrote();
		assert_eq!(rig.ids(), [vec!["-", "-"], vec![]]);
	}

	#[test]
	fn a_reference_never_points_from_one_file_into_the_other() {
		const HINGED: &str = "{ entities: [ { id: 'a' }, { id: 'b' }, { components: { hinge: { first: { $entity: 'a' }, second: { $entity: 'b' } } } } ] }";
		let mut rig = Rig::new(HINGED, Transform::identity());
		for index in [0, 2] {
			assert!(rig.keep(rig.entity(index), true).is_err(), "entity {index}");
			assert_eq!(rig.saving.keeps(rig.entity(index)), Some(false));
		}
		assert_eq!(rig.save(), Outcome::default());
	}

	#[test]
	fn a_copy_takes_along_what_is_below_it_under_ids_of_its_own() {
		const DOOR: &str = "{ entities: [\n\t{ id: 'post', components: { mesh: { box: {} } } },\n\t{ id: 'door', parent: 'post' },\n\t{ parent: 'post', components: { hinge: { first: { $entity: 'post' }, second: { $entity: 'door' } } } },\n] }";
		let mut rig = Rig::new(DOOR, Transform::identity());
		let [post, hinge] = [0, 2].map(|index| rig.entity(index));
		rig.saving.record(moved_by(post, [1.0, 0.0, 0.0]));
		let read = |_: &LevelFile| Ok(DOOR.to_owned());

		assert!(rig.saving.copy(hinge, read).is_err(), "a hinge alone has no bodies");
		let copied = rig.saving.copy(post, read).unwrap();
		assert_eq!(copied.entities, [0, 1, 2].map(|index| rig.entity(index)));
		// Each copy has its own IDs, though none has spawned yet.
		for id in ["post_2", "post_3"] {
			let mut sources = copied.sources.clone();
			rig.saving.name_copy(&mut sources, false, read).unwrap();
			let door = id.replace("post", "door");
			assert_eq!(
				sources,
				[
					json!({ "id": id, "components": { "mesh": { "box": {} }, "transform": { "position": [1.0, 0.0, 0.0] } } }),
					json!({ "id": door, "parent": id }),
					json!({ "parent": id, "components": { "hinge": { "first": { "$entity": id }, "second": { "$entity": door } } } }),
				]
			);
			let root = Handle::run(4);
			rig.saving.place(root, level_entity_handle_from_root(root, 0), sources, false);
		}
		rig.wrote();
		assert_eq!(rig.entities().len(), 9, "the originals stay beside both copies");
	}

	#[test]
	fn what_is_placed_goes_where_it_was_asked_to() {
		let mut rig = Rig::new(LEVEL, Transform::identity());
		for (id, personal) in [("mine", true), ("ours", false)] {
			let root = Handle::run(2);
			let entity = level_entity_handle_from_root(root, 0);
			rig.saving.place(root, entity, vec![json!({ "id": id })], personal);
			assert_eq!(rig.saving.keeps(entity), Some(personal));
		}
		assert_eq!(rig.save().saved.len(), 2);
		assert_eq!(rig.ids(), [vec!["-", "post", "ours"], vec!["mine"]]);
		assert_eq!(rig.saving.keeps(Handle::new()), None, "no file holds what the game made");
	}
}
