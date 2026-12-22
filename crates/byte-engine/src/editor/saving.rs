//! Saves what the editor changed into the `.level` files the scene was spawned from.
//!
//! What's unsaved is the sum of every [`Operation`] the editor applied since the last save, edits, undos, and redos
//! alike, so nothing but the editor's own changes reaches a file. A save adds each entity's sum to what its file holds,
//! off the frame. The rules are specified in
//! [History management](/docs/reference/editor/history-management#saving).

use std::thread::JoinHandle;

use resource_management::asset::handler::implementations::models::level::edit::{ComponentEdit, LevelText};
use serde::Deserialize as _;
use serde_json::{Map, Value};

use super::interaction::history::{Action, Delta, Operation, add_to_step, change, readdress};
use super::*;
use crate::gameplay::level::LevelOrigin;

/// How far a number of a transform may drift from its file's before a save writes it. Adding a change and its undo
/// leaves less than this.
const TOLERANCE: f64 = 1e-4;

/// The `Saving` struct keeps what the editor changed since the last save, and the levels it can save it into.
pub(super) struct Saving {
	origins: DefaultListener<CreateMessage<LevelOrigin>>,
	deletions: DefaultListener<DeleteMessage>,
	/// Empty while a save is under way, whose thread has it.
	scene: SavedScene,
	/// The sum of the operations applied since the last save, one per component.
	unsaved: Vec<Operation>,
	/// The entities with a change since the last save that no level file can take.
	unsavable: Vec<Handle>,
	/// The save under way.
	writing: Option<JoinHandle<Saved>>,
	/// How the last save ended, until the editor says so.
	outcome: Option<Outcome>,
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

/// The `EditedLevel` struct is a `.level` file that entities of the scene came from.
///
/// Its entities go by *place*: their position in the file, counted as if saves only ever added entities. A place stays
/// right when a save removes others.
#[derive(Clone)]
struct EditedLevel {
	id: String,
	spawns: Vec<Spawn>,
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
	/// The root of the spawn that holds only this group; none while it's part of its level's spawn.
	root: Option<Handle>,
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

impl Saving {
	/// Follows the levels that spawn into `app`'s world from now on.
	pub(super) fn new(app: &GraphicsApplication) -> Self {
		Self::following(
			app.world().factory::<LevelOrigin>().listener(),
			app.world().channel::<DeleteMessage>().listener(),
		)
	}

	fn following(origins: DefaultListener<CreateMessage<LevelOrigin>>, deletions: DefaultListener<DeleteMessage>) -> Self {
		Self {
			origins,
			deletions,
			scene: SavedScene::default(),
			unsaved: Vec::new(),
			unsavable: Vec::new(),
			writing: None,
			outcome: None,
		}
	}

	/// Takes in the levels that spawned and went since the last call, unless a save is under way.
	pub(super) fn follow(&mut self) {
		if self.writing.is_some() {
			return;
		}
		while let Some(origin) = self.origins.read() {
			// Levels made in memory, such as those the editor places meshes with, have no file. Neither has a level's cell.
			if origin.data().id.ends_with(".level") {
				self.scene.add_spawn(origin.handle(), origin.data().clone());
			}
		}
		while let Some(deletion) = self.deletions.read() {
			for spawn in self.scene.levels.iter_mut().flat_map(|level| &mut level.spawns) {
				spawn.live &= spawn.root != *deletion.handle();
			}
		}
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
	/// `handle` is the spawned entity, or `root` for a prefab, and `source` the entity as a level file writes it.
	pub(super) fn place(&mut self, root: Handle, handle: Handle, source: Value) {
		self.settle();
		let current = |level: &EditedLevel| level.spawns.iter().any(|spawn| spawn.live && at_origin(spawn));
		self.scene.groups.push(Group {
			level: self.scene.levels.iter().position(current),
			root: Some(root),
			members: vec![Member {
				handle,
				source,
				place: None,
			}],
			unread: None,
			deleted: false,
		});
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
		read: impl Fn(&str) -> Result<String, String>,
	) -> Result<Vec<Value>, String> {
		self.settle();
		self.scene.source(entity, &self.unsaved, read)
	}

	/// Notes that the deleted `entity` spawned again under `root`, as [`Self::source`] gave it. Returns the old and new
	/// handle of it and of each entity below it.
	pub(super) fn restored(&mut self, entity: Handle, root: Handle) -> Vec<(Handle, Handle)> {
		let moves = self.scene.restored(entity, root);
		readdress(&mut self.unsaved, &moves);
		moves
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

impl SavedScene {
	fn add_spawn(&mut self, root: Handle, origin: LevelOrigin) {
		let known = self.levels.iter().position(|level| level.id == origin.id);
		let level = known.unwrap_or_else(|| {
			self.levels.push(EditedLevel {
				id: origin.id.clone(),
				spawns: Vec::new(),
				places: None,
				removed: Vec::new(),
			});
			self.levels.len() - 1
		});
		self.levels[level].spawns.push(Spawn {
			root,
			origin,
			live: true,
			order: None,
		});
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
		let (level, members, unread) = match self.find(entity)? {
			Found::Member { group, member: 0 } => {
				let group = &mut self.groups[group];
				group.deleted = true;
				return Some(group.root.unwrap_or(entity));
			}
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
				};
				(Some(level), vec![member], Some((spawn, index)))
			}
		};
		self.groups.push(Group {
			level,
			root: None,
			members,
			unread,
			deleted: true,
		});
		Some(entity)
	}

	/// See [`Saving::source`].
	fn source(
		&mut self,
		entity: Handle,
		unsaved: &[Operation],
		read: impl Fn(&str) -> Result<String, String>,
	) -> Result<Vec<Value>, String> {
		const GONE: &str = "The most likely cause is that its level's file no longer holds it. Place it again.";
		if let Some(Group {
			unread: Some(_),
			level: Some(level),
			..
		}) = self.led_by(entity)
		{
			let level = *level;
			let source = read(&self.levels[level].id)?;
			self.read(level, &LevelText::new(&source)?)?;
		}
		let group = self.led_by(entity).filter(|group| group.unread.is_none()).ok_or(GONE)?;
		let mut sources = Vec::with_capacity(group.members.len());
		for member in &group.members {
			let mut source = member.source.clone();
			for operation in unsaved.iter().filter(|operation| operation.entity == member.handle) {
				apply(&mut source, &operation.action)?;
			}
			sources.push(source);
		}
		// It spawns on its own, so its parent isn't there. The member keeps it for the file.
		if let Some(fields) = sources[0].as_object_mut() {
			fields.remove("parent");
		}
		Ok(sources)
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
				let mut members = self.groups.iter().filter(|group| group.level == Some(level));
				edited.removed.contains(&place)
					|| members.any(|group| group.members.iter().any(|member| member.place == Some(place)))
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
		read: impl Fn(&str) -> Result<String, String>,
		write: impl Fn(&str, &str) -> Result<(), String>,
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
		for (level, operations) in by_level.into_iter().enumerate() {
			let differs = |group: &Group| {
				let held = group.members[0].place.is_some();
				group.level == Some(level) && (group.unread.is_some() || held == group.deleted)
			};
			if operations.is_empty() && !self.groups.iter().any(differs) {
				continue;
			}
			// A save that fails partway leaves the scene as it was.
			let mut next = self.clone();
			let id = self.levels[level].id.clone();
			match next.save_level(level, &operations, &read, &write) {
				Ok(written) => {
					self = next;
					if written {
						outcome.saved.push(id);
					}
				}
				Err(error) => {
					outcome.failed.push(format!("The editor couldn't save '{id}'. {error}"));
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
		read: impl Fn(&str) -> Result<String, String>,
		write: impl Fn(&str, &str) -> Result<(), String>,
	) -> Result<bool, String> {
		let id = self.levels[level].id.clone();
		let source = read(&id)?;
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
		for group in self.groups.iter_mut().filter(|group| group.level == Some(level)) {
			for member in &mut group.members {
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
		for entity in added.iter_mut().filter_map(Value::as_object_mut) {
			let held = |parent: &Value| parents.contains(parent) || parent.as_str().is_some_and(|id| text.holds_id(id));
			if entity.get("parent").is_some_and(|parent| !held(parent)) {
				entity.remove("parent");
			}
		}
		let positions: Vec<_> = gone.iter().map(|&place| position(&removed, place)).collect();
		write(&id, &text.with(&edits, &positions, &added)?)?;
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

/// The kind of the component `action` changes, or `None` when it brings or takes an entity.
fn component(action: &Action) -> Option<&'static str> {
	match action {
		Action::Transform(_) => Some("transform"),
		Action::Setting { kind, .. } => Some(kind),
		Action::Spawn | Action::Delete => None,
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
		Action::Spawn | Action::Delete => Ok(None),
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
	pub(super) fn save_levels(&mut self, engine: &mut Engine<Shell>, app: &GraphicsApplication) {
		// A save under way holds changes this one would have to build on.
		if self.saving.writing.is_some() {
			engine
				.ctx_mut()
				.toasts
				.post(log::Level::Info, "Still saving. Save again once it's done.");
			return;
		}
		let inspector = app.inspector().clone();
		let scene = std::mem::take(&mut self.saving.scene);
		let operations = std::mem::take(&mut self.saving.unsaved);
		let unsavable = std::mem::take(&mut self.saving.unsavable);
		let write = move || {
			scene.save(
				operations,
				unsavable,
				|id| read_level(&inspector, id),
				|id, text| inspector.write_source_asset(id, text),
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

impl Editor {
	/// Takes in a save that finished since the last frame, and says in toasts which levels it wrote, which failed, and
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
			self.ui.engine.ctx_mut().toasts.post(log::Level::Info, &saved);
		} else if failed.is_empty() && unsavable.is_empty() {
			self.ui.engine.ctx_mut().toasts.post(log::Level::Info, "Nothing to save.");
		}
	}
}

/// Returns the text of the level source `id`.
pub(super) fn read_level(inspector: &crate::inspector::DefaultInspector, id: &str) -> Result<String, String> {
	String::from_utf8(inspector.read_source_asset(id)?)
		.map_err(|_| "The most likely cause is that the file isn't UTF-8 text. Save it as UTF-8.".to_owned())
}

#[cfg(test)]
mod tests {
	use std::cell::RefCell;

	use serde_json::json;

	use super::*;
	use crate::core::messaging::message_bus::MessageScope;

	/// The scene holds this level, with `post` spawned first though the file holds it last.
	const LEVEL: &str = "{\n\tentities: [\n\t\t{ parent: \"post\", components: { transform: { position: [1, 0, 0] } } }, // sign\n\t\t{ id: \"post\" },\n\t],\n}\n";

	/// A lamp, and a switch below a box, which spawn in the file's order.
	const ROOM: &str = "{ entities: [\n\t{ components: { point_light: { color: { kelvin: 3000 }, blinds: 0.5 } } },\n\t{ id: 'box', components: { name: 'Box' } },\n\t{ id: 'switch', parent: 'box' },\n\t{},\n] }";

	/// The `Rig` struct is a level file, and the editor's scene that a spawn of it is in.
	struct Rig {
		saving: Saving,
		file: RefCell<String>,
		root: Handle,
	}

	impl Rig {
		fn new(file: &str, transform: Transform) -> Self {
			let world = MessageScope::standalone("world");
			let mut saving = Saving::following(
				world.factory::<LevelOrigin>().listener(),
				world.channel::<DeleteMessage>().listener(),
			);
			let entities = LevelText::new(file).unwrap().entity_count() as u32;
			let root = Handle::run(entities + 1);
			let origin = LevelOrigin {
				id: "test.level".to_owned(),
				entities,
				transform,
			};
			world.factory::<LevelOrigin>().derive(root, origin);
			saving.follow();
			Self {
				saving,
				file: RefCell::new(file.to_owned()),
				root,
			}
		}

		fn entity(&self, index: u32) -> Handle {
			level_entity_handle_from_root(self.root, index)
		}

		/// Saves as the save's thread and the frame after it do, and checks that the file still bakes.
		fn save(&mut self) -> Outcome {
			let scene = std::mem::take(&mut self.saving.scene);
			let operations = std::mem::take(&mut self.saving.unsaved);
			let unsavable = std::mem::take(&mut self.saving.unsavable);
			let write = |_: &str, text: &str| {
				self.file.replace(text.to_owned());
				Ok(())
			};
			let saved = scene.save(operations, unsavable, |_| Ok(self.file.borrow().clone()), write);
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
		rig.saving
			.place(root, entity, json!({ "components": { "name": "crate", "transform": {} } }));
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
		rig.saving.place(root, entity, json!({ "components": {} }));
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
		rig.saving.place(root, placed, json!({}));
		assert_eq!(rig.saving.delete(entity), None);
		let outcome = rig.save();
		assert_eq!(outcome.unsavable, [entity, placed]);
		assert!(outcome.saved.is_empty());
	}
}
