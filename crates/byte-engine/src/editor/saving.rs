//! Saves what the editor changed into the `.level` files the scene was spawned from.
//!
//! What's unsaved is the sum of every [`Operation`] the editor applied since the last save, edits, undos, and redos
//! alike, so nothing but the editor's own changes reaches a file. A save adds each entity's sum to the transform its
//! file holds, off the frame. The rules are specified in
//! [History management](/docs/reference/editor/history-management#saving).

use std::thread::JoinHandle;

use resource_management::asset::handler::implementations::models::level::edit::{ComponentEdit, LevelText};
use serde::Deserialize as _;
use serde_json::{Map, Value};

use super::interaction::history::{Delta, Operation, add_to_step};
use super::*;
use crate::core::messaging::message::DeleteMessage;
use crate::gameplay::level::LevelOrigin;

/// How far a number of a transform may drift from its file's before a save writes it. Adding a change and its undo
/// leaves less than this.
const TOLERANCE: f64 = 1e-4;

/// The `Saving` struct keeps what the editor changed since the last save, and the levels it can save it into.
pub(super) struct Saving {
	origins: DefaultListener<CreateMessage<LevelOrigin>>,
	deletions: DefaultListener<DeleteMessage>,
	/// The levels the game spawned from files, in the order they first spawned.
	levels: Vec<EditedLevel>,
	/// The sum of the operations applied since the last save, one per entity.
	unsaved: Vec<Operation>,
	/// The entities with a change since the last save that no level file can take yet, such as a new name.
	unsavable: Vec<Handle>,
	/// The save under way.
	writing: Option<Writing>,
}

/// A save under way on a thread of its own, which returns each level's changes and whether its file took them.
type Writing = JoinHandle<Vec<(Changes, Result<(), String>)>>;

/// The `EditedLevel` struct is a `.level` file that entities of the scene came from.
struct EditedLevel {
	id: String,
	/// How many entities the file holds.
	entities: usize,
	/// Each spawn of it, by its root.
	spawns: Vec<Spawn>,
	/// The entities the editor placed in it, in the order they were placed.
	placed: Vec<Placed>,
}

/// The `Spawn` struct is one spawn of an edited level.
struct Spawn {
	root: Handle,
	origin: LevelOrigin,
	/// Whether the game hasn't deleted it.
	live: bool,
}

/// The `Placed` struct is an entity the editor added to a level.
struct Placed {
	/// The root of the spawn that shows it.
	root: Handle,
	/// The entity whose transform is the one the file holds; none for a prefab, whose spawned entities don't follow it.
	entity: Option<Handle>,
	/// The entity as a level file writes it.
	source: Value,
	/// Its position in the file, once a save wrote it.
	position: Option<usize>,
}

/// The `Place` enum says where an entity is in its level's file.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
	/// The entity that spawns at this index.
	Spawned(u32),
	/// The entity at this position in the file.
	Position(usize),
}

/// The `Changes` struct is what one save changes in one level's file.
struct Changes {
	id: String,
	/// How many entities the file must hold for the places to be right.
	entities: usize,
	moved: Vec<(Place, Operation)>,
	/// Each entity to add, by the root of the spawn that shows it.
	added: Vec<(Handle, Value)>,
}

impl Saving {
	/// Follows the levels that spawn into `app`'s world from now on.
	pub(super) fn new(app: &GraphicsApplication) -> Self {
		Self {
			origins: app.world().factory::<LevelOrigin>().listener(),
			deletions: app.world().channel::<DeleteMessage>().listener(),
			levels: Vec::new(),
			unsaved: Vec::new(),
			unsavable: Vec::new(),
			writing: None,
		}
	}

	/// Takes in the levels that spawned and went since the last call.
	pub(super) fn follow(&mut self) {
		while let Some(origin) = self.origins.read() {
			let (root, origin) = (origin.handle(), origin.data().clone());
			// Levels made in memory, such as those the editor places meshes with, have no file. Neither has a level's cell.
			if !origin.id.ends_with(".level") {
				continue;
			}
			let entities = origin.entities as usize;
			let known = self.levels.iter().position(|level| level.id == origin.id);
			let level = known.unwrap_or_else(|| {
				self.levels.push(EditedLevel {
					id: origin.id.clone(),
					entities,
					spawns: Vec::new(),
					placed: Vec::new(),
				});
				self.levels.len() - 1
			});
			let level = &mut self.levels[level];
			// A spawn from before the last save's bake holds fewer entities than the file does.
			level.entities = level.entities.max(entities);
			level.spawns.push(Spawn {
				root,
				origin,
				live: true,
			});
		}
		while let Some(deletion) = self.deletions.read() {
			for spawn in self.levels.iter_mut().flat_map(|level| &mut level.spawns) {
				spawn.live &= spawn.root != *deletion.handle();
			}
		}
	}

	/// Adds `operation`, which the editor applied, to what's unsaved.
	pub(super) fn record(&mut self, operation: Operation) {
		add_to_step(&mut self.unsaved, operation);
	}

	/// Notes that `entity` has a change no level file can take yet, so the next save says so.
	pub(super) fn record_unsavable(&mut self, entity: Handle) {
		if !self.unsavable.contains(&entity) {
			self.unsavable.push(entity);
		}
	}

	/// Adds what the editor placed, shown by the spawn at `root`, to the current level: the first one still spawned.
	/// `source` is the entity as a level file writes it, and `entity` the spawned entity that moves it, if one does.
	pub(super) fn place(&mut self, root: Handle, entity: Option<Handle>, source: Value) {
		let current = self
			.levels
			.iter_mut()
			.find(|level| level.spawns.iter().any(|spawn| spawn.live && at_origin(spawn)));
		match current {
			Some(level) => level.placed.push(Placed {
				root,
				entity,
				source,
				position: None,
			}),
			None => self.record_unsavable(root),
		}
	}

	/// Forgets what the editor placed and hasn't saved yet when `handle`, which the editor deletes, is its entity or the
	/// root of its spawn. Returns whether there was such an entity; one a file already holds stays in the file.
	pub(super) fn forget(&mut self, handle: Handle) -> bool {
		let mut forgotten = false;
		for level in &mut self.levels {
			level.placed.retain(|placed| {
				let deleted = placed.position.is_none() && (placed.root == handle || placed.entity == Some(handle));
				if deleted {
					forgotten = true;
					self.unsaved.retain(|operation| Some(operation.entity) != placed.entity);
				}
				!deleted
			});
		}
		forgotten
	}

	/// Takes what's unsaved as the changes to each level's file. What no file can take becomes unsavable.
	fn take_changes(&mut self) -> Vec<Changes> {
		let mut changes: Vec<Changes> = self
			.levels
			.iter()
			.map(|level| Changes {
				id: level.id.clone(),
				entities: level.entities,
				moved: Vec::new(),
				added: Vec::new(),
			})
			.collect();
		for operation in std::mem::take(&mut self.unsaved) {
			match find(&self.levels, operation.entity) {
				Some((level, Some(place))) => changes[level].moved.push((place, operation)),
				// It moves an entity this save adds, so it's added where it stands now.
				Some((level, None)) => {
					let placed = self.levels[level]
						.placed
						.iter_mut()
						.find(|placed| placed.entity == Some(operation.entity));
					if let Some(components) = placed.and_then(|placed| placed.source.get_mut("components"))
						&& let Ok(Some(transform)) = moved(components.get("transform"), operation.delta)
					{
						components["transform"] = transform;
					}
				}
				None => self.record_unsavable(operation.entity),
			}
		}
		for (level, changes) in self.levels.iter().zip(&mut changes) {
			let added = level.placed.iter().filter(|placed| placed.position.is_none());
			changes.added.extend(added.map(|placed| (placed.root, placed.source.clone())));
		}
		changes.retain(|changes| !changes.moved.is_empty() || !changes.added.is_empty());
		changes
	}

	/// Takes in how the save of `changes` ended: what was added has a position now, or what failed is unsaved again.
	fn settle(&mut self, changes: Changes, saved: bool) {
		if !saved {
			// What the editor applied since comes after what the save held.
			let since = std::mem::take(&mut self.unsaved);
			for operation in changes.moved.into_iter().map(|(_, operation)| operation).chain(since) {
				add_to_step(&mut self.unsaved, operation);
			}
			return;
		}
		let Some(level) = self.levels.iter_mut().find(|level| level.id == changes.id) else {
			return;
		};
		for (index, (root, _)) in changes.added.iter().enumerate() {
			if let Some(placed) = level.placed.iter_mut().find(|placed| placed.root == *root) {
				placed.position = Some(changes.entities + index);
			}
		}
		level.entities = changes.entities + changes.added.len();
	}
}

impl Drop for Saving {
	/// Waits for the save under way, so closing the application right after a save doesn't lose it.
	fn drop(&mut self) {
		if let Some(writing) = self.writing.take() {
			// The editor is gone, so nobody is left to tell how it ended.
			drop(writing.join());
		}
	}
}

/// Whether the spawn's entities stand where its file says, so what moves one moves its file's transform alike.
fn at_origin(spawn: &Spawn) -> bool {
	spawn.origin.transform == Transform::identity()
}

/// Finds the level whose file holds `entity`, and its place there: none while the entity waits for its first save.
fn find(levels: &[EditedLevel], entity: Handle) -> Option<(usize, Option<Place>)> {
	levels.iter().enumerate().find_map(|(index, level)| {
		if let Some(placed) = level.placed.iter().find(|placed| placed.entity == Some(entity)) {
			return Some((index, placed.position.map(Place::Position)));
		}
		let spawned = level.spawns.iter().filter(|spawn| at_origin(spawn));
		let spawned = spawned.filter_map(|spawn| spawn.origin.entity(spawn.root, entity)).next()?;
		Some((index, Some(Place::Spawned(spawned))))
	})
}

/// Returns the text of the level `source` with `changes` made, or `None` when they leave it as it is.
fn changed(source: &str, changes: &Changes) -> Result<Option<String>, String> {
	let text = LevelText::new(source)?;
	let count = text.entity_count();
	if count != changes.entities {
		return Err(format!(
			"The most likely cause is that the file changed outside the editor, or that its bake merges it or cuts it into cells: it holds {count} entities, and the scene has {} of it. Undo the outside change, or restart the application to load it.",
			changes.entities
		));
	}
	let order = text.spawn_order()?;
	let mut edits: Vec<ComponentEdit> = Vec::with_capacity(changes.moved.len());
	for (place, operation) in &changes.moved {
		let entity = match *place {
			Place::Spawned(index) => order[index as usize],
			Place::Position(position) => position,
		};
		// Two spawns of one level can both have moved the entity, so a second change goes on top of the first.
		let earlier = edits.iter().position(|edit| edit.entity == entity);
		let authored = match earlier {
			Some(earlier) => Some(edits[earlier].payload.clone()),
			None => text.component(entity, "transform")?,
		};
		let Some(payload) = moved(authored.as_ref(), operation.delta)? else {
			continue;
		};
		match earlier {
			Some(earlier) => edits[earlier].payload = payload,
			None => edits.push(ComponentEdit {
				entity,
				kind: "transform".to_owned(),
				payload,
			}),
		}
	}
	if edits.is_empty() && changes.added.is_empty() {
		return Ok(None);
	}
	let added: Vec<Value> = changes.added.iter().map(|(_, source)| source.clone()).collect();
	text.with(&edits, &added).map(Some)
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
		// The shortest text of an `f32` reads back as that `f32`; as an `f64` it would show digits nobody set.
		let short = |number: f64| (number as f32).to_string().parse::<f64>().unwrap_or(number);
		fields.insert(name.clone(), to.into_iter().map(short).collect());
	}
	changed
}

impl Editor {
	/// Starts saving what the editor changed into the levels it belongs to, on a thread of its own.
	pub(super) fn save_levels(&mut self, app: &GraphicsApplication) {
		// A save under way holds changes this one would have to build on.
		if self.saving.writing.is_some() {
			self.engine
				.ctx_mut()
				.toasts
				.post(log::Level::Info, "Still saving. Save again once it's done.");
			return;
		}
		let changes = self.saving.take_changes();
		if changes.is_empty() {
			self.report_save(Vec::new(), Vec::new());
			return;
		}
		let inspector = app.inspector().clone();
		let write = move || {
			let save = |changes: &Changes| {
				let bytes = inspector.read_source_asset(&changes.id)?;
				let source = String::from_utf8(bytes)
					.map_err(|_| "The most likely cause is that the file isn't UTF-8 text. Save it as UTF-8.".to_owned())?;
				match changed(&source, changes)? {
					Some(text) => inspector.write_source_asset(&changes.id, &text),
					None => Ok(()),
				}
			};
			changes
				.into_iter()
				.map(|changes| {
					let saved = save(&changes);
					(changes, saved)
				})
				.collect()
		};
		let thread = std::thread::Builder::new()
			.name("Editor save".to_owned())
			.spawn(write)
			.expect(
				"The editor couldn't start a thread to save. The most likely cause is a system out of threads. Close other applications.",
			);
		self.saving.writing = Some(thread);
	}

	/// Takes in the save that finished since the last frame, and says in a toast how it ended.
	pub(super) fn finish_save(&mut self) {
		let Some(writing) = self.saving.writing.take_if(|writing| writing.is_finished()) else {
			return;
		};
		let Ok(results) = writing.join() else {
			self.toast_failure(
				"Saving failed, and its changes are lost. The most likely cause is a bug that the log reports as a panic. Report the bug.",
			);
			return;
		};
		let (mut saved, mut failed) = (Vec::new(), Vec::new());
		for (changes, result) in results {
			let id = changes.id.clone();
			self.saving.settle(changes, result.is_ok());
			match result {
				Ok(()) => saved.push(id),
				Err(error) => failed.push(format!("The editor couldn't save '{id}'. {error}")),
			}
		}
		self.report_save(saved, failed);
	}

	/// Says in toasts which levels were `saved`, which `failed`, and how many entities have changes no file can take.
	fn report_save(&mut self, saved: Vec<String>, failed: Vec<String>) {
		for failure in &failed {
			self.toast_failure(failure);
		}
		let unsavable = std::mem::take(&mut self.saving.unsavable).len();
		if unsavable > 0 {
			self.toast_failure(&format!(
				"Changes to {unsavable} entities weren't saved. The most likely cause is a change saves don't cover, such as a name, a light, a deletion, or an entity no level file places. Write it into the level file by hand."
			));
		}
		if !saved.is_empty() {
			let saved = format!("Saved {}.", saved.join(", "));
			self.engine.ctx_mut().toasts.post(log::Level::Info, &saved);
		} else if failed.is_empty() && unsavable == 0 {
			self.engine.ctx_mut().toasts.post(log::Level::Info, "Nothing to save.");
		}
	}
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;

	/// The scene holds this level, with `post` spawned first though the file holds it last.
	const LEVEL: &str = "{\n\tentities: [\n\t\t{ parent: \"post\", components: { transform: { position: [1, 0, 0] } } }, // sign\n\t\t{ id: \"post\" },\n\t],\n}\n";

	/// The level [`LEVEL`] spawned under `root`, its two entities after it.
	fn saving(root: Handle, transform: Transform) -> Saving {
		let world = crate::core::messaging::message_bus::MessageScope::standalone("world");
		Saving {
			origins: world.factory::<LevelOrigin>().listener(),
			deletions: world.channel::<DeleteMessage>().listener(),
			levels: vec![EditedLevel {
				id: "test.level".to_owned(),
				entities: 2,
				spawns: vec![Spawn {
					root,
					origin: LevelOrigin {
						id: "test.level".to_owned(),
						entities: 2,
						transform,
					},
					live: true,
				}],
				placed: Vec::new(),
			}],
			unsaved: Vec::new(),
			unsavable: Vec::new(),
			writing: None,
		}
	}

	fn moved_by(entity: Handle, offset: [f32; 3]) -> Operation {
		let [x, y, z] = offset;
		Operation {
			entity,
			delta: Delta::between(&Transform::identity(), &Transform::from_position(Point::new(x, y, z))),
		}
	}

	/// Saves into `file`, as the save's thread and the frame after it do.
	fn save(saving: &mut Saving, file: &mut String) -> Result<(), String> {
		for changes in saving.take_changes() {
			let result = changed(file, &changes);
			saving.settle(changes, result.is_ok());
			if let Some(text) = result? {
				*file = text;
			}
		}
		Ok(())
	}

	#[test]
	fn a_save_adds_what_the_editor_did_to_the_entity_its_file_holds() {
		let root = Handle::run(3);
		let sign = level_entity_handle_from_root(root, 1);
		let mut saving = saving(root, Transform::identity());
		let mut file = LEVEL.to_owned();
		saving.record(moved_by(sign, [0.1, 0.0, 0.0]));
		saving.record(moved_by(sign, [0.0, 2.0, 0.0]));
		save(&mut saving, &mut file).unwrap();
		assert_eq!(
			file,
			LEVEL.replace("{ position: [1, 0, 0] }", r#"{ "position": [1.1, 2.0, 0.0] }"#)
		);

		// Undoing past the save takes the file back; a change and its undo between saves leave it alone.
		saving.record(-moved_by(sign, [0.0, 2.0, 0.0]));
		save(&mut saving, &mut file).unwrap();
		assert!(file.contains(r#"{ "position": [1.1, 0.0, 0.0] }"#), "{file}");
		let before = file.clone();
		saving.record(moved_by(sign, [0.3, 0.7, 0.0]));
		saving.record(-moved_by(sign, [0.3, 0.7, 0.0]));
		save(&mut saving, &mut file).unwrap();
		assert_eq!(file, before);
	}

	#[test]
	fn a_placed_entity_is_added_where_it_stands_and_then_changed_in_place() {
		let root = Handle::run(3);
		let mut saving = saving(root, Transform::identity());
		let mut file = LEVEL.to_owned();
		let placed = Handle::run(2);
		let entity = level_entity_handle_from_root(placed, 0);
		saving.place(
			placed,
			Some(entity),
			json!({ "components": { "name": "crate", "transform": {} } }),
		);
		saving.record(moved_by(entity, [5.0, 0.0, 0.0]));
		save(&mut saving, &mut file).unwrap();
		saving.record(moved_by(entity, [1.0, 0.0, 0.0]));
		save(&mut saving, &mut file).unwrap();

		let text = LevelText::new(&file).unwrap();
		assert_eq!(text.component(2, "name").unwrap(), Some(json!("crate")));
		assert_eq!(
			text.component(2, "transform").unwrap(),
			Some(json!({ "position": [6.0, 0.0, 0.0] }))
		);
		assert_eq!(text.entity_count(), 3, "it's added once");
		assert!(
			file.starts_with(&LEVEL[..LEVEL.len() - 5]),
			"the rest of the file keeps its text: {file}"
		);
	}

	#[test]
	fn a_failed_save_keeps_the_changes_for_the_next_one() {
		let root = Handle::run(3);
		let post = level_entity_handle_from_root(root, 0);
		let mut saving = saving(root, Transform::identity());
		saving.record(moved_by(post, [1.0, 0.0, 0.0]));
		let mut outside = "{ entities: [] }".to_owned();
		assert!(save(&mut saving, &mut outside).is_err());
		assert_eq!(outside, "{ entities: [] }");
		saving.record(moved_by(post, [1.0, 0.0, 0.0]));
		let mut file = LEVEL.to_owned();
		save(&mut saving, &mut file).unwrap();
		let transform = LevelText::new(&file).unwrap().component(1, "transform").unwrap();
		assert_eq!(transform, Some(json!({ "position": [2.0, 0.0, 0.0] })));
	}

	#[test]
	fn what_no_file_can_take_is_reported_and_not_saved() {
		let root = Handle::run(3);
		let entity = level_entity_handle_from_root(root, 0);
		// The level stands away from where its file puts it, so its transforms aren't the file's.
		let mut saving = saving(root, Transform::from_position(Point::new(9.0, 0.0, 0.0)));
		let placed = Handle::run(2);
		saving.record(moved_by(entity, [1.0, 0.0, 0.0]));
		saving.place(placed, None, json!({}));
		assert!(saving.take_changes().is_empty());
		assert_eq!(saving.unsavable, [placed, entity]);
	}

	#[test]
	fn a_placed_entity_deleted_before_a_save_never_reaches_the_file() {
		let mut saving = saving(Handle::run(3), Transform::identity());
		let placed = Handle::run(2);
		let entity = level_entity_handle_from_root(placed, 0);
		saving.place(placed, Some(entity), json!({ "components": {} }));
		saving.record(moved_by(entity, [1.0, 0.0, 0.0]));
		assert!(saving.forget(entity));
		assert!(saving.take_changes().is_empty() && saving.unsavable.is_empty());
	}
}
