//! The properties the inspector tracks for each entity: an open set, each kept under the name it was registered with.
//!
//! [`DefaultInspector::watch_property`](super::DefaultInspector::watch_property) adds one. Each property keeps the
//! latest value of every entity in a table of its own type, so a publication only replaces a value in place; a value
//! is serialized only when a query reads it, through [`Properties::read`].

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{any::Any, collections::VecDeque, sync::Arc};

use serde::Serialize;
use utils::{
	hash::HashMap,
	sync::{Mutex, RwLock},
};

use super::InspectedEntity;
use crate::core::handle::Handle;

/// Maximum entity change events retained before lagging clients fall back to a full snapshot.
const ENTITY_CHANGE_HISTORY: usize = 4096;

/// One recorded entity mutation in [`EntityChangeLog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EntityChangeEntry {
	revision: u64,
	handle: Handle,
	removed: bool,
}

/// Entity changes observed after a client's cursor.
pub(super) struct EntityChanges {
	/// Next cursor revision past all returned changes.
	pub(super) next: u64,
	/// Whether entries older than the requested cursor were evicted.
	pub(super) lagged: bool,
	/// Deduplicated handles whose properties were created or updated (excluding handles also removed after).
	pub(super) updated: Vec<Handle>,
	/// Deduplicated handles that were deleted.
	pub(super) removed: Vec<Handle>,
}

/// Bounded ring of recent entity updates and deletions for incremental inspector event streams.
#[derive(Default)]
struct EntityChangeLog {
	next_revision: u64,
	entries: VecDeque<EntityChangeEntry>,
}

impl EntityChangeLog {
	fn record(&mut self, handle: Handle, removed: bool) {
		self.next_revision += 1;
		if self.entries.len() == ENTITY_CHANGE_HISTORY {
			self.entries.pop_front();
		}
		self.entries.push_back(EntityChangeEntry {
			revision: self.next_revision,
			handle,
			removed,
		});
	}

	fn changes_since(&self, since: u64) -> EntityChanges {
		let next = self.next_revision;
		if since >= next {
			return EntityChanges {
				next,
				lagged: false,
				updated: Vec::new(),
				removed: Vec::new(),
			};
		}
		let lagged = self
			.entries
			.front()
			.is_some_and(|oldest| since.saturating_add(1) < oldest.revision);
		let mut updated = Vec::new();
		let mut removed = Vec::new();
		for entry in self.entries.iter().filter(|entry| entry.revision > since) {
			if entry.removed {
				updated.retain(|h| *h != entry.handle);
				if !removed.contains(&entry.handle) {
					removed.push(entry.handle);
				}
			} else {
				removed.retain(|h| *h != entry.handle);
				if !updated.contains(&entry.handle) {
					updated.push(entry.handle);
				}
			}
		}
		updated.sort_unstable_by_key(|handle| handle.id());
		removed.sort_unstable_by_key(|handle| handle.id());
		EntityChanges {
			next,
			lagged,
			updated,
			removed,
		}
	}
}

/// The `Table` trait is one property's latest values, by entity, read without knowing their type.
trait Table: Any + Send + Sync {
	/// Appends this property's values to a handle-sorted entity snapshot.
	fn read(&self, name: &'static str, entities: &mut [InspectedEntity]);
	/// Appends the handle of every entity that has a value of this property.
	fn handles(&self, handles: &mut Vec<Handle>);
	/// Forgets the entity, once it was deleted.
	fn forget(&self, handle: Handle);
}

/// The `Typed` struct is one property's latest values, in their own type.
struct Typed<T>(Mutex<HashMap<Handle, T>>);

impl<T: Serialize + Send + Sync + 'static> Table for Typed<T> {
	fn read(&self, name: &'static str, entities: &mut [InspectedEntity]) {
		let values = self.0.lock();
		let append = |entity: &mut InspectedEntity, value: &T| match serde_json::to_value(value) {
			Ok(value) => entity.properties.push((name, value)),
			Err(error) => log::warn!(
				"An inspector property couldn't be read. The most likely cause is that its type doesn't serialize to JSON: {error}. Make its `Serialize` implementation produce JSON-compatible data."
			),
		};
		// Sparse tables join their stored handles by binary search; dense tables and narrow queries use direct lookups.
		let search_steps = entities.len().checked_ilog2().unwrap_or(0) as usize + 1;
		if values.len().saturating_mul(search_steps) < entities.len() {
			for (handle, value) in values.iter() {
				if let Ok(index) = entities.binary_search_by_key(&handle.id(), |entity| entity.handle().id()) {
					append(&mut entities[index], value);
				}
			}
		} else {
			for entity in entities {
				if let Some(value) = values.get(&entity.handle()) {
					append(entity, value);
				}
			}
		}
	}

	fn handles(&self, handles: &mut Vec<Handle>) {
		handles.extend(self.0.lock().keys().copied());
	}

	fn forget(&self, handle: Handle) {
		self.0.lock().remove(&handle);
	}
}

/// The `Properties` struct holds every tracked property's table, in registration order, which is the order a query
/// lists them in.
#[derive(Default)]
pub(super) struct Properties {
	/// Each table is shared through `Arc` with the recorder [`Self::add`] returns, which the message bus's `'static`
	/// `watch` closures call.
	tables: RwLock<Vec<(&'static str, Arc<dyn Table>)>>,
	/// Bounded ring of entity property updates and deletions for incremental event streams.
	changes: Arc<Mutex<EntityChangeLog>>,
}

impl Properties {
	/// Adds the property `name`, and returns the function that records an entity's new value of it.
	///
	/// Panics when `name` is empty or already registered, because a client could not tell the properties apart.
	pub(super) fn add<T: Serialize + Send + Sync + 'static>(
		&self,
		name: &'static str,
	) -> impl Fn(Handle, T) + Send + Sync + 'static {
		let mut tables = self.tables.write();
		assert!(
			!name.is_empty() && !tables.iter().any(|(registered, _)| *registered == name),
			"Inspector property '{name}' could not be registered. The most likely cause is that its name is empty or already registered. Give each property the name clients read it by."
		);
		let table = Arc::new(Typed::<T>(Mutex::new(HashMap::default())));
		tables.push((name, Arc::clone(&table) as Arc<dyn Table>));
		let changes = Arc::clone(&self.changes);
		move |handle, value| {
			table.0.lock().insert(handle, value);
			changes.lock().record(handle, false);
		}
	}

	/// Appends properties in registration order, locking each table once for the whole handle-sorted snapshot.
	pub(super) fn read(&self, entities: &mut [InspectedEntity]) {
		debug_assert!(entities.windows(2).all(|pair| pair[0].handle().id() < pair[1].handle().id()));
		for (name, table) in self.tables.read().iter() {
			table.read(name, entities);
		}
	}

	/// Returns the entity's latest value of the property `name`, or `None` when it has none or the property holds
	/// values of another type than `T`.
	pub(super) fn get<T: Clone + 'static>(&self, name: &str, handle: Handle) -> Option<T> {
		let tables = self.tables.read();
		let (_, table) = tables.iter().find(|(registered, _)| *registered == name)?;
		let table: &dyn Any = table.as_ref();
		table.downcast_ref::<Typed<T>>()?.0.lock().get(&handle).cloned()
	}

	/// Returns every `(handle, value)` entry stored under property `name` of type `T`, sorted by handle ID.
	pub(super) fn entries<T: Clone + 'static>(&self, name: &str) -> Vec<(Handle, T)> {
		let tables = self.tables.read();
		let Some((_, table)) = tables.iter().find(|(registered, _)| *registered == name) else {
			return Vec::new();
		};
		let table: &dyn Any = table.as_ref();
		let Some(typed) = table.downcast_ref::<Typed<T>>() else {
			return Vec::new();
		};
		let mut items: Vec<_> = typed
			.0
			.lock()
			.iter()
			.map(|(&handle, value)| (handle, value.clone()))
			.collect();
		items.sort_unstable_by_key(|(handle, _)| handle.id());
		items
	}

	/// Returns the handle of every entity that has a value of the property `name`, in no order, or nothing when no
	/// property has that name.
	pub(super) fn handles(&self, name: &str) -> Vec<Handle> {
		let mut handles = Vec::new();
		if let Some((_, table)) = self.tables.read().iter().find(|(registered, _)| *registered == name) {
			table.handles(&mut handles);
		}
		handles
	}

	/// Returns the latest entity change revision.
	pub(super) fn revision(&self) -> u64 {
		self.changes.lock().next_revision
	}

	/// Returns deduplicated entity updates and deletions recorded after `since`.
	pub(super) fn changes_since(&self, since: u64) -> EntityChanges {
		self.changes.lock().changes_since(since)
	}

	/// Forgets every property of the entity, once it was deleted.
	pub(super) fn forget(&self, handle: Handle) {
		for (_, table) in self.tables.read().iter() {
			table.forget(handle);
		}
		self.changes.lock().record(handle, true);
	}
}
