//! The properties the inspector tracks for each entity: an open set, each kept under the name it was registered with.
//!
//! [`DefaultInspector::watch_property`](super::DefaultInspector::watch_property) adds one. Each property keeps the
//! latest value of every entity in a table of its own type, so a publication only replaces a value in place; a value
//! is serialized only when a query reads it, through [`Properties::read`].

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{any::Any, sync::Arc};

use serde::Serialize;
use utils::{
	hash::HashMap,
	sync::{Mutex, RwLock},
};

use super::InspectedEntity;
use crate::core::handle::Handle;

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
		move |handle, value| {
			table.0.lock().insert(handle, value);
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

	/// Returns the handle of every entity that has a value of the property `name`, in no order, or nothing when no
	/// property has that name.
	pub(super) fn handles(&self, name: &str) -> Vec<Handle> {
		let mut handles = Vec::new();
		if let Some((_, table)) = self.tables.read().iter().find(|(registered, _)| *registered == name) {
			table.handles(&mut handles);
		}
		handles
	}

	/// Forgets every property of the entity, once it was deleted.
	pub(super) fn forget(&self, handle: Handle) {
		for (_, table) in self.tables.read().iter() {
			table.forget(handle);
		}
	}
}
