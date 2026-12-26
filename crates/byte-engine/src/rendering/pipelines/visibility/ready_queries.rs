//! The draw ready queries that wait for an entity.
//!
//! The rules are specified under [draw ready queries](/docs/reference/rendering/visibility#draw-ready-queries).

use std::ops::Range;

use crate::{core::handle::Handle, rendering::DrawReadyQuery};

/// The `ReadyQueries` struct keeps each draw ready query until everything it names is ready.
///
/// Add queries with [`Self::push`], then call [`Self::answer`] each frame once the frame knows what it draws.
#[derive(Default)]
pub(crate) struct ReadyQueries {
	/// Each query's handle and the identities it still has to look at.
	pending: Vec<(Handle, Range<u32>)>,
}

impl ReadyQueries {
	/// Reports whether no draw-ready queries are waiting.
	pub(crate) fn is_empty(&self) -> bool {
		self.pending.is_empty()
	}

	/// Keeps `query`, created with `handle`, until it's answered.
	pub(crate) fn push(&mut self, handle: Handle, query: DrawReadyQuery) {
		let first = query.first().id();
		self.pending.push((handle, first..first.saturating_add(query.count())));
	}

	/// Hands `answered` every query whose entities were all `ready`, and forgets it.
	///
	/// Each query stops at its first entity that isn't ready and goes on from there next time, so it looks at every
	/// ready entity once, however many frames it waits.
	pub(crate) fn answer(&mut self, mut ready: impl FnMut(Handle) -> bool, mut answered: impl FnMut(Handle)) {
		self.pending.retain_mut(|(query, entities)| {
			while entities.start < entities.end && ready(Handle::from_id(entities.start)) {
				entities.start += 1;
			}
			let waits = entities.start < entities.end;
			if !waits {
				answered(*query);
			}
			waits
		});
	}
}

#[cfg(test)]
mod tests {
	use std::collections::HashSet;

	use super::*;

	/// Returns the queries answered while the entities `waiting` aren't ready.
	fn answered(queries: &mut ReadyQueries, waiting: &[u32]) -> Vec<Handle> {
		let waiting = waiting.iter().copied().collect::<HashSet<_>>();
		let mut answers = Vec::new();
		queries.answer(|entity| !waiting.contains(&entity.id()), |query| answers.push(query));
		answers
	}

	#[test]
	fn each_query_is_answered_once_when_its_last_entity_is_ready() {
		let mut queries = ReadyQueries::default();
		let [level, other, nothing] = [Handle::from_id(1), Handle::from_id(2), Handle::from_id(3)];
		queries.push(level, DrawReadyQuery::new(Handle::from_id(100), 50));
		queries.push(other, DrawReadyQuery::new(Handle::from_id(200), 1));
		queries.push(nothing, DrawReadyQuery::new(Handle::from_id(300), 0));

		assert_eq!(answered(&mut queries, &[120, 149, 200]), [nothing]);
		assert_eq!(answered(&mut queries, &[149, 150]), [other]);
		assert_eq!(answered(&mut queries, &[99, 150]), [level]);
		assert!(answered(&mut queries, &[]).is_empty());
	}

	#[test]
	fn a_waiting_query_looks_at_each_ready_entity_once() {
		let mut queries = ReadyQueries::default();
		queries.push(Handle::from_id(1), DrawReadyQuery::new(Handle::from_id(100), 1_000));
		let mut looks = 0;
		for _ in 0..10 {
			queries.answer(
				|entity| {
					looks += 1;
					entity.id() != 1_000
				},
				|_| panic!("an entity isn't ready"),
			);
		}
		// 900 ready entities, and the one that isn't in each of the ten frames.
		assert_eq!(looks, 910);
	}
}
