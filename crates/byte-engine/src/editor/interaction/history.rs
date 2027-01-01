//! The editor's undo and redo, in three layers: the [`Delta`] algebra of transforms, the [`Operation`]s that change,
//! add, or remove one entity, and the [`History`] of steps on two stacks. The editor applies an operation through one path
//! whether it's an edit, an undo, or a redo, so undo applies the very operation the edit applied, negated.
//!
//! The rules are specified in [History management](/docs/reference/editor/history-management).

use std::ops::{Add, Neg};

use resource_management::asset::rename::new_id;
use serde_json::Value;

use crate::core::handle::Handle;
use crate::math::{Orientation, Scale, Vector};
use crate::simulation::space::Transform;

/// The `Delta` struct is the difference between two transforms, which edits record and undo negates.
///
/// Deltas form a group: `+` applies one, then the other, and `-` undoes one. A
/// transform plus a delta, [`Delta::applied_to`], is a transform, and a transform less another, [`Delta::between`],
/// is the delta between them; a transform less itself is the zero delta, which changes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Delta {
	/// What the position moves by.
	offset: Vector,
	/// What the orientation turns by, after its own rotation. The position doesn't move with it.
	turn: Orientation,
	/// What the scale grows by, per axis. It adds rather than multiplies, so a scale of zero still has an inverse.
	stretch: Scale,
}

impl Add for Delta {
	type Output = Self;

	/// `self`, then `other`.
	fn add(self, other: Self) -> Self {
		Self {
			offset: self.offset + other.offset,
			turn: other.turn.compose(self.turn),
			stretch: self.stretch + other.stretch,
		}
	}
}

impl Neg for Delta {
	type Output = Self;

	fn neg(self) -> Self {
		Self {
			offset: -self.offset,
			turn: self.turn.inverse(),
			stretch: Scale::new(0.0, 0.0, 0.0) - self.stretch,
		}
	}
}

impl Delta {
	/// The delta that takes `from` to `to`: `to − from`.
	pub(crate) fn between(from: &Transform, to: &Transform) -> Self {
		Self {
			offset: to.get_position() - from.get_position(),
			turn: to.get_orientation().compose(from.get_orientation().inverse()),
			stretch: to.scale() - from.scale(),
		}
	}

	/// `transform + self`: the transform moved, turned, and stretched by this delta.
	pub(crate) fn applied_to(self, transform: &Transform) -> Transform {
		Transform::new(
			transform.get_position() + self.offset,
			transform.scale() + self.stretch,
			self.turn.compose(transform.get_orientation()),
		)
	}
}

/// The `Operation` struct is one change to one entity, which the editor applies to its copy and posts to the game. Its
/// negation undoes it, and two alike on the same entity add into one. Next, record one in a [`History`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Operation {
	pub(crate) entity: Handle,
	pub(crate) action: Action,
}

/// The `Action` enum is what an [`Operation`] does to its entity.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Action {
	/// Changes the transform by a delta.
	Transform(Delta),
	/// Changes the component a level calls `kind`, such as `name` or `point_light`, by what differs between its
	/// payloads `from` and `to`; see [`change`].
	Setting { kind: &'static str, from: Value, to: Value },
	/// Brings the entity into the scene.
	Spawn,
	/// Takes the entity out of the scene.
	Delete,
	/// Moves the entity to the user's personal file, or back to the shared level; see
	/// [personal entities](/docs/reference/editor/personal-entities).
	Keep { personal: bool },
}

/// Changes what differs between `from` and `to` in `value`, field by field, so what else changed in it since stays.
pub(crate) fn change(value: &mut Value, from: &Value, to: &Value) {
	if from == to {
		return;
	}
	let (Value::Object(fields), Value::Object(from), Value::Object(to)) = (&mut *value, from, to) else {
		*value = to.clone();
		return;
	};
	for key in from.keys().chain(to.keys().filter(|key| !from.contains_key(*key))) {
		let [from, to] = [from, to].map(|fields| fields.get(key).unwrap_or(&Value::Null));
		if from != to {
			change(fields.entry(key.as_str()).or_insert(Value::Null), from, to);
		}
	}
}

impl Operation {
	/// Adds `other`, which was applied after this one, and returns whether it could: both must change the same
	/// component of the same entity.
	fn add(&mut self, other: &Self) -> bool {
		if self.entity != other.entity {
			return false;
		}
		match (&mut self.action, &other.action) {
			(Action::Transform(delta), Action::Transform(after)) => *delta = *delta + *after,
			(Action::Setting { kind, to, .. }, Action::Setting { kind: of, to: after, .. }) if kind == of => {
				*to = after.clone()
			}
			_ => return false,
		}
		true
	}
}

impl Neg for Operation {
	type Output = Self;

	fn neg(self) -> Self {
		let action = match self.action {
			Action::Transform(delta) => Action::Transform(-delta),
			Action::Setting { kind, from, to } => Action::Setting {
				kind,
				from: to,
				to: from,
			},
			Action::Spawn => Action::Delete,
			Action::Delete => Action::Spawn,
			Action::Keep { personal } => Action::Keep { personal: !personal },
		};
		Self { action, ..self }
	}
}

/// Adds `operation` to `step`, a sum of operations with one for each component changed: to that component's, or as a
/// new one.
pub(crate) fn add_to_step(step: &mut Vec<Operation>, operation: Operation) {
	if !step.iter_mut().any(|done| done.add(&operation)) {
		step.push(operation);
	}
}

/// Makes the `operations` on entities that spawned again follow them: `moves` pairs each old handle with its new one.
pub(crate) fn readdress(operations: &mut [Operation], moves: &[(Handle, Handle)]) {
	for operation in operations {
		if let Some((_, new)) = moves.iter().find(|(old, _)| *old == operation.entity) {
			operation.entity = *new;
		}
	}
}

/// Makes the `operations` name the assets that `moved` by their new IDs.
pub(crate) fn rename_assets(operations: &mut [Operation], moved: &[(String, String)]) {
	for operation in operations {
		if let Action::Setting { from, to, .. } = &mut operation.action {
			rename_in(from, moved);
			rename_in(to, moved);
		}
	}
}

/// Replaces the ID of each asset that `moved` in the strings `value` holds, at any depth.
pub(crate) fn rename_in(value: &mut Value, moved: &[(String, String)]) {
	match value {
		Value::String(named) => {
			if let Some(new) = new_id("", named, moved) {
				*named = new;
			}
		}
		Value::Array(values) => values.iter_mut().for_each(|value| rename_in(value, moved)),
		Value::Object(fields) => fields.values_mut().for_each(|value| rename_in(value, moved)),
		_ => {}
	}
}

/// The `History` struct keeps what the editor did as steps on two stacks, so Cmd+Z and Cmd+Shift+Z can take them back
/// and apply them again. A step is a sum of operations, one per component it changed; a pointer gesture records one step.
#[derive(Default)]
pub(crate) struct History {
	/// The steps undo takes back, oldest first.
	undo: Vec<Vec<Operation>>,
	/// The steps redo applies again, most recently undone last.
	redo: Vec<Vec<Operation>>,
	/// Whether a pointer is pressed, so what's recorded joins one step.
	gesture: bool,
	/// Whether the top undo step is the open gesture's, which what's recorded adds to.
	open: bool,
}

impl History {
	/// Starts a gesture: what's recorded until [`Self::end_gesture`] is one step.
	pub(crate) fn begin_gesture(&mut self) {
		self.gesture = true;
		self.open = false;
	}

	/// Reports whether a pointer gesture is currently open.
	pub(crate) fn in_gesture(&self) -> bool {
		self.gesture
	}

	/// Ends the gesture, so what's recorded next starts a step of its own.
	pub(crate) fn end_gesture(&mut self) {
		self.gesture = false;
		self.open = false;
	}

	/// Records `operation`, which the editor applied: it adds to the open gesture's step, or starts a step. Redo has
	/// nothing left to apply once something new is done.
	pub(crate) fn record(&mut self, operation: Operation) {
		self.redo.clear();
		match self.undo.last_mut() {
			Some(step) if self.open => add_to_step(step, operation),
			_ => {
				self.undo.push(vec![operation]);
				self.open = self.gesture;
			}
		}
	}

	/// Records `operation` into the top undo step if one exists (used when asynchronous batch spawns complete across
	/// ticks), otherwise starts a new step.
	pub(crate) fn record_grouped(&mut self, operation: Operation) {
		self.redo.clear();
		match self.undo.last_mut() {
			Some(step) => add_to_step(step, operation),
			None => self.undo.push(vec![operation]),
		}
	}

	/// Moves the last step to the redo stack and returns what undoes it: its operations, negated, in reverse order.
	/// Returns nothing when there's nothing to undo.
	pub(crate) fn undo(&mut self) -> impl Iterator<Item = Operation> + '_ {
		// What's recorded after an undo starts a step, even within a gesture.
		self.open = false;
		let step = self.undo.pop();
		let undone = step.map(|step| {
			self.redo.push(step);
			&self.redo[self.redo.len() - 1]
		});
		undone
			.into_iter()
			.flat_map(|step| step.iter().rev().map(|operation| -operation.clone()))
	}

	/// Moves the last undone step back to the undo stack and returns its operations, to apply again. Returns nothing
	/// when nothing was undone.
	pub(crate) fn redo(&mut self) -> impl Iterator<Item = Operation> + '_ {
		self.open = false;
		let step = self.redo.pop();
		let redone = step.map(|step| {
			self.undo.push(step);
			&self.undo[self.undo.len() - 1]
		});
		redone.into_iter().flat_map(|step| step.iter().cloned())
	}

	/// Makes the steps on both stacks follow entities that spawned again; see [`readdress`].
	pub(crate) fn readdress(&mut self, moves: &[(Handle, Handle)]) {
		for step in self.undo.iter_mut().chain(&mut self.redo) {
			readdress(step, moves);
		}
	}

	/// Makes the steps on both stacks follow assets that were renamed; see [`rename_assets`].
	pub(crate) fn rename_assets(&mut self, moved: &[(String, String)]) {
		for step in self.undo.iter_mut().chain(&mut self.redo) {
			rename_assets(step, moved);
		}
	}

	/// Drops what the steps do to `entity`, which turned out not to be one.
	pub(crate) fn forget(&mut self, entity: Handle) {
		for stack in [&mut self.undo, &mut self.redo] {
			stack.retain_mut(|step| {
				step.retain(|operation| operation.entity != entity);
				!step.is_empty()
			});
		}
		self.open = false;
	}
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;
	use crate::math::{Point, Radians};

	fn transform(position: [f32; 3], turn: f32, scale: [f32; 3]) -> Transform {
		let axis: crate::math::UnitVector = Vector::new(0.0, 1.0, 0.0).normalized().unwrap();
		Transform::new(
			Point::new(position[0], position[1], position[2]),
			Scale::from_array(scale),
			Orientation::try_from_axis_angle(axis, Radians::new(turn)).unwrap(),
		)
	}

	/// Whether two transforms are the same within rounding; a rotation and its negated quaternion are the same.
	fn same(a: &Transform, b: &Transform) -> bool {
		let close = |x: [f32; 3], y: [f32; 3]| x.iter().zip(y).all(|(x, y)| (x - y).abs() < 1e-4);
		close(a.get_position().to_array(), b.get_position().to_array())
			&& close(a.scale().to_array(), b.scale().to_array())
			&& a.get_orientation().dot(b.get_orientation()).abs() > 1.0 - 1e-5
	}

	#[test]
	fn deltas_follow_the_group_laws() {
		let a = transform([1.0, 2.0, 3.0], 0.4, [1.0, 2.0, 0.0]);
		let b = transform([-4.0, 0.5, 7.0], -1.3, [0.0, 3.0, 2.0]);
		let c = transform([0.0, 9.0, -2.0], 2.1, [5.0, 1.0, 1.0]);
		let (d, e, f) = (Delta::between(&a, &b), Delta::between(&b, &c), Delta::between(&c, &a));

		assert!(same(&d.applied_to(&a), &b), "difference");
		assert!(
			same(&(-d).applied_to(&d.applied_to(&a)), &a),
			"inverse, a scale of zero included"
		);
		assert!(same(&(d + -d).applied_to(&a), &a), "a delta plus its negation is zero");
		let zero = Delta::between(&a, &a);
		assert!(
			same(&zero.applied_to(&b), &b) && same(&(d + zero).applied_to(&a), &b),
			"identity"
		);
		assert!(
			same(&((d + e) + f).applied_to(&a), &(d + (e + f)).applied_to(&a)),
			"associativity"
		);
		assert!(same(&(d + e).applied_to(&a), &c), "adding applies one, then the other");
	}

	/// What applying `operations` to one entity leaves `start` as.
	fn apply(start: &Transform, operations: impl Iterator<Item = Operation>) -> Transform {
		operations.fold(start.clone(), |transform, operation| match operation.action {
			Action::Transform(delta) => delta.applied_to(&transform),
			other => panic!("{other:?} isn't a move"),
		})
	}

	#[test]
	fn a_gesture_is_one_step_that_undo_and_redo_take_back_and_apply_again() {
		let entity = Handle::new();
		let start = transform([0.0, 0.0, 0.0], 0.0, [1.0, 1.0, 1.0]);
		let moves = [
			transform([1.0, 0.0, 0.0], 0.2, [1.0, 1.0, 1.0]),
			transform([2.0, 1.0, 0.0], 0.5, [2.0, 1.0, 1.0]),
		];
		let mut history = History::default();
		history.begin_gesture();
		let mut at = start.clone();
		for to in &moves {
			history.record(Operation {
				entity,
				action: Action::Transform(Delta::between(&at, to)),
			});
			at = to.clone();
		}
		history.end_gesture();

		let undone = apply(&at, history.undo());
		assert!(same(&undone, &start), "one undo takes the whole gesture back");
		assert_eq!(history.undo().count(), 0, "nothing is left to undo");
		let redone = apply(&undone, history.redo());
		assert!(same(&redone, &moves[1]));
		assert_eq!(history.redo().count(), 0, "nothing is left to redo");
	}

	#[test]
	fn steps_outside_a_gesture_stand_alone_and_a_new_edit_clears_redo() {
		let (entity, other) = (Handle::new(), Handle::new());
		let step = |x: f32| Delta::between(&transform([0.0; 3], 0.0, [1.0; 3]), &transform([x, 0.0, 0.0], 0.0, [1.0; 3]));
		let mut history = History::default();
		history.record(Operation {
			entity,
			action: Action::Transform(step(1.0)),
		});
		history.record(Operation {
			entity,
			action: Action::Transform(step(2.0)),
		});
		assert_eq!(
			history.undo().collect::<Vec<_>>(),
			[Operation {
				entity,
				action: Action::Transform(-step(2.0))
			}],
			"a typed edit is a step of its own"
		);

		history.record(Operation {
			entity: other,
			action: Action::Transform(step(3.0)),
		});
		assert_eq!(history.redo().count(), 0, "a new edit clears redo");

		// A gesture over two entities keeps one operation for each, undone in reverse order.
		history.begin_gesture();
		history.record(Operation {
			entity,
			action: Action::Transform(step(1.0)),
		});
		history.record(Operation {
			entity: other,
			action: Action::Transform(step(1.0)),
		});
		history.record(Operation {
			entity,
			action: Action::Transform(step(1.0)),
		});
		history.end_gesture();
		let undone: Vec<_> = history.undo().collect();
		assert_eq!(undone.len(), 2);
		assert!(matches!(&undone[0], Operation { entity: e, .. } if *e == other));
		assert!(
			matches!(&undone[1], Operation { entity: e, action: Action::Transform(delta) } if *e == entity
			&& same(&delta.applied_to(&transform([0.0; 3], 0.0, [1.0; 3])), &transform([-2.0, 0.0, 0.0], 0.0, [1.0; 3])))
		);
	}

	#[test]
	fn a_setting_changes_only_the_fields_its_edit_did() {
		let entity = Handle::new();
		let set = |from: Value, to: Value| Operation {
			entity,
			action: Action::Setting {
				kind: "point_light",
				from,
				to,
			},
		};
		let [dim, bright, blue] = [(1, 2700), (5, 2700), (5, 9000)]
			.map(|(lumens, kelvin)| json!({ "flux": { "lumens": lumens }, "color": { "kelvin": kelvin } }));
		let mut history = History::default();
		history.begin_gesture();
		history.record(set(dim.clone(), bright.clone()));
		history.record(set(bright, blue.clone()));
		history.end_gesture();
		let undone: Vec<_> = history.undo().collect();
		assert_eq!(undone, [set(blue, dim)], "a gesture's edits of one light add into one");

		// The game turned on the blinds since, which undoing the color and flux leaves alone.
		let mut light = json!({ "flux": { "lumens": 5 }, "color": { "kelvin": 9000 }, "blinds": 1 });
		let Action::Setting { from, to, .. } = &undone[0].action else {
			unreachable!()
		};
		change(&mut light, from, to);
		assert_eq!(
			light,
			json!({ "flux": { "lumens": 1 }, "color": { "kelvin": 2700 }, "blinds": 1 })
		);
	}

	#[test]
	fn undoing_a_deletion_spawns_and_the_steps_follow_the_new_entity() {
		let (old, new) = (Handle::new(), Handle::new());
		let operation = |entity, action| Operation { entity, action };
		let step = Delta::between(
			&transform([0.0; 3], 0.0, [1.0; 3]),
			&transform([1.0, 0.0, 0.0], 0.0, [1.0; 3]),
		);
		let mut history = History::default();
		history.record(operation(old, Action::Transform(step)));
		history.record(operation(old, Action::Delete));
		assert_eq!(history.undo().collect::<Vec<_>>(), [operation(old, Action::Spawn)]);
		history.readdress(&[(old, new)]);
		assert_eq!(history.undo().collect::<Vec<_>>(), [operation(new, Action::Transform(-step))]);
		assert_eq!(history.redo().count(), 1);
		assert_eq!(history.redo().collect::<Vec<_>>(), [operation(new, Action::Delete)]);
	}
}
