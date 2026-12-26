//! Moving the selection with G, as Blender does: it follows the pointer with no button held until a click or Enter
//! keeps the move, or Escape or a right click drops it.
//!
//! A grab is a gizmo [`Drag`] that starts at the gizmo's center wherever the pointer is, so it shares the gizmo's
//! math and snapping. This module holds what a grab adds to one: where the pointer was, and the distance typed. The
//! rules are specified in [Moving with the keyboard](/docs/reference/editor/keyboard-move).

use crate::core::handle::Handle;
use crate::editor::interaction::gizmo::{Drag, Part};
use crate::simulation::space::Transform;

/// The `Dragging` struct is the entity a gizmo drag or a grab changes, from its start until it ends.
pub(crate) struct Dragging {
	pub(crate) entity: Handle,
	pub(crate) drag: Drag,
	/// What G started, or `None` for a gizmo part held with the pointer's button.
	pub(crate) grab: Option<Grab>,
}

/// The `Grab` struct is what a move started with G keeps besides its [`Drag`].
pub(crate) struct Grab {
	/// The pixel the pointer was at when the grab started, which it measures the pointer's motion from.
	pub(crate) from: [f32; 2],
	/// The pixel its drag starts at: the selection's origin, so the entity doesn't jump to the pointer.
	pub(crate) center: [f32; 2],
	/// The distance typed so far, which replaces the pointer's while there is one.
	typed: String,
}

impl Grab {
	pub(crate) fn new(from: [f32; 2], center: [f32; 2]) -> Self {
		Self {
			from,
			center,
			typed: String::new(),
		}
	}

	/// The pixel the drag is at while the pointer is at `pointer`.
	pub(crate) fn pixel(&self, pointer: [f32; 2]) -> [f32; 2] {
		[0, 1].map(|lane| self.center[lane] + pointer[lane] - self.from[lane])
	}

	/// Adds `character` to the typed distance, and returns whether it's part of one. A minus turns the distance around
	/// wherever it's typed, so it can come last.
	pub(crate) fn type_character(&mut self, character: char) -> bool {
		match character {
			'0'..='9' => self.typed.push(character),
			'.' if !self.typed.contains('.') => self.typed.push(character),
			'-' if self.typed.starts_with('-') => {
				self.typed.remove(0);
			}
			'-' => self.typed.insert(0, character),
			_ => return false,
		}
		true
	}

	/// Erases the last character typed. With none left, the pointer moves the entity again.
	pub(crate) fn erase(&mut self) {
		self.typed.pop();
	}

	/// The typed distance in meters, or `None` while the pointer sets it. One that isn't a number yet, such as a lone
	/// minus, is no distance.
	pub(crate) fn distance(&self) -> Option<f32> {
		(!self.typed.is_empty()).then(|| self.typed.parse().unwrap_or(0.0))
	}

	/// What the grab does to an entity now at `to`, as the shell says it, such as `Move 1.25 m along X`.
	pub(crate) fn label(&self, drag: &Drag, local: bool, to: &Transform) -> String {
		let axes = match drag.part {
			Part::AxisX => "X",
			Part::AxisY => "Y",
			Part::AxisZ => "Z",
			Part::PlaneX => "Y and Z",
			Part::PlaneY => "X and Z",
			Part::PlaneZ => "X and Y",
			// A typed distance needs a direction, and an unlocked grab takes X.
			_ if !self.typed.is_empty() => "X",
			_ => return format!("Move {:.2} m", drag.distance(to)),
		};
		let along = if local { "along local" } else { "along" };
		if self.typed.is_empty() {
			format!("Move {:.2} m {along} {axes}", drag.distance(to))
		} else {
			format!("Move {} m {along} {axes}", self.typed)
		}
	}
}

/// What locking a grab to `asked` does while it's locked to `part`, along the entity's own axes when `local`: the
/// part it moves along next, and whether along the entity's own axes. Asking again goes from the world's axes to the
/// entity's, and then back to no lock.
pub(crate) fn next_lock(part: Part, local: bool, asked: Part) -> (Part, bool) {
	match (part == asked, local) {
		(false, _) => (asked, false),
		(true, false) => (asked, true),
		(true, true) => (Part::Center, false),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_typed_distance_takes_one_point_and_a_minus_anywhere() {
		let mut grab = Grab::new([0.0; 2], [0.0; 2]);
		assert_eq!(grab.distance(), None, "the pointer sets the distance until one is typed");
		for character in "1.5".chars() {
			assert!(grab.type_character(character));
		}
		assert!(!grab.type_character('.') && !grab.type_character('g'));
		assert_eq!(grab.distance(), Some(1.5));
		grab.type_character('-');
		assert_eq!(grab.distance(), Some(-1.5));
		grab.type_character('-');
		assert_eq!(grab.distance(), Some(1.5));
		for _ in 0..3 {
			grab.erase();
		}
		assert_eq!(grab.distance(), None);
		grab.type_character('-');
		assert_eq!(grab.distance(), Some(0.0), "a lone minus is no distance yet");
	}

	#[test]
	fn a_lock_goes_from_the_worlds_axis_to_the_entitys_to_none() {
		let world = next_lock(Part::Center, false, Part::AxisX);
		assert_eq!(world, (Part::AxisX, false));
		let own = next_lock(world.0, world.1, Part::AxisX);
		assert_eq!(own, (Part::AxisX, true));
		assert_eq!(next_lock(own.0, own.1, Part::AxisX), (Part::Center, false));
		assert_eq!(
			next_lock(own.0, own.1, Part::PlaneY),
			(Part::PlaneY, false),
			"another key starts over"
		);
	}
}
