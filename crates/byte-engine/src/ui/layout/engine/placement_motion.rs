//! Springs that move a container's children to where its flow places them; see
//! [Placement motion](/docs/reference/gui/layout#placement-motion).
//!
//! This module only keeps each child's spring and turns it into the child's placement shift, which it writes into the
//! tree as a visual edit. The visual pass draws the shift; layout, hits, and focus never read it.

use super::*;
use crate::{
	accessibility::MotionPreference,
	simulation::time::MediaTime,
	ui::{Spring, animation::Animation, flow::Offset, layout::in_flow},
};

/// The `PlacementMotion` struct owns the spring of every child of a container with a placement spring, keyed by the
/// child's id so a child keeps its motion when a reorder moves it to another tree index.
#[derive(Default)]
pub(super) struct PlacementMotion {
	/// Each child's offset from its container, headed where the last layout placed it.
	lanes: HashMap<Id, Animation<Offset, Spring>>,
	/// Whether any lane wasn't settled after the last retarget or step, so an idle frame skips the lanes.
	moving: bool,
}

impl PlacementMotion {
	/// Reports whether any child's spring isn't settled, so the engine asks for another frame.
	pub(super) fn moving(&self) -> bool {
		self.moving
	}

	/// Heads each child of a container with a placement spring toward where `placement` puts it, keeping where it
	/// stands and its speed, and writes the shifts that follow. A child new to its container starts at rest there, and
	/// a child that left one stops at its target.
	///
	/// `placement` holds the elements the last layout placed, in layout units, and `indices` each tree index's offset
	/// into it, or `usize::MAX`.
	pub(super) fn retarget(&mut self, tree: &mut RetainedTree, placement: &[LayoutElement], indices: &[usize]) {
		for element in placement {
			let Some((spring, parent)) = spring_of_parent(tree, element.index, indices) else {
				continue;
			};
			let from = placement[indices[parent]].position;
			let target = Offset::new(element.position.x() - from.x(), element.position.y() - from.y());
			let lane = self.lanes.entry(element.id).or_insert_with(|| Animation::new(target, spring));
			// A spring's retarget is a no-op, so setting the same spring again keeps the child's motion.
			lane.set_motion(spring);
			lane.set_target(target);
			write_shift(tree, element.id, lane);
		}
		// A lane whose child left its container, or whose container lost its spring or its place, stops at its target.
		self.lanes.retain(|&id, _| {
			let placed = tree
				.index_of_id(id)
				.filter(|&index| indices.get(index).is_some_and(|&offset| offset != usize::MAX));
			let kept = placed.is_some_and(|index| spring_of_parent(tree, index, indices).is_some());
			if !kept {
				tree.set_motion(id, |motion| motion.placement_shift = Offset::new(0, 0));
			}
			kept
		});
		self.moving = self.lanes.values().any(|lane| !lane.is_settled());
	}

	/// Moves every spring that isn't settled by `elapsed`, or straight to its target under reduced `motion`, and writes
	/// the shifts that follow. A child whose container lost its spring since the last layout stops at its target.
	pub(super) fn step(&mut self, tree: &mut RetainedTree, elapsed: MediaTime, motion: MotionPreference) {
		if !self.moving {
			return;
		}
		let mut moving = false;
		for (&id, lane) in self.lanes.iter_mut() {
			if lane.is_settled() {
				continue;
			}
			let parent = tree.index_of_id(id).and_then(|index| tree.parent(index));
			let spring = parent.and_then(|parent| placement_at(tree, parent));
			match spring {
				Some(spring) => {
					lane.set_motion(spring);
					super::runtime::advance(lane, elapsed, motion);
				}
				None => lane.snap(lane.target()),
			}
			write_shift(tree, id, lane);
			moving |= !lane.is_settled();
		}
		self.moving = moving;
	}
}

/// Returns the placement spring of the container whose flow places the element at `index`, and that container's index,
/// or `None` when the element isn't in its parent's flow, or its parent has no spring or wasn't placed.
fn spring_of_parent(tree: &RetainedTree, index: usize, indices: &[usize]) -> Option<(Spring, usize)> {
	if !in_flow(&tree.elements[index]) {
		return None;
	}
	let parent = tree.parent(index)?;
	let spring = placement_at(tree, parent)?;
	(indices[parent] != usize::MAX).then_some((spring, parent))
}

/// Returns the placement spring of the element at `index`, when it's a container with one.
fn placement_at(tree: &RetainedTree, index: usize) -> Option<Spring> {
	match &tree.elements[index].primitive {
		Primitives::Container(container) => container.placement(),
		_ => None,
	}
}

/// Writes the shift `animation` stands at: where it stands minus where it's headed.
fn write_shift(tree: &mut RetainedTree, id: Id, animation: &Animation<Offset, Spring>) {
	tree.set_motion(id, |motion| motion.placement_shift = animation.current() - animation.target());
}
