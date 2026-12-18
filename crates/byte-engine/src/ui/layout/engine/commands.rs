//! Structural changes components make to their engine, and how the engine applies them.
//!
//! A component makes one by awaiting a change such as [`EvaluationContext::remove`], which applies it while the
//! component's task is polled, like an element declaration. A mounted component dropped before it ended, as the
//! losing branch of a `select!` is, cannot reach the engine from its destructor, so it sends the removal of its scope
//! through the engine's channel instead. [`UiPoll::apply_commands`] applies those before every direct write and after
//! every task poll, so every change lands in the order it happened.

use super::*;

/// The `UiCommand` enum is one structural change to the retained tree or runtime, such as a removal.
///
/// Components make these through futures such as [`EvaluationContext::remove`], and dropped mounts send them; see
/// the module documentation. Next, see [`apply`], which applies one.
pub(super) enum UiCommand {
	/// Removes everything declared under `path` with the tasks declared there, or, with `owner`, the tasks that
	/// mounted scope owns instead. Two live mounts can share a path, so a mounted scope ends by its owner.
	Remove { path: u64, owner: Option<ScopeId> },
	/// Moves `child` under `parent` as its last child.
	Reparent { child: Id, parent: Id },
	/// Makes `target` its layer's focused element, or leaves the layer without one if `target` was it.
	Focus { target: Id, focused: bool },
	/// Heads the scroll of the container `target` to `offset`; see [Scrolling](/docs/reference/gui/layout#scrolling).
	ScrollTo { target: Id, offset: crate::ui::Offset },
	/// Edits the container `target` with `edit`, such as an interrupted animation run's end; see [`Animate`].
	Edit { target: Id, edit: ContainerEdit },
	/// Stops and forgets an animation whose [`super::AnimationHandle`] dropped.
	RemoveAnimation(AnimationId),
}

/// An edit a dropped future hands the engine, since its destructor can't reach the tree itself.
pub(super) type ContainerEdit = Box<dyn for<'s> FnOnce(Properties<'s, Container>) -> Properties<'s, Container>>;

/// Applies one command. Invalid requests, such as moving a removed element, are logged and skipped.
///
/// Removing a scope drops the futures of the tasks declared in it. A dropped mounted component sends the command that
/// ends its own scope, so the caller drains the channel afterwards.
pub(super) fn apply(command: UiCommand, runtime: &mut Runtime, tree: &mut RetainedTree) {
	match command {
		UiCommand::Remove { path, owner } => {
			let removed = tree.remove_scope(path);
			if !removed.is_empty() {
				runtime.remove_targets(removed);
			}
			runtime.end_tasks(|task| match owner {
				Some(owner) => task.owner == owner,
				None => tree.path_is_under(task.path, path),
			});
		}
		UiCommand::Reparent { child, parent } => tree.reparent(child, parent),
		UiCommand::Focus { target, focused: true } => runtime.request_focus(target, tree.layer_of(target)),
		UiCommand::Focus { target, focused: false } => runtime.release_focus(target),
		UiCommand::ScrollTo { target, offset } => runtime.scroll.scroll_to(target, offset),
		UiCommand::Edit { target, edit } => {
			// A container removed since the edit was sent has nothing left to edit.
			tree.update_element(target, |element, spares| {
				super::properties::properties::<Container>(element, spares)
					.map(edit)
					.is_some()
			});
		}
		UiCommand::RemoveAnimation(id) => runtime.remove_animation(id),
	}
}
