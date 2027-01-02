use crate::ui::{
	Container,
	components::{curve::Curve, image::Image, path::Path, text::Text},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Events {
	Actuated,
	Scrolled,
	/// The user asked to change the value under the pointer by scrolling over it, as with Alt held; see
	/// [`Engine::adjust`](crate::ui::Engine::adjust). Delivered like [`Self::Scrolled`], with the same
	/// [`super::UiEvent::delta`], but nothing scrolls.
	Adjusted,
	/// The user asked for the menu of what's under the pointer, as with a right click; see
	/// [`Engine::request_menu`](crate::ui::Engine::request_menu). Delivered to the surface under the pointer and then to
	/// each ancestor, so a row can answer for the text in it.
	MenuRequested,
	/// The pointer was pressed on this element and the engine holds it until
	/// release or cancellation. Delivered to the surface under the press.
	Grabbed,
	/// The held element moved past the drag threshold. Delivered to the source
	/// once per evaluation while the pointer moves, with
	/// [`super::UiEvent::delta`] set to the offset from the press point in the units of the source's parent: inside
	/// a scaled or turned layer, the layer's own units, so moving the source by it keeps it under the pointer.
	Dragged,
	/// A source was released over this element or one of its descendants.
	/// Delivered to the target under the release point, then to each ancestor,
	/// with [`super::UiEvent::source`] set. The source never receives its own drop.
	Dropped,
	/// A grab ended by release or cancellation. Delivered to the source after any
	/// [`Self::Dropped`] the release produced, with [`super::UiEvent::source`]
	/// set to the surface the drag was dropped on, if any.
	DragEnded,
	/// The pointer moved onto this surface or one of its descendants. Delivered
	/// once per evaluation in which the surface under the pointer changed, to
	/// the new surface and then to each ancestor that did not already contain
	/// the pointer. A held drag source is skipped, so a target under a dragged
	/// item still hears about the pointer.
	PointerEntered,
	/// The pointer left this surface and all of its descendants. Delivered to
	/// the previous surface and then to each ancestor that no longer contains
	/// the pointer, before any [`Self::PointerEntered`] of the same evaluation.
	PointerExited,
	/// A directional focus move found nowhere to go and left focus where it was, such as Down on the bottom row.
	/// Delivered once per such move, repeats included, to the focused element and then to each ancestor, so a screen
	/// can answer every blocked move in one place, such as with a short sound. See
	/// [Directional moves](/docs/reference/gui/focus#directional-moves).
	FocusBlocked,
	/// The user asked to close the window the interface fills, such as with its close button; see
	/// [`Engine::request_close`](crate::ui::Engine::request_close). Delivered to the root component's own element, which
	/// decides whether the window closes, such as after asking about unsaved work.
	CloseRequested,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, facet::Facet)]
#[repr(u8)]
pub enum Key {
	Escape,
	Backspace,
	Enter,
	Up,
	Down,
}

impl Key {
	/// How many keys there are.
	pub(crate) const COUNT: usize = Self::Down as usize + 1;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextEdit {
	Inserted(char),
	Deleted(char),
}

impl TextEdit {
	pub fn apply_to(self, content: &mut String) {
		match self {
			Self::Inserted(character) => content.push(character),
			Self::Deleted(character) => {
				if content.ends_with(character) {
					content.pop();
				}
			}
		}
	}
}

/// The `Primitives` enum holds the kind-specific state of one element the engine owns.
///
/// Layout, hit testing, and rendering match on it to reach what only that kind has, such as a container's flow or
/// a text's content. The state every kind shares, such as style and transform, lives on the tree node instead.
pub enum Primitives {
	Container(Container),
	Curve(Curve),
	Path(Path),
	Image(Image),
	Text(Text),
}

impl Primitives {
	/// Reports whether pointer hit testing can find this element.
	///
	/// Containers opt in with [`crate::ui::Properties::hit_testable`], editable text is always a target, and curves
	/// are one once they have a hit width.
	pub(crate) fn hit_testable(&self) -> bool {
		match self {
			Primitives::Container(container) => container.takes_hits(),
			Primitives::Text(text) => text.editable,
			Primitives::Curve(curve) => curve.hit_width().is_some(),
			Primitives::Path(_) | Primitives::Image(_) => false,
		}
	}
}
