//! The kit's drawer: a panel that runs a window's height against its left or right edge and slides out past it.

use super::surfaces::panel;
use super::theme::{INSET, SECTION_GAP};
use crate::editor::views::drawer;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Anchor, AnimationHandle, ElementKey, Easing, Position, Sizing, Transform, flow};

/// How far a drawer reaches past the window's edge, which hides its corners there, so only the corners facing the
/// window's content are round.
pub(crate) const TUCK: f32 = 24.0;
/// How much further than its width a drawer moves to hide, so its shadow hides too.
const SHADOW_ROOM: f32 = 32.0;

/// The `Side` enum is the window edge a [`Drawer`] runs against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
	Left = 0,
	Right = 1,
}

/// The `Drawer` struct is a side panel a window shows its tools in, such as the scene's list or a resource's
/// properties, which slides in as the window opens it and out once it doesn't need it.
///
/// The owner decides when it shows and calls [`Self::follow`]; the engine moves it from wherever it stands.
pub(crate) struct Drawer<C: 'static> {
	/// The panel itself, for the owner to restyle or to hang what moves with it on.
	pub(crate) frame: EvaluationContext<C>,
	/// How much of the drawer shows, from 0, hidden past the window's edge, to 1, in place.
	pub(crate) shown: AnimationHandle<C, f32, Easing>,
}

impl<C: 'static> Drawer<C> {
	/// Declares a drawer `width` wide and `height` tall against the window's `side` under `parent`, `shown` of it
	/// showing. Returns it with its content: a column inside its insets, which the owner fills in.
	pub(crate) async fn declare(
		parent: &mut EvaluationContext<C>,
		key: impl Into<ElementKey>,
		side: Side,
		width: f32,
		height: Sizing,
		shown: f32,
	) -> (Self, EvaluationContext<C>) {
		let anchor = match side {
			Side::Left => Anchor::Start(-TUCK),
			Side::Right => Anchor::End(-TUCK),
		};
		let mut frame = panel(parent, key, |c| {
			c.position(Position::anchored(anchor, Anchor::Start(0.0)))
				.width((width + TUCK).into())
				.height(height)
				.flow(flow::row)
				.transform(transform(side, width, shown))
		})
		.await;
		// Padding is the same on both sides, so a spacer keeps the content past the part tucked behind a left edge.
		let lead = match side {
			Side::Left => TUCK + INSET,
			Side::Right => INSET,
		};
		frame
			.element("lead")
			.container(|c| c.width(lead.into()).height(0.into()))
			.await;
		let content = frame
			.element("content")
			.container(|c| {
				c.width((width - INSET * 2.0).into())
					.height(Sizing::full())
					.padding(0.0, INSET)
					// A list's scroll bar stands in the inset beside it.
					.clip(false)
					.flow(flow::column_with_gap(SECTION_GAP))
			})
			.await;
		let id = frame.id();
		let shown = parent
			.animation(drawer::shown(shown), move |frame, v| {
				frame.update_container(id, |c| c.transform(transform(side, width, v.current)))
			})
			.await;
		(Self { frame, shown }, content)
	}

	/// Turns the drawer toward `open` from wherever it stands; the engine moves it from there.
	pub(crate) async fn follow(&self, open: bool) {
		self.shown
			.update(|shown| drawer::head(shown, open, drawer::ENTER, drawer::EXIT))
			.await;
	}

	/// Whether the drawer has left: it's hidden and not on its way back.
	pub(crate) async fn gone(&self) -> bool {
		self.shown.current().await == 0.0 && self.shown.target().await == 0.0
	}

	pub(crate) async fn remove(mut self) {
		self.frame.remove().await;
	}
}

/// The transform that shows `shown` of a drawer `width` wide on `side`, from 0, hidden past the window's edge, to 1,
/// in place.
fn transform(side: Side, width: f32, shown: f32) -> Transform {
	let hidden = (1.0 - shown) * (width + SHADOW_ROOM);
	Transform::identity().translate_x(match side {
		Side::Left => -hidden,
		Side::Right => hidden,
	})
}
