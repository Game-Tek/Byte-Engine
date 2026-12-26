//! The kit's list highlight, which slides behind a list's picked row. The rows are [`super::Button`]s in
//! [`super::Look::Quiet`].

use super::theme::{self, CONTROL_CORNER, SQUIRCLE};
use crate::editor::views::drawer;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{
	Animation, AnimationHandle, Position, Smoothing, Transform,
};

/// The `Highlight` struct marks the picked row of a list, such as the palette's highlighted result, and slides from row to row as the pick moves, on the curve the editor's camera glides on.
///
/// Declare it before the rows, so they draw over it. It moves by its transform, so following the pick never lays the
/// list out again.
pub(crate) struct Highlight<C: 'static> {
	frame: EvaluationContext<C>,
	slide: AnimationHandle<C, f32, Smoothing>,
	/// Whether it shows, so it appears where it belongs instead of sliding in from the first row.
	shown: bool,
}

impl<C: 'static> Highlight<C> {
	/// Declares a highlight `width` wide and `height` tall under `parent` at `position`, where its first row starts,
	/// hidden until [`Self::follow`] shows it.
	pub(crate) async fn declare(parent: &mut EvaluationContext<C>, position: Position, width: f32, height: f32) -> Self {
		let frame = parent
			.element("highlight")
			.container(|c| {
				c.position(position)
					.width(width.into())
					.height(height.into())
					.corner_radius(CONTROL_CORNER)
					.corner_exponent(SQUIRCLE)
					.opacity(0.0)
					.style(theme::row(true, false))
			})
			.await;
		let id = frame.id();
		let slide = parent
			.animation(Animation::new(0.0, drawer::following()), move |frame, v| {
				frame.update_container(id, |c| c.transform(Transform::identity().translate_y(v.current)))
			})
			.await;
		Self {
			frame,
			slide,
			shown: false,
		}
	}

	/// Shows the highlight `width` wide, such as narrower beside a scroll bar.
	pub(crate) async fn set_width(&mut self, width: f32) {
		self.frame.update_container(|c| c.display_width(width.into())).await;
	}

	/// Sends the highlight `offset` down from the first row, or hides it for `None`. One that wasn't showing appears in
	/// place; one that was slides there.
	pub(crate) async fn follow(&mut self, offset: Option<f32>) {
		match (offset, self.shown) {
			(None, _) => {
				self.frame.update_container(|c| c.opacity(0.0)).await;
				self.shown = false;
			}
			(Some(offset), false) => {
				self.slide.snap(offset).await;
				self.frame
					.update_container(|c| c.opacity(1.0).transform(Transform::identity().translate_y(offset)))
					.await;
				self.shown = true;
			}
			(Some(offset), true) => self.slide.set_target(offset).await,
		}
	}
}
