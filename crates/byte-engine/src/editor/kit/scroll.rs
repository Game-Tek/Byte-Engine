//! The kit's scroll bar, which shows how much of a scrolling container's content is in view, and where.

use super::theme;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Anchor, Depth, LayoutExtent, Position, Transform, Values};
use crate::utils::r#async::select;

/// How wide the bar is.
const WIDTH: f32 = 4.0;
/// The room between the bar and the container's right edge.
const MARGIN: f32 = 2.0;
/// The shortest the bar gets, so it's still seen beside a very long list.
const SHORTEST: f32 = 24.0;

/// Declares a scroll bar over the right edge of `container`, which scrolls down with
/// [`Properties::scroll`](crate::ui::Properties::scroll). It follows the content on its own, shows only while there's
/// more than fits, and lets the pointer through to what's under it.
pub(crate) async fn scroll_bar<C: 'static>(container: &mut EvaluationContext<C>) {
	container.element("scroll bar").component(async |ctx| follow(ctx).await).await;
}

/// Declares the bar under `ctx`, the scrolling container, and keeps it matching the container's extent and scroll.
async fn follow<C: 'static>(ctx: &mut EvaluationContext<C>) {
	// Out of the container's flow, so it doesn't scroll with the content.
	let mut bar = ctx
		.element("bar")
		.container(|c| {
			c.position(Position::anchored(Anchor::End(MARGIN), Anchor::Start(0.0)))
				.width(WIDTH.into())
				.height(SHORTEST.into())
				.corner_radius(WIDTH * 0.5)
				.hit_testable(false)
				.opacity(0.0)
				.depth(Depth::Relative(1))
				.style(theme::scroll_bar())
		})
		.await;
	let mut extent = LayoutExtent::default();
	let mut scrolled = Values::default();
	loop {
		select! {
			changed = ctx.extent_change(extent) => extent = changed,
			changed = ctx.scroll_change(scrolled) => scrolled = changed,
		}
		let place = place(extent.size.y(), extent.overflow().y(), scrolled.current.y());
		bar.update_container(|c| match place {
			Some((top, height)) => c
				.height(height.into())
				.transform(Transform::identity().translate_y(top))
				.opacity(1.0),
			None => c.opacity(0.0),
		})
		.await;
	}
}

/// Where the bar starts and how tall it is, in a container `visible` tall whose content reaches `overflow` further and
/// is scrolled by `scrolled`, or `None` when everything fits. Content pulled past an end leaves the bar at that end.
fn place(visible: f32, overflow: f32, scrolled: f32) -> Option<(f32, f32)> {
	if visible <= 0.0 || overflow <= 0.0 {
		return None;
	}
	let height = (visible * visible / (visible + overflow)).max(SHORTEST).min(visible);
	Some(((scrolled / overflow).clamp(0.0, 1.0) * (visible - height), height))
}

#[cfg(test)]
mod tests {
	use super::place;

	#[test]
	fn the_bar_is_as_long_as_the_share_in_view_and_runs_from_end_to_end() {
		assert_eq!(place(100.0, 0.0, 0.0), None, "Everything fits.");
		assert_eq!(place(100.0, 100.0, 0.0), Some((0.0, 50.0)));
		assert_eq!(place(100.0, 100.0, 50.0), Some((25.0, 50.0)));
		assert_eq!(place(100.0, 100.0, 100.0), Some((50.0, 50.0)));
		assert_eq!(place(100.0, 100.0, 130.0), Some((50.0, 50.0)), "It stops at the end.");
		assert_eq!(place(100.0, 100.0, -30.0), Some((0.0, 50.0)), "It stops at the start.");
		assert_eq!(
			place(100.0, 9900.0, 9900.0),
			Some((76.0, 24.0)),
			"It stays long enough to see."
		);
	}
}
