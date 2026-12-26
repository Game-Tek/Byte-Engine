//! The kit's scroll bar, which shows how much of a scrolling container's content is in view, and where.

use super::theme;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Anchor, Depth, Events, LayoutExtent, Position, Transform, Values};
use crate::utils::r#async::select;

/// How wide the bar is.
const WIDTH: f32 = 4.0;
/// The room between the bar and the container's right edge.
const MARGIN: f32 = 2.0;
/// The shortest the bar gets, so it's still seen beside a very long list.
const SHORTEST: f32 = 24.0;
/// The room an entry beside the bar leaves it: the bar, and its margin on both sides.
pub(super) const ROOM: f32 = WIDTH + MARGIN * 2.0;

/// Declares a scroll bar over the right edge of `container`, which scrolls down with
/// [`Properties::scroll`](crate::ui::Properties::scroll). It follows the content on its own, shows only while there's
/// more than fits, and lets the pointer through to what's under it.
///
/// `placed` gets where the bar starts and ends down the window each time that changes, or `None` while it doesn't show.
/// Keep it in the context for the entries that make way with [`make_way`].
pub(crate) async fn scroll_bar<C: 'static>(
	container: &mut EvaluationContext<C>,
	placed: impl Fn(&mut C, Option<[f32; 2]>) + Clone + 'static,
) {
	container
		.element("scroll bar")
		.component(async move |ctx| follow(ctx, placed).await)
		.await;
}

/// Narrows what `entry` paints while the pointer is on it and the bar that `bar` reads, as [`scroll_bar`] placed it, is
/// beside it. An entry paints its box only under the pointer, so the others have nothing to narrow and sleep.
///
/// Only the display width changes: a layout replay would draw the scrolling content without motion blur.
pub(crate) async fn make_way<C: 'static>(
	entry: &mut EvaluationContext<C>,
	bar: impl Fn(&C) -> Option<[f32; 2]> + Clone + 'static,
) {
	entry
		.element("way")
		.component(async move |ctx| {
			loop {
				ctx.on(Events::PointerEntered).await;
				let mut bar = ctx.proactive(bar.clone());
				loop {
					select! {
						_ = ctx.on(Events::PointerExited) => break,
						_ = bar.next() => {},
					}
					let Some(place) = ctx.geometry().await else { continue };
					let (top, width) = (place.display.y(), place.logical.width());
					let inset = bar
						.latest()
						.copied()
						.flatten()
						.map_or(0.0, |bar| inset([top, top + place.display.height()], bar));
					ctx.update_container(|c| c.display_width((width - inset).max(0.0).into()))
						.await;
				}
			}
		})
		.await;
}

/// How much an entry between `entry`'s two ends narrows for a bar between `bar`'s: the bar's whole room beside it, and
/// less the farther it is above or below, so the entry gives way smoothly as the bar arrives.
fn inset(entry: [f32; 2], bar: [f32; 2]) -> f32 {
	let gap = (bar[0] - entry[1]).max(entry[0] - bar[1]).max(0.0);
	(ROOM - gap).max(0.0)
}

/// How much an entry narrows for the bar of the container it's in, for one that's lit without the pointer on it; see
/// [`make_way`] otherwise. `entry` is where it starts and ends in the content, and the rest is as [`place`] takes it.
pub(super) fn way(entry: [f32; 2], visible: f32, overflow: f32, scrolled: f32) -> f32 {
	place(visible, overflow, scrolled).map_or(0.0, |(top, height)| {
		inset(entry.map(|end| end - scrolled), [top, top + height])
	})
}

/// Declares the bar under `ctx`, the scrolling container, and keeps it matching the container's extent and scroll.
async fn follow<C: 'static>(ctx: &mut EvaluationContext<C>, placed: impl Fn(&mut C, Option<[f32; 2]>) + Clone + 'static) {
	// Out of the container's flow, so it doesn't scroll with the content.
	let mut bar = ctx
		.element("bar")
		.container(|c| {
			c.position(Position::anchored(Anchor::End(MARGIN), Anchor::Start(0.0)))
				.width(WIDTH.into())
				.height(SHORTEST.into())
				.corner_radius(WIDTH * 0.5)
				.corner_exponent(theme::SQUIRCLE)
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
		let start = ctx.geometry().await.map_or(0.0, |geometry| geometry.display.y());
		let placed = placed.clone();
		ctx.with(move |context| placed(context, place.map(|(top, height)| [start + top, start + top + height])))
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
	use super::{ROOM, inset, place, way};

	#[test]
	fn an_entry_makes_way_as_the_bar_arrives() {
		assert_eq!(inset([100.0, 126.0], [90.0, 114.0]), ROOM, "The bar is beside it.");
		assert_eq!(inset([100.0, 126.0], [126.0, 150.0]), ROOM, "The bar touches it.");
		assert_eq!(
			inset([100.0, 126.0], [126.0 + ROOM * 0.25, 160.0]),
			ROOM * 0.75,
			"The bar nears it."
		);
		assert_eq!(inset([100.0, 126.0], [40.0, 64.0]), 0.0, "The bar is away.");

		// A container 100 tall over 400 of content has a bar 25 tall.
		assert_eq!(way([0.0, 26.0], 100.0, 300.0, 0.0), ROOM, "The bar is beside the first.");
		assert_eq!(way([52.0, 78.0], 100.0, 300.0, 0.0), 0.0, "The third is under it.");
		assert_eq!(way([374.0, 400.0], 100.0, 300.0, 300.0), ROOM, "At the end it's beside the last.");
		assert_eq!(way([0.0, 26.0], 100.0, 0.0, 0.0), 0.0, "There's no bar when everything fits.");
	}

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
