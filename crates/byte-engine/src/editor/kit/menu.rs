//! The kit's menu: a small panel of actions at the pointer, for what a right click landed on.

use std::future::poll_fn;
use std::pin::pin;
use std::task::Poll;

use super::buttons::{Button, Face, Look};
use super::fields::Typing;
use super::surfaces::panel;
use super::theme::{self, CONTROL_CORNER};
use crate::editor::views::drawer;
use crate::editor::views::palette::{ENTER, EXIT};
use crate::rendering::Pointer;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::{Events, Key};
use crate::ui::{Depth, LayoutExtent, Sizing, flow};
use crate::utils::r#async::{FutureExt as _, select};

/// The room between the menu's panel and its items.
const PADDING: f32 = 3.0;
/// The height of an item.
const ROW: f32 = 24.0;
/// The room between an item's end and its text.
const TEXT_PADDING: f32 = 8.0;

/// Opens a menu of `items`, `width` wide, at the pointer, and returns the index of the one the user clicks, or `None`
/// when they leave it. Call it when `over` gets [`Events::MenuRequested`]. `typing` runs around the open menu, which
/// takes the keys.
pub(crate) async fn menu<C: 'static>(
	over: &mut EvaluationContext<C>,
	width: f32,
	items: &[&str],
	typing: Typing<C>,
) -> Option<usize> {
	let from = over.geometry().await?.display;
	let at = over.pointer().await.position;
	over.with(move |ctx: &mut C| typing(ctx, true)).await;
	// Over the whole window, whatever `over` is in. A press on it closes the menu.
	let mut cover = over
		.element("menu")
		.container(|c| {
			c.depth(Depth::absolute(theme::LIST_DEPTH))
				.absolute_position(-from.x(), -from.y())
				.width(Sizing::full())
				.height(Sizing::full())
				.hit_testable(true)
				.pointer(Pointer::Default)
				.opacity(0.0)
		})
		.await;
	let window = cover.extent_change(LayoutExtent::default()).await;
	let height = items.len() as f32 * ROW + PADDING * 2.0;
	let mut frame = panel(&mut cover, "panel", |c| {
		// Near the window's edge it moves in as far as it needs to fit.
		let place = |at: f32, size: f32, room: f32| at.min(room - size).max(0.0);
		c.absolute_position(place(at.x, width, window.size.x()), place(at.y, height, window.size.y()))
			.width(width.into())
			.height(height.into())
			.corner_radius(CONTROL_CORNER + PADDING)
			.padding(PADDING, PADDING)
			.flow(flow::column)
			.role(crate::ui::Role::Menu)
	})
	.await;
	let mut buttons = Vec::with_capacity(items.len());
	for (index, item) in items.iter().enumerate() {
		let button = Button::declare(&mut frame, ("item", index), Look::Row, Face::Label(item), |c| {
			c.width((width - PADDING * 2.0).into())
				.height(ROW.into())
				.padding(TEXT_PADDING, 0.0)
				.flow(flow::centered_row)
		});
		buttons.push(button.await);
	}
	let id = cover.id();
	let shown = cover
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(id, |c| c.opacity(v.current));
		})
		.await;
	shown.update(|shown| drawer::head(shown, true, ENTER, EXIT)).await;

	let mut waits: Vec<_> = buttons.iter_mut().map(|button| Box::pin(button.clicked())).collect();
	let clicked = poll_fn(|cx| {
		let clicked = waits.iter_mut().position(|wait| wait.as_mut().poll(cx).is_ready());
		clicked.map_or(Poll::Pending, Poll::Ready)
	});
	let mut clicked = pin!(clicked.fuse());
	let picked = loop {
		frame.request_focus().await;
		select! {
			index = clicked => break Some(index),
			_ = frame.on_key(Key::Escape) => break None,
			_ = cover.on(Events::Actuated) => break None,
			_ = cover.on(Events::MenuRequested) => break None,
			// The menu was placed for the window it opened in.
			_ = cover.extent_change(window) => break None,
			// A press on the panel takes the focus, which the loop asks for again.
			_ = frame.focus_change(true) => {},
		}
	};
	over.with(move |ctx: &mut C| typing(ctx, false)).await;
	shown.update(|shown| drawer::head(shown, false, ENTER, EXIT)).await;
	shown.settled().await;
	cover.remove().await;
	picked
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size, UiPoint};

	const WINDOW: [f32; 2] = [400.0, 200.0];

	/// Asks for the menu of a surface that fills the window at `at`, in layout units, then plays `then`, and returns what
	/// was picked and whether the menu is closed.
	fn picked(at: [f32; 2], then: impl Fn(&mut Engine<Option<Option<usize>>>)) -> (Option<Option<usize>>, bool) {
		let mut engine = Engine::with_context(None);
		engine.mount(async |ctx: &mut EvaluationContext<Option<Option<usize>>>| {
			let mut surface = ctx.element("surface").container(|c| c.size(Sizing::full()).hit_testable(true)).await;
			surface.on(Events::MenuRequested).await;
			let picked = menu(&mut surface, 100.0, &["Copy", "Save"], |_, _| {}).await;
			ctx.with(move |ctx| *ctx = Some(picked)).await;
			std::future::pending::<()>().await;
		});
		settle(&mut engine);
		engine.request_menu(window(at));
		settle(&mut engine);
		then(&mut engine);
		settle(&mut engine);
		(*engine.ctx(), engine.find(["surface", "menu"]).is_none())
	}

	fn window([x, y]: [f32; 2]) -> UiPoint {
		UiPoint::new(x / WINDOW[0] * 2.0 - 1.0, 1.0 - y / WINDOW[1] * 2.0)
	}

	fn settle<C: 'static>(engine: &mut Engine<C>) {
		for _ in 0..60 {
			engine.advance_clock(MediaTime::from_millis(16));
			engine.evaluate(Size::new(WINDOW[0], WINDOW[1]), &bumpalo::Bump::new());
		}
	}

	fn click<C: 'static>(engine: &mut Engine<C>, at: [f32; 2]) {
		engine.pointer_moved(window(at));
		engine.pointer_pressed(window(at));
		engine.pointer_released(window(at));
	}

	#[test]
	fn a_click_picks_an_item_and_one_elsewhere_or_escape_leaves() {
		let second = [20.0, PADDING + ROW * 1.5];
		let at = [50.0, 60.0];
		let over = [at[0] + second[0], at[1] + second[1]];
		assert_eq!(picked(at, |engine| click(engine, over)), (Some(Some(1)), true));
		assert_eq!(picked(at, |engine| click(engine, [300.0, 20.0])), (Some(None), true));
		let escape = |engine: &mut Engine<_>| engine.update_key_state(Key::Escape, true);
		assert_eq!(picked(at, escape), (Some(None), true));
	}

	#[test]
	fn a_menu_asked_for_at_the_windows_corner_fits_in_it() {
		let last = [WINDOW[0] - 20.0, WINDOW[1] - PADDING - ROW * 0.5];
		assert_eq!(picked([399.0, 199.0], |engine| click(engine, last)), (Some(Some(1)), true));
	}
}
