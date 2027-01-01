//! Draws the toast stacks: one card per toast, easing toward the place
//! [`Toasts::placement`](crate::editor::views::toasts::Toasts::placement) gives it. A card lands in the window's
//! bottom-right corner, or in the top-right one when the pointer is where it would land.

use super::{Shell, find_icon, when};
use crate::editor::kit;
use crate::editor::kit::theme::{ACCENT, CORNER, ERROR, INFO, MARGIN, MUTED, SQUIRCLE, TEXT, WARNING, panel, solid};
use crate::editor::views::icons;
use crate::editor::views::toasts::{Corner, Tone, WIDTH};
use crate::ui::animation::{Animation, Smoothing};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::Events;
use crate::ui::{Anchor, Depth, LayoutExtent, Position, Sizing, Transform, UiPoint, flow};
use crate::utils::r#async::{FutureExt as _, select};

/// How far past its place a new card starts, on the side its stack doesn't run toward, so it slides in.
const ENTER: f32 = 24.0;
/// How fast a card closes on its place: half the distance in this many seconds.
const HALF_LIFE: f32 = 0.05;

/// Keeps one card per toast, newer cards over older ones, and ages the toasts every frame while any shows.
pub(super) async fn toasts(ctx: &mut EvaluationContext<Shell>) {
	ctx.each_by(
		|shell: &Shell| shell.toasts.list(),
		|toast| toast.id,
		async |holder, toast| holder_view(holder, toast.id).await,
	)
	.await;
	// The toasts age by each frame's time, from the engine's clock.
	let mut dt = 0.0;
	// Nothing ages while no toast shows, so the stack sleeps until one is posted.
	let mut empty = ctx.proactive(|shell: &Shell| shell.toasts.list().is_empty());
	loop {
		let showing = ctx
			.with(move |shell: &mut Shell| {
				shell.toasts.advance(dt);
				!shell.toasts.list().is_empty()
			})
			.await;
		if showing {
			dt = ctx.render().await.as_seconds_f32();
		} else {
			while *empty.next().await {}
			dt = 0.0;
		}
	}
}

/// Where a holder sits in the window's bottom-right and top-right corners.
const BOTTOM: (Anchor, Anchor) = (Anchor::End(MARGIN), Anchor::End(MARGIN));
const TOP: (Anchor, Anchor) = (Anchor::End(MARGIN), Anchor::Start(MARGIN));

/// The holder of toast `id`'s card, against a corner of the window, at the depth the stack gives the toast: a toast
/// posted again comes to the front, so its card's order among the others changes.
///
/// The holder lands in the bottom-right corner unless the pointer is where its card would be, and then in the
/// top-right one. Layout decides that with the card's real size; the holder then stays in that corner.
async fn holder_view(ctx: &mut EvaluationContext<Shell>, id: u64) {
	// Where the pointer is now, as the toast appears; the holder doesn't move away from a pointer that comes later.
	let pointer = ctx.pointer().await.position;
	let mut holder = ctx
		.element("holder")
		.container(move |c| {
			// Anchored at the window's edge, the holder grows away from it with its card's wrapped lines.
			c.depth(Depth::absolute(kit::theme::TOAST_DEPTH))
				.position(Position::anchored(BOTTOM.0, BOTTOM.1).or(TOP.0, TOP.1).clear_of(pointer))
				.width(WIDTH.into())
				.height(Sizing::fit())
				.clip(false)
		})
		.await;
	holder
		.element("card")
		.component(async move |card| card_view(card, id).await)
		.await;
	// The first layout sized the holder by its card and chose its corner.
	holder.extent_change(LayoutExtent::default()).await;
	let (corner, (x, y)) = match holder.position_choice().await {
		Some(1) => (Corner::Top, TOP),
		_ => (Corner::Bottom, BOTTOM),
	};
	// The holder keeps that corner alone, so no later layout, such as after a window resize, moves it to the other.
	holder.update_container(move |c| c.position(Position::anchored(x, y))).await;
	ctx.with(move |shell: &mut Shell| {
		if let Some(toast) = shell.toasts.get_mut(id) {
			toast.corner = Some(corner);
		}
	})
	.await;
	let mut depth = ctx.proactive(move |shell: &Shell| shell.toasts.placement(id).map(|placement| placement.depth));
	loop {
		if let Some(depth) = *depth.next().await {
			holder.update_container(move |c| c.depth(Depth::absolute(kit::theme::TOAST_DEPTH + depth))).await;
		}
	}
}

/// The room for the button of a toast's action and its height, and how far it's from the card's right, where the close button is.
const ACTION: [f32; 2] = [108.0, 26.0];
const ACTION_END: f32 = 42.0;

/// One toast's card: an icon in its tone's color, the title over the detail, the button of its action, a count once the
/// message repeats, and a close button. It follows the pointer, so the stack spreads out, and eases toward its placement.
async fn card_view(ctx: &mut EvaluationContext<Shell>, id: u64) {
	let Some((tone, title, detail, offer)) = ctx
		.with(move |shell: &mut Shell| {
			let toast = shell.toasts.get_mut(id)?;
			let label = toast.action.as_ref().map(|action| action.label);
			Some((toast.tone, toast.title.clone(), toast.detail.clone(), label))
		})
		.await
	else {
		return;
	};
	let (color, badge) = match tone {
		Tone::Done => (ACCENT, icons::TOAST_DONE),
		Tone::Note => (INFO, icons::TOAST_NOTE),
		Tone::Warning => (WARNING, icons::TOAST_WARNING),
		Tone::Error => (ERROR, icons::TOAST_ERROR),
	};
	let mut card = ctx
		.element("card")
		.container(|c| {
			c.width(WIDTH.into())
				.height(Sizing::fit())
				.padding(0.0, 12.0)
				.flow(flow::row)
				.corner_radius(CORNER)
				.corner_exponent(SQUIRCLE)
				.clip(false)
				.hit_testable(true)
				// A screen reader reads the card's message and badge as its content.
				.role(crate::ui::Role::Alert)
				.opacity(0.0)
				.transform(Transform::identity().translate_y(ENTER))
				.style(panel())
		})
		.await;
	let mut holder = card
		.element("badge")
		.container(|c| {
			c.absolute_position(14.0, 12.0)
				.width(18.into())
				.height(18.into())
				.flow(flow::center)
		})
		.await;
	let badge = find_icon(&holder, badge).await;
	kit::icon(&mut holder, &badge, 18.0, color).await;
	// The title over the detail, between the icon and the count, each wrapping to as many lines as it needs; the card
	// grows to hold them.
	card.element("indent")
		.container(|c| c.width(44.into()).height(0.into()))
		.await;
	let mut words = card
		.element("words")
		.container(|c| {
			// The button takes the count's room, since a message that offers something isn't one that repeats.
			let taken = if offer.is_some() { ACTION[0] + ACTION_END + 8.0 } else { 64.0 };
			c.width((WIDTH - 44.0 - taken).into())
				.height(Sizing::fit())
				.flow(flow::column_with_gap(2))
		})
		.await;
	words
		.element("title")
		.text(&title, |t| t.font_size(13.0).wrap(true).style([solid(TEXT)]))
		.await;
	words
		.element("detail")
		.text(&detail, |t| t.font_size(12.0).wrap(true).style([solid(MUTED)]))
		.await;
	let mut count = card
		.element("count")
		.container(|c| {
			c.absolute_position(WIDTH - 62.0, 12.0)
				.width(28.into())
				.height(18.into())
				.flow(flow::center)
		})
		.await
		.text("", |t| t.font_size(11.0).style([solid(MUTED)]))
		.await;
	let mut action = None;
	if let Some(label) = offer {
		let button = kit::Button::declare(&mut card, "action", kit::Look::Raised, kit::Face::Label(label), |c| {
			c.width(Sizing::fit())
				.height(ACTION[1].into())
				.padding(12.0, 0.0)
				.flow(flow::centered_row)
				.position(Position::anchored(Anchor::End(ACTION_END), Anchor::Center(0.0)))
		});
		action = Some(button.await);
	}
	let cross = find_icon(&card, icons::CLOSE_TOAST).await;
	let mut close = kit::Button::declare(&mut card, "close", kit::Look::Quiet(TEXT), kit::Face::Icon(&cross, 12.0), |c| {
		c.width(22.into()).height(22.into()).absolute_position(WIDTH - 32.0, 10.0).label("Dismiss")
	})
	.await;

	// The card stays unseen until its holder reports the corner layout put it in, which sets the way it slides in.
	let mut corner = ctx.proactive(move |shell: &Shell| {
		let toast = shell.toasts.list().iter().find(|toast| toast.id == id)?;
		Some(toast.corner)
	});
	let corner = loop {
		match *corner.next().await {
			Some(Some(corner)) => break corner,
			Some(None) => {}
			// The stack dropped the toast; the stack removes the card next.
			None => return,
		}
	};
	// A card slides in from the window's edge, against its stack's direction, and shrinks toward the edge its stack
	// runs to, so the cards behind the front one peek out past it.
	let enter = -corner.direction() * ENTER;
	let origin = match corner {
		Corner::Bottom => UiPoint::new(0.5, 0.0),
		Corner::Top => UiPoint::new(0.5, 1.0),
	};
	// The card's offset, scale, and opacity, chasing its placement, which moves as the stack spreads and toasts leave.
	// The engine moves the card while it chases.
	let card_id = card.id();
	let look = ctx
		.animation(
			Animation::new([enter, 1.0, 0.0], Smoothing::default().half_life(HALF_LIFE)),
			move |frame, v| {
				let [y, scale, opacity] = v.current;
				frame.update_container(card_id, |c| {
					c.transform(
						Transform::identity()
							.translate_y(y)
							.scale(scale)
							.origin(origin),
					)
					.opacity(opacity)
				});
			},
		)
		.await;
	let mut hovered = false;
	let mut shown_count = 1;
	// The toast's placement, which the stack changes as the toasts age, and how many times it was posted.
	let mut state = ctx.proactive(move |shell: &Shell| {
		let count = shell.toasts.list().iter().find(|toast| toast.id == id)?.count;
		Some((shell.toasts.placement(id)?, count))
	});
	state.next().await;
	// Whether the stack was last told the pointer is over the card, and the card extent it was last told.
	let mut told_over = false;
	let mut told_extent = LayoutExtent::default();
	loop {
		select! {
			_ = close.clicked() => {
				ctx.with(move |shell: &mut Shell| shell.toasts.dismiss(id)).await;
			},
			_ = when(action.as_mut().map(|action| action.clicked())).fuse() => {
				ctx.with(move |shell: &mut Shell| {
					if let Some(action) = shell.toasts.act(id) {
						shell.queue(action);
					}
				})
				.await;
			},
			_ = card.on(Events::PointerEntered) => hovered = true,
			_ = card.on(Events::PointerExited) => hovered = false,
			_ = state.next() => {},
			extent = card.extent_change(told_extent) => {
				told_extent = extent;
				let height = extent.size.y();
				ctx.with(move |shell: &mut Shell| {
					if let Some(toast) = shell.toasts.get_mut(id) {
						toast.height = height;
					}
				})
				.await;
			},
		}
		// Hover reaches the card through the close button over it, so the pointer on it still holds the stack open.
		let over = hovered;
		if over != told_over {
			told_over = over;
			ctx.with(move |shell: &mut Shell| {
				if let Some(toast) = shell.toasts.get_mut(id) {
					toast.hovered = over;
				}
			})
			.await;
		}
		let Some(&Some((placement, repeats))) = state.latest() else {
			// The stack dropped the toast; the stack removes the card next.
			return;
		};
		look.set_target([placement.y, placement.scale, placement.opacity]).await;
		if repeats != shown_count {
			shown_count = repeats;
			count.update_text(move |t| t.content(format_args!("{repeats}×"))).await;
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size};

	/// Shows `message` with the pointer at `pointer`, in layout units of an 800 by 600 window, and returns the corner
	/// its card landed in.
	fn post_with_pointer_at(engine: &mut Engine<Shell>, pointer: (f32, f32), message: &str) -> Option<Corner> {
		let size = Size::new(800, 600);
		engine.pointer_moved(UiPoint::new(pointer.0 * 2.0 / size.x() - 1.0, 1.0 - pointer.1 * 2.0 / size.y()));
		engine.ctx_mut().toasts.post(log::Level::Warn, message);
		for _ in 0..3 {
			engine.advance_clock(MediaTime::from_seconds_f32(0.016));
			engine.evaluate(size, &bumpalo::Bump::new());
		}
		engine.ctx().toasts.list().iter().find(|toast| toast.title == message)?.corner
	}

	#[test]
	fn a_toast_lands_in_the_top_corner_when_the_pointer_is_where_its_card_would_be() {
		let mut engine = Engine::with_context(Shell::new(Size::new(800, 600), icons::defaults()));
		engine.mount(async |ctx| toasts(ctx).await);

		// The pointer is near the bottom of the bottom-right card's place, so only a card with its real height covers it.
		assert_eq!(post_with_pointer_at(&mut engine, (700.0, 560.0), "Under."), Some(Corner::Top));
		assert_eq!(post_with_pointer_at(&mut engine, (100.0, 100.0), "Clear."), Some(Corner::Bottom));
		let first = &engine.ctx().toasts.list()[0];
		assert_eq!(first.corner, Some(Corner::Top), "a toast left its corner after the pointer moved away");
	}

	#[test]
	fn a_toast_shows_over_a_panel_in_its_corner() {
		let mut engine = Engine::with_context(Shell::new(Size::new(800, 600), icons::defaults()));
		engine.mount(async |ctx| {
			ctx.element("panel")
				.container(|c| c.size(Sizing::full()).style([solid(MUTED)]))
				.await;
			toasts(ctx).await
		});
		for message in ["Behind.", "Front."] {
			post_with_pointer_at(&mut engine, (100.0, 100.0), message);
		}
		let render = engine.render();
		let depth = |text: &str| {
			let text = render.texts().find(|shown| shown.content == text);
			text.expect("the toast shows its message").placement.position.z()
		};
		let panel = render.elements().find(|element| element.placement.size == Size::new(800, 600));
		assert!(depth("Behind.") > panel.expect("the panel shows").placement.position.z());
		assert!(depth("Front.") > depth("Behind."), "the newest toast is in front");
	}

	#[test]
	fn a_click_on_what_a_toast_offers_does_it_once_and_sends_the_toast_away() {
		use crate::editor::shell::ShellAction;
		use crate::editor::views::toasts::Action;

		let size = Size::new(800, 600);
		let mut engine = Engine::with_context(Shell::new(size, icons::defaults()));
		engine.mount(async |ctx| toasts(ctx).await);
		let action = Action {
			label: "Open",
			does: ShellAction::CopyText("cave".to_owned()),
		};
		engine.ctx_mut().toasts.offer(Tone::Done, "Created cave.level.", action);
		let run = |engine: &mut Engine<Shell>, frames: usize| {
			for _ in 0..frames {
				engine.advance_clock(MediaTime::from_seconds_f32(0.016));
				engine.evaluate(size, &bumpalo::Bump::new());
			}
		};
		run(&mut engine, 30);
		let button = engine
			.render()
			.texts()
			.find(|text| text.content == "Open")
			.map(|text| text.placement.position);
		let at = button.expect("the toast shows its button");
		let at = UiPoint::new((at.x() + 4.0) * 2.0 / size.x() - 1.0, 1.0 - (at.y() + 4.0) * 2.0 / size.y());
		for _ in 0..2 {
			engine.pointer_moved(at);
			engine.pointer_pressed(at);
			engine.pointer_released(at);
			run(&mut engine, 1);
		}
		let pending = &engine.ctx().pending;
		assert_eq!(pending.len(), 1);
		assert!(matches!(&pending[0], ShellAction::CopyText(text) if text == "cave"));
		run(&mut engine, 30);
		assert!(engine.ctx().toasts.list().is_empty());
	}
}
