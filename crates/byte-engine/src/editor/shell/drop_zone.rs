//! The drop zone: a frame around the main window, over a dimmed scene, and a card in its middle that says what dropping
//! the files dragged over it does.

use super::{Edge, Shell, find_icon, look};
use crate::editor::kit;
use crate::editor::kit::theme::{
	ACCENT, ACCENT_LIGHT, ACCENT_RGB, CORNER, DANGER, MARGIN, SQUIRCLE, TEXT, TextRole, dim, hex, solid,
};
use crate::editor::views::{drawer, icons, palette};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{ConcreteLayer, Sizing, flow};
use crate::utils::RGBA;

/// The room between the card's edge and what it says, across and down.
const PADDING: [f32; 2] = [56.0, 36.0];
/// The side of the card's icon.
const ICON: f32 = 56.0;

/// Shows the zone while files are dragged over the window, for as long as the shell runs. It arrives and leaves as the
/// palette does, and what it says stays in it while it leaves.
///
/// It follows [`Shell::dropping`], so it runs only when that changes.
pub(super) async fn drop_zone(ctx: &mut EvaluationContext<Shell>) {
	let mut zone = ctx
		.element("zone")
		.container(|c| {
			c.width(Sizing::full())
				.height(Sizing::full())
				.absolute_position(0.0, 0.0)
				.padding(MARGIN, MARGIN)
				.flow(flow::center)
				.opacity(0.0)
				.style([dim()])
				// The system holds the pointer during a drag, and nothing here takes presses after one.
				.hit_testable(false)
		})
		.await;
	let mut frame = zone
		.element("frame")
		.container(|c| {
			c.width(Sizing::full())
				.height(Sizing::full())
				.corner_radius(CORNER)
				.corner_exponent(SQUIRCLE)
				.flow(flow::center)
				.hit_testable(false)
				.style(edge(true))
		})
		.await;
	let mut card = kit::glass(&mut frame, "card", |c| {
		c.size(Sizing::fit())
			.padding(PADDING[0], PADDING[1])
			.flow(flow::centered_column)
			.hit_testable(false)
	})
	.await;
	let mark = find_icon(&card, icons::PLACE_MESH).await;
	let mut picture = card
		.element("picture")
		.container(|c| c.width(ICON.into()).height((ICON + 14.0).into()).flow(flow::row).hit_testable(false))
		.await;
	kit::badge(&mut picture, &mark, ICON, [ACCENT_LIGHT, ACCENT]).await;
	let mut title = kit::label(&mut card, "title", "", TextRole::Headline).await;
	card.element("gap").container(|c| c.width(1.into()).height(8.into())).await;
	let mut detail = kit::label(&mut card, "detail", "", TextRole::Body).await;

	let (zone_id, card_id) = (zone.id(), card.id());
	let shown = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(zone_id, |c| c.opacity(v.current));
			frame.update_container(card_id, |c| c.transform(look(v.current, Edge::Bottom)));
		})
		.await;
	let mut dropping = ctx.proactive(|shell: &Shell| shell.dropping.clone());
	loop {
		let dropping = dropping.next().await.clone();
		if let Some(Dropping { title: says, detail: more, taken }) = &dropping {
			let color = if *taken { TEXT } else { DANGER };
			title.update_text(|t| t.content(says).style([solid(color)])).await;
			detail.update_text(|t| t.content(more)).await;
			frame.update_container(|c| c.style(edge(*taken))).await;
		}
		shown
			.update(|shown| drawer::head(shown, dropping.is_some(), palette::ENTER, palette::EXIT))
			.await;
	}
}

/// The `Dropping` struct is what the drop zone says about the files dragged over the window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dropping {
	pub(crate) title: String,
	pub(crate) detail: String,
	/// Whether dropping them adds something.
	pub(crate) taken: bool,
}

/// The zone's tint and outline: green where a drop is `taken`, and red where it isn't.
fn edge(taken: bool) -> [ConcreteLayer; 2] {
	let color = |alpha: f32| {
		if taken {
			hex(ACCENT_RGB, alpha)
		} else {
			RGBA { a: alpha, ..DANGER }
		}
	};
	[solid(color(0.08)), solid(color(0.8)).stroke(2.0)]
}
