//! The drop zone: a frame around the main window that says what dropping the files dragged over it does.

use super::{Edge, Shell, look};
use crate::editor::kit;
use crate::editor::kit::theme::{ACCENT_RGB, CORNER, DANGER, GLASS_MUTED, MARGIN, SQUIRCLE, TEXT, TextRole, hex, solid};
use crate::editor::views::{drawer, palette};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{ConcreteLayer, Sizing, flow};
use crate::utils::RGBA;

/// The height of the bar that says what a drop does.
const HEIGHT: f32 = 44.0;
/// The room between the bar's edge and its text.
const PADDING: f32 = 18.0;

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
	let mut bar = kit::glass(&mut frame, "bar", |c| {
		c.width(Sizing::fit())
			.height(HEIGHT.into())
			.padding(PADDING, 0.0)
			.flow(flow::center)
			.hit_testable(false)
	})
	.await;
	let mut label = kit::label(&mut bar, "label", "", TextRole::Body).await;

	let (zone_id, bar_id) = (zone.id(), bar.id());
	let shown = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(zone_id, |c| c.opacity(v.current));
			frame.update_container(bar_id, |c| c.transform(look(v.current, Edge::Bottom)));
		})
		.await;
	let mut dropping = ctx.proactive(|shell: &Shell| shell.dropping.clone());
	loop {
		let dropping = dropping.next().await.clone();
		if let Some(Dropping { text, taken }) = &dropping {
			let color = if *taken { TEXT } else { GLASS_MUTED };
			label.update_text(|t| t.content(text.clone()).style([solid(color)])).await;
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
	pub(crate) text: String,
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
