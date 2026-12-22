//! The kit's static pieces: surfaces, copy, and the lines that divide them, which nothing but their parent changes.

use std::fmt::Display;

use super::theme::{self, CONTROL_CORNER, CORNER, FIELD_HEIGHT, HEADER_HEIGHT, SQUIRCLE, TextRole, solid, vertical};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{ConcreteLayer, Container, ElementKey, Setup};
use crate::ui::{Sizing, Vector, VectorView, draw_vector, flow};
use crate::utils::RGBA;

/// Declares a raised panel under `parent`. It takes presses, so a click on it never reaches what's behind it; `setup`
/// places and sizes it, and can change any of that.
pub(crate) async fn panel<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	setup: impl Setup<Container>,
) -> EvaluationContext<C> {
	surface(parent, key, theme::panel(), setup).await
}

/// Declares a pane of glass under `parent`, for a bar that floats over the scene. Like a [`panel`], it takes presses,
/// and `setup` places and sizes it, and can change any of that.
pub(crate) async fn glass<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	setup: impl Setup<Container>,
) -> EvaluationContext<C> {
	surface(parent, key, theme::glass(), setup).await
}

/// Declares a container under `parent` with a panel's corners, painted in `layers`, that takes presses.
async fn surface<C: 'static, const N: usize>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	layers: [ConcreteLayer; N],
	setup: impl Setup<Container>,
) -> EvaluationContext<C> {
	parent
		.element(key)
		.container(move |c| {
			setup(
				c.corner_radius(CORNER)
					.corner_exponent(SQUIRCLE)
					// The surface's shadow reaches past its box.
					.clip(false)
					.hit_testable(true)
					.style(layers),
			)
		})
		.await
}

/// The setup a text in `role` draws with, for a declaration or an edit, such as a label that turns muted.
pub(crate) fn text_style(role: TextRole) -> impl Setup<crate::ui::Text> {
	move |t| {
		let (size, color, font) = role.look();
		let t = t.font_size(size).style([solid(color)]);
		match font {
			Some(font) => t.font(font),
			None => t,
		}
	}
}

/// Declares a text under `parent` that shows `content` in `role`, and returns it, for the caller to change.
pub(crate) async fn label<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	content: impl Display,
	role: TextRole,
) -> EvaluationContext<C> {
	parent.element(key).text(content, text_style(role)).await
}

/// Declares an engraved rule `width` wide under `parent`, which separates a title from what's under it.
async fn rule<C: 'static>(parent: &mut EvaluationContext<C>, width: f32) -> EvaluationContext<C> {
	parent
		.element("rule")
		.container(|c| c.width(width.into()).height(2.into()).style(theme::groove()))
		.await
}

/// Declares a panel's title over a rule that separates it from the content, `width` wide, under `parent`. Returns the
/// title's row, which can hold a button at its end.
pub(crate) async fn header<C: 'static>(parent: &mut EvaluationContext<C>, title: &str, width: f32) -> EvaluationContext<C> {
	let mut header = parent
		.element("header")
		.container(|c| c.width(width.into()).height(HEADER_HEIGHT.into()).flow(flow::centered_row))
		.await;
	label(&mut header, "title", title, TextRole::Title).await;
	rule(parent, width).await;
	header
}

/// Declares a block under `parent`: a column `width` wide, as tall as the rows the caller adds, under a [`header`] that
/// names it. Returns the block, for the rows, and the header's row.
pub(crate) async fn block<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	title: &str,
	width: f32,
) -> (EvaluationContext<C>, EvaluationContext<C>) {
	let mut block = parent
		.element(key)
		.container(|c| c.width(width.into()).height(Sizing::fit()).flow(flow::column_with_gap(6)))
		.await;
	let header = header(&mut block, title, width).await;
	(block, header)
}

/// Declares a line `width` wide under `parent` with `name` in its first `label_width`, and returns the line, so the
/// caller adds the line's control after the name.
pub(crate) async fn labelled_row<C: 'static>(
	parent: &mut EvaluationContext<C>,
	name: &str,
	width: f32,
	label_width: f32,
) -> EvaluationContext<C> {
	let mut line = parent
		.element("line")
		.container(|c| c.width(width.into()).height(FIELD_HEIGHT.into()).flow(flow::centered_row))
		.await;
	let mut name_box = line
		.element("label")
		.container(|c| {
			c.width(label_width.into())
				.height(FIELD_HEIGHT.into())
				.padding(2.0, 0.0)
				.flow(flow::centered_row)
		})
		.await;
	label(&mut name_box, "text", name, TextRole::Label).await;
	line
}

/// Declares a badge `size` wide under `parent` that says what something is at a glance: `icon`, whose layers without a
/// paint of their own are lit from `tint`'s top to its bottom.
pub(crate) async fn badge<C: 'static>(parent: &mut EvaluationContext<C>, icon: &Vector, size: f32, tint: [RGBA; 2]) {
	let [top, bottom] = tint;
	draw_vector(parent, "icon", icon, size, [ConcreteLayer::default().color(vertical(top, bottom))]).await;
}

/// Declares `icon` `size` wide under `parent` in one `color`, and returns it, to recolor.
pub(crate) async fn icon<C: 'static>(parent: &mut EvaluationContext<C>, icon: &Vector, size: f32, color: RGBA) -> VectorView<C> {
	draw_vector(parent, "icon", icon, size, [solid(color)]).await
}

/// Declares a keycap `height` tall under `parent`, a pane of [`glass`], as wide as `text`, which names a key a shortcut takes.
pub(crate) async fn keycap<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	text: &str,
	height: f32,
	font_size: f32,
) -> EvaluationContext<C> {
	let mut cap = parent
		.element(key)
		.container(|c| {
			c.width(Sizing::fit())
				.height(height.into())
				.padding(6.0, 0.0)
				.corner_radius(CONTROL_CORNER)
				.corner_exponent(SQUIRCLE)
				// The cap's shadow reaches past its box.
				.clip(false)
				.flow(flow::center)
				.style(theme::keycap())
		})
		.await;
	cap.element("text")
		.text(text, |t| t.font_size(font_size).style([solid(theme::TEXT)]))
		.await;
	cap
}
