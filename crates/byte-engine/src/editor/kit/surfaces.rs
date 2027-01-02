//! The kit's static pieces: surfaces, copy, and the lines that divide them, which nothing but their parent changes.

use std::fmt::Display;

use super::theme::{self, CONTROL_CORNER, CORNER, HEADER_HEIGHT, SECTION_GAP, SQUIRCLE, TEXT_INSET, TextRole, solid, vertical};
use crate::ui::layout::engine::EvaluationContext;
use crate::rendering::Pointer;
use crate::ui::{Anchor, ConcreteLayer, Container, ElementKey, Position, Setup};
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

/// The width of the end of a [`glass`] bar that holds its name.
pub(crate) const NAME_WIDTH: f32 = 24.0;

/// Declares the left end of a [`glass`] bar, which names it with `name`, written upward. Put it first in a bar that lays
/// what it holds out from the left and clips it to its corners, and start the rest [`NAME_WIDTH`] further in.
pub(crate) async fn bar_name<C: 'static>(bar: &mut EvaluationContext<C>, name: &str) {
	bar.element("name")
		.container(|c| {
			c.width(NAME_WIDTH.into())
				.height(Sizing::full())
				.flow(flow::center)
				.hit_testable(false)
				.style(theme::glass_name())
		})
		.await
		.element("text")
		.text(name, |t| {
			// The bar's own label already names it to a screen reader.
			t.font_size(11.0).vertical(true).decorative(true).style([solid(theme::ACCENT)])
		})
		.await;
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

/// The thickness of the line between two sections.
const RULE: f32 = 2.0;

/// Declares an engraved line `width` wide under `parent`, which separates what's over it from what's under it.
pub(crate) async fn rule<C: 'static>(parent: &mut EvaluationContext<C>, width: f32) {
	rule_at(parent, width, |c| c).await;
}

async fn rule_at<C: 'static>(parent: &mut EvaluationContext<C>, width: f32, place: impl Setup<Container>) {
	parent
		.element("rule")
		.container(move |c| place(c.width(width.into()).height(RULE.into()).style(theme::groove())))
		.await;
}

/// Declares the line at the end of a settings panel, `width` wide, that says where changes go. Returns its text, for the
/// caller to change.
pub(crate) async fn footer<C: 'static>(
	parent: &mut EvaluationContext<C>,
	content: impl Display,
	width: f32,
) -> EvaluationContext<C> {
	let mut line = parent
		.element("line")
		.container(|c| {
			c.width(width.into())
				.height(16.0.into())
				.padding(TEXT_INSET, 0.0)
				.flow(flow::centered_row)
		})
		.await;
	label(&mut line, "text", content, TextRole::Detail).await
}

/// How wide the rows of a [`block`] `width` wide are, inset from both ends of the rule over it.
pub(crate) const fn rows_width(width: f32) -> f32 {
	width - TEXT_INSET * 2.0
}

/// Declares the room for a section's title, `width` wide, under `parent`, below a rule that separates it from the section before.
/// Returns the title's row, for the title, and for a button at its end.
///
/// The rule goes over the title and never under it, where it would cut the title off from its own rows.
async fn header<C: 'static>(parent: &mut EvaluationContext<C>, width: f32) -> EvaluationContext<C> {
	let top = RULE + SECTION_GAP as f32;
	let mut header = parent
		.element("header")
		.container(|c| {
			c.width(rows_width(width).into())
				.height((top + HEADER_HEIGHT).into())
				// The rule reaches past the rows.
				.clip(false)
		})
		.await;
	rule_at(&mut header, width, |c| c.absolute_position(-TEXT_INSET, 0.0)).await;
	header
		.element("title")
		.container(|c| {
			c.absolute_position(0.0, top)
				.width(rows_width(width).into())
				.height(HEADER_HEIGHT.into())
				.flow(flow::centered_row)
		})
		.await
}

/// The gap between the rows of a [`block`].
pub(crate) const BLOCK_GAP: u32 = 6;

/// The `Block` struct is a section of a panel, for its owner to fill, and to remove as a whole.
pub(crate) struct Block<C: 'static> {
	pub(crate) element: EvaluationContext<C>,
	/// The row that takes the title.
	pub(crate) header: EvaluationContext<C>,
	/// The column that takes the rows, with a [`BLOCK_GAP`] over the first and under the last too.
	pub(crate) rows: EvaluationContext<C>,
}

/// Declares a block under `parent`: a column `width` wide, as tall as the rows the caller adds, each at most
/// [`rows_width`] wide, under a [`header`]. Blocks go [`SECTION_GAP`] apart.
pub(crate) async fn block<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	width: f32,
) -> Block<C> {
	let mut element = parent
		.element(key)
		.container(|c| {
			c.width(width.into())
				.height(Sizing::fit())
				.padding(TEXT_INSET, 0.0)
				.flow(flow::column)
		})
		.await;
	let header = header(&mut element, width).await;
	let rows = element
		.element("rows")
		.container(|c| {
			c.width(rows_width(width).into())
				.height(Sizing::fit())
				.padding(0.0, BLOCK_GAP as f32)
				.flow(flow::column_with_gap(BLOCK_GAP))
		})
		.await;
	Block { element, header, rows }
}

/// The `Name` struct is the name of a setting that can show as a link, which a click opens the setting's docs from.
///
/// It takes no presses by itself: whether a click on it is one on the link depends on what's held, which its owner
/// knows. The owner calls [`Self::set_linked`] as that changes.
pub(crate) struct Name<C: 'static> {
	pub(crate) element: EvaluationContext<C>,
	text: EvaluationContext<C>,
	underline: EvaluationContext<C>,
	color: RGBA,
	linked: bool,
}

impl<C: 'static> Name<C> {
	/// Declares `text` in `role` and `color` under `parent`, as tall as its row. `setup` can change its box.
	pub(crate) async fn declare(
		parent: &mut EvaluationContext<C>,
		text: &str,
		role: TextRole,
		color: RGBA,
		setup: impl Setup<Container>,
	) -> Self {
		let mut element = parent
			.element("name")
			.container(|c| {
				setup(c.width(Sizing::fit()).height(Sizing::full()).flow(flow::centered_row))
			})
			.await;
		let text = element
			.element("text")
			.text(text, |t| text_style(role)(t).style([solid(color)]))
			.await;
		let (size, ..) = role.look();
		// Just under the text, which is centered.
		let place = Position::anchored(Anchor::Start(0.0), Anchor::Center((size * 0.65).round()));
		let underline = element
			.element("underline")
			.container(|c| {
				c.position(place)
					.width(Sizing::full())
					.height(1.0.into())
					.opacity(0.0)
					.style([solid(theme::ACCENT)])
			})
			.await;
		Self {
			element,
			text,
			underline,
			color,
			linked: false,
		}
	}

	/// Shows the name as a link, in the accent with a line under it, while `linked`.
	pub(crate) async fn set_linked(&mut self, linked: bool) {
		if self.linked == linked {
			return;
		}
		self.linked = linked;
		let color = if linked { theme::ACCENT } else { self.color };
		let pointer = if linked { Pointer::Hand } else { Pointer::Default };
		self.text.update_text(|t| t.style([solid(color)])).await;
		self.underline.update_container(|c| c.opacity(if linked { 1.0 } else { 0.0 })).await;
		self.element.update_container(|c| c.pointer(pointer)).await;
	}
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
