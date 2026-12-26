//! The layers every preview window lays out: the base, which fills the whole window with what the window shows, and
//! its drawers, which run the window's whole height against its edges, as the scene drawer does against the main
//! window's left. The right drawer holds the resource's name and settings; a window that lists more, such as a mesh's
//! primitives, adds a left one.
//!
//! The drawers slide away together while what the base shows needs the window's whole width, and come back once it
//! fits the room between them; [`fits`] decides, [`Shell::drawer_open`] carries the decision, and [`hold`] moves the
//! drawers by it. What the base shows stays centered in the open room, [`open_room`].

use super::{PANEL_WIDTH, Shell};
use crate::editor::kit::theme::{INSET, TextRole, hex, solid};
use crate::editor::kit;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Scroll, Sizing, flow};
use crate::utils::RGBA;
use crate::utils::r#async::select;

/// The height of the drawer's title row.
const TITLE_HEIGHT: f32 = 22.0;

/// Which side of the window a drawer runs against, which indexes [`Shell::drawers`].
pub(super) use kit::Side;

/// Whether content `width` pixels wide fits between `drawers`, the widths of a window's left and right drawers, 0 for
/// one it doesn't have, in a window `window` pixels wide, so the drawers can show.
pub(crate) fn fits(width: f32, window: f32, drawers: [f32; 2]) -> bool {
	width <= window - drawers[0] - drawers[1]
}

/// The room `drawers` showing `shown`, from 0 hidden to 1 in place, leave in a window `window` pixels wide, as its
/// left and right edges from the window's left edge. What the base shows is centered in it.
pub(crate) fn open_room(window: f32, shown: f32, drawers: [f32; 2]) -> [f32; 2] {
	[drawers[0] * shown, window - drawers[1] * shown]
}

/// The color of the base, the dark mat under a window's content.
pub(super) const BASE_COLOR: RGBA = hex(0x141518, 1.0);

/// Declares the base: a dark mat under the whole window, so transparent parts of what it shows read as such, and around
/// it. It takes presses, so a drag or a scroll over it reaches the view that declared it.
pub(super) async fn base(ctx: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let viewport = ctx.with(|shell: &mut Shell| shell.viewport).await;
	ctx.element("base")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width(viewport.x().into())
				.height(viewport.y().into())
				.clip(true)
				.hit_testable(true)
				.style([solid(BASE_COLOR)])
		})
		.await
}

/// The `Drawer` struct is a preview window's side panel, a [`kit::Drawer`] titled with the resource's name, declared
/// over the base, so a view can keep it following [`Shell::drawer_open`] while it shows, with [`hold`].
pub(super) struct Drawer {
	pub(super) slide: kit::Drawer<Shell>,
	/// The column the view fills in, under the title.
	pub(super) content: EvaluationContext<Shell>,
	/// The column's width.
	pub(super) width: f32,
}

impl Drawer {
	/// Declares the drawer against the window's `side`, titled `name`, with `detail` beside it in muted text, where the
	/// last drawers of the window left off, so one declared again as the window resizes doesn't move. It records its
	/// width in [`Shell::drawers`], which the room between the drawers is measured by.
	pub(super) async fn declare(ctx: &mut EvaluationContext<Shell>, side: Side, name: &str, detail: &str) -> Self {
		let width = PANEL_WIDTH;
		let (viewport, shown, open) = ctx
			.with(move |shell: &mut Shell| {
				shell.drawers[side as usize] = width;
				(shell.viewport, shell.drawer_shown, shell.drawer_open)
			})
			.await;
		// The drawer spans the window's height, at least enough for its insets and title.
		let height = viewport.y().max(INSET * 2.0 + TITLE_HEIGHT);
		let (slide, mut content) = kit::Drawer::declare(ctx, ("drawer", side as usize), side, width, height.into(), shown).await;
		let width = width - INSET * 2.0;
		let mut title = content
			.element("title")
			.container(|c| {
				c.width(width.into())
					.height(TITLE_HEIGHT.into())
					.padding(kit::theme::TEXT_INSET, 0.0)
					.flow(flow::centered_row_with_gap(8))
			})
			.await;
		kit::label(&mut title, "name", name, TextRole::Title).await;
		kit::label(&mut title, "detail", detail, TextRole::Detail).await;
		slide.follow(open).await;
		Self {
			slide,
			content,
			width,
		}
	}

	/// Turns the drawer toward `open` from wherever it stands; the engine moves it from there.
	pub(super) async fn follow(&self, open: bool) {
		self.slide.follow(open).await;
	}

	pub(super) async fn remove(self) {
		self.slide.remove().await;
	}
}

/// Declares the column that lists a drawer's entries, `width` wide and `gap` apart, in the height left under `parent`.
/// It scrolls once they don't fit.
pub(super) async fn list(
	parent: &mut EvaluationContext<Shell>,
	key: &'static str,
	width: f32,
	gap: u32,
) -> EvaluationContext<Shell> {
	let mut list = parent
		.element(key)
		.container(|c| {
			// Over the inset on the right too, which holds the scroll bar.
			c.width((width + INSET).into())
				.height(Sizing::fill())
				.clip(true)
				.scroll(Scroll::y())
				.flow(flow::column_with_gap(gap))
		})
		.await;
	kit::scroll_bar(&mut list, |_, _| {}).await;
	list
}

/// Keeps `drawers`, at least one, following [`Shell::drawer_open`] while `showing` says the window shows what they were
/// declared for and the window keeps its size, then returns, so the view declares its layers again or for what shows
/// next. As they move, it writes how much of them shows into [`Shell::drawer_shown`], which centers what the base shows.
///
/// The drawers move together, so the first one's motion stands for all of them; an idle window asks for no frames.
pub(super) async fn hold(ctx: &mut EvaluationContext<Shell>, drawers: &[Drawer], showing: impl Fn(&Shell) -> bool) {
	let viewport = ctx.with(|shell: &mut Shell| shell.viewport).await;
	let mut state = ctx.proactive(move |shell: &Shell| (shell.drawer_open, showing(shell) && shell.viewport == viewport));
	loop {
		let Some(&(open, kept)) = state.latest() else {
			state.next().await;
			continue;
		};
		if !kept {
			return;
		}
		for drawer in drawers {
			drawer.follow(open).await;
		}
		select! {
			_ = state.next() => {},
			shown = drawers[0].slide.shown.moved() => ctx.with(move |shell: &mut Shell| shell.drawer_shown = shown).await,
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn content_fits_while_it_leaves_the_drawers_room() {
		assert!(fits(500.0, 800.0, [0.0, 300.0]));
		assert!(!fits(501.0, 800.0, [0.0, 300.0]));
		assert!(fits(240.0, 800.0, [260.0, 300.0]));
		assert!(!fits(241.0, 800.0, [260.0, 300.0]));
	}

	#[test]
	fn the_open_room_lies_between_the_drawers_and_widens_as_they_leave() {
		assert_eq!(open_room(1000.0, 1.0, [0.0, 300.0]), [0.0, 700.0]);
		assert_eq!(open_room(1000.0, 1.0, [260.0, 300.0]), [260.0, 700.0]);
		assert_eq!(open_room(1000.0, 0.5, [260.0, 300.0]), [130.0, 850.0]);
		assert_eq!(open_room(1000.0, 0.0, [260.0, 300.0]), [0.0, 1000.0]);
	}
}
