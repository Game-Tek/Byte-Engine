//! What a resource window says about changes that aren't in the asset yet: over the preview, which doesn't show them, how
//! to bake or undo them, and, as the user closes the window, whether to keep them.
//!
//! Both read the window's layers; see [`crate::editor::views::changes`]. The cover over the preview leaves the drawers
//! free, so several settings can change before one bake.

use super::loading_view::{GRACE, SPINNER, spinner, turn};
use super::{Edge, Shell, ShellAction, look, open_room};
use crate::editor::kit::theme::{self, ERROR, LIST_DEPTH, TextRole};
use crate::editor::kit::{self, Button, Face, Look};
use crate::editor::views::{drawer, palette};
use crate::rendering::Pointer;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Depth, Sizing, flow};
use crate::utils::r#async::select;

const BUTTON_HEIGHT: f32 = 32.0;
const BUTTON_GAP: u32 = 8;
/// The room between the lines of a message, and between them and its buttons.
const LINE_GAP: f32 = 8.0;
const SECTION_GAP: f32 = 18.0;
/// The question's width and the room around what it holds.
const QUESTION: f32 = 420.0;
const QUESTION_PADDING: f32 = 20.0;

/// The `Stage` enum is how far the changes to an asset's settings are from its preview.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
	/// They wait for the user to bake or undo them.
	Waiting,
	/// They're being written or baked.
	Baking,
}

fn stage(shell: &Shell) -> Option<Stage> {
	let (_, changes) = shell.layers.changes()?;
	if changes.applying() {
		Some(Stage::Baking)
	} else {
		(!changes.waiting().is_empty()).then_some(Stage::Waiting)
	}
}

/// Declares the cover over a window's preview in `base`, which blurs it while it doesn't show the window's settings.
pub(super) async fn cover(base: &mut EvaluationContext<Shell>) {
	base.element("changes")
		.component(async |ctx| {
			let mut behind = ctx.proactive(|shell: &Shell| stage(shell).is_some());
			loop {
				// Declared only while it shows, since a blur costs even where nothing is seen of it.
				if *behind.next().await {
					show_cover(ctx).await;
				}
			}
		})
		.await;
}

/// Shows the cover until the preview shows the window's settings again and the cover has faded.
async fn show_cover(ctx: &mut EvaluationContext<Shell>) {
	let mut cover = ctx
		.element("cover")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.size(Sizing::full())
				.opacity(0.0)
				// The preview under it takes no drags or scrolls.
				.hit_testable(true)
				.pointer(Pointer::Default)
				.style(theme::frost())
		})
		.await;
	let id = cover.id();
	let shown = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(id, |c| c.opacity(v.current))
		})
		.await;
	let mut middle = cover
		.element("middle")
		.container(|c| c.absolute_position(0.0, 0.0).height(Sizing::full()).flow(flow::center))
		.await;
	middle.element("message").component(async |ctx| message(ctx).await).await;
	// The message stands in the middle of the room the drawers leave.
	let mut state = ctx.proactive(|shell: &Shell| {
		let room = open_room(shell.viewport.x(), shell.drawer_shown, shell.drawers);
		(stage(shell).is_some(), room)
	});
	let mut placed = None;
	loop {
		let Some(&(open, room)) = state.latest() else {
			state.next().await;
			continue;
		};
		if placed != Some(room) {
			placed = Some(room);
			middle
				.update_container(|c| c.absolute_position(room[0], 0.0).width((room[1] - room[0]).max(0.0).into()))
				.await;
		}
		shown
			.update(|shown| drawer::head(shown, open, drawer::ENTER, drawer::EXIT))
			.await;
		if !open && shown.current().await == 0.0 {
			break;
		}
		select! {
			_ = state.next() => {},
			_ = shown.moved() => {},
		}
	}
	cover.remove().await;
}

/// Says what the changes wait for, with the buttons that settle it, or that they bake. The last of it stays while the
/// cover fades.
async fn message(ctx: &mut EvaluationContext<Shell>) {
	let mut state = ctx.proactive(stage);
	let mut now = state.next().await.unwrap_or(Stage::Waiting);
	loop {
		if let Some(stage) = state.latest().copied().flatten() {
			now = stage;
		}
		let mut column = ctx
			.element("column")
			.container(|c| c.size(Sizing::fit()).flow(flow::centered_column))
			.await;
		match now {
			Stage::Waiting => {
				kit::label(&mut column, "title", "Settings changed", TextRole::Headline).await;
				gap(&mut column, "gap", LINE_GAP).await;
				kit::label(&mut column, "detail", "Bake to see them here.", TextRole::Label).await;
				gap(&mut column, "space", SECTION_GAP).await;
				let mut buttons = row(&mut column).await;
				let mut undo = button(&mut buttons, "undo", Look::Raised, "Undo changes", 120.0).await;
				let mut bake = button(&mut buttons, "bake", Look::Accent, "Bake", 96.0).await;
				loop {
					if state.latest() == Some(&Some(Stage::Baking)) {
						// A quick bake is over before it could be said.
						select! {
							_ = state.next() => continue,
							_ = ctx.wait(GRACE) => break,
						}
					}
					let action = select! {
						_ = state.next() => continue,
						_ = undo.clicked() => ShellAction::UndoSettings,
						_ = bake.clicked() => ShellAction::BakeSettings,
					};
					ctx.with(move |shell: &mut Shell| shell.queue(action)).await;
				}
			}
			Stage::Baking => {
				let mut place = column
					.element("spinner")
					.container(|c| c.width(SPINNER.into()).height(SPINNER.into()))
					.await;
				let (_, mut arc) = spinner(&mut place, 0.0).await;
				gap(&mut column, "gap", SECTION_GAP).await;
				kit::label(&mut column, "title", "Baking…", TextRole::Headline).await;
				while state.latest() != Some(&Some(Stage::Waiting)) {
					select! {
						_ = state.next() => {},
						_ = ctx.render() => turn(&mut arc).await,
					}
				}
			}
		}
		column.remove().await;
	}
}

/// Asks what becomes of the window's changes while [`Layers::asks_to_close`] says to, over everything in it.
///
/// [`Layers::asks_to_close`]: crate::editor::views::layers::Layers::asks_to_close
pub(super) async fn unsaved_view(ctx: &mut EvaluationContext<Shell>) {
	let mut asks = ctx.proactive(|shell: &Shell| shell.layers.asks_to_close());
	loop {
		if *asks.next().await {
			ask(ctx).await;
		}
	}
}

async fn ask(ctx: &mut EvaluationContext<Shell>) {
	let (verb, name) = ctx
		.with(|shell: &mut Shell| {
			let (verb, id) = match shell.layers.graph() {
				Some(graph) => ("Save", graph.id.as_str()),
				None => ("Bake", shell.layers.changes().map_or("", |(id, _)| id)),
			};
			(verb, id.rsplit('/').next().unwrap_or(id).to_owned())
		})
		.await;
	let mut cover = ctx
		.element("cover")
		.container(|c| {
			c.depth(Depth::absolute(LIST_DEPTH))
				.absolute_position(0.0, 0.0)
				.size(Sizing::full())
				.opacity(0.0)
				.hit_testable(true)
				.pointer(Pointer::Default)
				.flow(flow::center)
				.style([theme::dim()])
		})
		.await;
	let mut question = kit::glass(&mut cover, "question", |c| {
		c.width(QUESTION.into())
			.height(Sizing::fit())
			.padding(QUESTION_PADDING, QUESTION_PADDING)
			.flow(flow::column)
			.transform(look(0.0, Edge::Top))
			// Keys go here and not to a field under it.
			.focusable(true)
			.label("Unsaved changes")
	})
	.await;
	question.request_focus().await;
	let title = format!("{verb} your changes to {name}?");
	let inner = QUESTION - QUESTION_PADDING * 2.0;
	question
		.element("title")
		.text(title, |t| kit::text_style(TextRole::Title)(t).wrap(true))
		.await;
	gap(&mut question, "gap", LINE_GAP).await;
	kit::label(&mut question, "detail", "They'll be lost if you don't.", TextRole::Label).await;
	gap(&mut question, "space", SECTION_GAP).await;
	let mut end = question
		.element("end")
		.container(|c| c.width(inner.into()).height(Sizing::fit()).flow(flow::centered_end_row))
		.await;
	let mut buttons = row(&mut end).await;
	let mut keep = button(&mut buttons, "keep", Look::Raised, "Keep editing", 108.0).await;
	let mut discard = button(&mut buttons, "discard", Look::Quiet(ERROR), "Discard", 80.0).await;
	let mut save = button(&mut buttons, "save", Look::Accent, &format!("{verb} and close"), 124.0).await;

	let (cover_id, question_id) = (cover.id(), question.id());
	let shown = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			frame.update_container(cover_id, |c| c.opacity(v.current));
			frame.update_container(question_id, |c| c.transform(look(v.current, Edge::Top)));
		})
		.await;
	let mut asks = ctx.proactive(|shell: &Shell| shell.layers.asks_to_close());
	loop {
		let Some(&open) = asks.latest() else {
			asks.next().await;
			continue;
		};
		shown
			.update(|shown| drawer::head(shown, open, palette::ENTER, palette::EXIT))
			.await;
		if !open && shown.current().await == 0.0 {
			break;
		}
		let action = select! {
			_ = asks.next() => continue,
			_ = shown.moved() => continue,
			_ = keep.clicked() => ShellAction::KeepOpen,
			_ = discard.clicked() => ShellAction::DiscardChanges,
			_ = save.clicked() => ShellAction::SaveAndClose,
		};
		// What's clicked while it leaves was already answered.
		if open {
			ctx.with(move |shell: &mut Shell| shell.queue(action)).await;
		}
	}
	cover.remove().await;
}

async fn gap(parent: &mut EvaluationContext<Shell>, key: &'static str, height: f32) {
	parent
		.element(key)
		.container(|c| c.width(1.0.into()).height(height.into()))
		.await;
}

/// Declares the row a message's buttons stand in.
async fn row(parent: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	parent
		.element("buttons")
		.container(|c| {
			c.size(Sizing::fit())
				.clip(false)
				.flow(flow::centered_row_with_gap(BUTTON_GAP as f32))
		})
		.await
}

async fn button(
	parent: &mut EvaluationContext<Shell>,
	key: &'static str,
	look: Look,
	label: &str,
	width: f32,
) -> Button<Shell> {
	Button::declare(parent, key, look, Face::Label(label), |c| {
		c.width(width.into()).height(BUTTON_HEIGHT.into())
	})
	.await
}
