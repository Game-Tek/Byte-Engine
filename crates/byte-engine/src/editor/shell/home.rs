//! The main screen's menu: what to start with, over the game's frame drawn as text; see [`crate::editor::ascii`].

use super::{Shell, ShellAction};
use crate::editor::ascii;
use crate::editor::interaction::bindings::Key;
use crate::editor::kit::theme::{ROW_HEIGHT, TEXT, TextRole, VALUE_FONT, hex, solid};
use crate::editor::kit::{self, Button, Face, Look};
use crate::editor::views::drawer;
use crate::editor::views::layers::Layer;
use crate::editor::views::palette::{Create, Scope};
use crate::ui::flow::{FlowInput, FlowOutput};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Anchor, Position, Sizing, Transform, flow};
use crate::utils::RGBA;
use crate::utils::r#async::select;

/// The width of the menu's buttons, and the part of it their names take, with their keys after it.
const WIDTH: f32 = 240.0;
const NAME_WIDTH: f32 = 150.0;
const GAP: f32 = 4.0;
/// The height of the menu's three buttons, which the picture leaves room for under its logo.
pub(crate) const HEIGHT: f32 = ROW_HEIGHT * 3.0 + GAP * 2.0;
/// The room between a button's edge and its name.
const ITEM_PADDING: f32 = 8.0;
/// The sheet behind the text. It isn't quite opaque, because the renderer skips the game's frame under an opaque one, and
/// the text needs the frame's colors.
const SHEET: RGBA = hex(0x090A0C, 0.97);
/// How far below its place the menu starts as it arrives.
const RISE: f32 = 16.0;
/// The depths of the text and of the menu over it. They're the lowest, so the drawers cover the text as they arrive, and
/// toasts, which stack downward from depth 0, cover both.
const PICTURE_DEPTH: i32 = i32::MIN;
const MENU_DEPTH: i32 = PICTURE_DEPTH + 1;

/// Shows the menu while the main screen is the top layer, for as long as the shell runs.
pub(super) async fn home(ctx: &mut EvaluationContext<Shell>) {
	loop {
		let mut open = ctx.proactive(on_top);
		while !*open.next().await {}
		ctx.with(|shell: &mut Shell| shell.home_gone = false).await;
		let mut menu = menu(ctx).await;
		menu.remove().await;
		ctx.with(|shell: &mut Shell| shell.home_gone = true).await;
	}
}

/// Shows the game's frame as text while there is any, over a dark sheet, for as long as the shell runs.
pub(super) async fn picture(ctx: &mut EvaluationContext<Shell>) {
	// Every color's text starts at the window's corner, so the characters interlock.
	let mut sheet = ctx
		.element("sheet")
		.container(|c| {
			c.clip(true)
				.depth(PICTURE_DEPTH)
				.style([solid(SHEET)])
				.opacity(0.0)
				.flow(|input: FlowInput| FlowOutput::new(input.cursor(), input.cursor()))
		})
		.await;
	let mut texts = Vec::with_capacity(ascii::COLORS.len());
	for (index, color) in ascii::COLORS.into_iter().enumerate() {
		let text = sheet
			.element(("color", index))
			.text("", |t| t.font(VALUE_FONT).style([solid(color)]).decorative(true));
		texts.push(text.await);
	}
	let mut written = ctx.proactive(|shell: &Shell| shell.picture.revision);
	loop {
		written.next().await;
		// The strings are lent out for the copies into the elements and given back, so they keep their storage.
		let (copies, font_size, shown) = ctx
			.with(|shell: &mut Shell| {
				let picture = &mut shell.picture;
				(std::mem::take(&mut picture.texts), picture.grid.font_size, picture.shown)
			})
			.await;
		sheet.update_container(|c| c.opacity(shown)).await;
		for (text, copy) in texts.iter_mut().zip(&copies) {
			text.update_text(|t| t.content(copy).font_size(font_size)).await;
		}
		ctx.with(move |shell: &mut Shell| shell.picture.texts = copies).await;
	}
}

/// Whether the main screen takes input. A palette opened from it hides the menu until it closes.
fn on_top(shell: &Shell) -> bool {
	matches!(shell.layers.top(), Some(Layer::Home))
}

/// Runs the menu until the main screen closed and the menu faded, then returns it for removal.
async fn menu(ctx: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let mut menu = ctx
		.element("menu")
		.container(|c| {
			c.role(crate::ui::Role::Group)
				.label("Main screen")
				.depth(MENU_DEPTH)
				.width(WIDTH.into())
				.height(HEIGHT.into())
				.flow(flow::column_with_gap(GAP))
				.opacity(0.0)
		})
		.await;
	let mut edit = item(&mut menu, "Edit scene", &[Key::Enter]).await;
	let mut anything = item(&mut menu, "Do anything", &[Key::Cmd, Key::K]).await;
	let mut level = item(&mut menu, "New level", &[]).await;

	let id = menu.id();
	let shown = ctx
		.animation(drawer::shown(0.0), move |frame, v| {
			let rise = Transform::identity().translate_y((1.0 - v.current) * RISE);
			frame.update_container(id, |c| c.opacity(v.current).transform(rise))
		})
		.await;
	let mut open = ctx.proactive(on_top);
	// The menu stays in the picture's block as the window changes size.
	let mut place = ctx.proactive(|shell: &Shell| shell.picture.grid.actions);
	loop {
		let under = place.latest().copied().unwrap_or(0.0);
		menu.update_container(|c| c.position(Position::anchored(Anchor::Center(0.0), Anchor::Center(under))))
			.await;
		// What a click opens is handled after the wait, which holds the buttons.
		let asked = select! {
			_ = open.next() => None,
			_ = place.next() => None,
			_ = shown.moved() => None,
			_ = edit.clicked() => {
				ctx.with(|shell: &mut Shell| shell.layers.close(|layer| matches!(layer, Layer::Home))).await;
				None
			},
			_ = anything.clicked() => Some(Scope::All),
			_ = level.clicked() => Some(Scope::Folders(Create::Level)),
		};
		if let Some(scope) = asked {
			ctx.with(move |shell: &mut Shell| shell.queue(ShellAction::OpenPalette(scope)))
				.await;
		}
		let open = open.latest().copied().unwrap_or(true);
		shown
			.update(|shown| drawer::head(shown, open, drawer::ENTER, drawer::EXIT))
			.await;
		if !open && shown.current().await == 0.0 {
			return menu;
		}
	}
}

/// Declares the menu's button `name`, with the `keys` that do the same after it.
async fn item(menu: &mut EvaluationContext<Shell>, name: &'static str, keys: &[Key]) -> Button<Shell> {
	let mut button = Button::declare(menu, name, Look::Quiet(TEXT), Face::Empty, |c| {
		c.label(name)
			.width(WIDTH.into())
			.height(ROW_HEIGHT.into())
			.padding(ITEM_PADDING, 0.0)
			.flow(flow::centered_row_with_gap(3))
	})
	.await;
	let mut label = button
		.element
		.element("name")
		.container(|c| c.width(NAME_WIDTH.into()).height(Sizing::fit()))
		.await;
	kit::label(&mut label, "text", name, TextRole::Body).await;
	for (index, key) in keys.iter().enumerate() {
		kit::keycap(&mut button.element, ("key", index), key.label(), 20.0, 11.0).await;
	}
	button
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::simulation::time::MediaTime;
	use crate::ui::accesskit::Affine;
	use crate::ui::{Engine, Size};

	/// The labels of what the shell shows once it stops moving.
	fn settle(engine: &mut Engine<Shell>) -> Vec<String> {
		for _ in 0..20 {
			engine.advance_clock(MediaTime::from_seconds_f32(0.1));
			engine.evaluate(Size::new(800, 600), &bumpalo::Bump::new());
		}
		let tree = engine.accessibility_tree(Affine::IDENTITY);
		tree.nodes
			.iter()
			.filter_map(|(_, node)| node.label().map(str::to_owned))
			.collect()
	}

	#[test]
	fn the_menu_shows_while_the_main_screen_is_on_top_and_the_scenes_tools_wait() {
		let shell = Shell::new(Size::new(800, 600), crate::editor::views::icons::defaults());
		let mut engine = Engine::with_context(shell);
		engine.mount(async |ctx| crate::editor::shell::shell(ctx).await);
		let shows = |labels: &[String]| labels.iter().any(|label| label == "Do anything");

		assert!(!shows(&settle(&mut engine)), "a closed editor has no menu");
		engine.ctx_mut().layers.push(Layer::Scene);
		engine.ctx_mut().layers.push(Layer::Home);
		assert!(shows(&settle(&mut engine)));
		assert!(
			engine.ctx().drawer_gone,
			"the scene's drawer waits for the main screen to close"
		);

		engine.ctx_mut().layers.push(Layer::Palette(Default::default()));
		assert!(!shows(&settle(&mut engine)), "a palette hides the menu");
		engine.ctx_mut().layers.pop();
		assert!(shows(&settle(&mut engine)), "and gives it back");

		engine.ctx_mut().layers.pop();
		assert!(!shows(&settle(&mut engine)));
		assert!(engine.ctx().home_gone && !engine.ctx().drawer_gone, "the drawer takes over");
	}
}
