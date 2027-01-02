//! Names that link to their docs: with Cmd held, a setting's name lights up under the pointer, and a click opens the
//! section of the online docs that defines the setting.
//!
//! A name's page is a path for [`crate::online_docs_url`], written out where the setting is declared.

use super::{Shell, ShellAction};
use crate::editor::interaction::bindings::{Held, Key};
use crate::editor::kit::theme::TextRole;
use crate::editor::kit;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{ElementKey, flow};
use crate::utils::r#async::select;

/// How big the dot before an entry's name is, and how far before the name it starts.
const DOT: f32 = 4.0;
pub(super) const DOT_ROOM: f32 = 10.0;

/// The `Named` enum is who gave a row its name, which the name's look tells, so a name from a file never reads as one of
/// the editor's own.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Named {
	/// The editor names a setting, in its own words.
	Setting,
	/// A file names it, such as a parameter of a material. It shows as the file has it, in the font of values.
	File,
	/// A file names it, and it's an entry of a list, such as a mesh's material, which a dot marks.
	Entry,
}

/// Whether a click on a name opens its docs: while Cmd is held alone, as links open in a code editor.
pub(super) fn linking(shell: &Shell) -> bool {
	shell.held.modifiers() == Held::of(&[Key::Cmd])
}

/// Declares `text` under `parent`, a row, as the name `named` gave, whose docs are at `page`.
pub(super) async fn row_name(parent: &mut EvaluationContext<Shell>, text: &str, named: Named, page: &'static str) {
	if named == Named::Entry {
		parent
			.element("dot")
			.container(|c| c.width(DOT_ROOM.into()).height(DOT.into()))
			.await
			.element("mark")
			.container(|c| {
				c.size(DOT.into())
					.corner_radius(DOT * 0.5)
					.style([kit::theme::solid(kit::theme::MUTED)])
			})
			.await;
	}
	let role = if named == Named::Setting {
		TextRole::Label
	} else {
		TextRole::Value
	};
	name(parent, text, role, Some(page)).await;
}

/// Declares `text` in `role` under `parent`, as the name of a setting whose docs are at `page`, or as plain text
/// without one.
pub(super) async fn name(parent: &mut EvaluationContext<Shell>, text: &str, role: TextRole, page: Option<&'static str>) {
	let Some(page) = page else {
		kit::label(parent, "text", text, role).await;
		return;
	};
	let text = text.to_owned();
	parent
		.element("name")
		.component(async move |ctx| link(ctx, &text, role, page).await)
		.await;
}

async fn link(ctx: &mut EvaluationContext<Shell>, text: &str, role: TextRole, page: &'static str) {
	let (_, color, _) = role.look();
	let mut name = kit::Name::declare(ctx, text, role, color, |c| c).await;
	let mut linking = ctx.proactive(linking);
	let mut over = false;
	loop {
		let press = select! {
			_ = linking.next() => None,
			press = kit::press(&mut name.element) => Some(press),
		};
		let linking = linking.latest() == Some(&true);
		// What the name is on takes the pointer otherwise, such as a card's header.
		name.element.update_container(|c| c.hit_testable(linking)).await;
		match press {
			Some(kit::Press::Clicked) if linking => {
				ctx.with(move |shell: &mut Shell| shell.queue(ShellAction::OpenDocs(page))).await;
			}
			Some(kit::Press::Hovered(now)) => over = now,
			_ => {}
		}
		name.set_linked(over && linking).await;
	}
}

/// Declares a [`named_row`] for a setting, which the editor names.
pub(super) async fn labelled_row(
	parent: &mut EvaluationContext<Shell>,
	text: &str,
	page: &'static str,
	size: [f32; 2],
	label_width: f32,
) -> EvaluationContext<Shell> {
	named_row(parent, text, Named::Setting, page, size, label_width).await
}

/// Declares a line under `parent`, as wide and tall as `size`, with the `text` that `named` gave it in its first `label_width`,
/// which links to `page`, and returns the line, so the caller adds the setting's control after the name.
pub(super) async fn named_row(
	parent: &mut EvaluationContext<Shell>,
	text: &str,
	named: Named,
	page: &'static str,
	[width, height]: [f32; 2],
	label_width: f32,
) -> EvaluationContext<Shell> {
	let mut line = parent
		.element("line")
		.container(|c| c.width(width.into()).height(height.into()).flow(flow::centered_row))
		.await;
	let mut label = line
		.element("label")
		.container(|c| {
			c.width(label_width.into())
				.height(height.into())
				.flow(flow::centered_row)
		})
		.await;
	// A file's name can be of any length, so a long one loses its middle and ends a character before the control.
	let text = match named {
		Named::Setting => text.into(),
		_ => kit::shortened(text, kit::value_room(label_width) - 1),
	};
	row_name(&mut label, &text, named, page).await;
	line
}

/// Declares a [`kit::block`] titled `title`, which links to `page` when the title names a setting, such as the one its
/// switch turns on.
pub(super) async fn section(
	parent: &mut EvaluationContext<Shell>,
	key: impl Into<ElementKey>,
	title: &str,
	page: Option<&'static str>,
	width: f32,
) -> kit::Block<Shell> {
	let mut block = kit::block(parent, key, width).await;
	name(&mut block.header, title, TextRole::Title, page).await;
	block
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::editor::kit::theme::FIELD_HEIGHT;
	use crate::editor::views::icons;
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size, UiPoint};

	/// Clicks a name with `held` down, and returns the pages that asks for.
	fn clicked(held: Held) -> Vec<&'static str> {
		let size = Size::new(200, 100);
		let mut engine = Engine::with_context(Shell::new(size, icons::defaults()));
		engine.mount(async |ctx: &mut EvaluationContext<Shell>| {
			labelled_row(ctx, "Precision", "reference/assets#precision", [200.0, FIELD_HEIGHT], 100.0).await;
			std::future::pending::<()>().await;
		});
		engine.ctx_mut().held = held;
		let settle = |engine: &mut Engine<Shell>| {
			for _ in 0..4 {
				engine.advance_clock(MediaTime::from_seconds_f32(0.1));
				engine.evaluate(size, &bumpalo::Bump::new());
			}
		};
		settle(&mut engine);
		let name = UiPoint::new(10.0 / 100.0 - 1.0, 1.0 - 13.0 / 50.0);
		engine.pointer_moved(name);
		settle(&mut engine);
		engine.pointer_pressed(name);
		engine.pointer_released(name);
		settle(&mut engine);
		let pages = engine.ctx().pending.iter().filter_map(|action| match action {
			ShellAction::OpenDocs(page) => Some(*page),
			_ => None,
		});
		pages.collect()
	}

	#[test]
	fn a_click_on_a_name_opens_its_docs_only_with_cmd_held_alone() {
		assert_eq!(clicked(Held::of(&[Key::Cmd])), ["reference/assets#precision"]);
		assert!(clicked(Held::default()).is_empty());
		assert!(clicked(Held::of(&[Key::Cmd, Key::Shift])).is_empty());
	}
}
