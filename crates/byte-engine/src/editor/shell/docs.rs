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

/// Whether a click on a name opens its docs: while Cmd is held alone, as links open in a code editor.
pub(super) fn linking(shell: &Shell) -> bool {
	shell.held.modifiers() == Held::of(&[Key::Cmd])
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
	let mut name = kit::Name::declare(ctx, text, role, color, |c| c.hit_testable(true)).await;
	let mut linking = ctx.proactive(linking);
	let mut over = false;
	loop {
		let press = select! {
			_ = linking.next() => None,
			press = kit::press(&mut name.element) => Some(press),
		};
		let linking = linking.latest() == Some(&true);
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

/// Declares a line under `parent`, as wide and tall as `size`, with the setting's `text` in its first `label_width`, which links to
/// `page`, and returns the line, so the caller adds the setting's control after the name.
pub(super) async fn labelled_row(
	parent: &mut EvaluationContext<Shell>,
	text: &str,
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
	name(&mut label, text, TextRole::Label, Some(page)).await;
	line
}

/// Declares a [`kit::block`] titled `title`, which links to `page` when the title names a setting, such as the one its
/// switch turns on. Returns the block, for the rows, and the header's row.
pub(super) async fn section(
	parent: &mut EvaluationContext<Shell>,
	key: impl Into<ElementKey>,
	title: &str,
	page: Option<&'static str>,
	width: f32,
) -> (EvaluationContext<Shell>, EvaluationContext<Shell>) {
	let (block, mut header) = kit::block(parent, key, width).await;
	name(&mut header, title, TextRole::Title, page).await;
	(block, header)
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
