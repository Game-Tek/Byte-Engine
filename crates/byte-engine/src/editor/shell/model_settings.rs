//! The settings a mesh's window shows for a glTF, or a part of one: a block for each group of them, a line that says
//! where they're saved, and, for a model a drop just added, a button that removes it again.
//!
//! What the rows are, and what a click or a typed value changes, is [`crate::editor::views::model`]'s. A value the model
//! sets itself reads brighter than a default.

use std::time::Duration;

use resource_management::asset::handler::implementations::models::gltf::MESH_PART_ASSET_TYPE;

use super::{Shell, ShellAction, typing};
use crate::editor::kit;
use crate::editor::kit::theme::{ERROR, FIELD_HEIGHT, INSET, MUTED, ROW_HEIGHT, TEXT, TextRole};
use crate::editor::views::model::{Control, Group, Model, Row, typed};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Anchor, Position, Scroll, Sizing, flow};
use crate::utils::RGBA;
use crate::utils::r#async::select;

/// The width of a setting's control at the end of its row.
const CONTROL_WIDTH: f32 = 132.0;
/// The gap between two groups.
const GROUP_GAP: u32 = 12;
/// The height of the line that says where the settings are saved.
const FOOTER_HEIGHT: f32 = 16.0;
/// The width of the button that brings back a group's defaults.
const RESET_WIDTH: f32 = 48.0;
/// How long the button that removes an import waits for the click that confirms it.
const CONFIRMS_WITHIN: Duration = Duration::from_secs(4);

/// The open mesh's model, if it has one.
fn model(shell: &Shell) -> Option<&Model> {
	shell.layers.mesh()?.model.as_ref()
}

/// What tells a row that its model may have changed.
pub(super) fn revision(shell: &Shell) -> Option<u64> {
	shell.layers.mesh().map(|mesh| mesh.revision)
}

/// Declares the open model's settings under `parent`, a drawer's content `width` wide, in the height left over what's
/// declared there already.
pub(super) async fn settings(parent: &mut EvaluationContext<Shell>, width: f32) {
	let mut groups = parent
		.element("settings")
		.container(|c| {
			// Over the inset on the right too, which holds the scroll bar.
			c.width((width + INSET).into())
				.height(Sizing::fill())
				.clip(true)
				.scroll(Scroll::y())
				.flow(flow::column_with_gap(GROUP_GAP))
		})
		.await;
	kit::scroll_bar(&mut groups, |_, _| {}).await;
	groups
		.each_by(
			|shell: &Shell| model(shell).map_or(&[], |model| model.groups.as_slice()),
			|group: &Group| group.title,
			async move |ctx, group| group_block(ctx, group, width).await,
		)
		.await;
	parent
		.element("footer")
		.component(async move |ctx| footer(ctx, width).await)
		.await;
	let removable = parent
		.with(|shell: &mut Shell| model(shell).is_some_and(|model| !model.created.is_empty()))
		.await;
	if removable {
		parent
			.element("remove")
			.component(async move |ctx| remove_button(ctx, width).await)
			.await;
	}
}

/// One group's block: its rows under its title, with a button that brings back its defaults while the model sets any.
async fn group_block(ctx: &mut EvaluationContext<Shell>, group: Group, width: f32) {
	let title = group.title;
	let (mut rows, mut header) = kit::block(ctx, "block", title, width).await;
	rows.each_by(
		move |shell: &Shell| {
			let group = model(shell).and_then(|model| model.groups.iter().find(|group| group.title == title));
			group.map_or(&[], |group| group.rows.as_slice())
		},
		// A row whose setting takes another kind of control is another row.
		|row: &Row| (row.path.clone(), row.control),
		async move |ctx, row| setting_row(ctx, row, width).await,
	)
	.await;
	let Some(key) = group.reset else {
		return;
	};
	let path = vec![key.to_owned()];
	let mut reset: Option<kit::Button<Shell>> = None;
	let of = path.clone();
	let mut owned = ctx.proactive(move |shell: &Shell| model(shell).is_some_and(|model| model.owns(&of)));
	loop {
		let clicked = match &mut reset {
			Some(button) => select! {
				_ = button.clicked() => true,
				_ = owned.next() => false,
			},
			None => {
				owned.next().await;
				false
			}
		};
		if clicked {
			let path = path.clone();
			ctx.with(move |shell: &mut Shell| shell.queue(ShellAction::EditSetting((path, None))))
				.await;
		}
		match (&mut reset, owned.latest() == Some(&true)) {
			(None, true) => {
				let face = kit::Face::Label("Reset");
				let button = kit::Button::declare(&mut header, "reset", kit::Look::Quiet(TEXT), face, |c| {
					c.position(Position::anchored(Anchor::End(0.0), Anchor::Start(0.0)))
						.width(RESET_WIDTH.into())
						.height(Sizing::full())
						.label(format!("Reset {title}"))
				});
				reset = Some(button.await);
			}
			(Some(button), false) => {
				button.element.remove().await;
				reset = None;
			}
			_ => {}
		}
	}
}

/// One setting's row: its name, and a switch, a dropdown, a field, or, for what the model's file says, its text.
async fn setting_row(ctx: &mut EvaluationContext<Shell>, row: Row, width: f32) {
	let mut line = kit::labelled_row(ctx, &row.label, width, width - CONTROL_WIDTH).await;
	match row.control {
		Control::Switch | Control::Block | Control::Hull => {
			let mut control = line
				.element("control")
				.container(|c| {
					c.width(CONTROL_WIDTH.into())
						.height(FIELD_HEIGHT.into())
						.flow(flow::centered_end_row)
				})
				.await;
			switch(ctx, &mut control, &row).await;
		}
		Control::Fixed(text) => {
			let mut control = line
				.element("control")
				.container(|c| {
					c.width(CONTROL_WIDTH.into())
						.height(FIELD_HEIGHT.into())
						// In line with the values in the fields.
						.padding(8.0, 0.0)
						.flow(flow::centered_end_row)
				})
				.await;
			kit::label(&mut control, "text", text, TextRole::Label).await;
			std::future::pending::<()>().await;
		}
		Control::Decided(_) | Control::Choice(..) | Control::Material => dropdown(ctx, &mut line, &row).await,
		_ => field(ctx, &mut line, &row).await,
	}
}

/// Asks for the change a click on `row` makes.
async fn click(ctx: &mut EvaluationContext<Shell>, row: &Row) {
	let row = row.clone();
	ctx.with(move |shell: &mut Shell| {
		if let Some(edit) = model(shell).and_then(|model| model.clicked(&row)) {
			shell.queue(ShellAction::EditSetting(edit));
		}
	})
	.await;
}

async fn switch(ctx: &mut EvaluationContext<Shell>, control: &mut EvaluationContext<Shell>, row: &Row) {
	let label = row.label.clone();
	let mut switch = kit::Switch::declare(control, "switch", move |c| c.label(label)).await;
	let mut changed = ctx.proactive(revision);
	loop {
		let clicked = select! {
			_ = switch.clicked() => true,
			_ = changed.next() => false,
		};
		if clicked {
			click(ctx, row).await;
		}
		let of = row.clone();
		let on = ctx
			.with(move |shell: &mut Shell| model(shell).and_then(|model| model.switched(&of)))
			.await;
		if let Some(on) = on {
			switch.set_on(on).await;
		}
	}
}

/// A setting's field, which takes a typed value when clicked.
async fn field(ctx: &mut EvaluationContext<Shell>, line: &mut EvaluationContext<Shell>, row: &Row) {
	let label = row.label.clone();
	let mut field =
		kit::Field::declare(line, "well", CONTROL_WIDTH, true, TextRole::Value, None, move |c| c.label(label)).await;
	let mut shown = None;
	let mut changed = ctx.proactive(revision);
	loop {
		let clicked = select! {
			_ = field.clicked() => true,
			_ = changed.next() => false,
		};
		// Text the setting can't take changes nothing.
		if clicked && let Some(edit) = field.type_text(typing).await.and_then(|text| typed(row, &text)) {
			ctx.with(move |shell: &mut Shell| shell.queue(ShellAction::EditSetting(edit)))
				.await;
		}
		let now = value(ctx, row).await;
		if let Some((text, color)) = &now
			&& shown != now
		{
			field.show(text, *color).await;
			shown = now;
		}
	}
}

/// The dropdown of a setting that takes one of a few values. A material's lists the variants there are each time it's
/// asked, so one made since the window opened is among them.
async fn dropdown(ctx: &mut EvaluationContext<Shell>, line: &mut EvaluationContext<Shell>, row: &Row) {
	let label = row.label.clone();
	let mut field = kit::Select::declare(line, "well", CONTROL_WIDTH, move |c| c.label(label)).await;
	let mut shown = None;
	let mut changed = ctx.proactive(revision);
	loop {
		let asked = select! {
			asked = field.asked() => Some(asked),
			_ = changed.next() => None,
		};
		if let Some(asked) = asked {
			if row.control == Control::Material {
				list_variants(ctx).await;
			}
			let of = row.clone();
			let offered = ctx
				.with(move |shell: &mut Shell| model(shell).map(|model| model.choices(&of)))
				.await;
			let Some((choices, chosen)) = offered else {
				continue;
			};
			field.offer(choices, chosen);
			if let Some(index) = field.choose(asked, typing).await {
				let of = row.clone();
				ctx.with(move |shell: &mut Shell| {
					if let Some(edit) = model(shell).and_then(|model| model.choose(&of, index)) {
						shell.queue(ShellAction::EditSetting(edit));
					}
				})
				.await;
				// The field shows the pick already, and the change to the model shows it again.
				shown = None;
				continue;
			}
		}
		let now = value(ctx, row).await;
		if let Some((text, color)) = &now
			&& shown != now
		{
			field.show(text, *color).await;
			shown = now;
		}
	}
}

/// Lists the variants the model's materials can draw with, and waits for them.
async fn list_variants(ctx: &mut EvaluationContext<Shell>) {
	ctx.with(|shell: &mut Shell| {
		if let Some(model) = shell.layers.mesh_mut().and_then(|mesh| mesh.model.as_mut()) {
			model.variants = None;
			shell.queue(ShellAction::ListVariants);
		}
	})
	.await;
	let mut listed = ctx.proactive(|shell: &Shell| model(shell).is_none_or(|model| model.variants.is_some()));
	while !*listed.next().await {}
}

/// What `row` shows, brighter when the model sets it itself.
async fn value(ctx: &mut EvaluationContext<Shell>, row: &Row) -> Option<(String, RGBA)> {
	let of = row.clone();
	ctx.with(move |shell: &mut Shell| {
		let model = model(shell)?;
		// A new set has no value of its own yet.
		let own = of.control != Control::NewHull && model.owns(&of.path);
		Some((model.text(&of), if own { TEXT } else { MUTED }))
	})
	.await
}

/// The line that says where the settings are saved, or that a change is baking.
async fn footer(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut line = ctx
		.element("line")
		.container(|c| {
			c.width(width.into())
				.height(FOOTER_HEIGHT.into())
				.padding(2.0, 0.0)
				.flow(flow::centered_row)
		})
		.await;
	let mut text = kit::label(&mut line, "text", "", TextRole::Detail).await;
	let mut state = ctx.proactive(|shell: &Shell| model(shell).map(|model| (model.baking, model.source.own.is_some())));
	loop {
		let Some((baking, saved)) = *state.next().await else {
			continue;
		};
		let file = ctx
			.with(|shell: &mut Shell| {
				let id = shell.layers.mesh().map_or("", |mesh| mesh.id.as_str());
				let file = id.rsplit('/').next().unwrap_or(id);
				// A part's own file holds its settings.
				let part = file.ends_with(MESH_PART_ASSET_TYPE);
				format!("{file}{}", if part { "" } else { ".bead" })
			})
			.await;
		let line = match (baking, saved) {
			(true, _) => "Baking…".to_owned(),
			(false, true) => format!("Saved in {file}"),
			(false, false) => format!("Defaults; a change creates {file}"),
		};
		text.update_text(|t| t.content(line)).await;
	}
}

/// The button that deletes what the drop that opened the window created. The first click asks for a second, which has to
/// come soon.
async fn remove_button(ctx: &mut EvaluationContext<Shell>, width: f32) {
	const REMOVE: &str = "Remove import";
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Quiet(ERROR), kit::Face::Label(REMOVE), |c| {
		c.width(width.into()).height(ROW_HEIGHT.into())
	})
	.await;
	loop {
		button.clicked().await;
		let files = ctx
			.with(|shell: &mut Shell| model(shell).map_or(0, |model| model.created.len()))
			.await;
		let files = if files == 1 {
			"1 file".to_owned()
		} else {
			format!("{files} files")
		};
		button.set_label(&format!("Click again to delete {files}")).await;
		let confirmed = select! {
			_ = button.clicked() => true,
			_ = ctx.wait(CONFIRMS_WITHIN) => false,
		};
		if confirmed {
			ctx.with(|shell: &mut Shell| shell.queue(ShellAction::RemoveImport)).await;
		}
		button.set_label(REMOVE).await;
	}
}
