//! The settings a mesh's window shows for a glTF, or a part of one: a block for each group of them, a line that says
//! where they're saved, and, for a model a drop just added, a button that removes it again.
//!
//! What the rows are, and what a click or a typed value changes, is [`crate::editor::views::model`]'s. A value the model
//! sets itself reads brighter than a default.

use std::time::Duration;

use resource_management::asset::handler::implementations::models::gltf::MESH_FILE_ASSET_TYPE;

use super::resource_panels::list;
use super::resource_field::resource_group;
use super::{FIELD_KEY_WIDTH, Shell, ShellAction, docs, typing};
use crate::editor::kit;
use crate::editor::kit::theme::{ERROR, FIELD_HEIGHT, MUTED, ROW_HEIGHT, SECTION_GAP, TEXT, TextRole};
use crate::editor::views::drawer;
use crate::editor::views::model::{Control, Group, Model, Row, typed};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Anchor, Container, Position, Setup, Sizing, flow};
use crate::utils::RGBA;
use crate::utils::r#async::{FutureExt as _, select};

/// The width of a setting's control at the end of its row.
pub(super) const CONTROL_WIDTH: f32 = 132.0;
/// The width of the button that brings back a group's defaults.
const RESET_WIDTH: f32 = 48.0;
/// The gap between that button and the group's switch.
const SWITCH_GAP: f32 = 4.0;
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
	let mut groups = list(parent, "settings", width, SECTION_GAP).await;
	groups
		.each_by(
			|shell: &Shell| model(shell).map_or(&[], |model| model.groups.as_slice()),
			|group: &Group| group.title,
			async move |ctx, group| group_block(ctx, group, width).await,
		)
		.await;
	kit::rule(parent, width).await;
	parent
		.element("footer")
		.component(async move |ctx| footer(ctx, width).await)
		.await;
	removal(parent, width).await;
}

/// Ends a drawer with the button that removes what the drop that opened the window created, if one did.
pub(super) async fn removal(parent: &mut EvaluationContext<Shell>, width: f32) {
	if parent.with(|shell: &mut Shell| shell.layers.created().is_some()).await {
		parent
			.element("remove")
			.component(async move |ctx| remove_button(ctx, width).await)
			.await;
	}
}

/// One group's block: its rows under its title, with a button that brings back its defaults while the model sets any,
/// and, for a group that can be off, a switch, which collapses it.
async fn group_block(ctx: &mut EvaluationContext<Shell>, group: Group, width: f32) {
	let title = group.title;
	let page = group.switch.as_ref().map(Row::docs);
	let kit::Block { mut rows, mut header, .. } = docs::section(ctx, "block", title, page, width).await;
	let width = kit::rows_width(width);
	let switched = group.switch.is_some();
	if let Some(row) = group.switch.clone() {
		header
			.element("switch")
			.component(async move |ctx| {
				let label = format!("{} {title}", row.label);
				switch(ctx, &row, move |c| {
					c.position(Position::anchored(Anchor::End(0.0), Anchor::Center(0.0))).label(label)
				})
				.await
			})
			.await;
		// The gaps over and under the rows collapse with them, so a closed group's title stands midway between two rules.
		rows.update_container(|c| c.padding(0.0, 0.0)).await;
		let gap = kit::BLOCK_GAP as f32;
		let height = gap + group.rows.iter().map(|row| row_height(row) + gap).sum::<f32>();
		rows.element("rows")
			.component(async move |ctx| collapsing_rows(ctx, title, height, width).await)
			.await;
	} else {
		group_rows(&mut rows, title, width).await;
	}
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
					// Beside the group's switch, if it has one.
					let end = if switched { kit::SWITCH[0] + SWITCH_GAP } else { 0.0 };
					c.position(Position::anchored(Anchor::End(end), Anchor::Start(0.0)))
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

/// Declares the rows of the group titled `title` under `parent`.
async fn group_rows(parent: &mut EvaluationContext<Shell>, title: &'static str, width: f32) {
	parent
		.each_by(
			move |shell: &Shell| {
				let group = model(shell).and_then(|model| model.groups.iter().find(|group| group.title == title));
				group.map_or(&[], |group| group.rows.as_slice())
			},
			// A row whose setting takes another kind of control is another row.
			|row: &Row| (row.path.clone(), row.control),
			async move |ctx, row| setting_row(ctx, row, width).await,
		)
		.await;
}

/// The rows of the group titled `title`, `height` tall with the gaps over and under each, which slide open and closed
/// as its switch turns. They're there only while some of them shows, so nothing reaches a hidden one.
async fn collapsing_rows(ctx: &mut EvaluationContext<Shell>, title: &'static str, height: f32, width: f32) {
	let gap = kit::BLOCK_GAP as f32;
	let mut state = ctx.proactive(move |shell: &Shell| model(shell).is_some_and(|model| model.expanded(title)));
	// A group that's on as the window opens is open already.
	let mut expanded = *state.next().await;
	let placed = if expanded { 1.0 } else { 0.0 };
	let mut frame = ctx
		.element("frame")
		.container(|c| c.width(width.into()).height((height * placed).into()).clip(true))
		.await;
	let id = frame.id();
	let shown = ctx
		.animation(drawer::shown(placed), move |frame, v| {
			frame.update_container(id, |c| c.height((height * v.current).into()));
		})
		.await;
	let mut rows: Option<EvaluationContext<Shell>> = None;
	loop {
		if expanded && rows.is_none() {
			let mut column = frame
				.element("column")
				.container(|c| {
					c.absolute_position(0.0, gap)
						.width(width.into())
						.height((height - gap).into())
						.flow(flow::column_with_gap(kit::BLOCK_GAP))
				})
				.await;
			group_rows(&mut column, title, width).await;
			rows = Some(column);
		}
		shown
			.update(|shown| drawer::head(shown, expanded, drawer::ENTER, drawer::EXIT))
			.await;
		select! {
			now = state.next() => expanded = *now,
			_ = super::when((!expanded && rows.is_some()).then(|| shown.settled())).fuse() => {
				if let Some(mut rows) = rows.take() {
					rows.remove().await;
				}
			},
		}
	}
}

/// How tall `row` is: as tall as its control, so the gaps between the controls of stacked rows are all alike.
fn row_height(row: &Row) -> f32 {
	match row.control {
		Control::Switch | Control::Block | Control::Hull => kit::SWITCH[1],
		_ => FIELD_HEIGHT,
	}
}

/// One setting's row: its name, and a switch, a dropdown, a field, or, for what the model's file says, its text.
async fn setting_row(ctx: &mut EvaluationContext<Shell>, row: Row, width: f32) {
	let mut line = docs::labelled_row(ctx, &row.label, row.docs(), [width, row_height(&row)], width - CONTROL_WIDTH).await;
	match row.control {
		Control::Switch | Control::Block | Control::Hull => {
			let mut control = line
				.element("control")
				.container(|c| {
					c.width(CONTROL_WIDTH.into())
						.height(kit::SWITCH[1].into())
						.flow(flow::centered_end_row)
				})
				.await;
			let label = row.label.clone();
			switch(&mut control, &row, move |c| c.label(label)).await;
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
		Control::Decided(_) | Control::Choice(..) | Control::Coverage | Control::Material => dropdown(ctx, &mut line, &row).await,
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

/// The switch of `row`'s setting, which `setup` places and names.
async fn switch(ctx: &mut EvaluationContext<Shell>, row: &Row, setup: impl Setup<Container>) {
	let mut switch = kit::Switch::declare(ctx, "switch", setup).await;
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

/// The well of `row`'s field with the key that opens what it names, for a setting that names a resource.
async fn resource(line: &mut EvaluationContext<Shell>, row: &Row) -> Option<EvaluationContext<Shell>> {
	let kind = row.resource()?;
	let of = row.clone();
	Some(
		resource_group(line, CONTROL_WIDTH, &row.label, kind, move |shell| {
			model(shell)?.resource(&of)
		})
		.await,
	)
}

/// Where a setting's field goes: in the `group` of a [`resource`], or a well of its own in `line`. Returns whether it's
/// framed, its width, and its parent.
fn place<'a>(
	line: &'a mut EvaluationContext<Shell>,
	group: &'a mut Option<EvaluationContext<Shell>>,
) -> (bool, f32, &'a mut EvaluationContext<Shell>) {
	match group {
		Some(group) => (false, CONTROL_WIDTH - FIELD_KEY_WIDTH, group),
		None => (true, CONTROL_WIDTH, line),
	}
}

/// A setting's field, which takes a typed value when clicked.
async fn field(ctx: &mut EvaluationContext<Shell>, line: &mut EvaluationContext<Shell>, row: &Row) {
	let label = row.label.clone();
	let mut group = resource(line, row).await;
	let (framed, width, parent) = place(line, &mut group);
	let mut field = kit::Field::declare(parent, "well", width, framed, TextRole::Value, None, move |c| {
		let c = if framed { c } else { c.width(Sizing::fill()) };
		c.label(label)
	})
	.await;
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
	let mut group = resource(line, row).await;
	let (framed, width, parent) = place(line, &mut group);
	let mut field = kit::Select::declare(parent, "well", width, framed, move |c| c.label(label)).await;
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
			if let Some((index, typed)) = field.choose(asked, typing).await {
				let of = row.clone();
				ctx.with(move |shell: &mut Shell| {
					if let Some(edit) = model(shell).and_then(|model| model.choose(&of, index, &typed)) {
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

/// The line that says where the settings are saved, or that changes wait to be.
async fn footer(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut text = kit::footer(ctx, "", width).await;
	let mut state = ctx
		.proactive(|shell: &Shell| model(shell).map(|model| (!model.changes.waiting().is_empty(), model.source.own.is_some())));
	loop {
		let Some((waiting, saved)) = *state.next().await else {
			continue;
		};
		let file = ctx
			.with(|shell: &mut Shell| {
				let id = shell.layers.mesh().map_or("", |mesh| mesh.id.as_str());
				let file = id.rsplit('/').next().unwrap_or(id);
				// A part's own file holds its settings.
				let part = file.ends_with(MESH_FILE_ASSET_TYPE);
				format!("{file}{}", if part { "" } else { ".bead" })
			})
			.await;
		let line = match (waiting, saved) {
			(true, _) => format!("Not saved in {file} yet"),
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
			.with(|shell: &mut Shell| shell.layers.created().map_or(0, |(_, created)| created.len()))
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
