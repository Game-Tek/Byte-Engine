//! A material variant's window: a sphere wearing the variant fills it, and a drawer on the right, titled with the
//! variant and its parent, lists the variant's parameters, each in a field that takes a typed value.
//!
//! A typed value that reads for its parameter's kind becomes [`Shell::variant_edit`], which the editor writes to the
//! variant's file; see [`crate::editor::views::variant`].

use super::preview_view::preview;
use super::resource_panels::{Drawer, Side, base, hold};
use super::{Shell, typing};
use crate::editor::kit::{self, theme::TextRole};
use crate::editor::kit::theme::{MUTED, solid};
use crate::editor::views::variant::{self, Kind};
use crate::ui::flow;
use crate::ui::layout::engine::EvaluationContext;
use crate::utils::r#async::select;

/// How much of a parameter's row its field takes; the name takes the rest.
const FIELD_SHARE: f32 = 0.6;
/// The height of the line under the parameters that says where they're saved.
const FOOTER_HEIGHT: f32 = 16.0;

/// Shows the open variant's layers while a variant is open, declaring them again when the window resizes.
pub(super) async fn variant_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		// Waiting on the layer reads it only when the shell changed, so a closed view asks for no frames.
		let mut open = ctx.proactive(|shell: &Shell| shell.layers.variant().is_some());
		while !*open.next().await {}
		let mut picture = base(ctx).await;
		preview(&mut picture).await;
		let drawers = [parameters_drawer(ctx).await];
		hold(ctx, &drawers, |shell| shell.layers.variant().is_some()).await;
		for drawer in drawers {
			drawer.remove().await;
		}
		picture.remove().await;
	}
}

/// Declares the drawer, titled with the variant and the material it specializes, with a row for each of the variant's
/// parameters.
async fn parameters_drawer(ctx: &mut EvaluationContext<Shell>) -> Drawer {
	let (name, parent, count) = ctx
		.with(|shell: &mut Shell| {
			let variant = shell
				.layers
				.variant()
				.expect("The parameters drawer shows only while a variant is open.");
			(
				variant.file().to_owned(),
				format!("variant of {}", variant.parent),
				variant.parameters.len(),
			)
		})
		.await;
	let mut drawer = Drawer::declare(ctx, Side::Right, &name, &parent).await;
	let width = drawer.width;
	let (mut rows, _) = kit::block(&mut drawer.content, "parameters", "Parameters", width).await;
	for index in 0..count {
		rows.element(("parameter", index))
			.component(async move |ctx| parameter_row(ctx, index, width).await)
			.await;
	}
	drawer
		.content
		.element("footer")
		.component(async move |ctx| footer(ctx, &name, width).await)
		.await;
	drawer
}

/// The parameter at `index`, by its name and kind, while the variant is open.
async fn parameter(ctx: &mut EvaluationContext<Shell>, index: usize) -> Option<(String, Kind)> {
	ctx.with(move |shell: &mut Shell| {
		let parameter = shell.layers.variant()?.parameters.get(index)?;
		Some((parameter.name.clone(), parameter.kind))
	})
	.await
}

/// One parameter's row: its name, and a field that shows its value. A click takes a typed value, or for a texture
/// opens the palette on the textures to pick one from.
async fn parameter_row(ctx: &mut EvaluationContext<Shell>, index: usize, width: f32) {
	let Some((name, kind)) = parameter(ctx, index).await else {
		return;
	};
	let field_width = (width * FIELD_SHARE).floor();
	let mut line = kit::labelled_row(ctx, &name, width, width - field_width).await;
	let label = name.clone();
	let mut field = kit::Field::declare(&mut line, "well", field_width, true, move |c| c.label(label)).await;
	let mut value = kit::label(&mut field.well, "value", "", TextRole::Value).await;
	let mut shown = None;
	let mut current = ctx.proactive(move |shell: &Shell| Some(shell.layers.variant()?.parameters.get(index)?.value.clone()));
	loop {
		let clicked = select! {
			_ = current.next() => false,
			_ = field.clicked() => true,
		};
		// A texture is picked from the palette, by name, rather than typed.
		if clicked && kind == Kind::Texture {
			let scope = crate::editor::views::palette::Scope::Textures(name.clone());
			ctx.with(move |shell: &mut Shell| shell.queue(super::ShellAction::OpenPalette(scope)))
				.await;
		} else if clicked {
			value.update_text(|t| t.content("")).await;
			// Text that doesn't read as the parameter's kind changes nothing.
			if let Some(typed) = field.type_text("", typing).await.as_deref().and_then(|typed| kind.parse(typed)) {
				let name = name.clone();
				ctx.with(move |shell: &mut Shell| shell.queue(super::ShellAction::EditVariant(name, typed)))
					.await;
			}
			shown = None;
		}
		let current = current.latest().cloned().flatten();
		if shown != Some(current.clone()) {
			let text = current.as_ref().map_or_else(|| "–".to_owned(), variant::shown);
			value.update_text(|t| t.content(&text)).await;
			shown = Some(current);
		}
	}
}

/// The line under the parameters that says which file, `file`, a change is saved in.
async fn footer(ctx: &mut EvaluationContext<Shell>, file: &str, width: f32) {
	let mut line = ctx
		.element("line")
		.container(|c| {
			c.width(width.into())
				.height(FOOTER_HEIGHT.into())
				.padding(2.0, 0.0)
				.flow(flow::centered_row)
		})
		.await;
	line.element("text")
		.text(&format!("A change saves to {file}"), |t| {
			t.font_size(11.0).style([solid(MUTED)])
		})
		.await;
	// The file doesn't change while the variant is open.
	std::future::pending::<()>().await;
}
