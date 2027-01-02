//! A material variant's window: a sphere wearing the variant fills it, and a drawer on the right, titled with the
//! variant, shows the material it specializes, which can be changed or opened, and lists the variant's parameters, each
//! in a field that takes a typed value.
//!
//! A typed value that reads for its parameter's kind becomes [`Shell::variant_edit`], which the editor writes to the
//! variant's file; see [`crate::editor::views::variant`].

use super::preview_view::preview;
use super::resource_panels::{Drawer, Side, base, hold, list};
use super::{ResourceRow, Shell, docs, resource_row, typing};
use crate::editor::kit::{self, theme::TextRole};
use crate::editor::kit::theme::{FIELD_HEIGHT, TEXT};
use crate::editor::views::palette::{self, Scope};
use crate::editor::views::variant::{self, Kind};
use crate::ui::layout::engine::EvaluationContext;
use crate::utils::r#async::select;

/// How much of a parameter's row its field takes; the name takes the rest.
const FIELD_SHARE: f32 = 0.6;

/// Shows the open variant's layers while a variant is open, declaring them again when the window resizes or the variant
/// gets another parent, which has other parameters.
pub(super) async fn variant_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		// Waiting on the layer reads it only when the shell changed, so a closed view asks for no frames.
		let mut open = ctx.proactive(|shell: &Shell| shell.layers.variant().is_some());
		while !*open.next().await {}
		let of = ctx.with(|shell: &mut Shell| parent(shell).map(str::to_owned)).await;
		let mut picture = base(ctx).await;
		preview(&mut picture).await;
		let drawers = [parameters_drawer(ctx).await];
		hold(ctx, &drawers, |shell| {
			parent(shell).is_some() && parent(shell) == of.as_deref()
		})
		.await;
		for drawer in drawers {
			drawer.remove().await;
		}
		picture.remove().await;
	}
}

/// The material the open variant specializes.
fn parent(shell: &Shell) -> Option<&str> {
	Some(shell.layers.variant()?.parent.as_str())
}

/// Declares the drawer, titled with the variant, with a row for the material it specializes and one for each of its
/// parameters.
async fn parameters_drawer(ctx: &mut EvaluationContext<Shell>) -> Drawer {
	let (name, count) = ctx
		.with(|shell: &mut Shell| {
			let variant = shell
				.layers
				.variant()
				.expect("The parameters drawer shows only while a variant is open.");
			(variant.file().to_owned(), variant.parameters.len())
		})
		.await;
	let mut drawer = Drawer::declare(ctx, Side::Right, &name, "Variant").await;
	let width = drawer.width;
	let mut list = list(&mut drawer.content, "list", width, 0).await;
	let inner = kit::rows_width(width);
	let mut material = docs::section(&mut list, "material", "Material", None, width).await;
	let row = ResourceRow {
		label: "Parent",
		named: docs::Named::Setting,
		page: "reference/assets/bema#variant-files",
		field: "Parent material",
		width: inner,
		field_width: (inner * FIELD_SHARE).floor(),
		kind: palette::Kind::Variant,
		missing: |_| "–",
	};
	material
		.rows
		.element("parent")
		.component(async move |ctx| resource_row(ctx, row, parent, |_| Some(Scope::Parent(Vec::new()))).await)
		.await;
	let kit::Block { mut rows, .. } = docs::section(&mut list, "parameters", "Parameters", None, width).await;
	for index in 0..count {
		rows.element(("parameter", index))
			.component(async move |ctx| parameter_row(ctx, index, inner).await)
			.await;
	}
	kit::rule(&mut drawer.content, width).await;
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
	const PAGE: &str = "reference/assets/bema#values";
	let field_width = (width * FIELD_SHARE).floor();
	if kind == Kind::Texture {
		let row = ResourceRow {
			label: &name,
			named: docs::Named::File,
			page: PAGE,
			field: &name,
			width,
			field_width,
			kind: palette::Kind::Texture,
			missing: |_| "–",
		};
		resource_row(
			ctx,
			row,
			move |shell| shell.layers.variant()?.parameters.get(index)?.value.as_str(),
			move |shell| {
				Some(Scope::Textures(vec![
					shell.layers.variant()?.parameters.get(index)?.name.clone(),
				]))
			},
		)
		.await;
		return;
	}
	let mut line = docs::named_row(
		ctx,
		&name,
		docs::Named::File,
		PAGE,
		[width, FIELD_HEIGHT],
		width - field_width,
	)
	.await;
	let label = name.clone();
	let mut field = kit::Field::declare(&mut line, "well", field_width, true, TextRole::Value, None, move |c| c.label(label)).await;
	let mut shown = None;
	let mut current = ctx.proactive(move |shell: &Shell| Some(shell.layers.variant()?.parameters.get(index)?.value.clone()));
	loop {
		let clicked = select! {
			_ = current.next() => false,
			_ = field.clicked() => true,
		};
		if clicked {
			// Text that doesn't read as the parameter's kind changes nothing.
			if let Some(typed) = field.type_text(typing).await.as_deref().and_then(|typed| kind.parse(typed)) {
				let name = name.clone();
				ctx.with(move |shell: &mut Shell| shell.queue(super::ShellAction::EditVariant(name, typed)))
					.await;
			}
		}
		let current = current.latest().cloned().flatten();
		if shown != Some(current.clone()) {
			let text = current.as_ref().map_or_else(|| "–".to_owned(), variant::shown);
			field.show(&text, TEXT).await;
			shown = Some(current);
		}
	}
}

/// The line under the parameters that says which file, `file`, a change is saved in.
async fn footer(ctx: &mut EvaluationContext<Shell>, file: &str, width: f32) {
	kit::footer(ctx, format_args!("A change saves to {file}"), width).await;
	// The file doesn't change while the variant is open.
	std::future::pending::<()>().await;
}
