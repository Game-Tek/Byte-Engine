//! A drawer's row for an asset that something uses, such as a variant's parent or the mesh an entity draws: its name,
//! a field that opens the palette to pick another one, and a key joined to it that opens the asset in a window of its
//! own.

use super::{FIELD_HEIGHT, FIELD_KEY_WIDTH, MUTED, Shell, ShellAction, TEXT, TextRole, docs, find_icon, when};
use crate::editor::kit;
use crate::editor::views::icons;
use crate::editor::views::palette::{Entry, Scope, entity_name};
use crate::ui::Sizing;
use crate::ui::layout::engine::EvaluationContext;
use crate::utils::r#async::{FutureExt as _, select};

/// The `AssetRow` struct says what an asset's row shows and does, for [`asset_row`] to declare.
#[derive(Clone, Copy)]
pub(super) struct AssetRow {
	pub(super) label: &'static str,
	/// The docs page the label links to.
	pub(super) page: &'static str,
	/// What the field and the key are called for screen readers.
	pub(super) field: &'static str,
	pub(super) open: &'static str,
	/// The row's width, and the part of it the field takes with its key.
	pub(super) width: f32,
	pub(super) field_width: f32,
	/// The asset's ID, or `None` when there isn't one to name, such as for several entities with different ones.
	pub(super) asset: fn(&Shell) -> Option<&str>,
	/// The palette that picks another asset, or `None` while it can't change.
	pub(super) picks: fn(&Shell) -> Option<Scope>,
	/// The palette's entry for the asset, which opens it, or `None` while it has no window to open.
	pub(super) opens: fn(&Shell) -> Option<Entry>,
}

/// Declares `row` under `ctx` and follows its asset until it's removed.
pub(super) async fn asset_row(ctx: &mut EvaluationContext<Shell>, row: AssetRow) {
	let size = [row.width, FIELD_HEIGHT];
	let mut line = docs::labelled_row(ctx, row.label, row.page, size, row.width - row.field_width).await;
	let mut group = kit::group(&mut line, "asset", row.field_width).await;
	// Before the field, and without room while there's nothing to open.
	let mut slot = group.element("open").container(|c| c.size(Sizing::fit())).await;
	let mut field = kit::Field::declare(&mut group, "well", row.field_width, false, TextRole::Value, None, |c| {
		c.width(Sizing::fill()).label(row.field)
	})
	.await;
	let mut state = ctx.proactive(move |shell: &Shell| {
		let asset = (row.asset)(shell).map(|id| entity_name(id).to_owned());
		(asset, (row.picks)(shell).is_some(), (row.opens)(shell).is_some())
	});
	let mut open: Option<kit::Button<Shell>> = None;
	loop {
		enum Step {
			Pick,
			Open,
			Changed(Option<String>, bool, bool),
		}
		let step = select! {
			_ = field.clicked() => Step::Pick,
			_ = when(open.as_mut().map(|open| open.clicked())).fuse() => Step::Open,
			state = state.next() => Step::Changed(state.0.clone(), state.1, state.2),
		};
		match step {
			Step::Pick => {
				let from = group.geometry().await.map(|field| field.display);
				ctx.with(move |shell: &mut Shell| {
					if let Some(scope) = (row.picks)(shell) {
						shell.queue(ShellAction::OpenPalette(scope, from));
					}
				})
				.await;
			}
			Step::Open => {
				ctx.with(move |shell: &mut Shell| {
					if let Some(entry) = (row.opens)(shell) {
						shell.queue(ShellAction::Open(entry));
					}
				})
				.await;
			}
			Step::Changed(asset, picks, opens) => {
				// What can't change is dim.
				field
					.show(asset.as_deref().unwrap_or("–"), if picks { TEXT } else { MUTED })
					.await;
				if !opens {
					if let Some(mut open) = open.take() {
						open.element.remove().await;
					}
				} else if open.is_none() {
					let icon = find_icon(ctx, icons::OPEN_WINDOW).await;
					let button = kit::Button::declare(&mut slot, "key", kit::Look::Raised, kit::Face::Icon(&icon, 10.0), |c| {
						kit::group_key(c, FIELD_KEY_WIDTH).label(row.open)
					});
					open = Some(button.await);
				}
			}
		}
	}
}
