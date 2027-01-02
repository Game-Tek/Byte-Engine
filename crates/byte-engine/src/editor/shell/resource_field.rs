//! Fields that name a resource, such as the mesh an entity draws or a light's IES profile. Each has a key joined to it
//! that opens the resource in a window of its own.
//!
//! Every field or dropdown whose value is an asset ID is declared in a [`resource_group`], so none goes without the
//! key. One whose value is picked from the palette is a [`resource_row`], which does the rest too.

use super::{FIELD_HEIGHT, FIELD_KEY_WIDTH, MUTED, Shell, ShellAction, TEXT, TextRole, docs, find_icon};
use crate::editor::kit;
use crate::editor::views::icons;
use crate::editor::views::palette::{Entry, Kind, Scope, resource_name};
use crate::ui::Sizing;
use crate::ui::layout::engine::EvaluationContext;
use crate::utils::r#async::select;

/// Declares a well `width` wide under `parent` for the field that names a resource, with the key that opens it, and
/// returns the well.
///
/// `label` names the field for screen readers, `kind` is the palette entry that opens the resource, and `resource` reads
/// its asset ID, or `None` while there isn't one, which leaves the key out. Next, declare the [`kit::Field`] or
/// [`kit::Select`] in the well, unframed and [`FIELD_KEY_WIDTH`] narrower.
pub(super) async fn resource_group(
	parent: &mut EvaluationContext<Shell>,
	width: f32,
	label: &str,
	kind: Kind,
	resource: impl for<'a> Fn(&'a Shell) -> Option<&'a str> + Clone + 'static,
) -> EvaluationContext<Shell> {
	let mut group = kit::group(parent, "resource", width).await;
	open_key(&mut group, label, kit::Look::Raised, kind, resource).await;
	group
}

/// Declares the key of a [`resource_group`] under `parent` in `look`, for a surface of another shape, such as a card's
/// header.
pub(super) async fn open_key(
	parent: &mut EvaluationContext<Shell>,
	label: &str,
	look: kit::Look,
	kind: Kind,
	resource: impl for<'a> Fn(&'a Shell) -> Option<&'a str> + Clone + 'static,
) {
	let label = format!("Open {label}");
	// Holds the key's place beside the field, and takes no room while there's nothing to open.
	let mut slot = parent.element("open").container(|c| c.size(Sizing::fit())).await;
	slot.element("resource")
		.component(async move |ctx| {
			// A resource inside a model file has no file to open, except a mesh, which bakes on its own.
			let of = resource.clone();
			let opens = move |shell: &Shell| of(shell).is_some_and(|id| kind == Kind::MeshPreview || !id.contains('#'));
			let mut opens = ctx.proactive(opens);
			loop {
				while !*opens.next().await {}
				let icon = find_icon(ctx, icons::OPEN_WINDOW).await;
				let mut key = kit::Button::declare(ctx, "key", look, kit::Face::Icon(&icon, 10.0), |c| {
					kit::group_key(c, FIELD_KEY_WIDTH).label(label.clone())
				})
				.await;
				loop {
					let clicked = select! {
						_ = key.clicked() => true,
						opens = opens.next() => {
							if !*opens {
								break;
							}
							false
						},
					};
					if clicked {
						let resource = resource.clone();
						ctx.with(move |shell: &mut Shell| {
							if let Some(entry) = resource(shell).map(|id| Entry::new(id, kind)) {
								shell.queue(ShellAction::Open(entry));
							}
						})
						.await;
					}
				}
				key.element.remove().await;
			}
		})
		.await;
}

/// The `ResourceRow` struct says what the row of a resource picked from the palette shows, for [`resource_row`] to
/// declare.
#[derive(Clone, Copy)]
pub(super) struct ResourceRow<'a> {
	pub(super) label: &'a str,
	pub(super) named: docs::Named,
	/// The docs page the label links to.
	pub(super) page: &'static str,
	/// What the field is called for screen readers.
	pub(super) field: &'a str,
	/// The row's width, and the part of it the field takes with its key.
	pub(super) width: f32,
	pub(super) field_width: f32,
	/// The palette entry that opens the resource.
	pub(super) kind: Kind,
	/// What the field shows without a resource to name, such as for several entities with different ones.
	pub(super) missing: fn(&Shell) -> &'static str,
}

/// Declares `row` under `ctx`, with the name of the `resource` whose asset ID that reads, and follows it until it's
/// removed. A click opens the palette that `picks` gives, or does nothing while that gives none.
pub(super) async fn resource_row(
	ctx: &mut EvaluationContext<Shell>,
	row: ResourceRow<'_>,
	resource: impl for<'a> Fn(&'a Shell) -> Option<&'a str> + Clone + 'static,
	picks: impl Fn(&Shell) -> Option<Scope> + Clone + 'static,
) {
	let size = [row.width, FIELD_HEIGHT];
	let mut line = docs::named_row(ctx, row.label, row.named, row.page, size, row.width - row.field_width).await;
	let mut group = resource_group(&mut line, row.field_width, row.field, row.kind, resource.clone()).await;
	let room = row.field_width - FIELD_KEY_WIDTH;
	let mut field = kit::Field::declare(&mut group, "well", room, false, TextRole::Value, None, |c| {
		c.width(Sizing::fill()).label(row.field.to_owned())
	})
	.await;
	let missing = row.missing;
	let offers = picks.clone();
	let mut state = ctx.proactive(move |shell: &Shell| {
		let name = resource(shell)
			.map_or_else(|| missing(shell).into(), resource_name)
			.into_owned();
		(name, offers(shell).is_some())
	});
	loop {
		let changed = select! {
			_ = field.clicked() => None,
			state = state.next() => Some(state.clone()),
		};
		match changed {
			// What can't change is dim.
			Some((name, picks)) => field.show(&name, if picks { TEXT } else { MUTED }).await,
			None => {
				let from = group.geometry().await.map(|field| field.display);
				let picks = picks.clone();
				ctx.with(move |shell: &mut Shell| {
					if let Some(scope) = picks(shell) {
						shell.queue(ShellAction::OpenPalette(scope, from));
					}
				})
				.await;
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;
	use crate::editor::views::layers::Layer;
	use crate::editor::views::variant::Variant;
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size, UiPoint};

	fn parent(shell: &Shell) -> Option<&str> {
		Some(shell.layers.variant()?.parent.as_str()).filter(|id| !id.is_empty())
	}

	#[test]
	fn the_key_opens_the_resource_and_shows_only_while_there_is_one_to_open() {
		let size = Size::new(200, 100);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(Shell::new(size, icons::defaults()));
		let source = json!({ "parent": "props/Paint.bema", "variables": [] });
		let variant = Variant::open("props/Oak.bema", source, None).unwrap();
		engine.ctx_mut().layers.push(Layer::Variant(variant));
		engine.mount(async |ctx: &mut EvaluationContext<Shell>| {
			resource_group(ctx, 120.0, "Parent", Kind::Variant, parent).await;
			std::future::pending::<()>().await;
		});
		let shows = |engine: &mut Engine<Shell>, parent: &str| {
			engine.ctx_mut().layers.variant_mut().unwrap().parent = parent.to_owned();
			for _ in 0..4 {
				engine.advance_clock(MediaTime::from_seconds_f32(0.1));
				engine.evaluate(size, &allocator);
			}
			engine.find(["resource", "open", "resource", "key"]).is_some()
		};
		assert!(!shows(&mut engine, ""));
		assert!(!shows(&mut engine, "rock.glb#materials/Stone.material"));
		assert!(shows(&mut engine, "props/Metal.bema"));

		let key = UiPoint::new(10.0 / 100.0 - 1.0, 1.0 - 13.0 / 50.0);
		engine.pointer_moved(key);
		engine.pointer_pressed(key);
		engine.pointer_released(key);
		assert!(shows(&mut engine, "props/Metal.bema"));
		let opened = engine.ctx().pending.iter().filter_map(|action| match action {
			ShellAction::Open(entry) => Some((entry.label.as_str(), entry.kind)),
			_ => None,
		});
		assert_eq!(opened.collect::<Vec<_>>(), [("props/Metal.bema", Kind::Variant)]);
	}
}
