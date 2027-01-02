//! The nodes of a model, as a mesh's window lists them, to tick those to make assets of. What a node can become is
//! [`crate::editor::views::model`]'s.

use resource_management::asset::ModelNode;
use resource_management::asset::handler::implementations::models::gltf::PartProblem;

use super::mesh_view::{found_rows, grouped};
use super::model_settings::revision;
use super::{Shell, ShellAction};
use crate::editor::kit;
use crate::editor::kit::theme::{self, MUTED, ROW_HEIGHT, SQUIRCLE, TEXT, TextRole, solid};
use crate::inspector::fuzzy_find;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Sizing, flow};
use crate::utils::r#async::select;

/// How far a node stands right of the one it lies under.
const INDENT: f32 = 12.0;
/// The most levels that indent, so a deep node keeps room for its name.
const DEEPEST: u32 = 8;
/// The side of a row's tick box.
const TICK: f32 = 14.0;
/// The room at a row's ends.
const PADDING: f32 = 6.0;

/// Whether the parts list shows `node`: one without anything to draw, or not from a glTF, could never be a part.
pub(super) fn listed(node: &ModelNode) -> bool {
	!matches!(node.problem, Some(PartProblem::Empty | PartProblem::Format))
}

/// Declares a row for each of the open model's nodes that the search finds under `list`, `width` wide.
pub(super) async fn node_rows(list: &mut EvaluationContext<Shell>, width: f32) {
	let nodes = |mesh: &crate::editor::views::layers::Mesh, search: &str| {
		let nodes = mesh.model.iter().flat_map(|model| &model.source.nodes);
		let nodes: Vec<_> = nodes.filter(|node| listed(node)).collect();
		if search.trim().is_empty() {
			return nodes.into_iter().cloned().collect::<Vec<_>>();
		}
		let names: Vec<_> = nodes.iter().map(|node| node.name.as_str()).collect();
		// What's found is in the order of how well it matches, so no node is under its parent to be indented from it.
		let found = |index: usize| ModelNode { depth: 0, ..nodes[index].clone() };
		fuzzy_find(&names, search).into_iter().map(found).collect()
	};
	found_rows(list, width, nodes, async move |ctx, node| node_row(ctx, node, width).await).await;
}

/// One node's row: a tick box, its name, and its triangles, or why it can't be an asset. A click ticks it.
async fn node_row(ctx: &mut EvaluationContext<Shell>, node: ModelNode, width: f32) {
	let indent = PADDING + INDENT * node.depth.min(DEEPEST) as f32;
	let name = if node.name.is_empty() { "Unnamed" } else { &node.name };
	let label = name.to_owned();
	let mut row = kit::Button::declare(ctx, "row", kit::Look::Quiet(TEXT), kit::Face::Empty, move |c| {
		c.width(width.into())
			.height(ROW_HEIGHT.into())
			.role(crate::ui::Role::CheckBox)
			.label(label)
			.flow(flow::centered_row)
	})
	.await;
	row.element
		.element("indent")
		.container(|c| c.width(indent.into()).height(0.into()))
		.await;
	let mut tick = row
		.element
		.element("tick")
		.container(|c| {
			c.width(TICK.into())
				.height(TICK.into())
				.corner_radius(4.0)
				.corner_exponent(SQUIRCLE)
				.style(theme::well())
		})
		.await;
	let mut copy = row
		.element
		.element("copy")
		.container(|c| {
			c.width(Sizing::fill())
				.height(Sizing::full())
				.padding(PADDING, 0.0)
				.clip(true)
				.flow(flow::centered_row)
		})
		.await;
	let mut text = kit::label(&mut copy, "name", name, TextRole::Body).await;
	let mut end = row
		.element
		.element("end")
		.container(|c| {
			c.width(Sizing::fit())
				.height(Sizing::full())
				.padding(PADDING, 0.0)
				.flow(flow::centered_row)
		})
		.await;
	let mut detail = kit::label(&mut end, "text", "", TextRole::Detail).await;

	let mut shown = None;
	let mut changed = ctx.proactive(revision);
	loop {
		let clicked = select! {
			_ = row.clicked() => true,
			_ = changed.next() => false,
		};
		let of = node.clone();
		let state = ctx
			.with(move |shell: &mut Shell| {
				let model = if clicked {
					shell.layers.mesh_mut()?.model.as_mut()?
				} else {
					// Only a change advances the revision the rows wait for.
					let model = shell.layers.mesh()?.model.as_ref()?;
					return Some((
						model.can_pick(&of),
						model.picked.contains(&of.name),
						model.part(&of.name).is_some(),
					));
				};
				if model.can_pick(&of) && !model.creating {
					model.pick(&of.name);
				}
				Some((
					model.can_pick(&of),
					model.picked.contains(&of.name),
					model.part(&of.name).is_some(),
				))
			})
			.await;
		let Some((can_pick, picked, made)) = state.filter(|_| shown != state) else {
			continue;
		};
		shown = state;
		// A repeated name says nothing about which of its nodes are meant, so none of them is ticked.
		row.set_on(can_pick).await;
		row.element.update_container(|c| c.toggled(picked)).await;
		tick.update_container(|c| {
			c.opacity(if can_pick { 1.0 } else { 0.35 }).style(if picked {
				theme::accent_key(true, false, false)
			} else {
				theme::flat(theme::well())
			})
		})
		.await;
		text.update_text(|t| t.style([solid(if can_pick || made { TEXT } else { MUTED })]))
			.await;
		let line = match &node.problem {
			_ if made => "asset".to_owned(),
			None => grouped(node.triangles),
			Some(PartProblem::Unnamed) => "no name".to_owned(),
			Some(PartProblem::Repeated(count)) => format!("{count} share the name"),
			Some(PartProblem::Skinned) => "skinned".to_owned(),
			Some(PartProblem::Missing | PartProblem::Empty | PartProblem::Format) => String::new(),
		};
		detail.update_text(|t| t.content(line)).await;
	}
}

/// The button that makes an asset of each ticked node.
pub(super) async fn create_button(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut button = kit::Button::declare(ctx, "button", kit::Look::Accent, kit::Face::Label("Create assets"), |c| {
		c.width(width.into()).height(ROW_HEIGHT.into())
	})
	.await;
	let mut state = ctx.proactive(|shell: &Shell| {
		let model = shell.layers.mesh().and_then(|mesh| mesh.model.as_ref());
		model.map_or((0, false), |model| (model.picked.len(), model.creating))
	});
	loop {
		let clicked = select! {
			_ = button.clicked() => true,
			_ = state.next() => false,
		};
		if clicked {
			ctx.with(|shell: &mut Shell| shell.queue(ShellAction::CreateParts)).await;
		}
		let (picked, creating) = state.latest().copied().unwrap_or_default();
		let label = match (creating, picked) {
			(true, _) => "Creating…".to_owned(),
			(false, 0) => "Select parts to create assets".to_owned(),
			(false, 1) => "Create 1 asset".to_owned(),
			(false, picked) => format!("Create {picked} assets"),
		};
		button.set_label(&label).await;
		button.set_on(picked > 0 && !creating).await;
	}
}
