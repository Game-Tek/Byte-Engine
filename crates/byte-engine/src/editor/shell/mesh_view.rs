//! A stored mesh's window: the mesh, on the editor's stage, fills it; a drawer on the right, titled with the mesh and
//! its folder, holds its size and totals over its settings, and a drawer on the left lists the nodes to make assets of
//! and the mesh's primitives, each with its material and counts. The settings and nodes are a glTF's; see
//! [`super::model_settings`] and [`super::model_parts`].
//!
//! The layers are declared each time a mesh opens and when the window resizes, to fill it again, and removed when it
//! closes, by Escape or by closing the window. See [`crate::editor::views::preview`].

use resource_management::resources::geometry::mesh::{Mesh, Primitive};
use resource_management::types::{IndexStreamTypes, Stream, Streams};

use super::level_slider::{level_slider, stops};
use super::model_parts::{create_button, listed, node_rows};
use super::model_settings::{revision, settings};
use super::preview_view::preview;
use super::resource_panels::{Drawer, Side, base, hold, list};
use super::{Shell, changes_view};
use crate::editor::kit;
use crate::editor::kit::theme::{
	CONTROL_CORNER, INSET, MUTED, ROW_GAP, ROW_HEIGHT, SQUIRCLE, TEXT, TextRole, VALUE_FONT, hairline, hex, solid,
	top_highlight,
};
use crate::editor::views::layers;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::Events;
use crate::ui::{Sizing, flow};
use crate::utils::r#async::select;

/// The height of one line of a primitive's card: its title, or two of its counts.
const CARD_LINE: f32 = 16.0;
/// The lines of counts under a primitive's title.
const CARD_FACT_LINES: usize = 3;
/// The space around a card's lines.
const CARD_PADDING: f32 = 6.0;
/// A card's height: its title and counts, padded.
const CARD_HEIGHT: f32 = CARD_LINE * (1 + CARD_FACT_LINES) as f32 + CARD_PADDING * 2.0;
/// The width of a card's number, so its material name starts at the same place on every card.
const CARD_NUMBER: f32 = 28.0;

/// Shows the open mesh's layers while a mesh is open, declaring them again when the window resizes.
pub(super) async fn mesh_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		// Waiting on the layer reads it only when the shell changed, so a closed view asks for no frames.
		let mut open = ctx.proactive(|shell: &Shell| shell.layers.mesh().is_some());
		while !*open.next().await {}
		let mut picture = base(ctx).await;
		preview(&mut picture).await;
		// The slider sits over the picture, in the base, which removes it with itself.
		picture
			.element("levels")
			.component(async |ctx| {
				redrawn(
					ctx,
					|mesh| stops(&mesh.resource),
					async |holder, stops| {
						// Besides Auto, a mesh with one way to draw it has nothing to choose between.
						if stops.len() > 2 {
							// The slider places itself in the whole picture.
							holder
								.update_container(|c| c.absolute_position(0.0, 0.0).size(Sizing::full()))
								.await;
							let stops = stops.clone();
							holder
								.element("slider")
								.component(async move |ctx| level_slider(ctx, &stops).await)
								.await;
						}
					},
				)
				.await
			})
			.await;
		changes_view::cover(&mut picture).await;
		let drawers = [contents_drawer(ctx).await, summary_drawer(ctx).await];
		hold(ctx, &drawers, |shell| shell.layers.mesh().is_some()).await;
		for drawer in drawers {
			drawer.remove().await;
		}
		picture.remove().await;
	}
}

/// How many indices `primitive` draws its triangles with at full detail, three a triangle.
fn index_count(primitive: &Primitive) -> usize {
	// A triangle's corners are one element of the stream each.
	primitive
		.stream(Streams::Indices(IndexStreamTypes::MeshletTriangles), 0)
		.map_or(0, Stream::count)
}

/// `count` with its digits grouped in threes, such as `12,345`, so large counts read at a glance.
pub(super) fn grouped(count: usize) -> String {
	let digits = count.to_string();
	let mut text = String::with_capacity(digits.len() + digits.len() / 3);
	for (index, digit) in digits.chars().enumerate() {
		if index > 0 && (digits.len() - index).is_multiple_of(3) {
			text.push(',');
		}
		text.push(digit);
	}
	text
}

/// The last part of a resource ID, past its folders and any `#` that names a part of its file, which is how a list
/// names it in little room.
fn short_name(id: &str) -> &str {
	id.rsplit(['/', '#']).next().unwrap_or(id)
}

/// The mesh's totals, as labels and values: its size's sides, the box that holds it, then its counts summed over its
/// primitives at full detail.
fn summary(mesh: &layers::Mesh) -> [(&'static str, String); 10] {
	let half = mesh.bounds.half_extents();
	let resource = &mesh.resource;
	let vertices = resource.primitives().map(|primitive| primitive.vertex_count as usize).sum();
	let indices: usize = resource.primitives().map(index_count).sum();
	let skeleton = if resource.skeleton.is_some() { "Yes" } else { "None" };
	[
		("Width", format!("{:.2} m", half.x() * 2.0)),
		("Height", format!("{:.2} m", half.y() * 2.0)),
		("Depth", format!("{:.2} m", half.z() * 2.0)),
		("Primitives", grouped(resource.primitives.len())),
		("Materials", grouped(resource.materials.len())),
		("Vertices", grouped(vertices)),
		("Indices", grouped(indices)),
		("Triangles", grouped(indices / 3)),
		("Detail levels", grouped(resource.level_count() as usize)),
		("Skeleton", skeleton.to_owned()),
	]
}

/// Declares the right drawer, titled with the mesh's file name and its folder: its size and totals, which stay in place,
/// over its settings, for a glTF or a part of one.
async fn summary_drawer(ctx: &mut EvaluationContext<Shell>) -> Drawer {
	let (id, has_settings) = ctx
		.with(|shell: &mut Shell| {
			let mesh = shell
				.layers
				.mesh()
				.expect("The mesh's drawers show only while a mesh is open.");
			(mesh.id.clone(), mesh.model.is_some())
		})
		.await;
	let (name, folder) = id.rsplit_once('/').map_or((id.as_str(), ""), |(folder, name)| (name, folder));
	let mut drawer = Drawer::declare(ctx, Side::Right, name, folder).await;
	let width = drawer.width;
	// The component declares its lines later, so a container keeps their place over the settings.
	let mut facts = drawer
		.content
		.element("facts")
		.container(|c| c.width(width.into()).height(Sizing::fit()).flow(flow::column))
		.await;
	facts
		.element("lines")
		.component(async move |ctx| {
			redrawn(ctx, summary, async move |lines, facts| {
				lines
					.update_container(|c| c.padding(CARD_PADDING, ROW_GAP as f32).flow(flow::column))
					.await;
				fact_lines(lines, facts, width - CARD_PADDING * 2.0).await;
			})
			.await
		})
		.await;
	if has_settings {
		settings(&mut drawer.content, width).await;
	}
	drawer
}

/// Declares `facts` under `parent`, two to a line, each a muted label and its value in half of `width`.
async fn fact_lines(parent: &mut EvaluationContext<Shell>, facts: &[(&'static str, String)], width: f32) {
	for (index, pair) in facts.chunks(2).enumerate() {
		let mut line = parent
			.element(("facts", index))
			.container(|c| c.width(width.into()).height(CARD_LINE.into()).flow(flow::centered_row))
			.await;
		for (label, value) in pair {
			let mut fact = line
				.element(*label)
				.container(|c| {
					c.width((width * 0.5).into())
						.height(CARD_LINE.into())
						.flow(flow::centered_row_with_gap(6))
				})
				.await;
			kit::label(&mut fact, "label", *label, TextRole::Detail).await;
			fact.element("value")
				.text(value, |t| t.font_size(11.0).font(VALUE_FONT).style([solid(TEXT)]))
				.await;
		}
	}
}

/// Shows what `show` declares of what `read` takes from the open mesh, and declares it again each time that changed, such
/// as the counts once the mesh baked with other settings.
pub(super) async fn redrawn<T: PartialEq + 'static>(
	ctx: &mut EvaluationContext<Shell>,
	read: impl Fn(&layers::Mesh) -> T + Clone + 'static,
	show: impl AsyncFn(&mut EvaluationContext<Shell>, &T),
) {
	let mut changed = ctx.proactive(revision);
	let mut shown: Option<(T, EvaluationContext<Shell>)> = None;
	loop {
		changed.next().await;
		let read = read.clone();
		let now = ctx.with(move |shell: &mut Shell| shell.layers.mesh().map(read)).await;
		let Some(now) = now.filter(|now| shown.as_ref().is_none_or(|(shown, _)| shown != now)) else {
			continue;
		};
		if let Some((_, mut old)) = shown.take() {
			old.remove().await;
		}
		let mut holder = ctx
			.element("shown")
			.container(|c| c.width(Sizing::fit()).height(Sizing::fit()))
			.await;
		show(&mut holder, &now).await;
		shown = Some((now, holder));
	}
}

/// The `Card` struct is what a primitive's card shows: its title and material, and its counts, two to a line.
#[derive(PartialEq)]
struct Card {
	/// The material's resource id, whose short name the card shows and an Alt-click on it copies, for code that names
	/// the material.
	material: String,
	facts: [(&'static str, String); CARD_FACT_LINES * 2],
}

impl Card {
	/// The card of `primitive` of `mesh`, its counts at full detail.
	fn new(mesh: &Mesh, primitive: &Primitive) -> Self {
		let indices = index_count(primitive);
		let full = primitive.lods.first();
		Self {
			material: mesh.material(primitive).id().as_str().to_owned(),
			facts: [
				("Vertices", grouped(primitive.vertex_count as usize)),
				("Indices", grouped(indices)),
				("Triangles", grouped(indices / 3)),
				("Meshlets", grouped(full.map_or(0, |level| level.meshlet_count as usize))),
				("Levels", grouped(primitive.lods.len())),
				("Skinned", if primitive.skin.is_some() { "Yes" } else { "No" }.to_owned()),
			],
		}
	}
}

/// Declares the left drawer: the mesh's primitives, and, for a model with nodes to make assets of, those first, with tabs
/// to go between the two.
async fn contents_drawer(ctx: &mut EvaluationContext<Shell>) -> Drawer {
	let has_nodes = ctx
		.with(|shell: &mut Shell| {
			let model = shell.layers.mesh().and_then(|mesh| mesh.model.as_ref());
			model.is_some_and(|model| model.source.nodes.iter().any(listed))
		})
		.await;
	let title = if has_nodes { "Contents" } else { "Primitives" };
	let mut drawer = Drawer::declare(ctx, Side::Left, title, "").await;
	let width = drawer.width;
	if has_nodes {
		drawer
			.content
			.element("tabbed")
			.component(async move |ctx| tabbed(ctx, width).await)
			.await;
	} else {
		let mut list = list(&mut drawer.content, "list", width, 0).await;
		primitive_cards(&mut list, width).await;
	}
	drawer
}

/// Shows the tab picked of the model's nodes and its primitives.
async fn tabbed(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut frame = ctx
		.element("frame")
		.container(|c| {
			c.width((width + INSET).into())
				.height(Sizing::fill())
				.flow(flow::column_with_gap(6))
		})
		.await;
	let mut tabs = frame
		.element("tabs")
		.container(|c| {
			c.width(width.into())
				.height(ROW_HEIGHT.into())
				.flow(flow::row_with_gap(ROW_GAP))
		})
		.await;
	let half = (width - ROW_GAP as f32) * 0.5;
	let mut nodes = tab(&mut tabs, "Parts", half).await;
	let mut primitives = tab(&mut tabs, "Primitives", half).await;
	let mut on_nodes = true;
	loop {
		nodes.set_chosen(on_nodes).await;
		primitives.set_chosen(!on_nodes).await;
		let mut body = frame
			.element("body")
			.container(|c| {
				c.width((width + INSET).into())
					.height(Sizing::fill())
					.flow(flow::column_with_gap(6))
			})
			.await;
		let mut list = list(&mut body, "list", width, 0).await;
		if on_nodes {
			node_rows(&mut list, width).await;
			body.element("create")
				.component(async move |ctx| create_button(ctx, width).await)
				.await;
		} else {
			primitive_cards(&mut list, width).await;
		}
		let shown = on_nodes;
		while on_nodes == shown {
			on_nodes = select! {
				_ = nodes.clicked() => true,
				_ = primitives.clicked() => false,
			};
		}
		body.remove().await;
	}
}

async fn tab(tabs: &mut EvaluationContext<Shell>, name: &'static str, width: f32) -> kit::Button<Shell> {
	kit::Button::declare(tabs, name, kit::Look::Toggle, kit::Face::Label(name), |c| {
		c.width(width.into()).height(Sizing::full())
	})
	.await
}

/// Declares a card for each of the mesh's primitives under `list`, in order.
async fn primitive_cards(list: &mut EvaluationContext<Shell>, width: f32) {
	let cards = |mesh: &layers::Mesh| {
		let card = |primitive: &Primitive| Card::new(&mesh.resource, primitive);
		mesh.resource.primitives().map(card).collect::<Vec<_>>()
	};
	list.element("cards")
		.component(async move |ctx| {
			redrawn(ctx, cards, async move |list, cards| {
				list.update_container(|c| c.flow(flow::column_with_gap(ROW_GAP))).await;
				for (index, card) in cards.iter().enumerate() {
					primitive_card(list, index, card, width).await;
				}
			})
			.await
		})
		.await;
}

/// Declares the card of the primitive at `index` in `list`: its number and material over its counts, two to a line.
async fn primitive_card(list: &mut EvaluationContext<Shell>, index: usize, card: &Card, width: f32) {
	let inner = width - CARD_PADDING * 2.0;
	let mut frame = list
		.element(("primitive", index))
		.container(|c| {
			c.width(width.into())
				.height(CARD_HEIGHT.into())
				.corner_radius(CONTROL_CORNER)
				.corner_exponent(SQUIRCLE)
				.style([solid(hex(0xFFFFFF, 0.03)), top_highlight(0.05), hairline(0.35)])
		})
		.await;
	let mut lines = frame
		.element("lines")
		.container(|c| {
			c.absolute_position(CARD_PADDING, CARD_PADDING)
				.width(inner.into())
				.height((CARD_HEIGHT - CARD_PADDING * 2.0).into())
				.flow(flow::column)
		})
		.await;
	let mut title = lines
		.element("title")
		.container(|c| c.width(inner.into()).height(CARD_LINE.into()).flow(flow::centered_row))
		.await;
	title
		.element("number")
		.container(|c| c.width(CARD_NUMBER.into()).height(CARD_LINE.into()).flow(flow::centered_row))
		.await
		.element("text")
		.text(&format!("#{index}"), |t| {
			t.font_size(12.0).font(VALUE_FONT).style([solid(TEXT)])
		})
		.await;
	let (id, width) = (card.material.clone(), inner - CARD_NUMBER);
	title
		.element("material")
		.component(async move |ctx| material_name(ctx, &id, width).await)
		.await;
	fact_lines(&mut lines, &card.facts, inner).await;
}

/// Shows the short name of the material `id` names in a card's title, `width` pixels wide, and copies the whole `id`
/// to the clipboard when it's clicked with Alt held, until the card is removed.
async fn material_name(ctx: &mut EvaluationContext<Shell>, id: &str, width: f32) {
	let mut row = ctx
		.element("name")
		.container(|c| {
			c.width(width.into())
				.height(CARD_LINE.into())
				.flow(flow::centered_row)
				// The name takes clicks, so an Alt-click on it reaches it instead of the drawer behind.
				.hit_testable(true)
		})
		.await;
	row.element("text")
		.text(short_name(id), |t| t.font_size(11.0).style([solid(MUTED)]))
		.await;
	loop {
		row.on(Events::Actuated).await;
		ctx.with(|shell: &mut Shell| {
			if shell.held.contains(crate::editor::interaction::bindings::Key::Alt) {
				shell.queue(super::ShellAction::CopyText(id.to_owned()));
			}
		})
		.await;
	}
}

#[cfg(test)]
mod tests {
	use resource_management::asset::ModelNode;
	use resource_management::asset::handler::implementations::models::gltf::ModelSource;

	use super::*;
	use crate::editor::views::icons;
	use crate::editor::views::layers::Layer;
	use crate::editor::views::model::Model;
	use crate::math::{AABB, Point};
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size};

	#[test]
	fn a_list_of_more_parts_than_fit_shows_its_scroll_bar_in_the_drawer() {
		// Opens a model of `count` parts, and returns the scroll bars that show in its left drawer.
		let bars = |count: usize| {
			let size = Size::new(1200, 700);
			let mut engine = Engine::with_context(Shell::new(size, icons::defaults()));
			engine.mount(async |ctx| super::super::window(ctx).await);
			let node = |index| ModelNode {
				name: format!("part {index}"),
				depth: 0,
				triangles: 10,
				problem: None,
			};
			let source = ModelSource {
				part: None,
				nodes: (0..count).map(node).collect(),
				materials: Vec::new(),
				clips: Vec::new(),
				skeletal: false,
				hulls: Vec::new(),
				settings: serde_json::json!({}),
				own: None,
				ignored: &[],
			};
			engine.ctx_mut().layers.push(Layer::Mesh(layers::Mesh {
				id: "models/chair.glb".to_owned(),
				bounds: AABB::new(Point::new(0.0, 0.0, 0.0), Point::new(1.0, 1.0, 1.0)),
				resource: Mesh {
					skeleton: None,
					skins: Vec::new(),
					vertex_components: Vec::new(),
					position_step: 1.0,
					streams: Vec::new(),
					materials: Vec::new(),
					primitives: Vec::new(),
				},
				model: Some(Model::new(source, Vec::new(), Vec::new())),
				revision: 0,
			}));
			for _ in 0..40 {
				engine.advance_clock(MediaTime::from_millis(50));
				engine.evaluate(size, &bumpalo::Bump::new());
			}
			let shown = |element: &&crate::ui::layout::RenderElement| {
				let placement = &element.placement;
				let left = placement.position.x();
				// All of it is inside what clips it, not only a part.
				let whole = placement.clip.is_none_or(|clip| {
					left >= clip.position.x() && left + placement.size.x() <= clip.position.x() + clip.size.x()
				});
				placement.size.x() == 4.0 && placement.opacity > 0.0 && left < 300.0 && whole
			};
			engine.render().elements().filter(shown).count()
		};
		assert_eq!(bars(60), 1);
		assert_eq!(bars(3), 0, "Everything fits.");
	}
}
