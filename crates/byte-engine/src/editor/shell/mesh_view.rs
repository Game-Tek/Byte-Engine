//! A stored mesh's window: the mesh, on the editor's stage, fills it; a drawer on the right, titled with the mesh and
//! its folder, holds its size and totals over its settings, and a drawer on the left lists the nodes to make assets of
//! and the mesh's primitives, as the scene drawer lists entities: a row each, over the same search. A click on a primitive
//! picks it, and its row unfolds to its counts. The settings and nodes are a glTF's; see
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
use super::{
	ICON_GAP, ICON_SIZE, ROW_PADDING, SEARCH_HEIGHT, Shell, changes_view, entity_tint, find_icon, search_sheet,
};
use crate::editor::kit;
use crate::editor::kit::theme::{
	self, INSET, ROW_GAP, ROW_HEIGHT, SECTION_GAP, TEXT, TextRole, VALUE_FONT, solid,
};
use crate::editor::views::{icons, layers};
use crate::inspector::fuzzy_find;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Offset, Sizing, flow};
use crate::utils::r#async::select;

/// The height of a line of counts.
const FACT_LINE: f32 = 16.0;
/// The space over and under the lines of counts.
const FACT_PADDING: f32 = 6.0;
/// How far into a primitive's row its name starts, past its icon, where its counts start too.
const NAME_INSET: f32 = ROW_PADDING + ICON_SIZE + ICON_GAP as f32;
/// How many characters of where a detail level comes from fit beside its number.
const LEVEL_ORIGIN_ROOM: usize = 32;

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
					|shell| shell.layers.mesh().map(|mesh| stops(&mesh.resource)),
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

/// Where each detail level of `mesh` after the first comes from, as labels and values: the file of an authored level, such
/// as `rock_LOD2.fbx`, or `Generated`. The files the bake left out follow. Empty for a mesh without level files.
fn level_origins(mesh: &layers::Mesh) -> Vec<(String, String)> {
	let files = mesh.model.as_ref().map_or(&[][..], |model| &model.source.levels);
	if files.is_empty() {
		return Vec::new();
	}
	// Whether each level of the primitives that take over from others, or of the rest, is authored.
	let levels = |takes_over: bool| {
		let primitives = move || mesh.resource.primitives().filter(move |primitive| primitive.takes_over() == takes_over);
		let count = primitives().map(|primitive| primitive.lods.len()).max().unwrap_or(0);
		(0..count).map(move |level| primitives().any(|primitive| primitive.lods.get(level).is_some_and(|level| level.authored)))
	};
	// The bake takes the files in their order, and may fill a gap between two with any number of levels, or none.
	let mut files = files.iter().flatten().map(|file| short_name(file).to_owned());
	// A billboard's levels come after those it takes over from. An impostor takes over too, but no file holds it.
	let origins = levels(false).skip(1).chain(levels(true).filter(|authored| *authored));
	let origins = origins.filter_map(|authored| if authored { files.next() } else { Some("Generated".to_owned()) });
	let mut origins: Vec<_> = (1..).zip(origins).map(|(level, origin)| (format!("LOD {level}"), origin)).collect();
	// The bake's warning says why.
	origins.extend(files.map(|file| ("Not used".to_owned(), file)));
	origins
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
			let read = |shell: &Shell| shell.layers.mesh().map(|mesh| (summary(mesh), level_origins(mesh)));
			redrawn(ctx, read, async move |lines, (facts, levels)| {
				lines
					.update_container(|c| c.padding(FACT_PADDING, ROW_GAP as f32).flow(flow::column))
					.await;
				let inner = width - FACT_PADDING * 2.0;
				fact_lines(lines, facts, inner).await;
				for (index, (level, origin)) in levels.iter().enumerate() {
					level_line(lines, index, level, origin, inner).await;
				}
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
			.container(|c| c.width(width.into()).height(FACT_LINE.into()).flow(flow::centered_row))
			.await;
		for (label, value) in pair {
			let mut fact = line
				.element(*label)
				.container(|c| {
					c.width((width * 0.5).into())
						.height(FACT_LINE.into())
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

/// Declares the line at `index` of those under `parent` that say what each detail `level` comes from, its `origin`, which
/// keeps both its ends when it's too long for the line.
async fn level_line(parent: &mut EvaluationContext<Shell>, index: usize, level: &str, origin: &str, width: f32) {
	let mut line = parent
		.element(("level", index))
		.container(|c| {
			c.width(width.into())
				.height(FACT_LINE.into())
				.flow(flow::centered_row_with_gap(6))
		})
		.await;
	kit::label(&mut line, "label", level, TextRole::Detail).await;
	line.element("value")
		.text(&kit::shortened(origin, LEVEL_ORIGIN_ROOM), |t| {
			t.font_size(11.0).font(VALUE_FONT).style([solid(TEXT)])
		})
		.await;
}

/// Shows what `show` declares of what `read` takes from the open mesh, and what the search holds, and declares it again each
/// time that changed, such as the counts once the mesh baked with other settings.
pub(super) async fn redrawn<T: PartialEq + 'static>(
	ctx: &mut EvaluationContext<Shell>,
	read: impl Fn(&Shell) -> Option<T> + Clone + 'static,
	show: impl AsyncFn(&mut EvaluationContext<Shell>, &T),
) {
	let mut changed = ctx.proactive(|shell: &Shell| (revision(shell), shell.search.clone()));
	let mut shown: Option<(T, EvaluationContext<Shell>)> = None;
	loop {
		changed.next().await;
		let read = read.clone();
		let now = ctx.with(move |shell: &mut Shell| read(shell)).await;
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

/// The `PrimitiveRow` struct is what a primitive's row shows: its material, its number and triangles, and, once it's picked,
/// its counts, two to a line.
#[derive(Clone, PartialEq)]
struct PrimitiveRow {
	/// The primitive's place among the mesh's.
	index: usize,
	/// The material's resource id, whose short name the row shows and an Alt-click on it copies, for code that names
	/// the material.
	material: String,
	/// What the row says at its end.
	detail: String,
	facts: [(&'static str, String); 6],
}

impl PrimitiveRow {
	/// The row of the primitive at `index` of `mesh`, its counts at full detail.
	fn new(mesh: &Mesh, index: usize) -> Self {
		let primitive = &mesh.primitives[index];
		let indices = index_count(primitive);
		let triangles = grouped(indices / 3);
		let full = primitive.lods.first();
		Self {
			index,
			material: mesh.material(primitive).id().as_str().to_owned(),
			detail: format!("#{index} · {triangles} triangles"),
			facts: [
				("Vertices", grouped(primitive.vertex_count as usize)),
				("Indices", grouped(indices)),
				("Triangles", triangles),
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
	// A primitive has no name of its own, so its number finds it among others of its material.
	let hint = if has_nodes { "Search by name" } else { "Search by material or #number" };
	let search = search_sheet(&mut drawer.slide.frame, hint, theme::panel_sheet()).await;
	if has_nodes {
		// The component declares its tabs later, so a container keeps their place over what follows.
		drawer
			.content
			.element("lists")
			.container(|c| c.width((width + INSET).into()).height(Sizing::fill()).flow(flow::column))
			.await
			.element("tabbed")
			.component(async move |ctx| tabbed(ctx, width, search.shadow).await)
			.await;
	} else {
		let mut list = list(&mut drawer.content, "list", width, 0).await;
		primitive_rows(&mut list, width).await;
		kit::shade_end(&mut list, search.shadow.id()).await;
	}
	// The lists end where the search's sheet begins.
	drawer
		.content
		.element("search room")
		.container(|c| {
			c.width(width.into())
				.height((SEARCH_HEIGHT - INSET - SECTION_GAP as f32).into())
		})
		.await;
	drawer
}

/// Shows the tab picked of the model's nodes and its primitives. `shadow` is what the search's sheet throws on a list that
/// goes on under it.
async fn tabbed(ctx: &mut EvaluationContext<Shell>, width: f32, mut shadow: EvaluationContext<Shell>) {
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
			// Its foot keeps the button clear of the search's sheet.
			body.element("foot")
				.container(|c| c.width(width.into()).height((ROW_HEIGHT + INSET).into()).flow(flow::column))
				.await
				.element("create")
				.component(async move |ctx| create_button(ctx, width).await)
				.await;
			// This list ends over the button, away from the sheet.
			shadow.update_container(|c| c.opacity(0.0)).await;
		} else {
			primitive_rows(&mut list, width).await;
			kit::shade_end(&mut list, shadow.id()).await;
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

/// Fills `list`, `width` wide, with a `row` for each entry that `find` gives for the open mesh and the search, or says that
/// nothing matches.
pub(super) async fn found_rows<T: Clone + PartialEq + 'static>(
	list: &mut EvaluationContext<Shell>,
	width: f32,
	find: impl Fn(&layers::Mesh, &str) -> Vec<T> + Clone + 'static,
	row: impl AsyncFn(&mut EvaluationContext<Shell>, T) + Clone + 'static,
) {
	let read = move |shell: &Shell| shell.layers.mesh().map(|mesh| find(mesh, &shell.search));
	list.element("rows")
		.component(async move |ctx| {
			redrawn(ctx, read, async move |holder, found| {
				holder.update_container(|c| c.flow(flow::column_with_gap(ROW_GAP))).await;
				if found.is_empty() {
					let mut line = holder
						.element("empty")
						.container(|c| c.width(width.into()).height(ROW_HEIGHT.into()).flow(flow::centered_row))
						.await;
					kit::label(&mut line, "text", "No matches", TextRole::Label).await;
				}
				for (index, entry) in found.iter().cloned().enumerate() {
					let row = row.clone();
					holder
						.element(("row", index))
						.component(async move |ctx| row(ctx, entry).await)
						.await;
				}
			})
			.await
		})
		.await;
	// A search lists its best match first, so it brings the list's top back in view.
	list.element("top")
		.component(async |ctx| {
			let mut searched = ctx.proactive(|shell: &Shell| shell.search.clone());
			loop {
				searched.next().await;
				ctx.scroll_to(Offset::default()).await;
			}
		})
		.await;
}

/// Declares a row for each of the mesh's primitives that the search finds under `list`, in order, or best match first.
async fn primitive_rows(list: &mut EvaluationContext<Shell>, width: f32) {
	let find = |mesh: &layers::Mesh, search: &str| {
		let mesh = &mesh.resource;
		let name = |(index, primitive)| format!("{} #{index}", short_name(mesh.material(primitive).id().as_str()));
		let names: Vec<_> = mesh.primitives.iter().enumerate().map(name).collect();
		let names: Vec<_> = names.iter().map(String::as_str).collect();
		// An empty search finds them all, in order.
		let found = fuzzy_find(&names, search).into_iter();
		found.map(|index| PrimitiveRow::new(mesh, index)).collect()
	};
	found_rows(list, width, find, async move |ctx, row| primitive_row(ctx, row, width).await).await;
}

/// One primitive's row, which looks as an entity's in the scene list: an icon, its material's name, and, in muted text at
/// its end, its number and triangles. A click picks it, which unfolds its counts under its name, or folds them again. A
/// click with Alt held copies its material's whole id to the clipboard instead.
async fn primitive_row(ctx: &mut EvaluationContext<Shell>, row: PrimitiveRow, width: f32) {
	let PrimitiveRow { index, material, detail, facts } = row;
	let icon = find_icon(ctx, icons::MESH_ENTITY).await;
	let mut button = kit::Button::declare(ctx, "row", kit::Look::Row, kit::Face::Empty, |c| {
		c.width(width.into()).height(Sizing::fit()).flow(flow::column)
	})
	.await;
	let mut head = button
		.element
		.element("head")
		.container(|c| {
			c.width(width.into())
				.height(ROW_HEIGHT.into())
				.padding(ROW_PADDING, 0.0)
				.flow(flow::centered_row_with_gap(ICON_GAP))
		})
		.await;
	let mut mark = head
		.element("mark")
		.container(|c| c.width(ICON_SIZE.into()).height(ICON_SIZE.into()).flow(flow::row))
		.await;
	kit::badge(&mut mark, &icon, ICON_SIZE, entity_tint(icons::MESH_ENTITY)).await;
	// A long name is cut off before what's at the row's end.
	let mut name = head
		.element("name")
		.container(|c| {
			c.width(Sizing::fill())
				.height(Sizing::full())
				.clip(true)
				.flow(flow::centered_row)
		})
		.await;
	kit::label(&mut name, "text", short_name(&material), TextRole::Body).await;
	kit::label(&mut head, "detail", detail, TextRole::Detail).await;

	let mut counts: Option<EvaluationContext<Shell>> = None;
	let mut picked = ctx.proactive(move |shell: &Shell| shell.layers.mesh().is_some_and(|mesh| mesh.primitive == Some(index)));
	loop {
		select! {
			_ = button.clicked() => {
				let material = material.clone();
				ctx.with(move |shell: &mut Shell| {
					if shell.held.contains(crate::editor::interaction::bindings::Key::Alt) {
						shell.queue(super::ShellAction::CopyText(material));
					} else if let Some(mesh) = shell.layers.mesh_mut() {
						mesh.primitive = (mesh.primitive != Some(index)).then_some(index);
					}
				})
				.await;
			},
			_ = picked.next() => {
				let picked = picked.latest() == Some(&true);
				button.set_chosen(picked).await;
				if let Some(mut counts) = counts.take() {
					counts.remove().await;
				}
				if picked {
					let height = FACT_LINE * facts.len().div_ceil(2) as f32 + FACT_PADDING;
					let mut lines = button
						.element
						.element("counts")
						.container(|c| {
							c.width(width.into())
								.height(height.into())
								.padding(NAME_INSET, 0.0)
								.flow(flow::column)
						})
						.await;
					fact_lines(&mut lines, &facts, width - NAME_INSET * 2.0).await;
					counts = Some(lines);
				}
			},
		}
	}
}

#[cfg(test)]
mod tests {
	use resource_management::asset::ModelNode;
	use resource_management::asset::handler::implementations::models::gltf::ModelSource;
	use resource_management::Link;
	use resource_management::resources::geometry::mesh::PrimitiveLod;

	use super::*;
	use crate::editor::views::layers::Layer;
	use crate::editor::views::model::Model;
	use crate::math::{AABB, Point};
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size};

	fn size() -> Size {
		Size::new(1200, 700)
	}

	/// Opens the window of a mesh whose primitives draw with `materials`, one each, and, for a model, with `parts`.
	fn open(parts: Option<usize>, materials: &[&str]) -> Engine<Shell> {
		let mut engine = Engine::with_context(Shell::new(size(), icons::defaults()));
		engine.mount(async |ctx| super::super::window(ctx).await);
		let node = |index| ModelNode {
			name: format!("part {index}"),
			depth: 0,
			triangles: 10,
			problem: None,
		};
		let model = parts.map(|count| {
			let source = ModelSource {
				part: None,
				levels: Vec::new(),
				nodes: (0..count).map(node).collect(),
				materials: Vec::new(),
				clips: Vec::new(),
				skeletal: false,
				hulls: Vec::new(),
				settings: serde_json::json!({}),
				own: None,
				ignored: &[],
			};
			Model::new(source, Vec::new(), Vec::new())
		});
		let bounds = AABB::new(Point::new(0.0, 0.0, 0.0), Point::new(1.0, 1.0, 1.0));
		let primitive = |index: usize| Primitive {
			material: index as u32,
			transform_node: None,
			skin: None,
			streams: Vec::new(),
			bounding_box: bounds,
			bounding_sphere: [0.0; 4],
			vertex_count: 1234,
			lods: Vec::new(),
			replaced_at: None,
			caster_radius: None,
		};
		engine.ctx_mut().layers.push(Layer::Mesh(layers::Mesh {
			id: "models/chair.glb".to_owned(),
			bounds,
			resource: Mesh {
				skeleton: None,
				skins: Vec::new(),
				vertex_components: Vec::new(),
				position_step: 1.0,
				streams: Vec::new(),
				materials: materials.iter().map(|id| Link::new(*id)).collect(),
				primitives: (0..materials.len()).map(primitive).collect(),
			},
			model,
			primitive: None,
			revision: 0,
		}));
		settle(&mut engine);
		engine
	}

	fn settle(engine: &mut Engine<Shell>) {
		for _ in 0..40 {
			engine.advance_clock(MediaTime::from_millis(50));
			engine.evaluate(size(), &bumpalo::Bump::new());
		}
	}

	/// The place of the text `content` in the left drawer, if it shows, as its left edge and top.
	fn text(engine: &mut Engine<Shell>, content: &str) -> Option<[f32; 2]> {
		let render = engine.render();
		let at = render
			.texts()
			.filter(|text| text.content == content)
			.map(|text| text.placement.position)
			.find(|at| at.x() < 300.0);
		at.map(|at| [at.x(), at.y()])
	}

	/// Clicks the text `content` in the left drawer.
	fn click(engine: &mut Engine<Shell>, content: &str) {
		let [x, y] = text(engine, content).expect("the text shows");
		let at = crate::ui::UiPoint::new((x + 2.0) / 600.0 - 1.0, 1.0 - (y + 4.0) / 350.0);
		engine.pointer_moved(at);
		engine.pointer_pressed(at);
		settle(engine);
		engine.pointer_released(at);
		settle(engine);
	}

	#[test]
	fn the_search_keeps_the_primitives_whose_material_or_number_it_finds() {
		let mut engine = open(None, &["props/steel.bema", "props/wood.bema", "props/steel.bema"]);
		assert!(text(&mut engine, "wood.bema").is_some());

		engine.ctx_mut().search = "steel".to_owned();
		settle(&mut engine);
		assert!(text(&mut engine, "wood.bema").is_none());
		assert!(text(&mut engine, "#0 · 0 triangles").is_some() && text(&mut engine, "#2 · 0 triangles").is_some());

		engine.ctx_mut().search = "#1".to_owned();
		settle(&mut engine);
		assert!(text(&mut engine, "wood.bema").is_some() && text(&mut engine, "steel.bema").is_none());

		engine.ctx_mut().search = "glass".to_owned();
		settle(&mut engine);
		assert!(text(&mut engine, "No matches").is_some());
	}

	#[test]
	fn a_mesh_says_where_each_of_its_detail_levels_comes_from() {
		let mut engine = open(Some(1), &["props/leaf.bema", "props/billboard.bema"]);
		let level = |error: f32, authored| PrimitiveLod {
			meshlet_count: 1,
			vertex_count: 4,
			error,
			authored,
		};
		let mesh = engine.ctx_mut().layers.mesh_mut().unwrap();
		mesh.resource.primitives[0].lods = vec![level(0.0, true), level(0.1, true), level(0.2, false)];
		mesh.resource.primitives[1].lods = vec![level(0.5, true)];
		let files = ["leaf_LOD1.fbx", "leaf_LOD3.fbx", "leaf_LOD4.fbx"].map(|file| Some(format!("plants/{file}")));
		let [first, third, fourth] = files;
		mesh.model.as_mut().unwrap().source.levels = vec![first, None, third, fourth];
		mesh.revision += 1;
		settle(&mut engine);

		let mut rows: Vec<(i32, i32, String)> = (engine.render().texts())
			.filter(|text| text.placement.position.x() > 900.0)
			.map(|text| (text.placement.position.y() as i32 / 8, text.placement.position.x() as i32, text.content.to_string()))
			.collect();
		rows.sort();
		let shown: Vec<&str> = rows.iter().map(|(.., text)| text.as_str()).collect();
		let start = shown.iter().position(|text| *text == "LOD 1").expect("the levels are listed");
		assert_eq!(
			shown[start..start + 8],
			[
				"LOD 1",
				"leaf_LOD1.fbx",
				"LOD 2",
				"Generated",
				"LOD 3",
				"leaf_LOD3.fbx",
				"Not used",
				"leaf_LOD4.fbx"
			]
		);
	}

	#[test]
	fn the_search_keeps_the_parts_whose_name_it_finds() {
		let mut engine = open(Some(5), &[]);
		engine.ctx_mut().search = "part 3".to_owned();
		settle(&mut engine);
		assert!(text(&mut engine, "part 3").is_some() && text(&mut engine, "part 2").is_none());
	}

	#[test]
	fn the_button_that_creates_assets_stands_between_the_parts_and_the_search() {
		let mut engine = open(Some(60), &[]);
		let [_, button] = text(&mut engine, "Select parts to create assets").expect("the button shows");
		let [_, search] = text(&mut engine, "Search by name").expect("the search shows");
		// The sheet reaches an inset over the field, and the button stands another over the sheet.
		let apart = ROW_HEIGHT + INSET * 2.0;
		assert!(button > 350.0 && search - button > apart - 2.0, "{button} {search}");
	}

	#[test]
	fn a_click_on_a_primitive_unfolds_its_counts_and_folds_the_last_ones() {
		let mut engine = open(None, &["props/steel.bema", "props/wood.bema"]);
		assert!(text(&mut engine, "1,234").is_none());

		click(&mut engine, "steel.bema");
		let of_steel = text(&mut engine, "1,234").expect("the counts of the first show");
		click(&mut engine, "wood.bema");
		let of_wood = text(&mut engine, "1,234").expect("the counts of the second show");
		assert!(of_wood[1] > of_steel[1]);
		// Under its name, and the first's are gone, so the second moved up.
		assert!(of_wood[1] > text(&mut engine, "wood.bema").unwrap()[1]);

		click(&mut engine, "wood.bema");
		assert!(text(&mut engine, "1,234").is_none());
	}

	#[test]
	fn a_list_of_more_parts_than_fit_shows_its_scroll_bar_in_the_drawer() {
		// Opens a model of `count` parts, and returns the scroll bars that show in its left drawer.
		let bars = |count: usize| {
			let mut engine = open(Some(count), &[]);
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
