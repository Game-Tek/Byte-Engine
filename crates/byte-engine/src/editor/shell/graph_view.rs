//! Material graph canvas: pan/zoom viewport, editable node fields, magnetic wire dragging, and top-left status/save bar.
//! Redeclares the world on structural/wire edits or resize; zoom scales the world layer in place.

use resource_management::formats::bemx::Type;
use serde_json::Value as Json;

use super::resource_panels::{BASE_COLOR, base};
use super::{Shell, find_icon, typing};
use crate::editor::kit;
use crate::editor::kit::theme::{self, ACCENT, AXIS_COLORS, CONTROL_CORNER, INSET, MARGIN, MUTED, SQUIRCLE, TEXT, TextRole, hex, solid, vertical};
use crate::editor::views::graph::{
	Graph, HEADER_HEIGHT, NODE_WIDTH, PLUG_REACH, PendingWire, ROW_HEIGHT, Row, Source, Wire, distance,
};
use crate::editor::views::icons;
use crate::ui::AnimationHandle;
use crate::ui::animation::{Animation, Smoothing};
use crate::ui::components::container::Sector;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::Events;
use crate::ui::{Anchor, ConcreteLayer, Material, Position, Sizing, Transform, UiPoint, flow};
use crate::ui::ElementKey;
use crate::utils::RGBA;
use crate::utils::r#async::select;

/// The height of the bar that names the graph, over the canvas's top-left corner.
const BAR_HEIGHT: f32 = 36.0;
/// The smallest and largest zoom.
const ZOOM_RANGE: (f32, f32) = (0.3, 2.0);
/// How much one scroll step zooms in or out.
const ZOOM_STEP: f32 = 1.15;
/// The UI material that draws the grid behind the graph; see `assets/editor/graph-grid.bemx`.
const GRID_MATERIAL: &str = "byte_engine/editor/graph-grid.bema";
/// The width of the bar's Save button.
const SAVE_WIDTH: f32 = 48.0;
/// Plug diameter in graph units (half socket inside node edge, half knob outside).
const SOCKET: f32 = 14.0;
/// Outer ring width around a connected plug; inner halves inset by this to prevent anti-aliased color fringes.
const RING: f32 = 1.0;
/// How far behind a knob's flat face its cable ends, inside the knob, so the cable never shows past the face.
const KNOB_DEPTH: f32 = (SOCKET * 0.5 - RING) * 0.5;
/// Smoothing half-life (seconds) for dragged knob position and heading.
const PLUG_HALF_LIFE: f32 = 0.03;
/// Distance range `(start, full)` where a dragged knob rotates to face the nearest input socket.
const FACE_REACH: (f32, f32) = (ROW_HEIGHT * 3.0, PLUG_REACH);
/// Distance range `(start, full)` where a dragged knob magnetically snaps toward a socket (tight so passing drags aren't tugged).
const PULL_REACH: (f32, f32) = (PLUG_REACH + ROW_HEIGHT * 0.5, PLUG_REACH);
/// A value field's size: about half of its node's width, and as tall as its row leaves with a gap between two fields.
const FIELD_WIDTH: f32 = NODE_WIDTH * 0.52;
const VALUE_HEIGHT: f32 = ROW_HEIGHT - 3.0;
/// Numeric scrub delta per graph unit so scrubbing feels identical across zoom levels.
const SCRUB_STEP: f64 = 0.01;
/// The color of a value the file leaves out, which its kind gives.
const DEFAULT_VALUE: RGBA = hex(0x999999, 0.6);

/// Shows the open graph's canvas while a graph is open, declaring it again for each graph that opens.
pub(super) async fn graph_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		// Waiting on the layer reads it only when the shell changed, so a closed view asks for no frames.
		let mut open = ctx.proactive(|shell: &Shell| shell.layers.graph().is_some());
		while !*open.next().await {}
		let mut root = graph_canvas(ctx).await;
		root.remove().await;
	}
}

/// The `View` struct is where the canvas looks: how far the graph is panned, in pixels, and how much it's zoomed.
#[derive(Clone, Copy, Debug)]
struct View {
	pan: [f32; 2],
	zoom: f32,
}

impl View {
	/// Fits graph `bounds` centered inside `size` without zooming in past 1.0.
	fn fitting(bounds: [f32; 4], size: [f32; 2]) -> Self {
		let [left, top, right, bottom] = bounds;
		let (width, height) = ((right - left).max(1.0), (bottom - top).max(1.0));
		let zoom = ((size[0] / width).min(size[1] / height) * 0.9).clamp(ZOOM_RANGE.0, 1.0);
		View {
			pan: [
				(size[0] - width * zoom) * 0.5 - left * zoom,
				(size[1] - height * zoom) * 0.5 - top * zoom,
			],
			zoom,
		}
	}

	/// World-layer transform (pan + top-left zoom) so zooming requires no node redeclaration.
	fn transform(self) -> Transform {
		Transform::identity()
			.origin(UiPoint::zero())
			.translate(self.pan[0], self.pan[1])
			.scale(self.zoom)
	}

	/// The canvas's layers in this view: the base's color, and the grid over it, panned and zoomed with the graph.
	fn canvas_style(self) -> [ConcreteLayer; 2] {
		let grid = Material::new(GRID_MATERIAL).set("pan", self.pan).set("zoom", self.zoom);
		[solid(BASE_COLOR), ConcreteLayer::default().color(grid.into())]
	}

	/// Where the canvas pans to: `pan` pixels, keeping the zoom.
	fn panned_to(self, pan: [f32; 2]) -> Self {
		View { pan, ..self }
	}

	/// Zooms by `factor` while keeping the graph point under pixel `anchor` stationary.
	fn zoomed(self, factor: f32, anchor: [f32; 2]) -> Self {
		let zoom = (self.zoom * factor).clamp(ZOOM_RANGE.0, ZOOM_RANGE.1);
		let scale = zoom / self.zoom;
		View {
			pan: [
				anchor[0] - (anchor[0] - self.pan[0]) * scale,
				anchor[1] - (anchor[1] - self.pan[1]) * scale,
			],
			zoom,
		}
	}
}

/// Runs the open graph canvas and status bar until closed or resized, returning the root layer for removal.
async fn graph_canvas(ctx: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let viewport = ctx.with(|shell: &mut Shell| shell.viewport).await;
	// The canvas is the window's whole content; the bar floats over its top-left corner.
	let canvas_size = [viewport.x(), viewport.y()];
	let mut root = ctx
		.element("graph")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width(canvas_size[0].into())
				.height(canvas_size[1].into())
		})
		.await;
	let mut canvas = base(&mut root).await;
	// A press on the canvas pans the graph, so it must turn into a drag.
	canvas.update_container(|c| c.draggable(true)).await;
	let (title, id) = ctx
		.with(|shell: &mut Shell| {
			let graph = shell
				.layers
				.graph()
				.expect("The graph canvas shows only while a graph is open.");
			(graph.file_name().to_string(), graph.id.clone())
		})
		.await;
	// Declared after the canvas, beside it, so it draws over the nodes the canvas holds and takes its own presses.
	let mut bar = kit::glass(&mut root, "bar", |c| {
		c.position(Position::anchored(Anchor::Start(MARGIN), Anchor::Start(MARGIN)))
			.width(Sizing::fit())
			.height(BAR_HEIGHT.into())
			.padding(14.0, 0.0)
			.flow(flow::centered_row_with_gap(8))
	})
	.await;
	bar.element("name")
		.text(&title, |t| t.font_size(13.0).style([solid(TEXT)]))
		.await;
	bar.element("id").text(&id, |t| t.font_size(11.0).style([solid(MUTED)])).await;
	let mut status = bar
		.element("status")
		.text("", |t| t.font_size(11.0).style([solid(MUTED)]))
		.await;
	let mut save = bar
		.element("save")
		.container(|c| {
			c.width(SAVE_WIDTH.into())
				.height(24.into())
				.corner_radius(CONTROL_CORNER)
				.corner_exponent(SQUIRCLE)
				.flow(flow::center)
				.hit_testable(true)
				.style(theme::row(false, false))
		})
		.await;
	let mut save_label = save
		.element("label")
		.text("Save", |t| t.font_size(12.0).style([solid(MUTED)]))
		.await;

	let bounds = ctx
		.with(|shell: &mut Shell| shell.layers.graph().map(Graph::bounds))
		.await
		.unwrap_or_default();
	let mut view = View::fitting(bounds, canvas_size);
	canvas.update_container(|c| c.style(view.canvas_style())).await;
	let mut world = draw_world(ctx, &mut canvas, view, None).await;

	let mut pan_start = view.pan;
	let mut save_hovered = false;
	// The graph's revisions the bar and canvas last showed: its rows', and its values' and status's.
	let mut shown_shape = ctx
		.with(|shell: &mut Shell| shell.layers.graph().map_or(0, |graph| graph.shape_revision))
		.await;
	let mut shown_status = None;
	// The wires the world last drew, to tell which one a drop added.
	let mut known_wires = wires_of(ctx).await;
	// Smoothed `[x, y, facing]` pose of the dragged cable's knob.
	let pose = ctx
		.animation(
			Animation::new([0.0; 3], Smoothing::default().half_life(PLUG_HALF_LIFE)),
			|_, _| {},
		)
		.await;
	let mut cable = Cable::default();
	// Reactive snapshot of open state, structural/status revisions, viewport size, and active wire drag.
	let mut state = ctx.proactive(|shell: &Shell| {
		let graph = shell.layers.graph();
		let pending = graph.and_then(|graph| {
			let wire = graph.pending?;
			Some(Dragged {
				from: wire.from,
				start: graph.nodes.get(wire.from)?.output(),
				end: wire.end,
				detached: wire.detach.map(|(to, row)| Wire {
					from: wire.from,
					to,
					row,
				}),
			})
		});
		(
			graph.is_some(),
			graph.map_or(0, |graph| graph.shape_revision),
			graph.map_or(0, |graph| graph.revision),
			shell.viewport,
			pending,
		)
	});
	loop {
		select! {
			_ = canvas.on(Events::Grabbed) => pan_start = view.pan,
			event = canvas.on(Events::Dragged) => {
				if let Some(delta) = event.delta {
					view = view.panned_to([pan_start[0] + delta.x, pan_start[1] + delta.y]);
					world.update_container(|c| c.transform(view.transform())).await;
					canvas.update_container(|c| c.style(view.canvas_style())).await;
				}
			},
			event = canvas.on(Events::Scrolled) => {
				if let Some(delta) = event.delta.filter(|delta| delta.y != 0.0) {
					let pointer = ctx.pointer().await.position;
					let anchor = canvas
						.geometry()
						.await
						.map(|geometry| geometry.logical)
						.map_or([0.0, 0.0], |geometry| [pointer.x - geometry.x(), pointer.y - geometry.y()]);
					let factor = if delta.y > 0.0 { ZOOM_STEP } else { 1.0 / ZOOM_STEP };
					view = view.zoomed(factor, anchor);
					world.update_container(|c| c.transform(view.transform())).await;
					canvas.update_container(|c| c.style(view.canvas_style())).await;
				}
			},
			_ = save.on(Events::Actuated) => {
				ctx.with(|shell: &mut Shell| shell.queue(super::ShellAction::SaveGraph)).await;
			},
			_ = save.on(Events::PointerEntered) => save_hovered = true,
			_ = save.on(Events::PointerExited) => save_hovered = false,
			_ = pose.moved() => cable.mark_moved(),
			_ = state.next() => {},
		}
		save.update_container(|c| c.style(theme::row(false, save_hovered))).await;
		// Another branch can win before the first read resolves; the next pass shows the state then.
		let Some(&(open, shape, status_revision, now, pending)) = state.latest() else {
			continue;
		};
		// The graph closing removes the canvas, and the window resizing declares it again, fitted to the window.
		if !open || now != viewport {
			return root;
		}
		let hidden = cable.hidden();
		let added = if shape != shown_shape {
			let wires = wires_of(ctx).await;
			let added = wires.iter().find(|wire| !known_wires.contains(wire)).copied();
			known_wires = wires;
			added
		} else {
			None
		};
		cable.follow(&pose, pending, added, ctx).await;
		if shape != shown_shape || cable.hidden() != hidden {
			shown_shape = shape;
			world.remove().await;
			world = draw_world(ctx, &mut canvas, view, cable.hidden()).await;
			cable.lose_drawing();
		}
		// A settling cable that arrived hands over to the wire the world draws.
		if cable.redraw(&pose, &mut world, ctx).await {
			cable = Cable::default();
			world.remove().await;
			world = draw_world(ctx, &mut canvas, view, None).await;
		}
		// The status shows why the last edit or save failed, or that the graph has unsaved changes.
		if shown_status != Some(status_revision) {
			shown_status = Some(status_revision);
			let (text, color, unsaved) = ctx
				.with(|shell: &mut Shell| {
					let graph = shell.layers.graph()?;
					Some(match &graph.notice {
						Some(notice) => (first_sentence(notice).to_string(), AXIS_COLORS[0], graph.unsaved),
						None if graph.unsaved => ("Unsaved changes".to_string(), MUTED, true),
						None => (String::new(), MUTED, false),
					})
				})
				.await
				.unwrap_or_default();
			status.update_text(|t| t.content(&text).style([solid(color)])).await;
			save_label
				.update_text(|t| t.style([solid(if unsaved { TEXT } else { MUTED })]))
				.await;
		}
	}
}

/// Declares the transformable graph world layer (wires, nodes, and plugs) in graph units.
async fn draw_world(
	ctx: &mut EvaluationContext<Shell>,
	canvas: &mut EvaluationContext<Shell>,
	view: View,
	hidden: Option<Wire>,
) -> EvaluationContext<Shell> {
	let (nodes, links, wires, types, [_, _, right, bottom]) = ctx
		.with(|shell: &mut Shell| {
			let graph = shell
				.layers
				.graph()
				.expect("The graph canvas draws only while a graph is open.");
			// Each node, and the color of the wires that leave its output, when any do.
			let nodes = graph
				.nodes
				.iter()
				.enumerate()
				.map(|(index, node)| {
					let feeds = graph.wires.iter().any(|wire| wire.from == index);
					(
						node.clone(),
						feeds.then(|| wire_color(graph.types.get(index).copied().flatten())),
					)
				})
				.collect::<Vec<_>>();
			// The wire the dragged cable stands for isn't drawn here.
			let wires = graph
				.wires
				.iter()
				.filter(|wire| Some(**wire) != hidden)
				.map(|wire| (graph.wire_ends(wire), graph.types.get(wire.from).copied().flatten()))
				.collect::<Vec<_>>();
			(nodes, graph.wires.clone(), wires, graph.types.clone(), graph.bounds())
		})
		.await;

	let mut world = canvas
		.element("world")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width((right + SOCKET).max(1.0).into())
				.height((bottom + SOCKET).max(1.0).into())
				.transform(view.transform())
				.clip(false)
		})
		.await;

	// Batch wires under nodes as one colored curve per BEMX type.
	for (index, kind) in WIRE_TYPES.into_iter().enumerate() {
		let mut typed = wires.iter().filter(|(_, wire_kind)| *wire_kind == kind).peekable();
		if typed.peek().is_none() {
			continue;
		}
		// Curves place in their parent's flow, so a container at the world's origin places each type's curve.
		world
			.element(("wires", index))
			.container(|c| {
				c.absolute_position(0.0, 0.0)
					.width((right + SOCKET).into())
					.height((bottom + SOCKET).into())
					.clip(false)
			})
			.await
			.element("curve")
			.curve(|curve| {
				let mut curve = curve
					.width((right + SOCKET).into())
					.height((bottom + SOCKET).into())
					.style(ConcreteLayer::default().color(wire_color(kind).into()).stroke(2.0));
				for ((start, end), _) in typed {
					let [a, b, c, d] = cable_curve(*start, *end, 0.0).map(|[x, y]| (x, y));
					curve = curve.cubic(a, b, c, d);
				}
				curve
			})
			.await;
	}

	for (index, (graph_node, feeds)) in nodes.iter().enumerate() {
		let ([x, y], height) = (graph_node.position, graph_node.height());
		let mut node = world
			.element(("node", index))
			.container(|c| {
				c.absolute_position(x, y)
					.width(NODE_WIDTH.into())
					.height(height.into())
					.corner_radius(12.0)
					.corner_exponent(SQUIRCLE)
					.clip(false)
					.style(theme::panel())
			})
			.await;
		let mut header = node
			.element("header")
			.container(|c| {
				c.absolute_position(0.0, 0.0)
					.width(NODE_WIDTH.into())
					.height(HEADER_HEIGHT.into())
					.padding(10.0, 0.0)
					.flow(flow::centered_row_with_gap(6))
			})
			.await;
		header
			.element("name")
			.text(&graph_node.name, |t| t.font_size(12.5).style([solid(TEXT)]))
			.await;
		header
			.element("kind")
			.text(&graph_node.kind_name, |t| t.font_size(11.0).style([solid(MUTED)]))
			.await;
		// A line under the header, in the node's tint when it has one: the surface, or an unknown kind.
		let rule = graph_node.tint().unwrap_or(hex(0x000000, 0.4));
		node.element("rule")
			.container(|c| {
				c.absolute_position(0.0, HEADER_HEIGHT - 1.0)
					.width(NODE_WIDTH.into())
					.height(1.into())
					.style([solid(rule)])
			})
			.await;
		if graph_node.kind.is_none_or(|kind| kind.produces) {
			let grip = PendingWire {
				from: index,
				detach: None,
				end: graph_node.output(),
			};
			socket(
				&mut node,
				"output",
				[NODE_WIDTH, HEADER_HEIGHT * 0.5],
				Half::Left,
				*feeds,
				Some(grip),
			)
			.await;
		}
		node.element("remove")
			.container(|c| {
				c.absolute_position(NODE_WIDTH - 26.0, (HEADER_HEIGHT - 20.0) * 0.5)
					.width(20.into())
					.height(20.into())
			})
			.await
			.element("button")
			.component(async move |ctx| remove_button(ctx, index).await)
			.await;

		for (row_index, row) in graph_node.rows.iter().enumerate() {
			let row_top = HEADER_HEIGHT + row_index as f32 * ROW_HEIGHT;
			// Inputs show colored sockets when wired; unwired inputs and settings are editable.
			let link = links.iter().find(|wire| wire.to == index && wire.row == row_index);
			let connected = match row {
				Row::Input { source, .. } => Some(
					(*source == Source::Node)
						.then(|| wire_color(link.and_then(|wire| types.get(wire.from).copied().flatten()))),
				),
				Row::Setting { .. } => None,
			};
			let mut line = node
				.element(("row", row_index))
				.container(|c| {
					c.absolute_position(0.0, row_top)
						.width(NODE_WIDTH.into())
						.height(ROW_HEIGHT.into())
						.padding(14.0, 0.0)
						.flow(flow::centered_row_with_gap(6))
				})
				.await;
			line.element("label")
				.text(row.field(), |t| t.font_size(11.0).style([solid(MUTED)]))
				.await;
			if !matches!(connected, Some(Some(_))) {
				// Values line up in a column halfway across the node.
				let mut column = line
					.element("value")
					.container(|c| {
						c.absolute_position(NODE_WIDTH - FIELD_WIDTH - INSET, (ROW_HEIGHT - VALUE_HEIGHT) * 0.5)
							.width(FIELD_WIDTH.into())
							.height(VALUE_HEIGHT.into())
					})
					.await;
				// Nodes aren't named to a screen reader, so the field names its node beside the row.
				let label = format!("{} {}", graph_node.name, row.field());
				column
					.element("field")
					.component(async move |ctx| value_field(ctx, index, row_index, label).await)
					.await;
			}
			if let Some(connected) = connected {
				// A wired input's socket picks its wire up; the wire leaves its source's output.
				let grip = connected.and(link).map(|wire| PendingWire {
					from: wire.from,
					detach: Some((index, row_index)),
					end: graph_node.input(row_index),
				});
				socket(
					&mut node,
					&format!("input {row_index}"),
					[0.0, row_top + ROW_HEIGHT * 0.5],
					Half::Right,
					connected,
					grip,
				)
				.await;
			}
		}
	}
	// Draw outer plug halves after nodes so node drop shadows don't darken them; inset under socket rings.
	for (index, ((from, to), kind)) in wires.iter().enumerate() {
		let color = wire_color(*kind);
		plug(&mut world, ("plug out", index), *from, std::f32::consts::PI, color).await;
		plug(&mut world, ("plug in", index), *to, 0.0, color).await;
	}
	world
}

/// Editable node row field supporting horizontal number scrubbing ([`SCRUB_STEP`]) and click-to-type.
async fn value_field(ctx: &mut EvaluationContext<Shell>, node: usize, row: usize, label: String) {
	let mut field = kit::Field::declare(ctx, "well", FIELD_WIDTH, true, TextRole::Value, None, move |c| {
		c.label(label).height(VALUE_HEIGHT.into())
	})
	.await;

	// The number when the pointer pressed, which a drag measures from; `None` for a value that isn't one number.
	let mut start: Option<Option<f64>> = None;
	let mut shown = None;
	let mut revision = ctx.proactive(|shell: &Shell| shell.layers.graph().map(|graph| graph.revision));
	loop {
		let event = select! {
			event = field.scrub() => Some(event),
			_ = revision.next() => None,
		};
		match event {
			Some(kit::Scrub::Pressed) => {
				start = Some(ctx.with(move |shell: &mut Shell| {
					let graph = shell.layers.graph()?;
					graph.number(node, graph.nodes.get(node)?.rows.get(row)?.field())
				}).await);
			}
			Some(kit::Scrub::Dragged(across)) => {
				if let Some(Some(start)) = start {
					// Two decimals, as the canvas shows numbers.
					let number = ((start + f64::from(across) * SCRUB_STEP) * 100.0).round() / 100.0;
					ctx.with(move |shell: &mut Shell| edit(shell, node, row, |_, _| Ok(Some(Json::from(number))))).await;
				}
			}
			Some(kit::Scrub::Released) => start = None,
			Some(kit::Scrub::Clicked) => {
				if start.take().is_some() {
					if let Some(typed) = field.type_text(typing).await {
						ctx.with(move |shell: &mut Shell| {
							edit(shell, node, row, |graph, field| graph.parse(node, field, &typed));
						})
						.await;
					}
				}
			}
			Some(kit::Scrub::Linked) | None => {}
		}
		// The value is shown again only when the graph's values changed.
		let revision = revision.latest().copied().flatten();
		if revision.is_some() && shown != revision {
			shown = revision;
			let (text, color, scrubs) = ctx
				.with(move |shell: &mut Shell| {
					let graph = shell.layers.graph()?;
					let row = graph.nodes.get(node)?.rows.get(row)?;
					// Only one number can be dragged.
					let scrubs = graph.number(node, row.field()).is_some();
					let (text, color) = shown_value(row);
					Some((text, color, scrubs))
				})
				.await
				.unwrap_or_default();
			field.set_scrubbing(scrubs).await;
			field.show(&text, color).await;
		}
	}
}

/// Edits the field row `row` of node `node` shows to the value `value` makes of it.
fn edit(shell: &mut Shell, node: usize, row: usize, value: impl FnOnce(&Graph, &str) -> Result<Option<Json>, String>) {
	change(shell, |graph| {
		let Some(field) = graph
			.nodes
			.get(node)
			.and_then(|node| node.rows.get(row))
			.map(|row| row.field().to_string())
		else {
			return Ok(());
		};
		let value = value(graph, &field)?;
		graph.set(node, &field, value);
		Ok(())
	});
}

/// Changes the open graph with `change`, or shows why it refused.
fn change(shell: &mut Shell, change: impl FnOnce(&mut Graph) -> Result<(), String>) {
	let Some(graph) = shell.layers.graph_mut() else {
		return;
	};
	if let Err(error) = change(graph) {
		log::warn!("The editor couldn't change the material graph. {error}");
		graph.fail(error);
	}
}

/// The text a row's value shows, and its color: faded for a value its kind gives, and empty for none.
fn shown_value(row: &Row) -> (String, RGBA) {
	match row {
		Row::Input {
			source: Source::Constant(value),
			..
		}
		| Row::Setting { value: Some(value), .. } => (value.clone(), TEXT),
		Row::Input {
			source: Source::Default(value),
			..
		} => (value.clone(), DEFAULT_VALUE),
		_ => (String::new(), DEFAULT_VALUE),
	}
}

/// The first sentence of `text`, which the title bar has room for; the log has the rest.
fn first_sentence(text: &str) -> &str {
	text.find(". ").map_or(text, |end| &text[..=end])
}

/// Which half of a plug's circle an element draws: the half left or right of the node's edge it straddles.
#[derive(Clone, Copy)]
enum Half {
	Left,
	Right,
}

impl Half {
	/// Draws this clipped plug half inside `square`, inset by `inset` to align with the shared [`ring`].
	async fn draw(self, square: &mut EvaluationContext<Shell>, inset: f32, style: impl IntoIterator<Item = ConcreteLayer>) {
		let radius = SOCKET * 0.5;
		// The clip's left edge in the square, and the circle's left edge in the clip.
		let (left, circle) = match self {
			Half::Left => (0.0, inset),
			Half::Right => (radius, inset - radius),
		};
		square
			.element("half")
			.container(|c| {
				c.absolute_position(left, 0.0)
					.width(radius.into())
					.height(SOCKET.into())
					.clip(true)
			})
			.await
			.element("circle")
			.container(|c| {
				c.absolute_position(circle, inset)
					.width((SOCKET - inset * 2.0).into())
					.height((SOCKET - inset * 2.0).into())
					.corner_radius(radius - inset)
					.style(style)
			})
			.await;
	}
}

/// Declares a [`SOCKET`]-wide square centered on `center`, which a plug's halves draw in.
async fn plug_square(
	parent: &mut EvaluationContext<Shell>,
	key: impl Into<ElementKey>,
	center: [f32; 2],
) -> EvaluationContext<Shell> {
	parent
		.element(key)
		.container(|c| {
			c.absolute_position(center[0] - SOCKET * 0.5, center[1] - SOCKET * 0.5)
				.width(SOCKET.into())
				.height(SOCKET.into())
				.clip(false)
		})
		.await
}

/// Draws a rotatable half-circle wire knob (as a `Sector`) centered on `center` facing `facing`; ring is drawn by the socket.
async fn plug(world: &mut EvaluationContext<Shell>, key: impl Into<ElementKey>, center: [f32; 2], facing: f32, color: RGBA) {
	let mut square = plug_square(world, key, center).await;
	// The knob lies behind its face: the half circle whose middle points away from `facing`.
	let behind = facing + std::f32::consts::FRAC_PI_2;
	square
		.element("knob")
		.container(|c| {
			c.absolute_position(RING, RING)
				.width((SOCKET - RING * 2.0).into())
				.height((SOCKET - RING * 2.0).into())
				.sector(Sector::new(behind, std::f32::consts::PI, 0.0))
				.style([plug_fill(color)])
		})
		.await;
}

/// Declares the ring around a whole plug, over both its halves, in `square`: the one edge they share.
async fn ring(square: &mut EvaluationContext<Shell>) {
	square
		.element("ring")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width(SOCKET.into())
				.height(SOCKET.into())
				.corner_radius(SOCKET * 0.5)
				.style([ConcreteLayer::default().color(hex(0x000000, 0.6).into()).stroke(RING)])
		})
		.await;
}

/// Draws a node socket via [`seat`], wrapping it in a draggable [`wire_handle`] when `grip` is present.
async fn socket(
	node: &mut EvaluationContext<Shell>,
	key: &str,
	center: [f32; 2],
	half: Half,
	connected: Option<RGBA>,
	grip: Option<PendingWire>,
) {
	let mut place = plug_square(node, key, center).await;
	match grip {
		Some(grip) => {
			place
				.element("handle")
				.component(async move |ctx| wire_handle(ctx, grip, half, connected).await)
				.await;
		}
		None => seat(&mut place, half, connected).await,
	}
}

/// Draggable socket using the full [`SOCKET`] square as hit target; calls [`Graph::drop_wire`] on release.
async fn wire_handle(ctx: &mut EvaluationContext<Shell>, grip: PendingWire, half: Half, connected: Option<RGBA>) {
	let mut handle = ctx
		.element("grip")
		.container(|c| {
			// A transparent fill keeps the square a surface the pointer can reach while it paints nothing.
			c.width(SOCKET.into())
				.height(SOCKET.into())
				.clip(false)
				.hit_testable(true)
				.draggable(true)
				.style([solid(hex(0x000000, 0.0))])
		})
		.await;
	seat(&mut handle, half, connected).await;
	loop {
		select! {
			_ = handle.on(Events::Grabbed) => {
				ctx.with(move |shell: &mut Shell| {
					if let Some(graph) = shell.layers.graph_mut() {
						graph.grab(grip);
					}
				})
				.await;
			},
			event = handle.on(Events::Dragged) => {
				if let Some(delta) = event.delta {
					// The drag's delta is in the graph layer's units, which the view's zoom already scales.
					let end = [grip.end[0] + delta.x, grip.end[1] + delta.y];
					ctx.with(move |shell: &mut Shell| {
						if let Some(wire) = shell.layers.graph_mut().and_then(|graph| graph.pending.as_mut()) {
							wire.end = end;
						}
					})
					.await;
				}
			},
			_ = handle.on(Events::DragEnded) => {
				ctx.with(|shell: &mut Shell| {
					if let Some(graph) = shell.layers.graph_mut()
						&& let Some(wire) = graph.pending.take()
					{
						graph.drop_wire(wire);
					}
				})
				.await;
			},
		}
	}
}

/// Draws a socket's inner plug half: colored + shared ring when connected, or dark recessed cutout when empty.
async fn seat(square: &mut EvaluationContext<Shell>, half: Half, connected: Option<RGBA>) {
	if let Some(color) = connected {
		// Inset under the ring, as the knob is, so their fills meet edge to edge and end under the ring's solid part.
		half.draw(square, RING, [plug_fill(color)]).await;
		ring(square).await;
	} else {
		half.draw(square, 0.0, theme::well()).await;
	}
}

/// Top-lit vertical gradient fill shared by both plug halves so shading matches across the seam.
fn plug_fill(color: RGBA) -> ConcreteLayer {
	// A fifth of the way to white, as the accent's own highlight is.
	let lit = |channel: f32| channel + (1.0 - channel) * 0.2;
	let top = RGBA::new(lit(color.r), lit(color.g), lit(color.b), color.a);
	ConcreteLayer::default().color(vertical(top, color))
}

/// The types a wire can carry, in the order their curves are declared; `None` is a wire whose type BEMX can't tell yet.
const WIRE_TYPES: [Option<Type>; 5] = [
	None,
	Some(Type::Float),
	Some(Type::Vector2),
	Some(Type::Vector3),
	Some(Type::Vector4),
];

/// Wire/plug color by BEMX type (float green, vec2 yellow, vec3 orange, vec4 purple, unresolved blue).
fn wire_color(kind: Option<Type>) -> RGBA {
	match kind {
		Some(Type::Float) => ACCENT,
		Some(Type::Vector2) => hex(0xF2C94C, 1.0),
		Some(Type::Vector3) => hex(0xF2994A, 1.0),
		Some(Type::Vector4) => hex(0xA66CFF, 1.0),
		None => hex(0x4C9AFF, 1.0),
	}
}

/// Computes cubic Bézier points between the backs of two knobs (inset by [`KNOB_DEPTH`]) aligned to each knob's axis.
fn cable_curve(start: [f32; 2], end: [f32; 2], facing: f32) -> [[f32; 2]; 4] {
	let heading = [facing.cos(), facing.sin()];
	let from = [start[0] + KNOB_DEPTH, start[1]];
	let to = [end[0] - heading[0] * KNOB_DEPTH, end[1] - heading[1] * KNOB_DEPTH];
	// Cables between stacked nodes need some bend to leave their knobs, but ends close together get less, or the cable
	// would bunch up in loops longer than the way between them.
	let least = (distance(from, to) * 0.5).min(40.0);
	let bend = ((to[0] - from[0]).abs() * 0.5).max(least);
	[
		from,
		[from[0] + bend, from[1]],
		[to[0] - heading[0] * bend, to[1] - heading[1] * bend],
		to,
	]
}

/// Draws the active dragged cable and both knobs above nodes in a tightly bounded container.
async fn pending_wire(
	world: &mut EvaluationContext<Shell>,
	start: [f32; 2],
	pose: [f32; 3],
	color: RGBA,
) -> EvaluationContext<Shell> {
	let [x, y, facing] = pose;
	let points = cable_curve(start, [x, y], facing);
	// The box spans the curve's control points, which hold the curve, and leaves room for the knobs at both ends.
	let margin = SOCKET * 0.5 + 2.0;
	let extent = |pick: fn(f32, f32) -> f32, axis: usize| {
		points
			.iter()
			.map(|point| point[axis])
			.chain([start[axis], [x, y][axis]])
			.fold(points[0][axis], pick)
	};
	let (left, top) = (extent(f32::min, 0) - margin, extent(f32::min, 1) - margin);
	let (right, bottom) = (extent(f32::max, 0) + margin, extent(f32::max, 1) + margin);
	let local = |[x, y]: [f32; 2]| (x - left, y - top);
	// Curves place in their parent's flow, so a container places this one.
	let mut place = world
		.element("pending")
		.container(|c| {
			c.absolute_position(left, top)
				.width((right - left).into())
				.height((bottom - top).into())
		})
		.await;
	place
		.element("wire")
		.curve(|curve| {
			curve
				.width((right - left).into())
				.height((bottom - top).into())
				.style(ConcreteLayer::default().color(color.into()).stroke(2.0))
				.cubic(local(points[0]), local(points[1]), local(points[2]), local(points[3]))
		})
		.await;
	// The knob that leaves the source's output, and the one the cable carries.
	plug(&mut place, "plug out", local(start).into(), std::f32::consts::PI, color).await;
	plug(&mut place, "plug in", local([x, y]).into(), facing, color).await;
	place
}

/// Snapshot of an in-progress wire drag (source, output, loose end, and optional detached wire).
#[derive(Clone, Copy, PartialEq)]
struct Dragged {
	from: usize,
	start: [f32; 2],
	end: [f32; 2],
	detached: Option<Wire>,
}

/// Visual overlay for an active or settling wire drag, hiding the underlying world wire until settled.
#[derive(Default)]
struct Cable {
	/// The source's output, while a cable shows.
	start: Option<[f32; 2]>,
	/// The source node, to tell the wire a drop added.
	from: usize,
	/// The wire picked up from an input, which the world hides while the cable stands for it.
	detached: Option<Wire>,
	/// The wire a drop connected, which the cable settles into before the world draws it.
	settling: Option<Wire>,
	element: Option<EvaluationContext<Shell>>,
	/// Whether the pose moved since the cable was last drawn.
	moved: bool,
}

impl Cable {
	/// Marks the cable to be drawn again, as its pose moved.
	fn mark_moved(&mut self) {
		self.moved = true;
	}

	/// Forgets the drawn cable, which went with the world it was drawn in, so the next redraw draws it again.
	fn lose_drawing(&mut self) {
		self.element = None;
		self.moved = true;
	}

	/// Redraws the dragged cable when `pose` moved; returns `true` once a settling cable reaches its socket.
	async fn redraw(
		&mut self,
		pose: &AnimationHandle<Shell, [f32; 3], Smoothing>,
		world: &mut EvaluationContext<Shell>,
		ctx: &mut EvaluationContext<Shell>,
	) -> bool {
		if !std::mem::take(&mut self.moved) {
			return false;
		}
		if let Some(mut element) = self.element.take() {
			element.remove().await;
		}
		let Some(start) = self.start else {
			return false;
		};
		if self.settling.is_some() && pose.update(|pose| pose.is_settled()).await {
			return true;
		}
		let from = self.from;
		let kind = ctx
			.with(move |shell: &mut Shell| shell.layers.graph()?.types.get(from).copied().flatten())
			.await;
		self.element = Some(pending_wire(world, start, pose.current().await, wire_color(kind)).await);
		false
	}

	/// The wire the world leaves out because this cable stands for it.
	fn hidden(&self) -> Option<Wire> {
		self.settling.or(self.detached)
	}

	/// Drives knob `pose` across grab, magnetic drag, and connect-settle/cancel transitions.
	async fn follow(
		&mut self,
		pose: &AnimationHandle<Shell, [f32; 3], Smoothing>,
		dragged: Option<Dragged>,
		added: Option<Wire>,
		ctx: &mut EvaluationContext<Shell>,
	) {
		match dragged {
			Some(dragged) => {
				if self.start.is_none() || self.settling.is_some() {
					if let Some(mut element) = self.element.take() {
						element.remove().await;
					}
					pose.snap([dragged.end[0], dragged.end[1], 0.0]).await;
					*self = Cable {
						moved: true,
						..Cable::default()
					};
				}
				self.start = Some(dragged.start);
				self.from = dragged.from;
				self.detached = dragged.detached;
				let along = [dragged.end[0] - dragged.start[0], dragged.end[1] - dragged.start[1]];
				let current = pose.current().await[2];
				// Right on its source the line has no heading, so the knob keeps the one it has.
				let heading = if along[0].hypot(along[1]) > 1.0 {
					along[1].atan2(along[0])
				} else {
					current
				};
				let end = dragged.end;
				let socket = ctx
					.with(move |shell: &mut Shell| shell.layers.graph()?.nearest_offered(end))
					.await;
				let facing = approach(heading, socket.map(|socket| distance(end, socket)));
				let [x, y] = pulled(end, socket);
				pose.set_target([x, y, nearest_turn(facing, current)]).await;
			}
			None if self.start.is_some() && self.settling.is_none() => {
				let connected = added.filter(|wire| wire.from == self.from);
				let socket = match connected {
					Some(wire) => {
						ctx.with(move |shell: &mut Shell| {
							let graph = shell.layers.graph()?;
							Some(graph.nodes.get(wire.to)?.input(wire.row))
						})
						.await
					}
					None => None,
				};
				match (connected, socket) {
					(Some(wire), Some([x, y])) => {
						self.settling = Some(wire);
						self.detached = None;
						let current = pose.current().await[2];
						pose.set_target([x, y, nearest_turn(0.0, current)]).await;
					}
					_ => {
						if let Some(mut element) = self.element.take() {
							element.remove().await;
						}
						*self = Cable::default();
					}
				}
			}
			None => {}
		}
	}
}

/// Smoothly blends knob `heading` toward 0 (facing right into socket) across [`FACE_REACH`].
fn approach(heading: f32, socket: Option<f32>) -> f32 {
	use std::f32::consts::{PI, TAU};
	let Some(distance) = socket else {
		return heading;
	};
	let (start, full) = FACE_REACH;
	let t = ((start - distance) / (start - full)).clamp(0.0, 1.0);
	let weight = t * t * (3.0 - 2.0 * t);
	// The short way from the heading to facing right.
	let toward = (0.0 - heading + PI).rem_euclid(TAU) - PI;
	heading + toward * weight
}

/// Smoothly pulls knob position `end` toward `socket` across [`PULL_REACH`] to preview snap-on-drop.
fn pulled(end: [f32; 2], socket: Option<[f32; 2]>) -> [f32; 2] {
	let Some(socket) = socket else {
		return end;
	};
	let (start, full) = PULL_REACH;
	let t = ((start - distance(end, socket)) / (start - full)).clamp(0.0, 1.0);
	let weight = t * t * (3.0 - 2.0 * t);
	[end[0] + (socket[0] - end[0]) * weight, end[1] + (socket[1] - end[1]) * weight]
}

/// Wraps `angle` within `±π` of `current` so knob rotation takes the shortest arc.
fn nearest_turn(angle: f32, current: f32) -> f32 {
	use std::f32::consts::{PI, TAU};
	current + (angle - current + PI).rem_euclid(TAU) - PI
}

/// The graph's wires.
async fn wires_of(ctx: &mut EvaluationContext<Shell>) -> Vec<Wire> {
	ctx.with(|shell: &mut Shell| shell.layers.graph().map(|graph| graph.wires.clone()).unwrap_or_default())
		.await
}

/// A node's trash can in its header's right corner, which removes the node from the graph.
async fn remove_button(ctx: &mut EvaluationContext<Shell>, node: usize) {
	let icon = find_icon(ctx, icons::REMOVE_NODE).await;
	let mut button = kit::Button::declare(ctx, "well", kit::Look::Danger, kit::Face::Icon(&icon, 13.0), |c| {
		c.width(20.into()).height(20.into()).label("Remove node")
	}).await;
	loop {
		button.clicked().await;
		ctx.with(move |shell: &mut Shell| {
			change(shell, |graph| {
				graph.remove(node);
				Ok(())
			});
		})
		.await;
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_fitted_view_centers_the_graph_without_zooming_in() {
		let view = View::fitting([0.0, 0.0, 400.0, 200.0], [800.0, 600.0]);
		assert_eq!(view.zoom, 1.0);
		assert_eq!(view.pan, [200.0, 200.0]);
		let tight = View::fitting([0.0, 0.0, 2000.0, 200.0], [800.0, 600.0]);
		assert!((tight.zoom - 0.36).abs() < 1e-5, "{}", tight.zoom);
	}

	#[test]
	fn zooming_keeps_the_point_under_the_anchor() {
		let view = View {
			pan: [100.0, 50.0],
			zoom: 1.0,
		};
		let anchor = [300.0, 250.0];
		let graph_point = |view: View| [(anchor[0] - view.pan[0]) / view.zoom, (anchor[1] - view.pan[1]) / view.zoom];
		let zoomed = view.zoomed(ZOOM_STEP, anchor);
		let [x, y] = graph_point(zoomed);
		assert!((x - 200.0).abs() < 1e-3 && (y - 200.0).abs() < 1e-3, "{:?}", [x, y]);
		assert_eq!(view.zoomed(100.0, anchor).zoom, ZOOM_RANGE.1);
	}

	#[test]
	fn a_cable_ends_inside_its_knobs_and_enters_along_the_knob() {
		let close = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4;
		// A knob facing straight down, below and right of its output.
		let [start, _, before, end] = cable_curve([0.0, 0.0], [200.0, 100.0], std::f32::consts::FRAC_PI_2);
		assert!(
			close(start, [KNOB_DEPTH, 0.0]),
			"it starts inside the output's knob: {start:?}"
		);
		assert!(close(end, [200.0, 100.0 - KNOB_DEPTH]), "it ends behind the face: {end:?}");
		assert!(
			(before[0] - end[0]).abs() < 1e-4 && before[1] < end[1],
			"it comes in along the knob's axis, from behind: {before:?}"
		);
	}

	#[test]
	fn a_cable_between_close_ends_stays_close_to_them() {
		for end in [[20.0, 0.0], [5.0, 20.0], [5.0, -20.0], [-15.0, 5.0]] {
			for facing in [0.0, f32::atan2(end[1], end[0])] {
				let points = cable_curve([0.0, 0.0], end, facing);
				let reach = points.iter().map(|point| distance(*point, [0.0, 0.0])).fold(0.0, f32::max);
				assert!(reach < 40.0, "a cable to {end:?} reaches {reach} away: {points:?}");
			}
		}
	}

	#[test]
	fn a_knob_turns_to_face_into_a_socket_as_it_nears_it() {
		use std::f32::consts::FRAC_PI_2;
		let (start, full) = FACE_REACH;
		assert_eq!(approach(FRAC_PI_2, None), FRAC_PI_2, "no sockets, no turn");
		assert_eq!(approach(FRAC_PI_2, Some(start + 1.0)), FRAC_PI_2, "too far to turn");
		assert!(
			approach(FRAC_PI_2, Some(full)).abs() < 1e-6,
			"within a drop's reach it faces right"
		);
		let halfway = approach(FRAC_PI_2, Some((start + full) * 0.5));
		assert!(halfway > 0.0 && halfway < FRAC_PI_2, "it turns on the way: {halfway}");
	}

	#[test]
	fn a_knob_is_drawn_into_a_socket_as_it_nears_it() {
		let socket = [100.0, 50.0];
		let (start, full) = PULL_REACH;
		assert_eq!(pulled([0.0, 0.0], None), [0.0, 0.0], "no sockets, no pull");
		let far = [socket[0] - start - 1.0, socket[1]];
		assert_eq!(pulled(far, Some(socket)), far, "too far to pull");
		let within = [socket[0] - full, socket[1]];
		assert_eq!(
			pulled(within, Some(socket)),
			socket,
			"within a drop's reach it sits in the socket"
		);
		let halfway = pulled([socket[0] - (start + full) * 0.5, socket[1]], Some(socket));
		assert!(
			halfway[0] > socket[0] - (start + full) * 0.5 && halfway[0] < socket[0],
			"it's drawn in on the way: {halfway:?}"
		);
	}
}
