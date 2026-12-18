//! Tests of the accessibility tree a screen reader reads, and of the actions it asks for. See
//! [Accessibility tree](/docs/reference/gui#accessibility-tree).

use accesskit::{Action, ActionData, ActionRequest, Affine, Node, NodeId, Orientation, Role, ScrollUnit, TreeId, TreeUpdate};

use super::*;
use crate::{simulation::time::MediaTime, ui::Scroll};

/// What the buttons tell the test.
#[derive(Default)]
struct Log {
	/// Each button's name, each time it's actuated.
	actuated: Vec<&'static str>,
}

/// Mounts a 200 by 200 menu at the origin: a list labeled "Menu" whose column holds a plain row, which arranges two
/// focusable 100 by 40 buttons with the texts "Play" and "Quit", and a decoration that's neither. A button relabels
/// itself "Clicked" when it's actuated.
fn menu() -> Engine<Log> {
	let mut engine = Engine::with_context(Log::default());
	engine.mount(async move |ctx| {
		let mut menu = ctx
			.element("menu")
			.container(|c| {
				c.width(200.into())
					.height(200.into())
					.flow(flow::column)
					.role(Role::List)
					.label("Menu")
			})
			.await;
		let mut row = menu
			.element("row")
			.container(|c| c.width(200.into()).height(40.into()).flow(flow::row))
			.await;
		for name in ["Play", "Quit"] {
			row.element(name)
				.component(async move |ctx| {
					let mut button = ctx
						.element("button")
						.container(|c| c.width(100.into()).height(40.into()).focusable(true).role(Role::Button))
						.await;
					button.element("text").text(name, |t| t).await;
					let _ = button.on(Events::Actuated).await;
					ctx.with(move |log: &mut Log| log.actuated.push(name)).await;
					button.update_container(|c| c.label("Clicked")).await;
					std::future::pending::<()>().await;
				})
				.await;
		}
		menu.element("decoration")
			.container(|c| c.width(200.into()).height(10.into()))
			.await;
	});
	engine
}

/// Evaluates and renders one frame 16 ms after the last.
fn frame<C: 'static>(engine: &mut Engine<C>) {
	let allocator = bumpalo::Bump::new();
	engine.advance_clock(MediaTime::from_millis(16));
	engine.evaluate(Size::new(400, 400), &allocator);
	engine.render();
}

/// Renders frames until nothing asks for one, failing after two seconds of frames.
fn settle<C: 'static>(engine: &mut Engine<C>) {
	for _ in 0..120 {
		frame(engine);
		if engine.next_tick().is_none() {
			return;
		}
	}
	panic!("The engine still asks for frames after two seconds of them.");
}

/// The tree a host would hold after applying `updates` in order, by node id.
#[derive(Default)]
struct Held {
	nodes: std::collections::HashMap<NodeId, Node>,
	focus: Option<NodeId>,
}

impl Held {
	fn apply(&mut self, update: TreeUpdate) {
		self.nodes.extend(update.nodes);
		self.focus = Some(update.focus);
	}

	/// The id of the only node `matches` picks among those the root reaches, failing when there isn't exactly one.
	fn find(&self, matches: impl Fn(&Node) -> bool) -> NodeId {
		let found: Vec<_> = self.reachable().into_iter().filter(|id| matches(&self.nodes[id])).collect();
		assert_eq!(found.len(), 1, "exactly one node matches");
		found[0]
	}

	/// The ids the root reaches, in tree order.
	fn reachable(&self) -> Vec<NodeId> {
		let mut order = Vec::new();
		let mut stack = vec![NodeId(0)];
		while let Some(id) = stack.pop() {
			order.push(id);
			stack.extend(self.nodes[&id].children().iter().rev());
		}
		order
	}

	fn node(&self, id: NodeId) -> &Node {
		&self.nodes[&id]
	}
}

/// Asks for `action` on `target`, with `data`.
fn act<C: 'static>(engine: &mut Engine<C>, target: NodeId, action: Action, data: Option<ActionData>) {
	engine.accessibility_action(ActionRequest {
		action,
		target_tree: TreeId::ROOT,
		target_node: target,
		data,
	});
}

fn labeled(label: &'static str) -> impl Fn(&Node) -> bool {
	move |node| node.label() == Some(label)
}

fn valued(value: &'static str) -> impl Fn(&Node) -> bool {
	move |node| node.value() == Some(value)
}

/// A button node: the one whose only child is the text `text`.
fn button(held: &Held, text: &'static str) -> NodeId {
	let label = held.find(valued(text));
	held.find(|node| node.role() == Role::Button && node.children() == [label])
}

/// The root holds the list, and the list holds the two buttons in flow order, with the plain row and the decoration
/// left out. Each node reports its role, its name or value, and the box hits test against, in the window's pixels.
#[test]
fn the_tree_follows_tree_order_and_leaves_out_plain_containers() {
	let mut engine = menu();
	settle(&mut engine);
	let mut held = Held::default();
	let update = engine.accessibility_update(Affine::scale(2.0)).expect("the first update");
	assert!(update.tree.is_some(), "the first update is a full tree");
	held.apply(update);

	let root = held.node(NodeId(0));
	assert_eq!(root.role(), Role::Window);
	assert_eq!(root.transform(), Some(&Affine::scale(2.0)));
	let list = held.find(labeled("Menu"));
	assert_eq!(root.children(), [list], "the list is the root's only child");
	let list_node = held.node(list);
	assert_eq!(list_node.role(), Role::List);
	assert_eq!(
		list_node.orientation(),
		Some(Orientation::Vertical),
		"a column is a vertical sequence"
	);
	let (play, quit) = (button(&held, "Play"), button(&held, "Quit"));
	assert_eq!(
		list_node.children(),
		[play, quit],
		"the plain row adds no node, nor does the decoration"
	);
	assert_eq!(held.node(held.find(valued("Play"))).role(), Role::Label);
	let bounds = held.node(quit).bounds().expect("a node has bounds");
	let quit_box = engine.find(["menu", "row", "Quit", "button"]).expect("laid out").logical;
	assert_eq!(
		(bounds.x0, bounds.y0, bounds.x1, bounds.y1),
		(
			quit_box.x().into(),
			quit_box.y().into(),
			quit_box.right().into(),
			quit_box.bottom().into()
		),
		"bounds are the logical box, in layout units under the root's transform"
	);
	assert!(held.node(quit).supports_action(Action::Focus) && held.node(quit).supports_action(Action::Click));
	assert_eq!(
		held.focus,
		Some(play),
		"kept focus gave the first button focus, and the tree reports it"
	);
}

/// Without a change there's no update; an edit sends only the node it changed, and the focus.
#[test]
fn an_update_sends_only_what_changed() {
	let mut engine = menu();
	settle(&mut engine);
	let mut held = Held::default();
	held.apply(engine.accessibility_update(Affine::IDENTITY).expect("the first update"));
	assert!(engine.accessibility_update(Affine::IDENTITY).is_none(), "nothing changed");

	let quit = button(&held, "Quit");
	act(&mut engine, quit, Action::Click, None);
	settle(&mut engine);
	assert_eq!(engine.ctx().actuated, ["Quit"], "a click action actuates the button");
	let update = engine.accessibility_update(Affine::IDENTITY).expect("the label changed");
	assert_eq!(update.nodes.len(), 1, "only the relabeled button");
	assert_eq!(update.nodes[0].0, quit);
	assert_eq!(update.nodes[0].1.label(), Some("Clicked"));
	assert!(update.tree.is_none(), "an update isn't a full tree");

	let full = engine.accessibility_tree(Affine::IDENTITY);
	assert!(full.tree.is_some(), "a full tree on request");
	assert_eq!(full.nodes.len(), held.nodes.len(), "every node, the root included");
}

/// A focus action moves focus, as a request does, and the next update reports it.
#[test]
fn a_focus_action_focuses_the_element() {
	let mut engine = menu();
	settle(&mut engine);
	let mut held = Held::default();
	held.apply(engine.accessibility_update(Affine::IDENTITY).expect("the first update"));
	let quit = button(&held, "Quit");
	act(&mut engine, quit, Action::Focus, None);
	assert!(engine.next_tick().is_some(), "an action asks for a frame");
	settle(&mut engine);
	held.apply(engine.accessibility_update(Affine::IDENTITY).expect("the focus moved"));
	assert_eq!(held.focus, Some(quit));
	let list = held.find(labeled("Menu"));
	act(&mut engine, list, Action::Focus, None);
	settle(&mut engine);
	assert!(
		engine.accessibility_update(Affine::IDENTITY).is_none(),
		"a container that isn't focusable doesn't take a focus action"
	);
}

/// Mounts a 100 by 200 list with a vertical scroll holding five 100 by 100 rows labeled "r0" to "r4".
fn long_list() -> Engine {
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut list = ctx
			.element("list")
			.container(|c| {
				c.width(100.into())
					.height(200.into())
					.flow(flow::column)
					.scroll(Scroll::y())
					.label("List")
			})
			.await;
		for label in ["r0", "r1", "r2", "r3", "r4"] {
			list.element(label)
				.container(|c| c.width(100.into()).height(100.into()).label(label))
				.await;
		}
	});
	engine
}

/// Reads the list's reported scroll after the frames settle.
fn scroll_y(engine: &mut Engine, held: &mut Held, list: NodeId) -> f64 {
	settle(engine);
	if let Some(update) = engine.accessibility_update(Affine::IDENTITY) {
		held.apply(update);
	}
	held.node(list).scroll_y().expect("the list reports its scroll")
}

/// A scrolling container reports its position and range, and scroll actions move it: a page, an item, to a node, and
/// to an offset, each kept within the range.
#[test]
fn scroll_actions_move_the_scroll() {
	let mut engine = long_list();
	settle(&mut engine);
	let mut held = Held::default();
	held.apply(engine.accessibility_update(Affine::IDENTITY).expect("the first update"));
	let list = held.find(labeled("List"));
	let node = held.node(list);
	assert_eq!(
		(node.scroll_y(), node.scroll_y_min(), node.scroll_y_max()),
		(Some(0.0), Some(0.0), Some(300.0))
	);
	assert!(!node.supports_action(Action::ScrollLeft), "it doesn't scroll across");

	act(&mut engine, list, Action::ScrollDown, None);
	assert_eq!(scroll_y(&mut engine, &mut held, list), 200.0, "a page, the list's height");
	act(
		&mut engine,
		list,
		Action::ScrollUp,
		Some(ActionData::ScrollUnit(ScrollUnit::Item)),
	);
	assert_eq!(scroll_y(&mut engine, &mut held, list), 160.0, "an item, 40 layout units");
	act(&mut engine, list, Action::ScrollDown, None);
	act(&mut engine, list, Action::ScrollDown, None);
	assert_eq!(scroll_y(&mut engine, &mut held, list), 300.0, "kept within the range");

	let first = held.find(labeled("r0"));
	act(&mut engine, first, Action::ScrollIntoView, None);
	assert_eq!(scroll_y(&mut engine, &mut held, list), 0.0, "the first row shows at the top");
	act(
		&mut engine,
		list,
		Action::SetScrollOffset,
		Some(ActionData::SetScrollOffset(accesskit::Point::new(0.0, 50.0))),
	);
	assert_eq!(scroll_y(&mut engine, &mut held, list), 50.0);
}

/// A switch reports its toggled state, and an edit to it alone sends the switch again with the new state.
#[test]
fn a_toggled_state_is_reported_and_follows_edits() {
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut switch = ctx
			.element("switch")
			.container(|c| {
				c.width(40.into())
					.height(20.into())
					.hit_testable(true)
					.role(Role::Switch)
					.label("Mipmaps")
					.toggled(false)
			})
			.await;
		let mut on = false;
		loop {
			let _ = switch.on(Events::Actuated).await;
			on = !on;
			switch.update_container(move |c| c.toggled(on)).await;
		}
	});
	settle(&mut engine);
	let mut held = Held::default();
	held.apply(engine.accessibility_update(Affine::IDENTITY).expect("the first update"));
	let switch = held.find(labeled("Mipmaps"));
	assert_eq!(held.node(switch).toggled(), Some(accesskit::Toggled::False));

	act(&mut engine, switch, Action::Click, None);
	settle(&mut engine);
	let update = engine.accessibility_update(Affine::IDENTITY).expect("the state changed");
	assert_eq!(update.nodes.len(), 1, "only the switch");
	assert_eq!(update.nodes[0].1.toggled(), Some(accesskit::Toggled::True));
}

/// A picker reports its value, and an edit to the value alone sends the picker again with the new one.
#[test]
fn a_value_is_reported_and_follows_edits() {
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut picker = ctx
			.element("picker")
			.container(|c| c.width(80.into()).height(20.into()).hit_testable(true).label("Quality").value("Low"))
			.await;
		let _ = picker.on(Events::Actuated).await;
		picker.update_container(|c| c.value("High")).await;
		std::future::pending::<()>().await;
	});
	settle(&mut engine);
	let mut held = Held::default();
	held.apply(engine.accessibility_update(Affine::IDENTITY).expect("the first update"));
	let picker = held.find(labeled("Quality"));
	assert_eq!(held.node(picker).value(), Some("Low"));

	act(&mut engine, picker, Action::Click, None);
	settle(&mut engine);
	let update = engine.accessibility_update(Affine::IDENTITY).expect("the value changed");
	assert_eq!(update.nodes.len(), 1, "only the picker");
	assert_eq!(update.nodes[0].1.value(), Some("High"));
}
