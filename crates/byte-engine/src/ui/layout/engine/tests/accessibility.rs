//! Tests of the accessibility tree a screen reader reads, and of the actions it asks for.

use accesskit::{Action, ActionData, ActionRequest, Affine, Node, NodeId, Orientation, Role, ScrollUnit, TreeId, TreeUpdate};

use super::*;
use crate::ui::Scroll;

#[derive(Default)]
struct Log {
	actuated: Vec<&'static str>,
}

fn menu() -> Engine<Log> {
	mount(Log::default(), async move |ctx| {
		let mut menu = ctx.element("menu").container(|c| {
			c.width(200.into()).height(200.into()).flow(flow::column).role(Role::List).label("Menu")
		}).await;
		let mut row = menu.element("row").container(|c| c.width(200.into()).height(40.into()).flow(flow::row)).await;
		for name in ["Play", "Quit"] {
			row.element(name).component(async move |ctx| {
				let mut button = ctx.element("button").container(|c| c.width(100.into()).height(40.into()).focusable(true).role(Role::Button)).await;
				button.element("text").text(name, |t| t).await;
				let _ = button.on(Events::Actuated).await;
				ctx.with(move |log: &mut Log| log.actuated.push(name)).await;
				button.update_container(|c| c.label("Clicked")).await;
				std::future::pending::<()>().await;
			}).await;
		}
		menu.element("decoration").container(|c| c.width(200.into()).height(10.into())).await;
	})
}

fn settle<C: 'static>(engine: &mut Engine<C>) {
	settle_in(engine, Size::new(400, 400));
}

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

	fn find(&self, matches: impl Fn(&Node) -> bool) -> NodeId {
		let found: Vec<_> = self.reachable().into_iter().filter(|id| matches(&self.nodes[id])).collect();
		assert_eq!(found.len(), 1);
		found[0]
	}

	fn reachable(&self) -> Vec<NodeId> {
		let (mut order, mut stack) = (Vec::new(), vec![NodeId(0)]);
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

fn init_tree<C: 'static>(engine: &mut Engine<C>, transform: Affine) -> (Held, TreeUpdate) {
	settle(engine);
	let update = engine.accessibility_update(transform).unwrap();
	let mut held = Held::default();
	held.apply(update.clone());
	(held, update)
}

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

fn button(held: &Held, text: &'static str) -> NodeId {
	let label = held.find(valued(text));
	held.find(|node| node.role() == Role::Button && node.children() == [label])
}

#[test]
fn the_tree_follows_tree_order_and_leaves_out_plain_containers() {
	let mut engine = menu();
	let (held, update) = init_tree(&mut engine, Affine::scale(2.0));
	assert!(update.tree.is_some());

	let root = held.node(NodeId(0));
	assert_eq!((root.role(), root.transform()), (Role::Window, Some(&Affine::scale(2.0))));
	let list = held.find(labeled("Menu"));
	assert_eq!(root.children(), [list]);
	let list_node = held.node(list);
	assert_eq!((list_node.role(), list_node.orientation()), (Role::List, Some(Orientation::Vertical)));
	let (play, quit) = (button(&held, "Play"), button(&held, "Quit"));
	assert_eq!(list_node.children(), [play, quit]);
	assert_eq!(held.node(held.find(valued("Play"))).role(), Role::Label);
	let bounds = held.node(quit).bounds().unwrap();
	let q = engine.find(["menu", "row", "Quit", "button"]).unwrap().logical;
	assert_eq!((bounds.x0, bounds.y0, bounds.x1, bounds.y1), (q.x().into(), q.y().into(), q.right().into(), q.bottom().into()));
	assert!(held.node(quit).supports_action(Action::Focus) && held.node(quit).supports_action(Action::Click));
	assert_eq!(held.focus, Some(play));
}

#[test]
fn decorative_text_is_left_out() {
	let mut engine = Engine::new();
	engine.mount(async |ctx| {
		ctx.element("picture").text("#=+", |t| t.decorative(true)).await;
		ctx.element("title").text("Title", |t| t).await;
	});
	let (held, _) = init_tree(&mut engine, Affine::IDENTITY);
	assert_eq!(held.node(NodeId(0)).children(), [held.find(valued("Title"))]);
}

#[test]
fn an_update_sends_only_what_changed() {
	let mut engine = menu();
	let (held, _) = init_tree(&mut engine, Affine::IDENTITY);
	assert!(engine.accessibility_update(Affine::IDENTITY).is_none());

	let quit = button(&held, "Quit");
	act(&mut engine, quit, Action::Click, None);
	settle(&mut engine);
	assert_eq!(engine.ctx().actuated, ["Quit"]);
	let update = engine.accessibility_update(Affine::IDENTITY).unwrap();
	assert_eq!((update.nodes.len(), update.nodes[0].0, update.nodes[0].1.label()), (1, quit, Some("Clicked")));
	assert!(update.tree.is_none());

	let full = engine.accessibility_tree(Affine::IDENTITY);
	assert!(full.tree.is_some());
	assert_eq!(full.nodes.len(), held.nodes.len());
}

#[test]
fn a_focus_action_focuses_the_element() {
	let mut engine = menu();
	let (mut held, _) = init_tree(&mut engine, Affine::IDENTITY);
	let quit = button(&held, "Quit");
	act(&mut engine, quit, Action::Focus, None);
	assert!(engine.next_tick().is_some());
	settle(&mut engine);
	held.apply(engine.accessibility_update(Affine::IDENTITY).unwrap());
	assert_eq!(held.focus, Some(quit));
	let list = held.find(labeled("Menu"));
	act(&mut engine, list, Action::Focus, None);
	settle(&mut engine);
	assert!(engine.accessibility_update(Affine::IDENTITY).is_none());
}

fn scroll_y(engine: &mut Engine, held: &mut Held, list: NodeId) -> f64 {
	settle(engine);
	if let Some(update) = engine.accessibility_update(Affine::IDENTITY) {
		held.apply(update);
	}
	held.node(list).scroll_y().unwrap()
}

#[test]
fn scroll_actions_move_the_scroll() {
	let mut engine = mount_unit(async move |ctx| {
		let mut list = ctx.element("list").container(|c| {
			c.width(100.into()).height(200.into()).flow(flow::column).scroll(Scroll::y()).label("List")
		}).await;
		for label in ["r0", "r1", "r2", "r3", "r4"] {
			list.element(label).container(|c| c.width(100.into()).height(100.into()).label(label)).await;
		}
	});
	let (mut held, _) = init_tree(&mut engine, Affine::IDENTITY);
	let list = held.find(labeled("List"));
	let node = held.node(list);
	assert_eq!((node.scroll_y(), node.scroll_y_min(), node.scroll_y_max()), (Some(0.0), Some(0.0), Some(300.0)));
	assert!(!node.supports_action(Action::ScrollLeft));

	act(&mut engine, list, Action::ScrollDown, None);
	assert_eq!(scroll_y(&mut engine, &mut held, list), 200.0);
	act(&mut engine, list, Action::ScrollUp, Some(ActionData::ScrollUnit(ScrollUnit::Item)));
	assert_eq!(scroll_y(&mut engine, &mut held, list), 160.0);
	act(&mut engine, list, Action::ScrollDown, None);
	act(&mut engine, list, Action::ScrollDown, None);
	assert_eq!(scroll_y(&mut engine, &mut held, list), 300.0);

	let first = held.find(labeled("r0"));
	act(&mut engine, first, Action::ScrollIntoView, None);
	assert_eq!(scroll_y(&mut engine, &mut held, list), 0.0);
	act(&mut engine, list, Action::SetScrollOffset, Some(ActionData::SetScrollOffset(accesskit::Point::new(0.0, 50.0))));
	assert_eq!(scroll_y(&mut engine, &mut held, list), 50.0);
}

#[test]
fn a_toggled_state_is_reported_and_follows_edits() {
	let mut engine = mount_unit(async move |ctx| {
		let mut switch = ctx.element("switch").container(|c| {
			c.width(40.into()).height(20.into()).hit_testable(true).role(Role::Switch).label("Mipmaps").toggled(false)
		}).await;
		let mut on = false;
		loop {
			let _ = switch.on(Events::Actuated).await;
			on = !on;
			switch.update_container(move |c| c.toggled(on)).await;
		}
	});
	let (held, _) = init_tree(&mut engine, Affine::IDENTITY);
	let switch = held.find(labeled("Mipmaps"));
	assert_eq!(held.node(switch).toggled(), Some(accesskit::Toggled::False));

	act(&mut engine, switch, Action::Click, None);
	settle(&mut engine);
	let update = engine.accessibility_update(Affine::IDENTITY).unwrap();
	assert_eq!((update.nodes.len(), update.nodes[0].1.toggled()), (1, Some(accesskit::Toggled::True)));
}

#[test]
fn a_value_is_reported_and_follows_edits() {
	let mut engine = mount_unit(async move |ctx| {
		let mut picker = ctx.element("picker").container(|c| {
			c.width(80.into()).height(20.into()).hit_testable(true).label("Quality").value("Low")
		}).await;
		let _ = picker.on(Events::Actuated).await;
		picker.update_container(|c| c.value("High")).await;
		std::future::pending::<()>().await;
	});
	let (held, _) = init_tree(&mut engine, Affine::IDENTITY);
	let picker = held.find(labeled("Quality"));
	assert_eq!(held.node(picker).value(), Some("Low"));

	act(&mut engine, picker, Action::Click, None);
	settle(&mut engine);
	let update = engine.accessibility_update(Affine::IDENTITY).unwrap();
	assert_eq!((update.nodes.len(), update.nodes[0].1.value()), (1, Some("High")));
}
