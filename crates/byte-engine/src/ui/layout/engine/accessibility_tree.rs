//! Describes the retained tree to assistive technology as an AccessKit tree, in the order focus moves walk and with the
//! boxes hits test against. See [Accessibility tree](/docs/reference/gui/accessibility).

use accesskit::{Action, Affine, Node, NodeId, Orientation, Rect, Role, TreeId, TreeInfo, TreeUpdate};

use super::{runtime::Published, sequence_axis};
use crate::ui::{Id, layout::retained_tree::RetainedTree, primitive::Primitives};

/// The id of the window node that holds every other node. Element ids are never 0, so it can't name an element.
const ROOT: NodeId = NodeId(0);

/// The `AccessibilityTree` struct keeps the nodes the host last received, so each update sends only what changed.
#[derive(Default)]
pub(super) struct AccessibilityTree {
	/// The nodes of the last update, by id, which the next one is compared with.
	sent: utils::hash::HashMap<NodeId, Node>,
	/// The focus the last update reported.
	focus: Option<NodeId>,
	/// What the last update was built from; an update from the same inputs would send nothing.
	inputs: Option<Inputs>,
	/// Reused for the nodes each update builds.
	built: Vec<(NodeId, Node)>,
}

/// The `Inputs` struct names what an update reads, so an unchanged one skips the build.
#[derive(Clone, Copy, PartialEq)]
struct Inputs {
	placement: u64,
	semantics: u64,
	text_content: u64,
	layout: u64,
	focus: Option<Id>,
	window: [f64; 6],
}

/// The `Sources` struct lends the engine state an update reads.
pub(super) struct Sources<'a> {
	pub(super) tree: &'a RetainedTree,
	/// The boxes and extents the last layout placed, by element.
	pub(super) placed: &'a utils::hash::HashMap<Id, Published>,
	/// The revision of the last layout, which moves whenever a box does.
	pub(super) layout: u64,
	/// The element keys reach.
	pub(super) focus: Option<Id>,
	/// The scroll positions, which a container with a scroll reports.
	pub(super) scroll: &'a super::scroll_motion::ScrollMotion,
	/// Maps layout units to the window's pixels.
	pub(super) window: Affine,
}

impl AccessibilityTree {
	/// Returns every node, the root, and the focus, and makes them what the next update compares with.
	pub(super) fn full(&mut self, sources: &Sources) -> TreeUpdate {
		self.sent.clear();
		self.focus = None;
		self.inputs = None;
		self.update(sources).expect("A full tree always has a root node.")
	}

	/// Returns the nodes that changed since the last update, and the focus, or `None` when neither changed. The first
	/// update is a full tree.
	pub(super) fn update(&mut self, sources: &Sources) -> Option<TreeUpdate> {
		let inputs = Inputs {
			placement: sources.tree.revisions.placement,
			semantics: sources.tree.semantics,
			text_content: sources.tree.text_content,
			layout: sources.layout,
			focus: sources.focus,
			window: sources.window.as_coeffs(),
		};
		if self.inputs == Some(inputs) {
			return None;
		}
		self.inputs = Some(inputs);
		let first = self.sent.is_empty();

		self.built.clear();
		let mut roots = Vec::new();
		let tree = sources.tree;
		for index in (0..tree.elements.len()).filter(|&index| tree.parent(index).is_none()) {
			visit(sources, index, &mut roots, &mut self.built);
		}
		let mut root = Node::new(Role::Window);
		root.set_transform(sources.window);
		root.set_children(roots);
		self.built.push((ROOT, root));

		let focus = sources
			.focus
			.map(|id| NodeId(id.get()))
			.filter(|id| self.built.iter().any(|(node, _)| node == id))
			.unwrap_or(ROOT);
		// A node that's gone needs nothing sent: its parent's new list of children drops it.
		let nodes: Vec<_> = self
			.built
			.iter()
			.filter(|(id, node)| self.sent.get(id) != Some(node))
			.cloned()
			.collect();
		if nodes.is_empty() && self.focus == Some(focus) {
			return None;
		}
		self.sent.clear();
		self.sent.extend(self.built.drain(..));
		self.focus = Some(focus);
		Some(TreeUpdate {
			nodes,
			tree: first.then(|| TreeInfo::new(ROOT)),
			tree_id: TreeId::ROOT,
			focus,
		})
	}
}

/// Adds the node of the element at `index`, when it's exposed, to `siblings` and its subtree's nodes to `nodes`; an
/// element that isn't exposed adds its exposed descendants to `siblings` instead. An element the last layout didn't
/// place adds nothing.
fn visit(sources: &Sources, index: usize, siblings: &mut Vec<NodeId>, nodes: &mut Vec<(NodeId, Node)>) {
	let tree = sources.tree;
	let element = &tree.elements[index];
	let Some(published) = sources.placed.get(&element.id) else {
		return;
	};
	let Some(mut node) = node_of(sources, index, published) else {
		for &child in &tree.children[index] {
			visit(sources, child, siblings, nodes);
		}
		return;
	};
	let mut children = Vec::new();
	for &child in &tree.children[index] {
		visit(sources, child, &mut children, nodes);
	}
	if !children.is_empty() {
		node.set_children(children);
	}
	let id = NodeId(element.id.get());
	siblings.push(id);
	nodes.push((id, node));
}

/// Returns the node of the element at `index` without its children, or `None` when the element isn't exposed: a text
/// without content, or a container without a role, a label, a value, a toggled state, focus, or a scroll.
fn node_of(sources: &Sources, index: usize, published: &Published) -> Option<Node> {
	let element = &sources.tree.elements[index];
	let mut node = match &element.primitive {
		Primitives::Text(text) if !text.content().is_empty() && !text.decorative => {
			let mut node = Node::new(if text.editable { Role::TextInput } else { Role::Label });
			node.set_value(text.content());
			node
		}
		Primitives::Container(container)
			if container.role().is_some()
				|| container.label().is_some()
				|| container.toggled().is_some()
				|| container.value().is_some()
				|| container.focusable()
				|| container.scroll().is_some() =>
		{
			let mut node = Node::new(container.role().unwrap_or(Role::Group));
			if let Some(label) = container.label() {
				node.set_label(label);
			}
			if let Some(value) = container.value() {
				node.set_value(value);
			}
			if let Some(toggled) = container.toggled() {
				node.set_toggled(toggled.into());
			}
			if container.takes_hits() || container.focusable() {
				node.add_action(Action::Click);
			}
			if container.focusable() {
				node.add_action(Action::Focus);
			}
			if let Some((axis, _)) = sequence_axis(sources.tree, sources.placed, index) {
				node.set_orientation(if axis == 0 {
					Orientation::Horizontal
				} else {
					Orientation::Vertical
				});
			}
			if let Some(scroll) = container.scroll() {
				let position = sources.scroll.values(element.id).target;
				let end = published.extent.overflow();
				node.add_action(Action::SetScrollOffset);
				if scroll.axes[0] {
					node.set_scroll_x(position.x().into());
					node.set_scroll_x_min(0.0);
					node.set_scroll_x_max(end.x().into());
					node.add_action(Action::ScrollLeft);
					node.add_action(Action::ScrollRight);
				}
				if scroll.axes[1] {
					node.set_scroll_y(position.y().into());
					node.set_scroll_y_min(0.0);
					node.set_scroll_y_max(end.y().into());
					node.add_action(Action::ScrollUp);
					node.add_action(Action::ScrollDown);
				}
			}
			node
		}
		_ => return None,
	};
	let bounds = published.geometry.logical;
	node.set_bounds(Rect::new(
		bounds.x().into(),
		bounds.y().into(),
		bounds.right().into(),
		bounds.bottom().into(),
	));
	node.add_action(Action::ScrollIntoView);
	Some(node)
}
