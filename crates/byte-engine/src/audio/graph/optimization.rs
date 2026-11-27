//! Authoring-time audio graph optimization passes.

use smallbox::{SmallBox, space::S4};
use smallvec::SmallVec;

use super::{AudioNode, AudioNodeId, INLINE_AUDIO_NODE_CAPACITY};

/// The node list of an authored graph, which the passes rewrite in place.
pub(super) type Nodes = SmallVec<[SmallBox<AudioNode, S4>; INLINE_AUDIO_NODE_CAPACITY]>;

/// Applies each audio graph optimization pass in pipeline order to a graph's `nodes` and its `output` node.
pub(super) fn optimize(nodes: &mut Nodes, output: &mut AudioNodeId) {
	eliminate_identity_nodes(nodes, output);
}

/// Removes nodes whose output is identical to their input.
fn eliminate_identity_nodes(nodes: &mut Nodes, output: &mut AudioNodeId) {
	// Optimization runs once when an authored graph is built, not per frame, and a mix graph holds tens of nodes, so
	// the rescan from index zero and the removal shift are cheap. A graph large enough to notice would need an index
	// that a single authoring pass does not amortize.
	while let Some((removed, replacement)) = nodes.iter().enumerate().find_map(|(index, node)| {
		let replacement = match &**node {
			AudioNode::RoundRobin(node) if node.inputs.len() == 1 => node.inputs[0],
			AudioNode::Random(node) if let Some(input) = node.sole_input() => input,
			AudioNode::Loop { input }
				if nodes
					.get(input.0)
					.is_some_and(|node| matches!(&**node, AudioNode::Loop { .. })) =>
			{
				*input
			}
			AudioNode::Gain { input, gain } if *gain == 1.0 => *input,
			AudioNode::Varispeed { input, rate } if *rate == 1.0 => *input,
			AudioNode::PitchShift { input, ratio } if *ratio == 1.0 => *input,
			_ => return None,
		};
		Some((AudioNodeId(index), replacement))
	}) {
		debug_assert_ne!(removed, replacement);
		nodes.remove(removed.0);

		for input in nodes.iter_mut().flat_map(|node| node.inputs_mut()) {
			reconnect_id_after_removal(input, removed, replacement);
		}
		reconnect_id_after_removal(output, removed, replacement);
	}
}

/// Reconnects one node ID and accounts for compaction after a node is removed.
fn reconnect_id_after_removal(id: &mut AudioNodeId, removed: AudioNodeId, replacement: AudioNodeId) {
	if *id == removed {
		*id = replacement;
	}
	if id.0 > removed.0 {
		id.0 -= 1;
	}
}
