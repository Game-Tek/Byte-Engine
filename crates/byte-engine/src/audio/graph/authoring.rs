//! Audio graph authoring and publication.

use super::*;

/// The `AudioGraph` struct describes resource-backed sources and the nodes that
/// select and process one source for the default audio output.
///
/// Build it with [`fns::sample`], [`fns::round_robin`], [`fns::random`], `loop`,
/// [`fns::gain`], [`fns::varispeed`], [`fns::pitch_shift`], and
/// [`fns::custom`]. Publish it with [`Creator::create`](crate::core::factory::Creator::create) on the world scope, or through an
/// `AudioGraphFactory` on it. Next, submit the same mutable graph again to advance its
/// selector nodes. Stop its current playback by sending a [`crate::core::messaging::message::DeleteMessage`] for it.
///
/// Its playbacks join the [audio channel](crate::audio::AudioChannel) set with [`Self::channel`], or `master`.
#[must_use = "Audio graphs do not play until they are published on the world scope"]
#[derive(Debug, Clone, PartialEq)]
pub struct AudioGraph {
	pub(super) nodes: SmallVec<[SmallBox<AudioNode, S4>; INLINE_AUDIO_NODE_CAPACITY]>,
	pub(super) output: AudioNodeId,
	/// The channel its playbacks join, or `None` for `master`.
	pub(super) channel: Option<Cow<'static, str>>,
}

impl AudioGraph {
	/// Makes the playbacks this graph is published for join the channel `name`, such as `"music"` or `"ui"`, whose
	/// volume [`crate::audio::AudioChannel`] sets.
	///
	/// Set it on the graph you publish. The inputs of a [`fns::round_robin`] or [`fns::random`] can't carry one.
	pub fn channel(mut self, name: impl Into<Cow<'static, str>>) -> Self {
		self.channel = Some(name.into());
		self
	}

	/// Combines independent input graphs under the selector node that `node` builds from their outputs.
	///
	/// A single input is returned directly without a selector node.
	pub(super) fn selector(
		inputs: impl IntoIterator<Item = AudioGraph>,
		selector_name: &str,
		node: impl FnOnce(SelectorInputs) -> AudioNode,
	) -> Self {
		let (mut nodes, input_ids) = Self::combine_selector_inputs(inputs, selector_name);
		let output = if input_ids.len() == 1 {
			input_ids[0]
		} else {
			assert!(
				nodes.len() < MAX_AUDIO_GRAPH_NODES,
				"Audio graph is too large. Combining the {selector_name} inputs would exceed {MAX_AUDIO_GRAPH_NODES} nodes."
			);
			nodes.push(SmallBox::new(node(input_ids)));
			AudioNodeId(nodes.len() - 1)
		};
		let mut graph = Self {
			nodes,
			output,
			channel: None,
		};
		graph.optimize();
		graph
	}

	/// Remaps independent graph inputs into one selector-ready node list.
	///
	/// A channel belongs to the graph that is published, so the inputs carry none.
	fn combine_selector_inputs(
		inputs: impl IntoIterator<Item = AudioGraph>,
		selector_name: &str,
	) -> (
		SmallVec<[SmallBox<AudioNode, S4>; INLINE_AUDIO_NODE_CAPACITY]>,
		SelectorInputs,
	) {
		let mut nodes = SmallVec::new();
		let mut input_ids = SmallVec::new();

		for input in inputs {
			assert!(
				input.channel.is_none(),
				"Audio graph input was given a channel. The most likely cause is that a {selector_name} input called `.channel()`. Set the channel on the combined graph instead."
			);
			assert!(
				nodes.len() + input.nodes.len() <= MAX_AUDIO_GRAPH_NODES,
				"Audio graph is too large. Combining the {selector_name} inputs would exceed {MAX_AUDIO_GRAPH_NODES} nodes."
			);
			let offset = nodes.len();
			input_ids.push(AudioNodeId(input.output.0 + offset));
			for mut node in input.nodes {
				// Inputs now live after the nodes of the earlier input graphs.
				for input in node.inputs_mut() {
					input.0 += offset;
				}
				nodes.push(node);
			}
		}

		assert!(
			!input_ids.is_empty(),
			"Invalid audio {selector_name} node. No input chains were provided."
		);
		(nodes, input_ids)
	}

	/// Applies the authoring-graph optimization pipeline in place.
	pub(super) fn optimize(&mut self) {
		optimization::optimize(&mut self.nodes, &mut self.output);
	}

	pub(super) fn push(&mut self, node: AudioNode) {
		assert!(
			self.nodes.len() < MAX_AUDIO_GRAPH_NODES,
			"Audio graph is too large. A graph can contain at most {MAX_AUDIO_GRAPH_NODES} nodes."
		);
		self.output = AudioNodeId(self.nodes.len());
		self.nodes.push(SmallBox::new(node));
	}
}

impl Entity for AudioGraph {}
