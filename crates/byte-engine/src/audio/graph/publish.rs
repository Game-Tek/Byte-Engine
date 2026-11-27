//! Publication of authored audio graphs: compiling them on the creating thread and sending the prepared plans.

use super::*;
use crate::core::{factory::Creator, messaging::message_bus::MessageScope};

/// A world scope publishes authored graphs through its audio graph factory, so `scope.create(&mut graph)` plays
/// one the way it creates any other entity.
impl Creator<&mut AudioGraph> for MessageScope {
	fn publish(&self, handle: Handle, graph: &mut AudioGraph) {
		AudioGraphFactory::in_scope(self).derive(handle, graph);
	}
}

/// The `AudioGraphFactory` struct validates authored graphs before publishing
/// their prepared resource and render plans.
///
/// Create graphs through [`Self::create`]. The default audio setup consumes the
/// prepared plans at hardware-period boundaries.
#[derive(Clone)]
pub struct AudioGraphFactory {
	compiled_graphs: Factory<CompiledAudioGraph>,
}

impl Default for AudioGraphFactory {
	fn default() -> Self {
		Self::new()
	}
}

impl AudioGraphFactory {
	/// Creates a standalone empty graph factory.
	///
	/// Use this constructor for isolated tests. Applications normally use
	/// [`Self::in_scope`] on their world scope instead.
	pub fn new() -> Self {
		Self {
			compiled_graphs: Factory::new(),
		}
	}

	/// Creates a graph factory that publishes through a shared message scope.
	///
	/// Use this during application setup so audio graph creation participates in
	/// unified message diagnostics. Next, install the audio worker's listener
	/// before calling [`Self::create`].
	pub fn in_scope(scope: &MessageScope) -> Self {
		Self {
			compiled_graphs: scope.factory(),
		}
	}

	/// Compiles and publishes a graph with a new lifecycle handle.
	///
	/// This commits each selector node on the selected path. Keep the graph and
	/// submit it again to play its next selection.
	///
	/// Send a [`crate::core::messaging::message::DeleteMessage`] for the returned handle to stop the graph.
	pub fn create(&self, graph: &mut AudioGraph) -> Handle {
		let handle = Handle::new();
		self.derive(handle, graph);
		handle
	}

	/// Compiles and publishes a replacement with an existing lifecycle handle.
	///
	/// This commits each selector node on the selected path.
	///
	/// Use this to replace a graph while preserving the identity returned by
	/// [`Self::create`].
	pub fn derive(&self, handle: Handle, graph: &mut AudioGraph) {
		let (compiled, selector_commits) = compile_for_factory(graph);
		self.compiled_graphs.derive(handle, compiled);
		graph.commit_selectors(&selector_commits);
	}

	pub(crate) fn listener(&self) -> DefaultListener<CreateMessage<CompiledAudioGraph>> {
		self.compiled_graphs.listener()
	}
}

/// Compiles an authored graph on its creating thread before the factory sends
/// any work to the audio worker.
fn compile_for_factory(graph: &mut AudioGraph) -> (CompiledAudioGraph, SelectorCommits) {
	graph.optimize();
	graph
		.compile_selection()
		.unwrap_or_else(|error| panic!("Audio graph was not created. The authored graph is invalid: {error}"))
}
