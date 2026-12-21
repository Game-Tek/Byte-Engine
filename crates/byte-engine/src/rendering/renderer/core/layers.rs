//! Reading the descriptor set layouts that scene pipelines and features declare, before the renderer builds them.

use super::*;
use crate::rendering::shaders::set_layout::{Layer, SetLayouts};

/// The `LayerCatalog` struct reads the layouts of every declared layer on a thread of its own, so building passes never
/// waits for the resource store.
#[derive(Default)]
pub(super) struct LayerCatalog {
	/// The layouts read so far, which passes create their sets from.
	pub(super) layouts: SetLayouts,
	/// The declared layers no read was started for.
	unread: Vec<Layer>,
	reading: Option<std::sync::mpsc::Receiver<Result<SetLayouts, String>>>,
	/// Whether a read failed. Nothing that needs the layouts is built from then on.
	failed: bool,
}

impl LayerCatalog {
	/// Adds the layers one scene pipeline or feature creates sets of.
	pub(super) fn declare(&mut self, layers: &[Layer]) {
		for layer in layers {
			if !self.layouts.contains(*layer) && !self.unread.contains(layer) {
				self.unread.push(*layer);
			}
		}
	}

	/// Reports whether every declared layer is read. Starts reading new ones from `resources`, and adopts what arrived.
	fn ready(&mut self, resources: Option<&EntityHandle<ResourceManager>>) -> bool {
		if let Some(reading) = &self.reading {
			match reading.try_recv() {
				Ok(read) => self.adopt(read),
				Err(std::sync::mpsc::TryRecvError::Empty) => return false,
				Err(std::sync::mpsc::TryRecvError::Disconnected) => self.adopt(Err(READER_GONE.to_string())),
			}
		}
		if !self.failed && !self.unread.is_empty() {
			self.start(resources);
		}
		!self.failed && self.reading.is_none()
	}

	/// Waits until every declared layer is read, and returns `false` when a read failed.
	fn wait(&mut self, resources: Option<&EntityHandle<ResourceManager>>) -> bool {
		while !self.ready(resources) {
			let Some(reading) = &self.reading else {
				return false;
			};
			let read = reading.recv().unwrap_or_else(|_| Err(READER_GONE.to_string()));
			self.adopt(read);
		}
		true
	}

	fn adopt(&mut self, read: Result<SetLayouts, String>) {
		self.reading = None;
		match read {
			Ok(layouts) => self.layouts.extend(layouts),
			Err(error) => {
				log::error!(
					"The render graph can't be built, so no frame draws. {error} Restart the application after the fix."
				);
				self.failed = true;
			}
		}
	}

	/// Starts reading the layers no read was started for.
	fn start(&mut self, resources: Option<&EntityHandle<ResourceManager>>) {
		let Some(resources) = resources.cloned() else {
			self.adopt(Err("The renderer has no resource manager to read descriptor set layouts from. The most likely cause is a renderer used without `Renderer::set_resource_manager`. Call it before opening a window.".to_string()));
			return;
		};
		let layers = std::mem::take(&mut self.unread);
		self.reading = Some(graph::read_in_background("Set Layouts", async move || {
			// The runtime runs nothing else, so the span covers only the read.
			let _span = debug_span!("Renderer::read_set_layouts", layers = layers.len()).entered();
			SetLayouts::read(&resources, layers).await
		}));
	}
}

/// The error of a read whose thread stopped before it answered.
const READER_GONE: &str = "Descriptor set layouts stopped being read. The most likely cause is a panic while reading the resource store, which the log shows.";

impl Renderer {
	/// Reports whether the layouts of every layer declared by scene pipelines and features are read, so passes can be
	/// built. Builds the scene pipelines that waited for them.
	pub(super) fn layouts_ready(&mut self) -> bool {
		let ready = self.layers.ready(self.resource_manager.as_ref());
		if ready {
			self.build_pipeline_managers();
		}
		ready
	}

	/// Waits for the layouts [`Self::layouts_ready`] reports, for a pipeline added to a sink that is already built.
	pub(super) fn wait_for_layouts(&mut self) -> bool {
		let ready = self.layers.wait(self.resource_manager.as_ref());
		if ready {
			self.build_pipeline_managers();
		}
		ready
	}

	/// Builds the scene pipelines added since the last call, whose layouts must all be read.
	fn build_pipeline_managers(&mut self) {
		for (_, pipeline_manager) in &mut self.pipeline_managers[self.built_pipeline_managers..] {
			let _span = debug_span!("Renderer::build_pipeline_manager", name = pipeline_manager.name()).entered();
			pipeline_manager.build(&mut self.context, &self.layers.layouts);
		}
		self.built_pipeline_managers = self.pipeline_managers.len();
	}

	/// Reports whether a sink with a camera can be built: its passes are planned and their layers are read.
	pub(super) fn scene_sinks_ready(&mut self) -> bool {
		// Both start here, so neither waits for the other.
		let planned = self.fusions_planned();
		self.layouts_ready() && planned
	}
}
