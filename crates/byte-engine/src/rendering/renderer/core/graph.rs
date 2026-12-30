//! Building each sink's render graph: render pass state, the scene background, registered features and pixel steps,
//! fusion planning, and the passes added after the scene.

use super::*;

/// Starts `read` on a thread of its own named `name`, so building the graph never waits for the resource store, and
/// returns where its answer arrives. The channel disconnects without one when `read` panics.
pub(super) fn read_in_background<T: Send + 'static>(
	name: &str,
	read: impl AsyncFnOnce() -> T + Send + 'static,
) -> std::sync::mpsc::Receiver<T> {
	let (sender, receiver) = std::sync::mpsc::channel();
	std::thread::Builder::new()
		.name(name.to_string())
		.spawn(move || {
			let runtime = compio::runtime::Runtime::new().expect(
				"Failed to create a background reader's runtime. The most likely cause is that the system ran out of file descriptors or threads. Close other applications, or raise the process's limits.",
			);
			// The renderer may have closed before the answer arrived.
			let _ = sender.send(runtime.block_on(read()));
		})
		.expect("Failed to start reading in the background. The most likely cause is that the process ran out of threads. Free some threads, or raise the process's thread limit.");
	receiver
}

impl Renderer {
	/// Changes the state of every registration named `name`, and with it the state of every pass they built.
	///
	/// Returns the number of registrations named `name`; `0` means that no registered feature uses it. Names come from
	/// [`RenderFeature::name`].
	pub fn set_render_pass_state(&mut self, name: &str, state: RenderPassState) -> usize {
		self.redraw_requested = true;
		set_render_pass_state(registration_states(&mut self.registrations), name, state)
	}

	/// Asserts that no sink has closed the render graph, so a registration for every sink still reaches every sink.
	pub(super) fn assert_graph_open(&self, what: &str) {
		assert!(
			self.graph.sinks.is_empty(),
			"Render graph is already closed. The most likely cause is that a {what} was registered after creating a window or render image. Register every pass before creating the first window or render image."
		);
	}

	/// Sets the scene background that every future sink's scene pipeline records between opaque and transparent
	/// surfaces, such as an atmosphere sky, and that may generate the environment each scene lights with.
	///
	/// Set it before creating a window. Its [`RenderFeature::name`] controls it like a post-scene pass. A later call
	/// replaces the feature an earlier one set, and returns the same id.
	pub fn set_scene_background<B: SceneBackground>(&mut self, background: B) -> RenderFeatureId<B> {
		self.assert_graph_open("scene background");
		let registration = registration(
			background.name(),
			SinkScope::All,
			RegistrationKind::Background(Box::new(InstalledSceneBackground::new(background))),
		);
		let index = match self.scene_background {
			Some(index) => {
				self.registrations[index] = registration;
				index
			}
			None => self.push_registration(registration),
		};
		self.scene_background = Some(index);
		RenderFeatureId::new(index)
	}

	/// Registers `feature`, which builds a pass for every sink `scope` names, and returns the id that reaches the
	/// feature with [`Self::render_feature_mut`].
	///
	/// A registration for [`SinkScope::All`] or [`SinkScope::Windows`] takes its place among the post-scene passes, in
	/// registration order, and must be made before the first window or render image is created: closing the graph at
	/// that boundary lets the renderer give the terminal pass the swapchain directly. A render image records the
	/// registrations for all sinks, and the last of those writes its image.
	///
	/// A registration for [`SinkScope::Window`] belongs to the one window created with that handle, which must have no
	/// camera. The window records its passes in the order they were registered, the last writing its swapchain, over
	/// black. Register every pass of a window before the frame after the window is created: that frame builds them and
	/// closes the window's graph.
	pub fn add_render_pass<F: RenderFeature>(&mut self, feature: F, scope: SinkScope) -> RenderFeatureId<F>
	where
		F::Pass: RenderPass<F>,
	{
		match scope {
			SinkScope::All | SinkScope::Windows => self.assert_graph_open("post-scene render pass"),
			SinkScope::Window(window) => {
				let built = self.sink_of(window).is_some_and(|sink_id| {
					matches!(
						self.graph.sinks[sink_id].as_ref().map(|entry| &entry.mode),
						Some(SinkMode::WindowGraph { built: true })
					)
				});
				assert!(
					!built,
					"Render graph of the window is already closed. The most likely cause is that a pass was registered for a window a frame after the window was created. Register every pass of a window right after creating it."
				);
			}
		}
		let index = self.push_registration(registration(
			feature.name(),
			scope,
			RegistrationKind::Pass(Box::new(Installed::new(feature))),
		));
		RenderFeatureId::new(index)
	}

	/// Registers `feature`, whose pass is a pixel step with its own pipeline `pipeline`, for every future sink.
	///
	/// Register every step before creating a window, like a post-scene pass, in the order of the other passes. When the
	/// first window opens, the renderer groups the steps registered one after another into runs: each run takes the
	/// longest fusion in the resource store whose steps are their pipelines, and records as one pass. The feature
	/// builds the step's resources for one sink; the step reads the run's incoming `main` and must not replace it. See
	/// [pixel steps and fusion](/docs/reference/rendering#pixel-steps-and-fusion).
	pub fn add_pixel_step<F: RenderFeature>(&mut self, pipeline: &'static str, feature: F) -> RenderFeatureId<F>
	where
		F::Pass: PixelStep<F>,
	{
		self.assert_graph_open("pixel step");
		let index = self.push_registration(registration(
			feature.name(),
			SinkScope::All,
			RegistrationKind::Step {
				pipeline,
				steps: Box::new(InstalledStep(Installed::new(feature))),
			},
		));
		RenderFeatureId::new(index)
	}

	/// Returns the feature `id` names, so application code can change state its passes read, such as the editor
	/// gizmo's.
	///
	/// Changing a feature does not request a frame by itself; the feature asks for one with
	/// [`RenderFeature::needs_frame`], or call [`Self::request_redraw`].
	pub fn render_feature_mut<F: 'static>(&mut self, id: RenderFeatureId<F>) -> &mut F {
		self.registrations[id.index].installed().feature_mut().downcast_mut().expect(
			"Render feature has another type. The most likely cause is a feature id from another renderer, or the id of a scene background a later call replaced with another type.",
		)
	}

	/// Adds `registration` after the others and returns its index.
	pub(super) fn push_registration(&mut self, registration: Registration) -> usize {
		self.registrations.push(registration);
		self.registrations.len() - 1
	}

	/// Starts reading the fusion catalog, once, when the render graph closes.
	///
	/// Without a resource manager, with `render.fusion` off, or when no two pixel steps are adjacent, every pixel step
	/// is planned to run alone at once without touching the resource store.
	pub(super) fn start_fusion_catalog(&mut self) {
		if !matches!(self.fusions, FusionCatalog::Unread) {
			return;
		}
		let registrations = self.post_scene_registrations();
		let Some(resources) = self
			.resource_manager
			.clone()
			.filter(|_| self.fusion_enabled && has_adjacent_steps(&registrations))
		else {
			self.fusions = FusionCatalog::Planned(plan(&registrations, &[]));
			return;
		};
		self.fusions = FusionCatalog::Loading(read_in_background("Fusion Catalog", async move || {
			load_fusions(&resources).await
		}));
	}

	/// Reports whether the fusion catalog is read and the passes are planned, adopting the catalog when it arrived.
	pub(super) fn fusions_planned(&mut self) -> bool {
		let FusionCatalog::Loading(receiver) = &self.fusions else {
			return matches!(self.fusions, FusionCatalog::Planned(_));
		};
		let fusions = match receiver.try_recv() {
			Ok(fusions) => fusions,
			Err(std::sync::mpsc::TryRecvError::Empty) => return false,
			Err(std::sync::mpsc::TryRecvError::Disconnected) => {
				log::error!(
					"The fusion catalog stopped before it was read. The most likely cause is a panic while reading the resource store, which the log shows. Every pixel step records on its own."
				);
				Vec::new()
			}
		};
		self.fusions = FusionCatalog::Planned(self.plan(&fusions));
		true
	}

	/// Lists post-scene registrations in order as `(index, step_pipeline_id)`.
	fn post_scene_registrations(&self) -> SmallVec<[(usize, Option<&'static str>); 16]> {
		(0..self.registrations.len())
			.filter(|index| self.registrations[*index].is_post_scene())
			.map(|index| match &self.registrations[index].kind {
				RegistrationKind::Step { pipeline, .. } => (index, Some(*pipeline)),
				RegistrationKind::Pass(_) | RegistrationKind::Background(_) => (index, None),
			})
			.collect()
	}

	/// Groups the registrations every sink with a camera records after its scene pipelines into the passes every such
	/// sink records, with `fusions`.
	pub(super) fn plan(&self, fusions: &[Fusion]) -> Vec<Planned> {
		let registrations = self.post_scene_registrations();
		plan(&registrations, fusions)
	}

	/// The sink of an open window without a camera that has passes registered and none built yet.
	pub(super) fn unbuilt_window_graph(&self) -> Option<SinkId> {
		self.graph.sinks.iter().enumerate().find_map(|(sink_id, entry)| {
			let entry = entry.as_ref()?;
			let SinkTarget::Window { handle, .. } = entry.target else {
				return None;
			};
			let unbuilt = matches!(entry.mode, SinkMode::WindowGraph { built: false })
				&& self
					.registrations
					.iter()
					.any(|registration| registration.scope == SinkScope::Window(handle));
			unbuilt.then_some(sink_id)
		})
	}

	/// Builds the passes registered for each open window without a camera, which closes those windows' graphs.
	pub(super) fn build_window_graphs(&mut self) {
		let mut built = false;
		while let Some(sink_id) = self.unbuilt_window_graph() {
			built = true;
			let window = self.graph.sinks[sink_id]
				.as_ref()
				.expect("Only open windows build graphs.")
				.target
				.handle();
			let passes = (0..self.registrations.len())
				.filter(|index| self.registrations[*index].scope == SinkScope::Window(window))
				.map(Planned::Pass)
				.collect::<SmallVec<[_; 4]>>();
			// A window without a camera has no scene, so there is a `main` only after a pass that replaces it.
			self.graph.add_sink_passes(&mut self.registrations, sink_id, &passes, false);
			if let Some(SinkMode::WindowGraph { built }) = self.graph.sinks[sink_id].as_mut().map(|entry| &mut entry.mode) {
				*built = true;
			}
		}
		if built {
			self.declare_render_passes();
		}
	}

	/// Declares a `render.pass.<name>` parameter for every registration, so adapters such as the console list the
	/// passes this application has.
	pub(super) fn declare_render_passes(&self) {
		declare_render_passes(
			&self.configuration,
			self.registrations
				.iter()
				.map(|registration| (registration.name, registration.state)),
		);
	}

	/// Instantiates all planned post-scene passes for a given sink.
	pub(super) fn add_post_scene_render_passes_for_sink(&mut self, sink_id: SinkId) {
		let FusionCatalog::Planned(planned) = &self.fusions else {
			unreachable!("Sinks initialize only after the fusion catalog is planned.");
		};
		// A render image leaves out the passes registered for windows alone, and its last remaining pass writes it.
		let image = matches!(
			self.graph.sinks[sink_id],
			Some(SinkEntry {
				target: SinkTarget::Image { .. },
				..
			})
		);
		let works = planned
			.iter()
			.filter(|entry| match entry {
				Planned::Pass(index) => !image || self.registrations[*index].scope == SinkScope::All,
				Planned::Run { .. } => true,
			})
			.collect::<SmallVec<[_; 16]>>();
		// The scene pipelines built before this, so a `main` here is the scene's.
		let scene_main = self.graph.render_targets.get("main", sink_id).is_some();
		let terminal = self.graph.add_sink_passes(&mut self.registrations, sink_id, works, scene_main);
		self.declare_render_passes();

		// A graph whose passes are all overlays, or that has none, has no terminal pass that can receive the final
		// target directly, so the scene's `main` is copied into it, under the overlays. A graph without a scene has no
		// scene color to copy, so presenting the acquired swapchain is the complete frame operation in that case.
		let final_target = self.graph.final_target(sink_id);
		if !terminal && scene_main {
			let mut builder = self.graph.sink_builder(sink_id, RenderNode::Presentation, MainPlace::Before);
			let source = builder.read_from("main");
			let copy = builder.bypass_copy(source, final_target);
			builder.record_node();
			self.graph.sinks[sink_id]
				.as_mut()
				.expect("Only open sinks build passes.")
				.tails
				.push(SinkTail::Presentation(copy));
		}

		// The debug views tile over everything, so their pass is the sink's last node.
		if self.graph.debug_view_settings.enabled {
			let mut builder = self.graph.sink_builder(sink_id, RenderNode::DebugView, MainPlace::Before);
			let pool = builder.debug_view_pool(ghi::AccessPolicies::READ);
			let present = DebugViewPresentPass::new(&mut builder, &pool, final_target.into());
			builder.record_node();
			self.graph.sinks[sink_id]
				.as_mut()
				.expect("Only open sinks build passes.")
				.tails
				.push(SinkTail::DebugView(present));
		}
	}
}

impl GraphState {
	/// Builds one node of a sink's graph doing `work` and adds it after the sink's other nodes; `place` says where the
	/// node stands relative to the sink's terminal node, which must write the final target.
	fn add_sink_pass(&mut self, registrations: &mut [Registration], sink_id: SinkId, place: MainPlace, work: &Planned) {
		let node_id = self.pass_nodes.len();
		// An overlay over the final target records after the node or copy that fills that target.
		let node = match place {
			MainPlace::Over => RenderNode::Over(node_id),
			MainPlace::Before | MainPlace::Terminal => RenderNode::Pass(node_id),
		};
		let mut builder = self.sink_builder(sink_id, node, place);
		let work = match work {
			Planned::Pass(index) => {
				registrations[*index].passes().create_pass(sink_id, &mut builder);
				NodeWork::Pass(*index)
			}
			Planned::Run { steps, pipeline } => {
				// The run's steps are distinct registrations in order, so each lends its steps at once.
				let mut installed = registrations
					.iter_mut()
					.enumerate()
					.filter(|(index, _)| steps.contains(index))
					.map(|(index, registration)| {
						let name = registration.name;
						(index, name, registration.steps())
					})
					.collect::<SmallVec<[_; 4]>>();
				NodeWork::Run(PixelRun::new(&mut builder, sink_id, &mut installed, pipeline))
			}
		};
		assert!(
			place != MainPlace::Terminal || builder.writes_final_output(),
			"Final render pass has no presentation output. The most likely cause is that it created or aliased an ordinary image instead of calling `RenderPassBuilder::create_main_render_target`."
		);
		builder.record_node();
		let reads = builder.read_targets();
		let writable_targets = builder.writable_targets();
		let main_copy = builder.take_main_copy();
		let stage_counters = builder.take_gpu_counters();
		let debug_views = builder.take_debug_views();
		// The upscaling pass marks its sink while it is built, so it and every later pass render at the output extent.
		let at_output = self.render_targets.is_output(sink_id);
		let name = work.name(registrations);
		let debug_views = self.register_debug_views(name, debug_views);
		self.adopt_stage_counters(stage_counters, sink_id);
		let counter = self.create_gpu_counter("pass", name, sink_id);
		self.pass_nodes.push(PassNode {
			terminal: place == MainPlace::Terminal,
			work,
			sink: sink_id,
			node,
			writable_targets,
			main_copy,
			counter,
			reads,
			debug_views,
			at_output,
		});
	}

	/// Builds `works` as the sink's post-scene nodes, in order, and returns whether one of them is terminal.
	/// `scene_main` says whether a scene pipeline of the sink wrote a `main`.
	pub(super) fn add_sink_passes<'w>(
		&mut self,
		registrations: &mut [Registration],
		sink_id: SinkId,
		works: impl IntoIterator<Item = &'w Planned, IntoIter: Clone>,
		scene_main: bool,
	) -> bool {
		let works = works.into_iter();
		let overlays = works
			.clone()
			.map(|work| match work {
				Planned::Pass(index) => registrations[*index].passes().draws_over(),
				// A run writes one replacement for `main`.
				Planned::Run { .. } => false,
			})
			.collect::<SmallVec<[_; 16]>>();
		let places = main_places(&overlays, scene_main);
		for (work, place) in works.zip(&places) {
			self.add_sink_pass(registrations, sink_id, *place, work);
		}
		places.contains(&MainPlace::Terminal)
	}
}
