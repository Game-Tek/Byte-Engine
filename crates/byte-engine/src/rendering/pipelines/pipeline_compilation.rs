//! Asynchronous pipeline compilation and frame-boundary publication.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

/// Stable key for a coalesced pipeline request; poll via [`PipelineManagerClient::get`] after frame-start publication.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PipelineRef(u64);

/// Specialized compute pipeline inputs; equal shader, constants, and push-constant ranges coalesce into one pipeline.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct SpecializedComputePipelineRequest {
	shader_id: String,
	specialization: Vec<ghi::resources::pipelines::SpecializationMapEntry>,
	push_constant_ranges: Vec<ghi::resources::pipelines::PushConstantRange>,
}

impl SpecializedComputePipelineRequest {
	/// Creates a request from the compute shader resource ID and the constants that specialize it.
	pub(crate) fn new(
		shader_id: impl Into<String>,
		specialization: Vec<ghi::resources::pipelines::SpecializationMapEntry>,
		push_constant_ranges: Vec<ghi::resources::pipelines::PushConstantRange>,
	) -> Self {
		Self {
			shader_id: shader_id.into(),
			specialization,
			push_constant_ranges,
		}
	}
}

/// Ray tracing pipeline inputs (raygen + ordered hit groups); adding groups compiles a new pipeline while reusing cached closest-hit shaders.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct RayTracingPipelineRequest {
	ray_generation: String,
	hit_groups: Vec<HitGroupShader>,
}

impl RayTracingPipelineRequest {
	/// Creates a request from the raygen shader ID and ordered hit-group closest-hit shaders.
	pub(crate) fn new(ray_generation: impl Into<String>, hit_groups: Vec<HitGroupShader>) -> Self {
		Self {
			ray_generation: ray_generation.into(),
			hit_groups,
		}
	}
}

/// Tile pipeline inputs (resource ID + ordered output formats); passes with matching output formats share one pipeline.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct TilePipelineRequest {
	pipeline_id: String,
	outputs: Vec<ghi::Formats>,
}

impl TilePipelineRequest {
	/// Creates a request from the tile pipeline resource ID and the formats of the outputs a pass binds.
	pub(crate) fn new(pipeline_id: impl Into<String>, outputs: Vec<ghi::Formats>) -> Self {
		Self {
			pipeline_id: pipeline_id.into(),
			outputs,
		}
	}
}

/// One ray tracing hit group's closest-hit shader and specialization constants; materials matching both share the group.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct HitGroupShader {
	/// The closest-hit shader's resource ID.
	pub(crate) shader_id: String,
	pub(crate) specialization: Vec<ghi::resources::pipelines::SpecializationMapEntry>,
}

/// The `PipelineState` enum reports the published state of a pipeline request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PipelineState {
	/// Compilation is queued or still running.
	Pending,
	/// Compilation succeeded and published this pipeline handle.
	Ready(ghi::PipelineHandle),
	/// Loading or compilation failed.
	Failed,
}

/// The `ComputePipeline` struct provides a compiled handle and its reflected dispatch contract.
pub(crate) struct ComputePipeline {
	pub(crate) handle: ghi::PipelineHandle,
	pub(crate) workgroup: utils::Extent,
	/// The descriptor set layouts the pipeline's shader declares, in the order it declares them.
	pub(crate) sets: Arc<[SetLayout]>,
}

/// Published tile pipeline, its reflected outputs, and how this platform dispatches it.
pub(crate) struct TilePipeline {
	pub(crate) handle: ghi::PipelineHandle,
	/// Declared descriptor set layouts in order (includes the output storage-image set on compute-fallback platforms).
	pub(crate) sets: Arc<[SetLayout]>,
	/// The shader's tile and outputs, in location order.
	pub(crate) interface: resource_management::resources::shading::material::TileInterface,
	pub(crate) native: NativeTile,
}

/// The `NativeTile` enum records how a published tile pipeline runs on the platform it was compiled for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum NativeTile {
	/// A tile function that a tile pass dispatches over the outputs, which are the pass's color attachments.
	TileFunction,
	/// Compute-fallback shader writing storage images in its sets; each `workgroup` covers one tile.
	Compute { workgroup: utils::Extent },
}

/// Read-locked view of published pipelines so callers inspect layouts or poll many states under one lock.
pub(crate) struct ComputePipelines<'a>(utils::sync::RwLockReadGuard<'a, HashMap<PipelineRef, PipelineEntry>>);

impl ComputePipelines<'_> {
	/// Returns the layout of the layer at the path `layer` that a published pipeline takes; see
	/// [`PipelineManagerClient::layout`].
	pub(crate) fn layout(&self, pipeline: PipelineRef, layer: &str) -> Option<SetLayout> {
		let sets = self.0.get(&pipeline)?.sets.as_ref()?;
		sets.iter().find(|set| set.interface().layout == layer).cloned()
	}

	/// Returns a published compute pipeline, or `None` while it is unavailable.
	pub(crate) fn get(&self, pipeline: PipelineRef) -> Option<&ComputePipeline> {
		self.0.get(&pipeline).and_then(|entry| entry.compute.as_ref())
	}

	/// Returns a published tile pipeline, or `None` while it is unavailable.
	pub(crate) fn tile(&self, pipeline: PipelineRef) -> Option<&TilePipeline> {
		self.0.get(&pipeline).and_then(|entry| entry.tile.as_ref())
	}

	/// Returns the state published for a pipeline, so a caller that polls many pipelines takes the lock once.
	pub(crate) fn state(&self, pipeline: PipelineRef) -> PipelineState {
		self.0.get(&pipeline).map_or(PipelineState::Failed, |entry| entry.state)
	}

	/// Returns a published pipeline handle, or `None` while it is unavailable.
	pub(crate) fn pipeline(&self, pipeline: PipelineRef) -> Option<ghi::PipelineHandle> {
		match self.state(pipeline) {
			PipelineState::Ready(handle) => Some(handle),
			PipelineState::Pending | PipelineState::Failed => None,
		}
	}
}

/// Non-blocking, cloneable client that coalesces identical pipeline requests before queuing compilation.
#[derive(Clone)]
pub struct PipelineManagerClient {
	shared: Arc<PipelineManagerShared>,
	requests: kanal::Sender<PipelineRequest>,
}

impl PipelineManagerClient {
	/// Requests a pipeline resource without waiting for storage or compilation.
	pub fn request_pipeline(&self, id: &str) -> PipelineRef {
		self.request(PipelineRequestKind::Resource {
			id: id.to_string(),
			shader: None,
			target: None,
		})
	}

	/// Requests raster pipeline `id` with its first attachment overridden to `target` (for sink-dependent formats).
	pub(crate) fn request_pipeline_for_target(&self, id: &str, target: ghi::Formats) -> PipelineRef {
		self.request(PipelineRequestKind::Resource {
			id: id.to_string(),
			shader: None,
			target: Some(target),
		})
	}

	/// Requests pipeline `id` with `shader` in place of a raster pipeline's fragment shader or a screen pipeline's shader
	/// (for bake-assembled shaders).
	pub(crate) fn request_pipeline_with_shader(&self, id: &str, shader: &str) -> PipelineRef {
		self.request(PipelineRequestKind::Resource {
			id: id.to_string(),
			shader: Some(shader.to_string()),
			target: None,
		})
	}

	/// Requests a specialized compute pipeline asynchronously; equal requests coalesce into one [`PipelineRef`].
	pub(crate) fn request_specialized_compute_pipeline(&self, request: SpecializedComputePipelineRequest) -> PipelineRef {
		self.request(PipelineRequestKind::SpecializedCompute(request))
	}

	/// Requests a ray tracing pipeline asynchronously; equal requests coalesce into one [`PipelineRef`].
	pub(crate) fn request_ray_tracing_pipeline(&self, request: RayTracingPipelineRequest) -> PipelineRef {
		self.request(PipelineRequestKind::RayTracing(request))
	}

	/// Requests a tile pipeline asynchronously; read the published result via [`ComputePipelines::tile`].
	pub(crate) fn request_tile_pipeline(&self, request: TilePipelineRequest) -> PipelineRef {
		self.request(PipelineRequestKind::Tile(request))
	}

	/// Returns the state published for a pipeline without draining worker results.
	pub fn get(&self, pipeline: PipelineRef) -> PipelineState {
		self.compute_pipelines().state(pipeline)
	}

	/// Returns the revision most recently published for a stable pipeline reference.
	pub(crate) fn revision(&self, pipeline: PipelineRef) -> u64 {
		self.shared
			.entries
			.read()
			.get(&pipeline)
			.map_or(0, |entry| entry.published_revision)
	}

	/// Recompiles pipelines rooted at a rebaked resource, clearing cached shaders so rebuilds read fresh bytes.
	pub(crate) fn resource_updated(&self, id: &str) {
		self.shared.shaders.lock().clear();
		let requests = {
			let mut entries = self.shared.entries.write();
			entries
				.iter_mut()
				.filter_map(|(key, entry)| {
					entry.kind.depends_on(id).then(|| {
						entry.requested_revision += 1;
						PipelineRequest {
							key: *key,
							revision: entry.requested_revision,
							kind: entry.kind.clone(),
						}
					})
				})
				.collect::<Vec<_>>()
		};

		for request in requests {
			if self.requests.send(request).is_err() {
				log::error!(
					"Pipeline rebuild request failed. The most likely cause is that every pipeline compilation server has stopped."
				);
			}
		}
	}

	/// Returns a published pipeline handle, or `None` while it is unavailable.
	pub fn pipeline(&self, pipeline: PipelineRef) -> Option<ghi::PipelineHandle> {
		match self.get(pipeline) {
			PipelineState::Ready(handle) => Some(handle),
			PipelineState::Pending | PipelineState::Failed => None,
		}
	}

	/// Returns merged descriptor set layouts across all stages of a published pipeline, or `None` if unavailable.
	pub fn sets(&self, pipeline: PipelineRef) -> Option<Arc<[SetLayout]>> {
		self.shared.entries.read().get(&pipeline).and_then(|entry| entry.sets.clone())
	}

	/// Returns the layout of the layer at the path `layer` that a pipeline's shaders take, or `None` before its shaders
	/// have been read or when none of them takes it.
	///
	/// Next, create the set with [`SetLayout::create_set`].
	pub fn layout(&self, pipeline: PipelineRef, layer: &str) -> Option<SetLayout> {
		self.compute_pipelines().layout(pipeline, layer)
	}

	/// Borrows the published compute pipelines and the metadata needed for descriptor adoption.
	///
	/// Keep the returned view short-lived: it holds a read lock on every pipeline entry that blocks
	/// [`PipelineManager::publish`] and new requests until it is dropped. Do not call other client methods while
	/// holding it.
	pub(crate) fn compute_pipelines(&self) -> ComputePipelines<'_> {
		ComputePipelines(self.shared.entries.read())
	}

	/// Coalesces a request before placing compilation work on the shared queue.
	fn request(&self, kind: PipelineRequestKind) -> PipelineRef {
		use std::hash::{Hash as _, Hasher as _};

		// The request kind is part of the hash, so resource and specialized requests never coalesce.
		let mut hasher = std::collections::hash_map::DefaultHasher::new();
		kind.hash(&mut hasher);
		let key = PipelineRef(hasher.finish());
		{
			let mut entries = self.shared.entries.write();
			if entries.contains_key(&key) {
				return key;
			}
			entries.insert(
				key,
				PipelineEntry {
					state: PipelineState::Pending,
					requested_revision: 0,
					published_revision: 0,
					kind: kind.clone(),
					compute: None,
					tile: None,
					sets: None,
				},
			);
		}

		if self.requests.send(PipelineRequest { key, revision: 0, kind }).is_err() {
			self.shared.entries.write().get_mut(&key).unwrap().state = PipelineState::Failed;
			log::error!(
				"Pipeline request failed. The most likely cause is that every pipeline compilation server has stopped."
			);
		}

		key
	}
}

/// Compiles pipeline requests on a detached GHI factory; run [`Self::run`] on a caller-owned thread.
pub struct PipelineManagerServer {
	factory: ghi::implementation::Factory,
	shared: Arc<PipelineManagerShared>,
	/// Cached factory shader handles keyed by ID; reused only while the shared `PreparedShader` Arc matches.
	shaders: HashMap<String, (Arc<PreparedShader>, ghi::ShaderHandle)>,
	requests: kanal::AsyncReceiver<PipelineRequest>,
	completions: kanal::Sender<PipelineCompletion>,
}

impl PipelineManagerServer {
	/// Publishes a pipeline's descriptor set layouts as soon as its shaders are read, before native GPU pipeline
	/// compilation finishes, so passes waiting only for layouts can build immediately.
	fn publish_sets(&self, key: PipelineRef, revision: u64, sets: &Arc<[SetLayout]>) {
		let mut entries = self.shared.entries.write();
		if let Some(entry) = entries.get_mut(&key).filter(|entry| entry.requested_revision == revision) {
			entry.sets = Some(sets.clone());
		}
	}

	/// Compiles requests with shaders and pipelines read from `resources` until every client sender is dropped.
	///
	/// Pass `refreshes` when something recompiles the pipelines whose resources a rebake replaces, such as the proof
	/// [`crate::rendering::renderer::Renderer::set_resource_manager`] returns. The server then compiles from stored
	/// pipelines and shaders while their fresh bakes run. Without it, each compilation waits for current resources.
	pub async fn run(
		mut self,
		resources: crate::core::EntityHandle<resource_management::ResourceManager>,
		refreshes: Option<resource_management::resource::Refreshes>,
	) {
		let resources = resources.requests(refreshes);
		while let Ok(PipelineRequest { key, revision, kind }) = self.requests.recv().await {
			let result = match kind {
				PipelineRequestKind::Resource { id, shader, target } => {
					self.compile_resource_pipeline(resources, key, revision, &id, shader.as_deref(), target)
						.await
				}
				PipelineRequestKind::SpecializedCompute(request) => {
					self.compile_specialized_compute_pipeline(resources, key, revision, request)
						.await
				}
				PipelineRequestKind::RayTracing(request) => self.compile_ray_tracing_pipeline(resources, request).await,
				PipelineRequestKind::Tile(request) => self.compile_tile_pipeline(resources, request).await,
			};
			if self.completions.send(PipelineCompletion { key, revision, result }).is_err() {
				break;
			}
		}
	}

	/// Loads a pipeline's dependency graph and compiles it, optionally overriding its shader or first attachment format.
	async fn compile_resource_pipeline(
		&mut self,
		resources: resource_management::resource::Requests<'_>,
		key: PipelineRef,
		revision: u64,
		id: &str,
		shader_override: Option<&str>,
		target: Option<ghi::Formats>,
	) -> Result<(DetachedPipeline, Arc<[SetLayout]>), String> {
		use ghi::{Device as _, resources::pipelines::raster};
		use resource_management::resources::shading::pipeline::{CullMode, FaceWinding, FillMode, PipelineKind, RasterPipeline};

		let pipeline: resource_management::Reference<resource_management::resources::shading::pipeline::Pipeline> =
			resources.request(id).await.map_err(|_| {
				format!(
					"Pipeline resource '{id}' could not be loaded. The most likely cause is that the pipeline asset was not baked."
				)
			})?;
		let pipeline = pipeline.resource();
		let push_constants = match &pipeline.kind {
			PipelineKind::Compute { push_constants, .. }
			| PipelineKind::Tile { push_constants, .. }
			| PipelineKind::Fused { push_constants, .. } => push_constants,
			PipelineKind::Raster(raster_pipeline) => &raster_pipeline.push_constants,
			PipelineKind::Screen(screen_pipeline) => &screen_pipeline.push_constants,
		};
		let ranges = push_constants
			.iter()
			.map(|range| ghi::resources::pipelines::PushConstantRange::new(range.offset, range.size))
			.collect::<Vec<_>>();
		match &pipeline.kind {
			PipelineKind::Tile { .. } | PipelineKind::Fused { .. } => Err(format!(
				"Tile pipeline '{id}' was requested without its outputs' formats. The most likely cause is a tile pipeline passed to a compute or raster pass. Record it with a `simple_tile` pass, which requests it for the formats of the images it binds."
			)),
			PipelineKind::Compute { shader, .. } => {
				let prepared = shared_shader(&self.shared, resources, shader, false).await?;
				self.publish_sets(key, revision, &prepared.sets);
				let (pipeline, workgroup) = self.compile_compute(&prepared, &ranges, &[], &pipeline.name)?;
				Ok((DetachedPipeline::Compute { pipeline, workgroup }, prepared.sets.clone()))
			}
			PipelineKind::Raster(raster_pipeline) => {
				let RasterPipeline {
					shaders,
					vertex_elements,
					face_winding,
					cull_mode,
					fill_mode,
					topology,
					depth_write,
					depth_compare,
					..
				} = raster_pipeline.as_ref();
				// Prepare all shaders concurrently before adopting handles in descriptor order.
				let mut prepared = utils::r#async::try_join_all(
					shaders
						.iter()
						.map(|shader| shared_shader(&self.shared, resources, shader, false)),
				)
				.await?;
				// A fragment shader the request names takes the place of the one the pipeline lists.
				if let Some(fragment) = shader_override {
					let fragment = shared_shader(&self.shared, resources, fragment, false).await?;
					if !matches!(fragment.stage, ghi::ShaderTypes::Fragment) {
						return Err(format!(
							"Raster pipeline '{id}' was requested with shader '{}' as its fragment shader, which is another stage. The most likely cause is an assembled shader baked with the wrong generation settings. Bake it with the `Fragment` stage.",
							fragment.id
						));
					}
					prepared.retain(|shader| !matches!(shader.stage, ghi::ShaderTypes::Fragment));
					prepared.push(fragment);
				}
				let sets = SetLayout::merged(prepared.iter().flat_map(|shader| shader.sets.iter()));
				self.publish_sets(key, revision, &sets);
				let loaded = prepared
					.iter()
					.map(|shader| self.adopt_shader(shader))
					.collect::<Result<Vec<_>, _>>()?;
				let parameters = prepared
					.iter()
					.zip(&loaded)
					.map(|(shader, handle)| shader.parameter(handle))
					.collect::<Vec<_>>();
				let vertices = vertex_elements
					.iter()
					.map(|element| {
						ghi::resources::pipelines::VertexElement::new(&element.name, data_type(element.format), element.binding)
					})
					.collect::<Vec<_>>();
				let targets = attachments(&raster_pipeline.attachments, target);
				let builder = raster::Builder::new(&ranges, &vertices, &parameters, &targets)
					.name(&pipeline.name)
					.face_winding(match face_winding {
						FaceWinding::Clockwise => raster::FaceWinding::Clockwise,
						FaceWinding::CounterClockwise => raster::FaceWinding::CounterClockwise,
					})
					.cull_mode(match cull_mode {
						CullMode::None => raster::CullMode::None,
						CullMode::Front => raster::CullMode::Front,
						CullMode::Back => raster::CullMode::Back,
					})
					.fill_mode(match fill_mode {
						FillMode::Solid => raster::FillMode::Solid,
						FillMode::Wireframe => raster::FillMode::Wireframe,
					})
					.topology(match topology {
						resource_management::resources::shading::pipeline::PrimitiveTopology::TriangleList => {
							raster::PrimitiveTopology::TriangleList
						}
						resource_management::resources::shading::pipeline::PrimitiveTopology::LineList => {
							raster::PrimitiveTopology::LineList
						}
					})
					.depth_write(*depth_write)
					.depth_compare(depth_compare_to_ghi(*depth_compare));
				Ok((DetachedPipeline::Raster(self.factory.create_raster_pipeline(builder)), sets))
			}
			PipelineKind::Screen(screen_pipeline) => {
				let shader = shader_override
					.or(screen_pipeline.shader.as_ref().map(|shader| shader.as_str()))
					.ok_or_else(|| {
						format!(
							"Screen pipeline '{id}' was requested without a shader. The most likely cause is a pipeline whose shader the renderer assembles, requested by ID alone. Name the shader in the pipeline's `shader` field or in the request."
						)
					})?;
				let prepared = shared_shader(&self.shared, resources, shader, false).await?;
				if !matches!(prepared.stage, ghi::ShaderTypes::Screen) {
					return Err(format!(
						"Screen pipeline '{id}' was requested with shader '{shader}', which is another stage. The most likely cause is an assembled shader baked with the wrong generation settings. Bake it with the `Screen` stage."
					));
				}
				self.publish_sets(key, revision, &prepared.sets);
				let handle = self.adopt_shader(&prepared)?;
				let targets = attachments(&screen_pipeline.attachments, target);
				let builder = ghi::resources::pipelines::screen::Builder::new(&ranges, prepared.parameter(&handle), &targets)
					.name(&pipeline.name)
					.depth_write(screen_pipeline.depth_write)
					.depth_compare(depth_compare_to_ghi(screen_pipeline.depth_compare));
				Ok((
					DetachedPipeline::Raster(self.factory.create_screen_pipeline(builder)),
					prepared.sets.clone(),
				))
			}
		}
	}

	/// Creates a specialized detached compute pipeline from its shader and constants.
	async fn compile_specialized_compute_pipeline(
		&mut self,
		resources: resource_management::resource::Requests<'_>,
		key: PipelineRef,
		revision: u64,
		request: SpecializedComputePipelineRequest,
	) -> Result<(DetachedPipeline, Arc<[SetLayout]>), String> {
		let SpecializedComputePipelineRequest {
			shader_id,
			specialization,
			push_constant_ranges,
		} = request;
		let prepared = shared_shader(&self.shared, resources, &shader_id, !specialization.is_empty()).await?;
		if !matches!(prepared.stage, ghi::ShaderTypes::Compute) {
			return Err(format!(
				"Specialized compute pipeline uses non-compute shader '{shader_id}'. The most likely cause is that the material variant references the wrong shader stage."
			));
		}
		self.publish_sets(key, revision, &prepared.sets);
		let (pipeline, workgroup) = self.compile_compute(&prepared, &push_constant_ranges, &specialization, &shader_id)?;
		Ok((DetachedPipeline::Compute { pipeline, workgroup }, prepared.sets.clone()))
	}

	/// Creates a detached ray tracing pipeline from its ray generation shader and the closest hit of each hit group.
	async fn compile_ray_tracing_pipeline(
		&mut self,
		resources: resource_management::resource::Requests<'_>,
		request: RayTracingPipelineRequest,
	) -> Result<(DetachedPipeline, Arc<[SetLayout]>), String> {
		use ghi::Device as _;

		let RayTracingPipelineRequest {
			ray_generation,
			hit_groups,
		} = request;
		// Shader reads are independent of mutable GHI state, so every shader is prepared before any is adopted.
		let shader_requests = std::iter::once((ray_generation.as_str(), false)).chain(
			hit_groups
				.iter()
				.map(|group| (group.shader_id.as_str(), !group.specialization.is_empty())),
		);
		let prepared = utils::r#async::try_join_all(
			shader_requests.map(|(id, load_variants)| shared_shader(&self.shared, resources, id, load_variants)),
		)
		.await?;
		let (prepared_ray_generation, prepared_hits) = prepared
			.split_first()
			.expect("The prepared shaders start with the ray generation shader.");
		let wrong_stage = |id: &str, stage: &str| {
			format!(
				"Ray tracing pipeline shader '{id}' is not a {stage} shader. The most likely cause is that the shader's `.besl.bead` file names another stage. Set its `stage` to `{stage}`."
			)
		};
		if !matches!(prepared_ray_generation.stage, ghi::ShaderTypes::RayGen) {
			return Err(wrong_stage(&ray_generation, "RayGeneration"));
		}
		if let Some(hit) = prepared_hits
			.iter()
			.find(|hit| !matches!(hit.stage, ghi::ShaderTypes::ClosestHit))
		{
			return Err(wrong_stage(&hit.id, "ClosestHit"));
		}
		check_ray_payloads(
			(&ray_generation, prepared_ray_generation.ray_payload.as_ref()),
			prepared_hits.iter().map(|hit| (hit.id.as_str(), hit.ray_payload.as_ref())),
		)?;

		let ray_generation_handle = self.adopt_shader(prepared_ray_generation)?;
		let hit_handles = prepared_hits
			.iter()
			.map(|hit| self.adopt_shader(hit))
			.collect::<Result<Vec<_>, _>>()?;
		let hit_parameters = prepared_hits
			.iter()
			.zip(&hit_handles)
			.zip(&hit_groups)
			.map(|((hit, handle), group)| hit.parameter(handle).with_specialization_map(&group.specialization))
			.collect::<Vec<_>>();
		let builder = ghi::resources::pipelines::ray_tracing::Builder::new(
			&[],
			prepared_ray_generation.parameter(&ray_generation_handle),
			&hit_parameters,
		)
		.name(&ray_generation);

		// Every closest hit's sets are a prefix of the ray generation shader's.
		Ok((
			DetachedPipeline::RayTracing(self.factory.create_ray_tracing_pipeline(builder)),
			prepared_ray_generation.sets.clone(),
		))
	}

	/// Compiles a tile pipeline as a native tile function or its compute fallback, matching how the shader was baked.
	async fn compile_tile_pipeline(
		&mut self,
		resources: resource_management::resource::Requests<'_>,
		request: TilePipelineRequest,
	) -> Result<(DetachedPipeline, Arc<[SetLayout]>), String> {
		use ghi::Device as _;
		use resource_management::resources::shading::pipeline::PipelineKind;

		let TilePipelineRequest {
			pipeline_id: id,
			outputs,
		} = request;
		let pipeline: resource_management::Reference<resource_management::resources::shading::pipeline::Pipeline> =
			resources.request(&id).await.map_err(|_| {
				format!(
					"Pipeline resource '{id}' could not be loaded. The most likely cause is that the pipeline asset was not baked."
				)
			})?;
		let pipeline = pipeline.resource();
		let (PipelineKind::Tile { shader, push_constants }
		| PipelineKind::Fused {
			shader, push_constants, ..
		}) = &pipeline.kind
		else {
			return Err(format!(
				"Pipeline '{id}' is not a tile pipeline. The most likely cause is a compute pipeline asset passed to a `simple_tile` pass. Set the pipeline's `type` to `tile` and its shader's `stage` to `Tile`."
			));
		};
		let ranges = push_constants
			.iter()
			.map(|range| ghi::resources::pipelines::PushConstantRange::new(range.offset, range.size))
			.collect::<Vec<_>>();
		let prepared = shared_shader(&self.shared, resources, shader, false).await?;
		let interface = prepared.tile.clone().ok_or_else(|| {
			format!(
				"Tile pipeline '{id}' runs shader '{shader}', which is not a `Tile` stage shader. The most likely cause is a compute shader left at `\"stage\": \"Compute\"` in its `.besl.bead` file. Set its stage to `Tile` and declare its results as `output` declarations."
			)
		})?;
		if interface.outputs.len() != outputs.len() {
			return Err(format!(
				"Tile pipeline '{id}' was requested for {} outputs, and its shader writes {}. The most likely cause is a pass that binds too few or too many outputs. Bind one image to each `output` the shader declares.",
				outputs.len(),
				interface.outputs.len(),
			));
		}

		// Dispatch as native tile function where baked as one, else compute fallback.
		if matches!(prepared.stage, ghi::ShaderTypes::Tile) {
			let handle = self.adopt_shader(&prepared)?;
			let builder =
				ghi::resources::pipelines::tile::Builder::new(&ranges, prepared.parameter(&handle), &outputs, interface.size)
					.threadgroup_memory(&interface.threadgroup_memory)
					.name(&pipeline.name);
			let pipeline = self.factory.create_tile_pipeline(builder);
			return Ok((DetachedPipeline::Tile { pipeline, interface }, prepared.sets.clone()));
		}
		let (pipeline, workgroup) = self.compile_compute(&prepared, &ranges, &[], &pipeline.name)?;
		let pipeline = DetachedPipeline::TileCompute {
			pipeline,
			workgroup,
			interface,
		};
		Ok((pipeline, prepared.sets.clone()))
	}

	/// Creates a detached compute pipeline from a prepared shader and returns it with its workgroup size.
	fn compile_compute(
		&mut self,
		prepared: &Arc<PreparedShader>,
		push_constant_ranges: &[ghi::resources::pipelines::PushConstantRange],
		specialization: &[ghi::resources::pipelines::SpecializationMapEntry],
		name: &str,
	) -> Result<(ghi::factory::ComputePipeline, utils::Extent), String> {
		use ghi::Device as _;

		let workgroup = prepared.workgroup.ok_or_else(|| {
			format!(
				"Compute shader '{}' has no workgroup size. The most likely cause is missing shader workgroup metadata. Rebake the shader.",
				prepared.id
			)
		})?;
		let shader = self.adopt_shader(prepared)?;
		let shader = prepared.parameter(&shader).with_specialization_map(specialization);
		let builder = ghi::resources::pipelines::compute::Builder::new(push_constant_ranges, shader).name(name);
		Ok((self.factory.create_compute_pipeline(builder), workgroup))
	}

	/// Returns this factory's shader handle for a prepared shader, creating the native shader only once.
	fn adopt_shader(&mut self, prepared: &Arc<PreparedShader>) -> Result<ghi::ShaderHandle, String> {
		use ghi::Device as _;

		if let Some((adopted, handle)) = self.shaders.get(&prepared.id)
			&& Arc::ptr_eq(adopted, prepared)
		{
			return Ok(*handle);
		}
		// Only a DXIL shader has variants; see `dxil_variants`.
		let variants = prepared.variants.as_ref().map_or_else(Vec::new, |variants| {
			variants
				.variants
				.iter()
				.map(|(map, range)| (map.as_slice(), &variants.backing.as_slice()[range.clone()]))
				.collect()
		});
		let source = shader_artifact_source(
			&prepared.artifact,
			prepared.workgroup,
			prepared.backing.as_slice(),
			prepared.hash,
			&variants,
		)?;
		let handle = self
			.factory
			.create_shader(
				Some(&prepared.id),
				source,
				prepared.stage,
				// Each set declares its whole layout, with the resources this shader reaches marked as used.
				prepared
					.sets
					.iter()
					.map(|set| ghi::ShaderDescriptorSet::with_used(set.layout().clone(), set.interface().used)),
			)
			.map_err(|_| {
				format!(
					"Shader '{}' could not be created. The most likely cause is an incompatible persisted interface.",
					prepared.id
				)
			})?;
		self.shaders.insert(prepared.id.clone(), (Arc::clone(prepared), handle));
		Ok(handle)
	}
}

/// Rejects closest-hit shaders whose reflected payload differs from `ray_generation`, since Metal links mismatches silently.
fn check_ray_payloads<'a>(
	ray_generation: (&str, Option<&RayPayload>),
	hits: impl IntoIterator<Item = (&'a str, Option<&'a RayPayload>)>,
) -> Result<(), String> {
	let layout = |payload: Option<&RayPayload>| payload.map(|payload| payload.layout_hash);
	let Some((hit, payload)) = hits
		.into_iter()
		.find(|(_, payload)| layout(*payload) != layout(ray_generation.1))
	else {
		return Ok(());
	};
	let name = |payload: Option<&RayPayload>| {
		payload.map_or_else(
			|| "no payload".to_owned(),
			|payload| format!("the payload `{}`", payload.name),
		)
	};
	Err(format!(
		"Closest-hit shader '{hit}' takes {}, but ray generation shader '{}' passes {}. The most likely cause is that the shaders declare their payload structs apart, or were baked against different versions of the layer that declares it. Declare the payload once, in a module both shaders use, and rebake them.",
		name(payload),
		ray_generation.0,
		name(ray_generation.1)
	))
}

/// Immutable resource-owned shader inputs shared across compilation servers via [`shared_shader`].
struct PreparedShader {
	id: String,
	stage: ghi::ShaderTypes,
	artifact: resource_management::resources::shading::material::ShaderArtifact,
	workgroup: Option<utils::Extent>,
	/// The descriptor set layouts the shader declares, in the order it declares them.
	sets: Arc<[SetLayout]>,
	backing: resource_management::resource::reader::ResourceReaderBacking,
	/// Content hash so GHI's pipeline cache can identify the shader without re-reading its bytes.
	hash: u64,
	/// The payload the shader passes through ray tracing, or `None` for a shader outside ray tracing pipelines.
	ray_payload: Option<RayPayload>,
	/// The tile and outputs of a `Tile` stage shader, `None` for every other stage.
	tile: Option<resource_management::resources::shading::material::TileInterface>,
	/// The shader's DX12 specializations, for a DXIL shader that material variants specialize; see [`dxil_variants`].
	variants: Option<DxilVariants>,
}

/// Pre-specialized DXIL bytecode variants; DX12 lacks runtime specialization constants so [`dxil_variants`] loads them up front.
struct DxilVariants {
	/// Each variant's specialization map and the byte range of its DXIL in `backing`.
	variants: Vec<(Vec<ghi::resources::pipelines::SpecializationMapEntry>, std::ops::Range<usize>)>,
	backing: resource_management::resource::reader::ResourceReaderBacking,
}

impl PreparedShader {
	/// Returns the shader parameter for `handle`, lending mapped SPIR-V bytes so GHI only reads disk on cache miss.
	fn parameter<'a>(&'a self, handle: &'a ghi::ShaderHandle) -> ghi::ShaderParameter<'a> {
		use resource_management::resources::shading::material::ShaderArtifact;

		let parameter = ghi::ShaderParameter::new(handle, self.stage);
		match self.artifact {
			ShaderArtifact::Spirv => parameter.with_code(self.backing.as_slice()),
			_ => parameter,
		}
	}
}

/// The `ShaderPreparation` type is one shader's pending or finished preparation, shared by every compilation server.
type ShaderPreparation = announcement::Announcement<Result<Arc<PreparedShader>, String>>;

/// Deduplicates shader loads across compilation servers; concurrent callers wait on the first, and rebakes clear the cache.
async fn shared_shader(
	shared: &PipelineManagerShared,
	resources: resource_management::resource::Requests<'_>,
	id: &str,
	load_variants: bool,
) -> Result<Arc<PreparedShader>, String> {
	let key = (id.to_owned(), load_variants);
	let role = {
		let mut shaders = shared.shaders.lock();
		match shaders.get(&key) {
			Some(preparation) => Err(preparation.listener()),
			None => {
				let (announcer, preparation) = ShaderPreparation::new();
				shaders.insert(key, preparation);
				Ok(announcer)
			}
		}
	};

	match role {
		Err(listener) => listener.listen().await.map_err(|_| {
			format!(
				"Shader '{id}' preparation stopped before it finished. The most likely cause is that the compilation server preparing it shut down."
			)
		})?,
		Ok(announcer) => {
			let result = prepare_shader(resources, id, load_variants).await.map(Arc::new);
			let _ = announcer.announce(result.clone());
			result
		}
	}
}

/// Converts a persisted pipeline's attachments. A `target` format takes the place of the first attachment's.
fn attachments(
	attachments: &[resource_management::resources::shading::pipeline::Attachment],
	target: Option<ghi::Formats>,
) -> Vec<ghi::resources::pipelines::raster::AttachmentDescriptor> {
	attachments
		.iter()
		.enumerate()
		.map(|(index, value)| attachment(value, target.filter(|_| index == 0)))
		.collect()
}

/// Converts a persisted depth comparison into its GHI comparison.
fn depth_compare_to_ghi(
	compare: resource_management::resources::shading::pipeline::DepthCompare,
) -> ghi::resources::pipelines::raster::DepthCompare {
	use ghi::resources::pipelines::raster::DepthCompare;
	use resource_management::resources::shading::pipeline::DepthCompare as Persisted;

	match compare {
		Persisted::GreaterEqual => DepthCompare::GreaterEqual,
		Persisted::Equal => DepthCompare::Equal,
		Persisted::NotEqual => DepthCompare::NotEqual,
		Persisted::Greater => DepthCompare::Greater,
		Persisted::Always => DepthCompare::Always,
	}
}

/// Converts one persisted shader stage into its GHI stage.
fn shader_type_to_ghi(stage: resource_management::types::ShaderTypes) -> ghi::ShaderTypes {
	match stage {
		resource_management::types::ShaderTypes::Vertex => ghi::ShaderTypes::Vertex,
		resource_management::types::ShaderTypes::Fragment => ghi::ShaderTypes::Fragment,
		resource_management::types::ShaderTypes::Screen => ghi::ShaderTypes::Screen,
		resource_management::types::ShaderTypes::Compute => ghi::ShaderTypes::Compute,
		resource_management::types::ShaderTypes::Task => ghi::ShaderTypes::Task,
		resource_management::types::ShaderTypes::Mesh => ghi::ShaderTypes::Mesh,
		resource_management::types::ShaderTypes::RayGen => ghi::ShaderTypes::RayGen,
		resource_management::types::ShaderTypes::ClosestHit => ghi::ShaderTypes::ClosestHit,
		resource_management::types::ShaderTypes::Tile => ghi::ShaderTypes::Tile,
	}
}

/// Borrows persisted shader bytes as a GHI source (`variants` is used only for DXIL specializations).
fn shader_artifact_source<'a>(
	artifact: &'a resource_management::resources::shading::material::ShaderArtifact,
	workgroup_size: Option<utils::Extent>,
	bytes: &'a [u8],
	hash: u64,
	variants: &'a [(&'a [ghi::resources::pipelines::SpecializationMapEntry], &'a [u8])],
) -> Result<ghi::resources::shader::Sources<'a>, String> {
	use resource_management::resources::shading::material::ShaderArtifact;

	let text = |language: &str| {
		std::str::from_utf8(bytes).map_err(|_| {
			format!("Failed to read baked {language} shader. The most likely cause is invalid UTF-8 shader bytes.")
		})
	};
	match artifact {
		// The key lets GHI skip the bytes for shaders its pipeline cache knows; see `PreparedShader::parameter`.
		ShaderArtifact::Spirv => Ok(ghi::resources::shader::Sources::KeyedSPIRV { key: hash, code: bytes }),
		ShaderArtifact::Dxil => Ok(ghi::resources::shader::Sources::DXIL { code: bytes, variants }),
		ShaderArtifact::Hlsl { entry_point } => Ok(ghi::resources::shader::Sources::HLSL {
			source: text("HLSL")?,
			entry_point,
		}),
		ShaderArtifact::Msl { entry_point } => Ok(ghi::resources::shader::Sources::MTL {
			source: text("MSL")?,
			entry_point,
		}),
		ShaderArtifact::Mtlb { entry_point } => Ok(ghi::resources::shader::Sources::MTLB {
			binary: bytes,
			entry_point,
			threadgroup_size: workgroup_size,
		}),
	}
}

/// Loads one shader resource without borrowing mutable GHI factory state.
async fn prepare_shader(
	resources: resource_management::resource::Requests<'_>,
	id: &str,
	load_variants: bool,
) -> Result<PreparedShader, String> {
	let mut shader: resource_management::Reference<resource_management::resources::shading::material::Shader> = resources
		.request(id)
		.await
		.map_err(|error| format!("Could not load shader '{id}'. {error}"))?;
	let resource = shader.resource();
	let stage = shader_type_to_ghi(resource.stage);
	let tile = resource.interface.tile.clone();
	let artifact = resource.artifact.clone();
	let workgroup = resource
		.interface
		.workgroup_size
		.map(|(width, height, depth)| utils::Extent::new(width, height, depth));
	let sets = resource.interface.sets.iter().map(SetLayout::new).collect();
	let ray_payload = resource.interface.ray_payload.clone();
	let hash = shader.hash();
	let backing = shader.consume_reader().into_backing_storage().await.map_err(|_| {
		format!("Shader bytes for '{id}' could not be loaded. The most likely cause is an unsupported resource reader.")
	})?;
	// Validate persisted source metadata before mutable GHI adoption begins.
	let _ = shader_artifact_source(&artifact, workgroup, backing.as_slice(), hash, &[])?;
	// Only DXIL pre-bakes variants, and only pipelines with specialization constants consume them.
	// Skipping `SHADER_VARIANTS` for unspecialized pipelines also avoids pulling the store-wide variant index into
	// offline bakes (such as impostor bakes), which would otherwise create a dependency cycle with baked variants.
	let variants = if load_variants
		&& matches!(
			artifact,
			resource_management::resources::shading::material::ShaderArtifact::Dxil
		) {
		dxil_variants(resources.manager(), id).await?
	} else {
		None
	};
	Ok(PreparedShader {
		id: id.to_string(),
		stage,
		artifact,
		workgroup,
		sets,
		backing,
		hash,
		ray_payload,
		tile,
		variants,
	})
}

/// Loads pre-baked DXIL variants for `id` if listed in [`SHADER_VARIANTS`](resource_management::asset::handler::implementations::shaders::bema::SHADER_VARIANTS), avoiding extra requests otherwise.
async fn dxil_variants(resources: &resource_management::ResourceManager, id: &str) -> Result<Option<DxilVariants>, String> {
	use resource_management::asset::handler::implementations::shaders::bema::{SHADER_VARIANTS, shader_variants_id};
	use resource_management::resources::shading::material::{ShaderVariants, SpecializedShaders};

	let Ok(specialized) = resources.request::<SpecializedShaders>(SHADER_VARIANTS).await else {
		return Ok(None);
	};
	if specialized
		.resource()
		.shaders
		.binary_search_by(|shader| shader.as_str().cmp(id))
		.is_err()
	{
		return Ok(None);
	}
	let variants_id = shader_variants_id(id);
	let mut stored: resource_management::Reference<ShaderVariants> = resources
		.request(&variants_id)
		.await
		.map_err(|error| format!("Could not load the DX12 variants of shader '{id}'. {error}"))?;
	let variants = stored
		.resource()
		.variants
		.iter()
		.map(|variant| {
			let start = variant.offset as usize;
			(
				variant.constants.iter().map(specialization_entry).collect(),
				start..start + variant.size as usize,
			)
		})
		.collect();
	let backing = stored.consume_reader().into_backing_storage().await.map_err(|_| {
		format!(
			"The DX12 variants of shader '{id}' could not be loaded. The most likely cause is an unsupported resource reader for '{variants_id}'."
		)
	})?;
	Ok(Some(DxilVariants { variants, backing }))
}

/// Converts a shader specialization constant into a GHI entry so runtime pipelines and DX12 variant maps match.
pub(crate) fn specialization_entry(
	constant: &resource_management::resources::shading::material::SpecializationConstant,
) -> ghi::resources::pipelines::SpecializationMapEntry {
	use ghi::resources::pipelines::SpecializationMapEntry;
	use resource_management::resources::shading::material::SpecializationValue;

	let float = f32::from_bits;
	match constant.value {
		SpecializationValue::Bool(value) => SpecializationMapEntry::new(constant.id, value),
		SpecializationValue::U32(value) => SpecializationMapEntry::new(constant.id, value),
		SpecializationValue::F32(bits) => SpecializationMapEntry::new(constant.id, float(bits)),
		SpecializationValue::Vec3f(bits) => SpecializationMapEntry::new(constant.id, ghi::pod::Vec3f::from(bits.map(float))),
		SpecializationValue::Vec4f(bits) => SpecializationMapEntry::new(constant.id, ghi::pod::Vec4f::from(bits.map(float))),
	}
}

fn data_type(format: resource_management::resources::shading::pipeline::Format) -> ghi::DataTypes {
	use resource_management::resources::shading::pipeline::Format;
	match format {
		Format::Float => ghi::DataTypes::Float,
		Format::Float2 => ghi::DataTypes::Float2,
		Format::Float3 => ghi::DataTypes::Float3,
		Format::Float4 => ghi::DataTypes::Float4,
		Format::U16 => ghi::DataTypes::U16,
		_ => panic!("Pipeline vertex format is invalid. The most likely cause is an image format used as a vertex element."),
	}
}

/// Converts a pipeline attachment to its GHI descriptor, overriding its format when `format` is given.
fn attachment(
	value: &resource_management::resources::shading::pipeline::Attachment,
	format: Option<ghi::Formats>,
) -> ghi::resources::pipelines::raster::AttachmentDescriptor {
	use resource_management::resources::shading::pipeline::{BlendMode, Format};
	let format = format.unwrap_or_else(|| match value.format {
		Format::Rgba8Unorm => ghi::Formats::RGBA8UNORM,
		Format::Rgba8Srgb => ghi::Formats::RGBA8sRGB,
		Format::Rgba16Unorm => ghi::Formats::RGBA16UNORM,
		Format::Rgba16Float => ghi::Formats::RGBA16F,
		Format::Rg16Float => ghi::Formats::RG16F,
		Format::Rg11b10Float => ghi::Formats::RGBu11u11u10,
		Format::Depth16 => ghi::Formats::Depth16,
		Format::Depth32 => ghi::Formats::Depth32,
		Format::U32 => ghi::Formats::U32,
		_ => panic!("Pipeline attachment format is invalid. The most likely cause is a vertex format used as an attachment."),
	});
	let mut descriptor = ghi::resources::pipelines::raster::AttachmentDescriptor::new(format).blend(match value.blend {
		BlendMode::None => ghi::resources::pipelines::raster::BlendMode::None,
		BlendMode::Alpha => ghi::resources::pipelines::raster::BlendMode::Alpha,
		BlendMode::Premultiplied => ghi::resources::pipelines::raster::BlendMode::Premultiplied,
		BlendMode::Additive => ghi::resources::pipelines::raster::BlendMode::Additive,
	});
	if let Some(layer) = value.layer {
		descriptor = descriptor.layer(layer);
	}
	if !value.writes {
		descriptor = descriptor.unwritten();
	}
	descriptor
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Creates a client without a GHI factory so request behavior can be tested independently.
	fn client() -> (PipelineManagerClient, kanal::Receiver<PipelineRequest>) {
		let (requests, receiver) = kanal::unbounded();
		(
			PipelineManagerClient {
				shared: Arc::new(PipelineManagerShared::default()),
				requests,
			},
			receiver,
		)
	}

	/// Builds a specialized request with one scalar constant, like a material variant with one factor.
	fn specialized(shader_id: &str, factor: f32) -> SpecializedComputePipelineRequest {
		SpecializedComputePipelineRequest::new(
			shader_id,
			vec![ghi::resources::pipelines::SpecializationMapEntry::new(0, factor)],
			vec![ghi::resources::pipelines::PushConstantRange::new(0, 16)],
		)
	}

	/// Equal requests coalesce into one compilation; differing shaders, constants, push constants, or kinds compile separately.
	#[test]
	fn equal_requests_enqueue_one_compilation_and_different_ones_compile_separately() {
		let (client, requests) = client();
		let resource = client.request_pipeline("shader/test");
		let base = client.request_specialized_compute_pipeline(specialized("shader/test", 1.0));

		assert_eq!(resource, client.request_pipeline("shader/test"));
		assert_eq!(
			base,
			client.request_specialized_compute_pipeline(specialized("shader/test", 1.0))
		);
		assert!(matches!(client.get(base), PipelineState::Pending));
		let others = [
			client.request_specialized_compute_pipeline(specialized("shader/test", 2.0)),
			client.request_specialized_compute_pipeline(specialized("shader/other", 1.0)),
			client.request_specialized_compute_pipeline(SpecializedComputePipelineRequest::new(
				"shader/test",
				vec![ghi::resources::pipelines::SpecializationMapEntry::new(0, 1.0f32)],
				vec![ghi::resources::pipelines::PushConstantRange::new(0, 32)],
			)),
		];
		assert_ne!(resource, base);
		assert!(others.iter().all(|other| *other != base && *other != resource));
		assert_eq!(requests.len(), 5);
		let queued = requests.try_recv().unwrap().unwrap();
		assert!(matches!(queued.kind, PipelineRequestKind::Resource { ref id, .. } if id == "shader/test"));
		let queued = requests.try_recv().unwrap().unwrap();
		assert!(matches!(
			queued.kind,
			PipelineRequestKind::SpecializedCompute(ref request)
				if request.shader_id == "shader/test" && request.push_constant_ranges.len() == 1
		));
	}

	#[test]
	fn ray_tracing_shaders_must_pass_one_payload_layout() {
		let payload = |name: &str, layout_hash: u64| RayPayload {
			name: name.to_owned(),
			size: 32,
			layout_hash,
		};
		let surface = payload("HitSurface", 1);
		let reordered = payload("HitSurface", 2);

		assert!(
			check_ray_payloads(
				("shade", Some(&surface)),
				[("stone", Some(&surface)), ("default", Some(&surface))]
			)
			.is_ok()
		);
		let error = check_ray_payloads(
			("shade", Some(&surface)),
			[("stone", Some(&surface)), ("glass", Some(&reordered))],
		)
		.expect_err("a closest-hit shader with another payload layout");
		assert!(error.contains("'glass'") && !error.contains("'stone'"), "{error}");
		assert!(check_ray_payloads(("shade", Some(&surface)), [("legacy", None)]).is_err());
	}

	/// Resource updates rebuild matching resource and specialized pipelines under the same ref with incremented revisions.
	#[test]
	fn resource_updates_rebuild_every_pipeline_that_reads_them() {
		let (client, requests) = client();
		let reference = client.request_pipeline("pipeline/test");
		assert_eq!(requests.try_recv().unwrap().unwrap().revision, 0);
		client.resource_updated("unrelated");
		assert!(matches!(requests.try_recv(), Ok(None)));
		client.resource_updated("pipeline/test");
		let rebuilt = requests.try_recv().unwrap().unwrap();
		assert_eq!((rebuilt.key, rebuilt.revision), (reference, 1));
		assert!(matches!(client.get(reference), PipelineState::Pending));

		let first = client.request_specialized_compute_pipeline(specialized("shader/test", 1.0));
		let second = client.request_specialized_compute_pipeline(specialized("shader/test", 2.0));
		let unrelated = client.request_specialized_compute_pipeline(specialized("shader/other", 1.0));
		while let Ok(Some(_)) = requests.try_recv() {}

		client.resource_updated("shader/test");

		let mut rebuilt = [
			requests.try_recv().unwrap().unwrap().key,
			requests.try_recv().unwrap().unwrap().key,
		];
		rebuilt.sort_by_key(|key| key.0);
		let mut expected = [first, second];
		expected.sort_by_key(|key| key.0);

		assert_eq!(rebuilt, expected);
		assert!(!rebuilt.contains(&unrelated));
		assert!(matches!(requests.try_recv(), Ok(None)));
	}
}

/// Owns frame-boundary publication of compiled pipelines for the renderer.
pub(crate) struct PipelineManager {
	shared: Arc<PipelineManagerShared>,
	completions: kanal::AsyncReceiver<PipelineCompletion>,
	/// Completions already pulled by [`Self::wait_for_completions`], published first on the next [`Self::publish`].
	pending_completions: Vec<PipelineCompletion>,
}

impl PipelineManager {
	/// Creates a client and independent servers that may be moved directly onto threads.
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		server_count: usize,
	) -> (PipelineManagerClient, Self, Vec<PipelineManagerServer>) {
		let (request_sender, request_receiver) = kanal::unbounded_async();
		let (completion_sender, completion_receiver) = kanal::unbounded_async();
		let shared = Arc::new(PipelineManagerShared::default());
		let servers = (0..server_count.max(1))
			.filter_map(|_| {
				context.create_factory().map(|factory| PipelineManagerServer {
					factory,
					shared: shared.clone(),
					shaders: HashMap::default(),
					requests: request_receiver.clone(),
					completions: completion_sender.clone().to_sync(),
				})
			})
			.collect();

		(
			PipelineManagerClient {
				shared: shared.clone(),
				requests: request_sender.to_sync(),
			},
			Self {
				shared,
				completions: completion_receiver,
				pending_completions: Vec::new(),
			},
			servers,
		)
	}

	/// Reports whether any requested pipeline is still compiling.
	pub(crate) fn has_pending(&self) -> bool {
		self.shared
			.entries
			.read()
			.values()
			.any(|entry| matches!(entry.state, PipelineState::Pending))
	}

	/// Returns a published pipeline handle for `pipeline`, or `None` if pending or failed.
	pub(crate) fn published_pipeline(&self, pipeline: PipelineRef) -> Option<ghi::PipelineHandle> {
		match self.shared.entries.read().get(&pipeline)?.state {
			PipelineState::Ready(handle) => Some(handle),
			PipelineState::Pending | PipelineState::Failed => None,
		}
	}

	/// Returns the published descriptor set layouts for `pipeline`, or `None` if unavailable.
	pub(crate) fn published_sets(&self, pipeline: PipelineRef) -> Option<Arc<[SetLayout]>> {
		self.shared.entries.read().get(&pipeline).and_then(|entry| entry.sets.clone())
	}

	/// Waits asynchronously until at least `count` pipeline completions are buffered and ready for [`Self::publish`],
	/// returning `false` if every server stopped before `count` completions arrived.
	pub(crate) async fn wait_for_completions(&mut self, count: usize) -> bool {
		while self.pending_completions.len() < count {
			match self.completions.recv().await {
				Ok(completion) => self.pending_completions.push(completion),
				Err(_) => return false,
			}
		}
		true
	}

	/// Interns completed pipelines into a frame snapshot, dropping superseded revisions and keeping prior pipelines on
	/// rebuild failure. Returns whether any pipeline finished publishing this frame.
	pub(crate) fn publish(&mut self, frame: &mut ghi::implementation::Frame) -> bool {
		let mut published = false;
		let mut buffered = std::mem::take(&mut self.pending_completions).into_iter();
		while let Some(completion) = buffered
			.next()
			.or_else(|| self.completions.as_sync().try_recv().ok().flatten())
		{
			let mut entries = self.shared.entries.write();
			let Some(entry) = entries
				.get_mut(&completion.key)
				.filter(|entry| entry.requested_revision == completion.revision)
			else {
				continue;
			};
			let (pipeline, sets) = match completion.result {
				Ok(compiled) => compiled,
				Err(reason) => {
					log::error!("Pipeline compilation failed: {reason}");
					if !matches!(entry.state, PipelineState::Ready(_)) {
						entry.state = PipelineState::Failed;
					}
					continue;
				}
			};
			// Interns the pipeline and records what each kind publishes beside its handle and sets.
			let tile = |handle, interface, native| TilePipeline {
				handle,
				sets: sets.clone(),
				interface,
				native,
			};
			let handle = match pipeline {
				DetachedPipeline::Compute { pipeline, workgroup } => {
					let handle = frame.intern_compute_pipeline(pipeline);
					entry.compute = Some(ComputePipeline {
						handle,
						workgroup,
						sets: sets.clone(),
					});
					handle
				}
				DetachedPipeline::Tile { pipeline, interface } => {
					let handle = frame.intern_raster_pipeline(pipeline);
					entry.tile = Some(tile(handle, interface, NativeTile::TileFunction));
					handle
				}
				DetachedPipeline::TileCompute {
					pipeline,
					workgroup,
					interface,
				} => {
					let handle = frame.intern_compute_pipeline(pipeline);
					entry.tile = Some(tile(handle, interface, NativeTile::Compute { workgroup }));
					handle
				}
				DetachedPipeline::Raster(pipeline) => frame.intern_raster_pipeline(pipeline),
				DetachedPipeline::RayTracing(pipeline) => frame.intern_ray_tracing_pipeline(pipeline),
			};
			entry.sets = Some(sets);
			entry.state = PipelineState::Ready(handle);
			entry.published_revision = completion.revision;
			published = true;
		}
		published
	}
}

#[derive(Default)]
struct PipelineManagerShared {
	entries: RwLock<HashMap<PipelineRef, PipelineEntry>>,
	/// Prepared shaders keyed by `(resource ID, load_variants)`, see [`shared_shader`].
	shaders: Mutex<HashMap<(String, bool), ShaderPreparation>>,
}

/// The `PipelineEntry` struct is the published state of one coalesced request, kept under one lock.
struct PipelineEntry {
	state: PipelineState,
	requested_revision: u64,
	published_revision: u64,
	/// What the pipeline was built from, so it is rebuilt when a rebake replaces one of its shader resources.
	kind: PipelineRequestKind,
	/// The dispatch contract of the latest compute pipeline; `None` until one publishes or for raster pipelines.
	compute: Option<ComputePipeline>,
	/// The latest tile pipeline and how to record it; `None` until one publishes or for other pipelines.
	tile: Option<TilePipeline>,
	/// The descriptor set layouts of the latest published pipeline; `None` until one publishes.
	sets: Option<Arc<[SetLayout]>>,
}

struct PipelineRequest {
	key: PipelineRef,
	revision: u64,
	kind: PipelineRequestKind,
}

#[derive(Clone, Hash)]
enum PipelineRequestKind {
	/// Pipeline resource with optional shader and first-attachment-format overrides.
	Resource {
		id: String,
		shader: Option<String>,
		target: Option<ghi::Formats>,
	},
	SpecializedCompute(SpecializedComputePipelineRequest),
	RayTracing(RayTracingPipelineRequest),
	Tile(TilePipelineRequest),
}

impl PipelineRequestKind {
	/// Returns whether a replaced root resource supplies this request's compilation inputs.
	fn depends_on(&self, id: &str) -> bool {
		match self {
			Self::Resource {
				id: pipeline_id,
				shader,
				..
			} => pipeline_id == id || shader.as_deref() == Some(id),
			Self::SpecializedCompute(request) => request.shader_id == id,
			Self::RayTracing(request) => {
				request.ray_generation == id || request.hit_groups.iter().any(|group| group.shader_id == id)
			}
			Self::Tile(request) => request.pipeline_id == id,
		}
	}
}

struct PipelineCompletion {
	key: PipelineRef,
	revision: u64,
	/// The compiled pipeline with the descriptor set layouts its shaders declare.
	result: Result<(DetachedPipeline, Arc<[SetLayout]>), String>,
}

/// The `DetachedPipeline` enum is a compiled pipeline before a frame interns it, with what its kind publishes.
enum DetachedPipeline {
	Compute {
		pipeline: ghi::factory::ComputePipeline,
		workgroup: utils::Extent,
	},
	Raster(ghi::factory::RasterPipeline),
	RayTracing(ghi::factory::RayTracingPipeline),
	/// A tile function, which frames intern as a raster pipeline.
	Tile {
		pipeline: ghi::factory::RasterPipeline,
		interface: resource_management::resources::shading::material::TileInterface,
	},
	/// The compute shader that stands in for a tile function on platforms without them.
	TileCompute {
		pipeline: ghi::factory::ComputePipeline,
		workgroup: utils::Extent,
		interface: resource_management::resources::shading::material::TileInterface,
	},
}

use std::sync::Arc;

use resource_management::shader::besl::evaluation::RayPayload;
use utils::{
	hash::HashMap,
	sync::{Mutex, RwLock},
};

use crate::rendering::SetLayout;
