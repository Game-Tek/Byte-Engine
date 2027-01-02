/// Orchestrates asset handlers and bakes source assets into resource storage; register handlers via [`Self::add_asset_handler`] and bake inside [`Self::with_workers`].
pub struct AssetManager {
	asset_handlers: Vec<Box<dyn DynAssetHandler>>,
	/// The project rules every resource must pass before it is stored.
	pub(in crate::asset) resource_validators: Vec<Box<dyn ResourceValidator>>,
	/// The image pipeline every handler that produces images shares.
	pub(in crate::asset) image_processor: ImageProcessor,
	/// Per-domain (e.g., `World`, `UI`) BEMX-to-program generators shared by material handlers.
	pub(in crate::asset) program_generators: HashMap<String, Box<dyn ProgramGenerator>>,
	/// The renderer's adaptation every standalone BESL program goes through before it links.
	pub(in crate::asset) program_transform: Option<Box<dyn ProgramTransform>>,
	pub(in crate::asset) impostor_baker: Option<Box<dyn crate::asset::impostor::ImpostorBaker>>,
	pub(in crate::asset) proxy_surface_baker: Option<Box<dyn crate::asset::proxy::ProxySurfaceBaker>>,
	/// The compiler every handler that bakes shaders compiles them with.
	pub(in crate::asset) shader_compiler: Box<dyn ShaderCompiler>,
	/// The BESL built-ins every shader a handler bakes links against, built once for the manager.
	pub(in crate::asset) besl_builtins: besl::Builtins,
	/// The caller that receives the intermediate products a bake emits, if any asked for them.
	pub(in crate::asset) interceptor: Option<Box<dyn BakeInterceptor>>,
	/// The post-processes every stored resource of their class goes through, in installation order.
	pub(in crate::asset) post_processes: Vec<Box<dyn DynPostProcess>>,
	pub(super) storage_backend: Box<dyn StorageBackend>,
	pub(in crate::asset) resource_storage_backend: Box<dyn ResourceStorageBackend>,
	/// The bake of each ID that runs now, which later requests for the ID wait on instead of baking it again.
	in_flight_bakes: Mutex<HashMap<String, announcement::Announcement<Result<BakeOutcome, LoadMessages>>>>,
	bake_memory_budget: Option<BakeMemoryBudget>,
	/// The bakes running and ended, reported to the reporter set with [`AssetManager::set_bake_reporter`].
	bakes: BakeTracker,
	/// Active root bakes (admitted or queued); the last one out triggers a single durable flush via [`RootInFlight`].
	roots_in_flight: AtomicUsize,
	/// Whether a root stored anything since the last flush, so a bake that reused every resource doesn't flush.
	unflushed: AtomicBool,
	/// The fingerprint of every declared setting, by name. See [`AssetManager::declare_setting`].
	settings: HashMap<String, u64>,
	/// The application's resolved parameters, which bakes read by name. See [`AssetManager::set_parameters`].
	pub(in crate::asset) parameters: Vec<Parameter>,
	/// Counts the times source files may have changed. A freshness check holds until the count moves.
	epoch: AtomicU64,
	/// Whether sources hold still for this manager's whole life, so no request discards earlier checks.
	verify_once: bool,
	/// Monotonic count of store mutations; invalidates cached freshness checks for query-dependent bakes.
	store_generation: AtomicU64,
	/// Per-ID freshness cache `(epoch, optional_store_gen, result)` so shared dependencies are checked once.
	checked: Mutex<HashMap<String, (u64, Option<u64>, Result<(), LoadMessages>)>>,
	/// The IDs of the resources this manager stored, so a forced rebuild builds each only once.
	stored: Mutex<HashSet<String>>,
	/// The source IDs the asset storage listed, sorted, and the epoch it listed them in.
	sources: Mutex<Option<(u64, Vec<String>)>>,
	/// Per-epoch cache of source file versions so shared `.bead` files and BESL modules aren't stat'd repeatedly.
	source_versions: Mutex<(u64, HashMap<String, AssetVersion>)>,
	/// The patterns of asset IDs that are never baked, from the project's `assets.exclude`.
	excluded: Vec<Glob>,
	/// Whether discovery lists an asset, from [`AssetManager::set_discovery_filter`]. Without one it lists every asset.
	discovery_filter: Option<Box<dyn Fn(&str) -> bool + Send + Sync>>,
	/// Assembled resources baked last in a full bake; see [`AssetManager::set_assembled_resources`].
	assembled_resources: Vec<String>,
	/// How many threads [`Self::with_workers`] bakes on.
	pub(in crate::asset) worker_count: NonZeroUsize,
	#[cfg(debug_assertions)]
	pub(in crate::asset) resource_trace: ResourceTrace,
	#[cfg(debug_assertions)]
	hot_reload: Mutex<HotReloadState>,
}

/// The `BakeOrigin` enum tells a dispatched bake whether it answers a caller directly or runs inside a parent bake.
#[derive(Clone)]
pub(crate) enum BakeOrigin<'b> {
	/// A bake requested through [`AssetWorkers`]; it waits for memory admission and makes its outputs durable.
	Root,
	/// Unawaited root (hot-reload or [`crate::Link`]); like [`Self::Root`] but keeps freshness caches to avoid rechecking shared deps.
	Background,
	/// Dependency of a running bake; inherits parent memory lease and `ancestors` (for cycle detection), leaving durability to the root.
	Dependency {
		memory: Option<MemoryLease<'b>>,
		ancestors: Vec<String>,
	},
}

impl<'b> BakeOrigin<'b> {
	/// Returns whether `id` is waiting on this bake, so this bake must not wait on `id`.
	fn waits_on(&self, id: &str) -> bool {
		matches!(self, BakeOrigin::Dependency { ancestors, .. } if ancestors.iter().any(|ancestor| ancestor == id))
	}

	/// Returns this origin with its lease borrowing `manager`'s budget, for a bake that runs on `manager`'s workers.
	fn rebind<'c>(self, manager: &'c AssetManager) -> BakeOrigin<'c> {
		match self {
			BakeOrigin::Root => BakeOrigin::Root,
			BakeOrigin::Background => BakeOrigin::Background,
			BakeOrigin::Dependency { memory, ancestors } => BakeOrigin::Dependency {
				memory: memory.and_then(|lease| Some(lease.rebind(manager.bake_memory_budget.as_ref()?))),
				ancestors,
			},
		}
	}
}

/// The `BakeMode` enum tells a dispatched bake how much the stored resource counts.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BakeMode {
	/// Bake only when the resource is missing or an input of its latest bake changed.
	IfStale,
	/// Bake the resource whatever its record says, and its dependencies only when stale.
	Always,
	/// Bake the resource and everything it is baked from, each once per manager.
	Forced,
}

/// RAII guard for an active root bake so the manager flushes disk storage once when the last concurrent root finishes.
struct RootInFlight<'w, 's> {
	workers: &'w AssetWorkers<'s>,
	/// Whether the root left through [`Self::leave`], whose caller waits for the flush.
	left: bool,
}

impl<'w, 's> RootInFlight<'w, 's> {
	fn enter(workers: &'w AssetWorkers<'s>) -> Self {
		let previous = workers.manager.roots_in_flight.fetch_add(1, Ordering::AcqRel);
		// Without `verify_once`, advance epoch when a new burst starts after going idle so edits missed by the watcher
		// are still caught, while concurrent roots in the same burst share one freshness cache.
		if previous == 0 && !workers.manager.verify_once {
			workers.manager.epoch.fetch_add(1, Ordering::AcqRel);
		}
		Self { workers, left: false }
	}

	/// Leaves, and returns the flush to wait for when this root left last with stored resources unflushed.
	fn leave(mut self) -> Option<utils::r#async::oneshot::Receiver<()>> {
		self.left = true;
		self.flush_if_last()
	}

	fn flush_if_last(&self) -> Option<utils::r#async::oneshot::Receiver<()>> {
		let manager = self.workers.manager;
		// A root marks its output before it leaves, so the root that leaves last sees every mark.
		let last = manager.roots_in_flight.fetch_sub(1, Ordering::AcqRel) == 1;
		if last && manager.unflushed.swap(false, Ordering::AcqRel) {
			Some(self.workers.flush())
		} else {
			None
		}
	}
}

impl Drop for RootInFlight<'_, '_> {
	fn drop(&mut self) {
		// A root whose caller stopped waiting can't wait for the flush either; it still ends before the workers do.
		if !self.left {
			drop(self.flush_if_last());
		}
	}
}

/// The `BakeOutcome` enum reports whether a freshness-checked bake wrote anything.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BakeOutcome {
	/// The stored resource was current and reused.
	Current,
	/// Reused as current assuming an ancestor bake currently deciding its own freshness also turns out current.
	Provisional,
	/// The resource was baked and stored.
	Baked,
}

/// Returns the ID of the file that holds the settings of the asset `id`: its sidecar, or a mesh part's own file.
fn settings_file(id: &str) -> String {
	if ResourceId::new(id)
		.get_asset_type()
		.eq_ignore_ascii_case(gltf::MESH_FILE_ASSET_TYPE)
	{
		return id.to_string();
	}
	format!("{id}.bead")
}

impl AssetManager {
	/// Creates an asset manager owning `storage_backend` and `resource_storage_backend`; register handlers next with [`Self::add_asset_handler`].
	pub fn new<AS, RS>(storage_backend: AS, resource_storage_backend: RS) -> AssetManager
	where
		AS: StorageBackend + 'static,
		RS: ResourceStorageBackend + 'static,
	{
		Self::from_boxed(Box::new(storage_backend), Box::new(resource_storage_backend))
	}

	/// Creates an asset manager over stores another owner handed over, such as the ones [`Self::into_storage`] returns.
	pub fn from_boxed(
		storage_backend: Box<dyn StorageBackend>,
		resource_storage_backend: Box<dyn ResourceStorageBackend>,
	) -> AssetManager {
		#[cfg(test)]
		let worker_count = NonZeroUsize::new(2).unwrap();

		#[cfg(not(test))]
		let worker_count = std::thread::available_parallelism()
			.unwrap_or(NonZeroUsize::MIN)
			.min(NonZeroUsize::new(16).unwrap());

		Self {
			asset_handlers: Vec::with_capacity(8),
			resource_validators: Vec::new(),
			image_processor: ImageProcessor::default(),
			program_generators: HashMap::default(),
			program_transform: None,
			impostor_baker: None,
			proxy_surface_baker: None,
			shader_compiler: Box::new(PlatformShaderCompilerAdapter::new()),
			besl_builtins: besl::Builtins::new(),
			interceptor: None,
			post_processes: Vec::new(),
			storage_backend,
			resource_storage_backend,
			in_flight_bakes: Mutex::new(HashMap::with_capacity_and_hasher(32, Default::default())),
			bake_memory_budget: None,
			bakes: BakeTracker::default(),
			roots_in_flight: AtomicUsize::new(0),
			unflushed: AtomicBool::new(false),
			settings: HashMap::from_iter([(SHADER_CODE_SETTING.to_owned(), shader_code_fingerprint())]),
			parameters: Vec::new(),
			epoch: AtomicU64::new(0),
			verify_once: false,
			store_generation: AtomicU64::new(0),
			checked: Mutex::new(HashMap::default()),
			stored: Mutex::new(Default::default()),
			sources: Mutex::new(None),
			source_versions: Mutex::new((0, HashMap::default())),
			excluded: Vec::new(),
			discovery_filter: None,
			assembled_resources: Vec::new(),
			worker_count,
			#[cfg(debug_assertions)]
			resource_trace: ResourceTrace::default(),
			#[cfg(debug_assertions)]
			hot_reload: Mutex::new(HotReloadState::default()),
		}
	}

	/// Gives back the source and resource stores, so another manager or reader takes them over.
	pub fn into_storage(self) -> (Box<dyn StorageBackend>, Box<dyn ResourceStorageBackend>) {
		(self.storage_backend, self.resource_storage_backend)
	}

	/// Returns the store this manager bakes into, to read back what it baked, such as after a dry run.
	pub fn resource_storage(&self) -> &dyn ResourceStorageBackend {
		self.resource_storage_backend.as_ref()
	}

	/// Returns the in-memory resource store this manager owns, for a test that reads what it baked.
	#[cfg(test)]
	pub(crate) fn memory_storage(&self) -> &crate::resource::MemoryStorageBackend {
		self.resource_storage_backend.as_memory().expect(
			"The resource store isn't in memory. The most likely cause is a test that created its manager over another store.",
		)
	}

	/// Returns the test source store this manager owns, for a test that edits sources between bakes.
	#[cfg(test)]
	pub(crate) fn test_sources(&self) -> &asset::storage_backend::tests::TestStorageBackend {
		self.storage_backend.as_test().expect(
			"The source store isn't the test store. The most likely cause is a test that created its manager over another store.",
		)
	}

	/// Test helper: bakes `id` in its own worker scope; see [`AssetWorkers::bake`].
	#[cfg(test)]
	pub(crate) async fn bake(&self, id: &str) -> Result<(), LoadMessages> {
		self.with_workers(async |workers| workers.bake(id).await)
	}

	/// Bakes `id` when stale in a worker scope of its own; see [`AssetWorkers::bake_if_stale`].
	#[cfg(test)]
	pub(crate) async fn bake_if_stale(&self, id: &str) -> Result<(), LoadMessages> {
		self.with_workers(async |workers| workers.bake_if_stale(id).await)
	}

	/// Rebuilds `id` in a worker scope of its own; see [`AssetWorkers::rebuild`].
	#[cfg(test)]
	pub(crate) async fn rebuild(&self, id: &str) -> Result<(), LoadMessages> {
		self.with_workers(async |workers| workers.rebuild(id).await)
	}

	/// Returns the stored `id` after baking it when stale, in a worker scope of its own.
	#[cfg(test)]
	pub(crate) async fn bake_if_not_exists<M: Model>(&self, id: &str) -> Result<Link<M>, LoadMessages> {
		self.with_workers(async |workers| workers.bake_if_not_exists(id).await)
	}

	/// Test helper: returns serialized `id` after baking if stale.
	#[cfg(all(test, debug_assertions))]
	pub(crate) async fn bake_if_not_exists_serialized(&self, id: &str) -> Result<crate::SerializableResource, LoadMessages> {
		self.with_workers(async |workers| workers.bake_if_not_exists_serialized(id).await)
	}

	/// Returns the registered handler of type `T`, for a test that reads what its handler counted.
	#[cfg(test)]
	pub(crate) fn handler_as<T: 'static>(&self) -> &T {
		self.asset_handlers
			.iter()
			.find_map(|handler| handler.as_any().downcast_ref())
			.expect("No handler of this type is registered. The most likely cause is a test that names the wrong handler.")
	}

	/// Sets the soft memory budget across concurrent bake trees (active work may temporarily exceed it to avoid deadlocks); set before [`Self::with_workers`].
	pub fn set_bake_memory_budget(&mut self, byte_budget: NonZeroUsize) {
		self.bake_memory_budget = Some(BakeMemoryBudget::new(byte_budget.get()));
	}

	/// Installs a [`BakeReporter`] receiving [`BakeState`](super::bake_state::BakeState) transitions; set before [`Self::with_workers`].
	pub fn set_bake_reporter(&mut self, reporter: Box<dyn BakeReporter>) {
		self.bakes = BakeTracker::new(reporter);
	}

	/// Declares a non-file setting fingerprint tracked by [`BakeContext::setting`] for staleness; call before [`Self::with_workers`].
	pub fn declare_setting(&mut self, name: &str, fingerprint: u64) {
		self.settings.insert(name.to_owned(), fingerprint);
	}

	/// Sets the application's resolved parameters, which bakes read through [`BakeContext`] so that each resource
	/// records the ones it depends on; set before [`Self::with_workers`].
	///
	/// Pass what [`layer_parameters`](crate::parameters::layer_parameters) returns, the same values the application runs with.
	pub fn set_parameters(&mut self, parameters: Vec<Parameter>) {
		self.parameters = parameters;
	}

	/// Promises sources never change during this manager's lifetime (for one-shot bakers like BELD) so each resource is checked once.
	pub fn verify_once(&mut self) {
		self.verify_once = true;
	}

	/// Sets glob patterns that fail baking with [`LoadMessages::Excluded`] (still listed by [`Self::discover`]; check with [`Self::is_excluded`]).
	pub fn set_excluded_assets(&mut self, patterns: Vec<Glob>) {
		self.excluded = patterns;
	}

	/// Filters which assets [`Self::discover`] includes without blocking explicit or dependency bakes; set before [`Self::with_workers`].
	pub fn set_discovery_filter(&mut self, filter: impl Fn(&str) -> bool + Send + Sync + 'static) {
		self.discovery_filter = Some(Box::new(filter));
	}

	/// Sets store-assembled resource IDs (e.g., uber-shaders) baked last via [`AssetWorkers::bake_if_stale`]; set before [`Self::with_workers`].
	pub fn set_assembled_resources(&mut self, ids: Vec<String>) {
		self.assembled_resources = ids;
	}

	/// Returns the resources set with [`Self::set_assembled_resources`], which a full bake bakes last.
	pub fn assembled_resources(&self) -> &[String] {
		&self.assembled_resources
	}

	/// Returns whether a pattern set with [`Self::set_excluded_assets`] matches the asset ID.
	pub fn is_excluded(&self, id: &str) -> bool {
		let base = crate::resource_id::get_base(id).unwrap_or(id);

		self.excluded
			.iter()
			.any(|pattern| pattern.matches(id) || pattern.matches(base))
	}

	/// Registers a handler for one source-asset family and declares its configuration identity as a setting.
	pub fn add_asset_handler<T: AssetHandler + Send + Sync + 'static>(&mut self, asset_handler: T) {
		let asset_handler: Box<dyn DynAssetHandler> = Box::new(asset_handler);
		// The handler's options are an input of every bake it runs.
		self.declare_setting(&asset_handler.setting_name(), asset_handler.identity());
		self.asset_handlers.push(asset_handler);
	}

	/// Registers a validator run in order before storing any newly baked resource (rejection fails with [`LoadErrors::ValidationFailed`]).
	pub fn add_resource_validator<T: ResourceValidator + 'static>(&mut self, validator: T) {
		self.resource_validators.push(Box::new(validator));
	}

	/// Replaces the shared image processor (default is CPU) so all image-producing handlers use the same pipeline.
	pub fn set_image_processor(&mut self, image_processor: ImageProcessor) {
		self.image_processor = image_processor;
	}

	/// Installs the BEMX-to-program generator for `domain` (e.g., `World`, `UI`); materials of unconfigured domains fail to bake.
	pub fn set_program_generator<G: ProgramGenerator + 'static>(&mut self, domain: &str, generator: G) {
		self.declare_setting(&program_generator_setting(domain), generator.identity());
		self.program_generators.insert(domain.to_string(), Box::new(generator));
	}

	/// Installs the pre-link transform applied to every standalone BESL program after module attachment.
	pub fn set_program_transform<T: ProgramTransform + 'static>(&mut self, transform: T) {
		self.declare_setting(PROGRAM_TRANSFORM_SETTING, transform.identity());
		self.program_transform = Some(Box::new(transform));
	}

	/// Installs the impostor baker for models requesting one in BEAD; without it, such models fail to bake.
	pub fn set_impostor_baker<B: crate::asset::impostor::ImpostorBaker + 'static>(&mut self, baker: B) {
		self.declare_setting(crate::asset::impostor::IMPOSTOR_BAKER_SETTING, baker.identity());
		self.impostor_baker = Some(Box::new(baker));
	}

	/// Installs the baker that draws the textures of cell proxies; without it, a level cut into cells bakes its
	/// proxies only with `cells.proxy.surface = "source"`.
	pub fn set_proxy_surface_baker<B: crate::asset::proxy::ProxySurfaceBaker + 'static>(&mut self, baker: B) {
		self.declare_setting(crate::asset::proxy::PROXY_SURFACE_BAKER_SETTING, baker.identity());
		self.proxy_surface_baker = Some(Box::new(baker));
	}

	/// Replaces the platform compiler every shader bakes with, so tests can bake shaders without a platform toolchain.
	#[cfg(test)]
	pub(crate) fn set_shader_compiler<C: ShaderCompiler + 'static>(&mut self, compiler: C) {
		self.shader_compiler = Box::new(compiler);
	}

	/// Appends a class post-process (run before validation) and folds its identity into the class setting for staleness; call before [`Self::with_workers`].
	pub fn add_post_process<P: PostProcess>(&mut self, post_process: P) {
		let post_process: Box<dyn DynPostProcess> = Box::new(post_process);
		let setting = post_process_setting(post_process.class());
		// Fold the identities of the class's post-processes in order, so reordering them is a change too.
		let fingerprint = self.setting(&setting);
		// A fixed-seed hash, so the fingerprint is the same in every run that installs the same post-processes.
		let mut hasher = utils::hash::FxHasher::with_seed(0x70_6f_73_74);
		std::hash::Hash::hash(&(fingerprint, post_process.identity()), &mut hasher);
		self.declare_setting(&setting, std::hash::Hasher::finish(&hasher));
		self.post_processes.push(post_process);
	}

	/// Installs a [`BakeInterceptor`] for intermediate bake products (near-zero cost when unset).
	pub fn set_interceptor(&mut self, interceptor: Box<dyn BakeInterceptor>) {
		self.interceptor = Some(interceptor);
	}

	/// Reports whether a source directory can be read when the storage backend exposes paths.
	#[cfg(debug_assertions)]
	pub(crate) fn source_directory_accessible(&self, path: &std::path::Path) -> Option<bool> {
		self.storage_backend.directory_accessible(path)
	}

	/// Returns the development trace populated by recent bakes; query via [`ResourceTrace::items`].
	#[cfg(debug_assertions)]
	pub fn resource_trace(&self) -> &ResourceTrace {
		&self.resource_trace
	}

	/// Returns whether a registered asset handler can bake the given source ID.
	pub fn supports(&self, id: &str) -> bool {
		let asset_type = ResourceId::new(id).get_asset_type();

		self.asset_handlers.iter().any(|handler| handler.can_handle(asset_type))
	}

	/// Returns whether recursive discovery should include the given supported source asset.
	pub fn should_discover(&self, id: &str, has_sidecar: bool) -> bool {
		if let Some(filter) = &self.discovery_filter
			&& !filter(id)
		{
			return false;
		}

		let id = ResourceId::new(id);
		let asset_type = id.get_asset_type();

		self.asset_handlers
			.iter()
			.any(|handler| handler.can_handle(asset_type) && handler.should_discover(id, has_sidecar))
	}

	/// Returns sorted discoverable source IDs supported by registered handlers.
	///
	/// The FBX files a mesh file is made of aren't listed, since they bake with it.
	pub async fn discover(&self) -> Result<Vec<String>, String> {
		let sources = self.storage_backend.discover().await?;
		let parts = self.mesh_file_parts(&sources).await;
		let mut ids = sources
			.into_iter()
			.filter(|source| !parts.contains(source.id()) && self.should_discover(source.id(), source.has_sidecar()))
			.map(crate::asset::AssetSource::into_id)
			.collect::<Vec<_>>();

		ids.sort_unstable();

		Ok(ids)
	}

	/// Returns the FBX files that the mesh files among `sources` are made of, by ID. A mesh file that can't be read has
	/// none, and its bake says why.
	async fn mesh_file_parts(&self, sources: &[asset::AssetSource]) -> HashSet<String> {
		let mut parts = HashSet::default();
		for source in sources {
			let url = ResourceId::new(source.id());
			if url.get_asset_type().eq_ignore_ascii_case(gltf::MESH_FILE_ASSET_TYPE)
				&& let Ok(bytes) = self.read_source(source.id()).await
				&& let Ok(file) = gltf::MeshFile::parse(url, &bytes)
			{
				parts.extend(file.into_parts());
			}
		}
		parts
	}

	/// Lists every source asset ID in storage (sorted), including unhandled sources, for editor tools.
	pub async fn sources(&self) -> Result<Vec<String>, String> {
		let mut ids = self
			.storage_backend
			.discover()
			.await?
			.into_iter()
			.map(crate::asset::AssetSource::into_id)
			.collect::<Vec<_>>();
		ids.sort_unstable();
		Ok(ids)
	}

	/// Lists every asset that is, or can bake to, a resource of one of `classes`, once each, in ID order, without baking
	/// any. The rules are specified under [Assets](/docs/reference/inspector#assets).
	///
	/// It walks the asset storage once, however many classes it's asked for, so ask for all of them together. Next,
	/// request the asset someone picks, which bakes it when it's missing or stale.
	pub async fn assets(&self, classes: &[&str]) -> Result<Vec<asset::Asset>, String> {
		let sources = self.storage_backend.discover().await?;
		let files: HashSet<&str> = sources.iter().map(asset::AssetSource::id).collect();
		let parts = self.mesh_file_parts(&sources).await;
		let mut assets = Vec::new();

		// What the store holds of the classes, but for what a deleted file left behind.
		for class in classes {
			let query = resource::storage_backend::Query::new(*class);
			let page = self.resource_storage_backend.query(query).await.map_err(|error| {
				format!(
					"Assets could not be listed. The most likely cause is an unreadable resource store: {error:?}. Check the resources directory."
				)
			})?;
			for (stored, _) in page.items {
				let id = ResourceId::new(stored.id());
				let Some(base) = id.try_get_base() else {
					continue;
				};
				let base = base.as_ref();
				// Only a format that lists its classes is known to bake from files; others may bake from none. The walk
				// leaves out mounts that aren't discovered, so the file itself decides.
				let gone = !files.contains(base)
					&& !self.source_classes(base).is_empty()
					&& self
						.storage_backend
						.version(ResourceId::new(base))
						.await
						.is_ok_and(|version| version == AssetVersion::missing());
				let part = *class == "Mesh" && parts.contains(stored.id());
				if !gone && !part && !self.is_excluded(stored.id()) {
					assets.push(asset::Asset {
						id: stored.id().to_owned(),
						classes: vec![(*class).to_owned()],
						baked: true,
					});
				}
			}
		}

		// The files that can bake to one of the classes and never baked.
		let listed: HashSet<&str> = assets.iter().map(|asset| asset.id.as_str()).collect();
		let mut unbaked = Vec::new();
		for source in &sources {
			let id = source.id();
			let candidates = self.source_classes(id);
			if listed.contains(id)
				|| parts.contains(id)
				|| !candidates.iter().any(|class| classes.contains(class))
				|| self.is_excluded(id)
				// A file stored as another class, such as a model that holds only an animation, isn't what was asked for.
				|| self.resource_storage_backend.read_metadata(ResourceId::new(id)).await.is_some()
			{
				continue;
			}
			unbaked.push(asset::Asset {
				id: id.to_owned(),
				classes: candidates.iter().map(|class| (*class).to_owned()).collect(),
				baked: false,
			});
		}
		assets.append(&mut unbaked);
		assets.sort_unstable_by(|a, b| a.id.cmp(&b.id));
		Ok(assets)
	}

	/// Returns the installed handlers, in the order they're asked.
	pub(super) fn handlers(&self) -> impl Iterator<Item = &dyn DynAssetHandler> {
		self.asset_handlers.iter().map(Box::as_ref)
	}

	/// Returns every class the source file `id` can bake to, by its format; none when no handler bakes it or its
	/// handler doesn't say.
	pub(super) fn source_classes(&self, id: &str) -> &'static [&'static str] {
		let asset_type = ResourceId::new(id).get_asset_type();
		self.asset_handlers
			.iter()
			.find(|handler| handler.can_handle(asset_type))
			.map_or(&[], |handler| handler.classes(asset_type))
	}

	/// The handler that bakes `id`, if one does.
	fn handler_of(&self, id: &str) -> Option<&dyn DynAssetHandler> {
		let id = ResourceId::new(id);
		let mut handlers = self.asset_handlers.iter();
		handlers
			.find(|handler| handler.can_handle(id.get_asset_type()))
			.map(|handler| &**handler)
	}

	/// Returns the settings the bake of `id` ignores, as its handler names them; none when no handler bakes it.
	fn ignored_settings(&self, id: &str) -> &'static [&'static str] {
		self.handler_of(id).map_or(&[], |handler| handler.ignored_settings())
	}

	/// Draws the source image `id` as its handler [previews](AssetHandler::preview) it, at most `longest` pixels on its
	/// longer side.
	pub async fn preview(&self, id: &str, longest: u32) -> Result<Preview, String> {
		let bytes = self.read_source(id).await?;
		match self.handler_of(id) {
			Some(handler) => handler.preview(&bytes, longest),
			None => preview_rgba8(&bytes, longest),
		}
	}

	/// Reads raw source bytes for `id` (pair with [`Self::write_source`]).
	pub async fn read_source(&self, id: &str) -> Result<Vec<u8>, String> {
		let url = ResourceId::new(id);
		if url.try_get_base().is_none() {
			return Err(format!(
				"Source asset ID '{id}' is invalid. The most likely cause is an empty ID or one with only a fragment or mount name. List the source assets to find a valid ID."
			));
		}
		let bytes = self.storage_backend.resolve(url, &std::alloc::Global).await.map_err(|error| {
			error.describe(id, || {
				format!(
					"Source asset '{id}' could not be read. The most likely cause is that no file has this ID, spelled with this case, under the asset directory. List the source assets to find its ID."
				)
			})
		})?;
		Ok(bytes.to_vec())
	}

	/// Writes or creates source `id` (triggers watcher rebakes in debug builds).
	pub async fn write_source(&self, id: &str, contents: &[u8]) -> Result<(), String> {
		let result = self.storage_backend.write(id, contents).await;
		self.epoch.fetch_add(1, Ordering::AcqRel);
		result
	}

	/// Resolves effective image settings (semantic defaults + directory/sidecar BEAD) for standalone image `id`.
	pub async fn image_settings(&self, id: &str) -> Result<asset::ResolvedImageSettings, String> {
		let unreadable = || {
			format!(
				"The settings of image '{id}' could not be read. The most likely cause is a BEAD file beside it, or above it, that isn't valid JSON5. Fix the file the bake log names."
			)
		};
		let url = ResourceId::new(id);
		let Some(base) = url.try_get_base() else {
			return Err(format!(
				"Source asset ID '{id}' is invalid. The most likely cause is an empty ID or one with only a fragment or mount name. Pass the ID of an image file under the asset directory."
			));
		};
		let semantic = crate::processing::processors::image::guess_semantic_from_name(base);
		let backend = &self.storage_backend;
		let spec = backend
			.load_sidecar(url)
			.await
			.map_err(|error| error.describe(id, unreadable))?;
		let sidecar = self.own_settings(id).await?.is_some();
		let settings = asset::parse_image_settings(spec.as_ref(), asset::IMAGE_SETTINGS_KEY, semantic)
			.map_err(|error| format!("{} {error}", unreadable()))?;
		Ok(asset::ResolvedImageSettings {
			semantic,
			settings,
			sidecar,
			ignored: self.ignored_settings(id),
		})
	}

	/// Describes the glTF, FBX, or mesh part `id`: what it holds, and the settings it bakes with, as they would be with
	/// `changes` made. Bakes and writes nothing, and fails when the asset couldn't bake with the changes.
	///
	/// Next, make the changes with [`Self::set_settings`].
	pub async fn model(&self, id: &str, changes: &[SettingChange]) -> Result<asset::ModelSource, String> {
		self.describe_model(id, changes, None).await
	}

	/// Collects texture bindings only during import. The editor also reads the model after every settings change.
	pub(super) async fn describe_model(
		&self,
		id: &str,
		changes: &[SettingChange],
		variants: Option<&mut Vec<asset::import::TextureVariant>>,
	) -> Result<asset::ModelSource, String> {
		let own = if changes.is_empty() {
			self.own_settings(id).await?
		} else {
			Some(self.changed_settings(id, changes).await?)
		};
		gltf::describe_model(
			self.storage_backend.as_ref(),
			ResourceId::new(id),
			own,
			self.ignored_settings(id),
			variants,
		)
		.await
	}

	/// Makes `changes` to the settings of the image, model, or mesh part `id`, in order and in one write.
	///
	/// They go to the asset's sidecar, created when missing, or to a mesh part's own file. The file is written as JSON,
	/// so its comments are lost. Fails without writing when the asset couldn't bake with the result. Read the settings
	/// back with [`Self::image_settings`] or [`Self::model`].
	pub async fn set_settings(&self, id: &str, changes: &[SettingChange]) -> Result<(), String> {
		let own = self.changed_settings(id, changes).await?;
		let text = serde_json::to_string_pretty(&own).map_err(|error| {
			format!("The settings of '{id}' could not be written ({error}). The most likely cause is a value JSON can't hold. Report it as a bug.")
		})?;
		self.storage_backend.write(&settings_file(id), text.as_bytes()).await
	}

	/// The settings the asset `id` would have of its own with `changes` made, once a bake would take them.
	async fn changed_settings(&self, id: &str, changes: &[SettingChange]) -> Result<asset::BEADType, String> {
		let url = ResourceId::new(id);
		let mut own = self.own_settings(id).await?.unwrap_or_else(|| serde_json::json!({}));
		for (path, value) in changes {
			let path: Vec<_> = path.iter().map(String::as_str).collect();
			own = asset::settings::with_setting(Some(own), &path, value.clone())?;
		}
		let checked = match url.get_asset_type().to_ascii_lowercase().as_str() {
			"png" | "jpg" | "jpeg" | "exr" => asset::settings::check_image_settings(&own),
			"gltf" | "glb" | "fbx" | "obj" | gltf::MESH_FILE_ASSET_TYPE => {
				let (_, _, settings) = gltf::load_model_settings(self.storage_backend.as_ref(), url, Some(&own)).await?;
				asset::settings::check_model_settings(url, &settings)
			}
			_ => Err("only images and models have settings a tool can change".to_string()),
		};
		checked.map_err(|problem| {
			let named: Vec<_> = changes.iter().map(|(path, _)| format!("`{}`", path.join("."))).collect();
			format!(
				"The settings of '{id}' can't change {}: {problem}. The most likely cause is a value outside what the setting takes. Give one the assets reference lists. See {}.",
				named.join(", "),
				crate::online_docs_url("reference/assets#sidecars")
			)
		})?;
		Ok(own)
	}

	/// Reads the settings the asset `id` has of its own, or `None` when it has no file for them.
	async fn own_settings(&self, id: &str) -> Result<Option<asset::BEADType>, String> {
		let file = settings_file(id);
		self.storage_backend
			.load_bead(ResourceId::new(&file))
			.await
			.map_err(|error| {
				error.describe(&file, || {
					format!(
						"The settings file '{file}' could not be read. The most likely cause is a file that isn't valid JSON5. Fix or delete the file, then try again."
					)
				})
			})
	}

	/// Deletes the source `id` for good, as a tool does to undo a file it created. A missing one counts as deleted.
	pub async fn remove_source(&self, id: &str) -> Result<(), String> {
		let result = self.storage_backend.remove(id).await;
		self.epoch.fetch_add(1, Ordering::AcqRel);
		result
	}

	/// Moves the source `from` to `to` and nothing else. Use [`Self::rename_source`] to keep what refers to it right.
	pub(super) async fn move_source(&self, from: &str, to: &str) -> Result<(), String> {
		let result = self.storage_backend.rename(from, to).await;
		self.epoch.fetch_add(1, Ordering::AcqRel);
		result
	}

	/// Registers root `id` for hot-reload tracking, keeping its initial `baked_at` so newer bakes trigger updates.
	#[cfg(debug_assertions)]
	pub(crate) fn track_resource(&self, id: &str, baked_at: u64) {
		let mut hot_reload = self.hot_reload.lock();

		if !hot_reload.tracked.contains_key(id) {
			hot_reload.tracked.insert(id.to_owned(), baked_at);
		}
	}

	/// Starts debounced source watching, invoking `changed` (call [`AssetWorkers::reload_changed`] in response); returns `None` if unsupported.
	#[cfg(debug_assertions)]
	pub fn watch(&self, changed: impl Fn() + Send + 'static) -> Option<SourceWatcher> {
		let roots = self.storage_backend.watch_paths(true);
		if roots.is_empty() {
			return None;
		}

		let mut watcher = match notify_debouncer_full::new_debouncer(
			std::time::Duration::from_millis(250),
			None,
			move |result: notify_debouncer_full::DebounceEventResult| match result {
				Ok(_) => changed(),
				Err(errors) => log::warn!(
					"Asset watching reported an error. The most likely cause is that the development asset directory became inaccessible: {errors:?}"
				),
			},
		) {
			Ok(watcher) => watcher,
			Err(error) => {
				log::warn!(
					"Asset watching could not start. The most likely cause is that the platform watcher is unavailable: {error}"
				);

				return None;
			}
		};

		for root in &roots {
			// A mount that isn't discovered, such as the application directory, is watched only for its own files.
			let mode = if root.recursive {
				notify_debouncer_full::notify::RecursiveMode::Recursive
			} else {
				notify_debouncer_full::notify::RecursiveMode::NonRecursive
			};
			if let Err(error) = watcher.watch(&root.path, mode) {
				log::warn!(
					"Asset watching could not watch '{}'. The most likely cause is that the directory is inaccessible: {error}",
					root.path.display()
				);

				return None;
			}
		}

		Some(SourceWatcher { _debouncer: watcher })
	}

	/// Sends every resource a later source change rebakes and publishes to `listener`.
	#[cfg(debug_assertions)]
	pub(crate) fn subscribe(&self, listener: flume::Sender<crate::resource::ResourceUpdate>) {
		self.hot_reload.lock().listeners.push(listener);
	}
}

/// Keeps the [`AssetManager::watch`] debouncer alive; dropping it stops watching.
#[cfg(debug_assertions)]
pub struct SourceWatcher {
	/// Held only so that dropping the watcher stops the watch.
	_debouncer: notify_debouncer_full::Debouncer<
		notify_debouncer_full::notify::RecommendedWatcher,
		notify_debouncer_full::RecommendedCache,
	>,
}

enum InFlightBakeRole<'m> {
	/// The caller runs the bake, announces its result, and drops the cleanup guard once it finishes.
	Leader(
		announcement::Announcer<Result<BakeOutcome, LoadMessages>>,
		InFlightBakeCleanup<'m>,
	),
	Follower(announcement::Listener<Result<BakeOutcome, LoadMessages>>),
}

/// The `InFlightBakeCleanup` struct removes a leader entry when its future completes, is canceled, or unwinds.
struct InFlightBakeCleanup<'m> {
	manager: &'m AssetManager,
	id: String,
}

impl Drop for InFlightBakeCleanup<'_> {
	fn drop(&mut self) {
		self.manager.in_flight_bakes.lock().remove(&self.id);
	}
}

#[cfg(debug_assertions)]
#[derive(Default)]
struct HotReloadState {
	/// Tracked hot-reload roots mapped to their last published `baked_at` timestamp.
	tracked: HashMap<String, u64>,
	/// Each root being checked; a root missing from the map is idle.
	reloads: HashMap<String, RootReload>,
	/// Who receives each published root; one that hung up is dropped.
	listeners: Vec<flume::Sender<crate::resource::ResourceUpdate>>,
}

/// Transitions `root` to `Running` (returning `true`) or marks an active reload `Rerun` (returning `false`) to avoid overlapping checks.
#[cfg(debug_assertions)]
fn begin_reload(reloads: &mut HashMap<String, RootReload>, root: &str) -> bool {
	if let Some(reload) = reloads.get_mut(root) {
		*reload = RootReload::Rerun;

		false
	} else {
		reloads.insert(root.to_owned(), RootReload::Running);

		true
	}
}

/// The `RootReload` enum is the phase of one root's hot-reload rebake.
#[cfg(debug_assertions)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum RootReload {
	/// One rebake runs and no source changed since it started.
	Running,
	/// A source changed while the rebake ran, so another rebake follows it.
	Rerun,
}

/// The `LoadMessages` enum identifies failures while an asset is loaded, baked, or stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadMessages {
	/// The asset was not found in the storage backend.
	NoAsset,
	/// No asset handler was found for the asset.
	NoAssetHandler,
	/// The asset or one of its dependencies could not be baked or loaded.
	FailedToBake { asset: String, error: LoadErrors },
	/// The asset matches an excluded pattern, so it is never baked. See [`AssetManager::set_excluded_assets`].
	Excluded { asset: String },
	/// The asset could not be stored in the resource storage backend.
	FailedToStore { asset: String, error: String },
	/// No asset worker was available to execute the request.
	ExecutionUnavailable,
}

impl<'s> AssetWorkers<'s> {
	/// Bakes `id` unconditionally (reusing current dependencies; use [`Self::rebuild`] to rebuild dependencies too).
	pub async fn bake(&self, id: &str) -> Result<(), LoadMessages> {
		self.dispatch_bake_in_scope(id, BakeMode::Always, BakeOrigin::Root)
			.await
			.map(|_| ())
	}

	/// Bakes `id` only if missing or any recorded input (sources, deps, queries, listings, settings) changed.
	pub async fn bake_if_stale(&self, id: &str) -> Result<(), LoadMessages> {
		self.dispatch_bake_in_scope(id, BakeMode::IfStale, BakeOrigin::Root)
			.await
			.map(|_| ())
	}

	/// Rebuilds `id` and all its dependencies once per manager regardless of stored freshness.
	pub async fn rebuild(&self, id: &str) -> Result<(), LoadMessages> {
		self.dispatch_bake_in_scope(id, BakeMode::Forced, BakeOrigin::Root)
			.await
			.map(|_| ())
	}

	/// Returns the stored asset, after baking it when it is missing or stale; see [`Self::bake_if_stale`].
	pub async fn bake_if_not_exists<M: Model>(&self, id: &str) -> Result<Link<M>, LoadMessages> {
		self.bake_if_not_exists_serialized(id).await.map(Into::into)
	}

	/// Returns the stored resource after ensuring its complete source provenance is current.
	pub(crate) async fn bake_if_not_exists_serialized(&self, id: &str) -> Result<crate::SerializableResource, LoadMessages> {
		self.bake_if_stale(id).await?;

		self.manager
			.resource_storage_backend
			.read(ResourceId::new(id))
			.await
			.map(|(resource, _)| resource)
			.ok_or(LoadMessages::NoAsset)
	}

	/// Invalidates freshness caches and schedules checks for all tracked roots on [`AssetManager::watch`] notifications.
	#[cfg(debug_assertions)]
	pub fn reload_changed(&self) {
		// The checks made before the change no longer hold.
		self.manager.epoch.fetch_add(1, Ordering::AcqRel);

		let roots = {
			let mut hot_reload = self.manager.hot_reload.lock();
			let hot_reload = &mut *hot_reload;

			hot_reload
				.tracked
				.keys()
				.filter(|root| begin_reload(&mut hot_reload.reloads, root))
				.cloned()
				.collect::<Vec<_>>()
		};

		for root in roots {
			self.dispatch_reload(root);
		}
	}

	/// Refreshes tracked root `id` in the background and publishes updates via [`crate::resource::ResourceUpdateListener`] when newer.
	#[cfg(debug_assertions)]
	pub(crate) fn refresh(&self, id: &str) {
		if begin_reload(&mut self.manager.hot_reload.lock().reloads, id) {
			self.dispatch_reload(id.to_owned());
		}
	}

	/// Checks `root` on a worker.
	#[cfg(debug_assertions)]
	fn dispatch_reload(&self, root: String) {
		// Nobody waits on the check: it publishes what it rebuilt, and the workers finish it before they stop.
		drop(self.spawn(move |workers| workers.reload_resource(root)));
	}

	/// Re-checks `id` and publishes an update whenever `baked_at` advanced (even if another root's check triggered the rebuild).
	#[cfg(debug_assertions)]
	async fn reload_resource(self, id: String) {
		// Enter the shared bake registry so a resource several changed roots use is rebuilt once.
		let current = self
			.dispatch_bake_in_scope(&id, BakeMode::IfStale, BakeOrigin::Background)
			.await
			.is_ok();

		if current
			&& let Some(resource) = self
				.manager
				.resource_storage_backend
				.read_metadata(ResourceId::new(&id))
				.await
		{
			let mut hot_reload = self.manager.hot_reload.lock();
			let hot_reload = &mut *hot_reload;

			if let Some(published) = hot_reload.tracked.get_mut(&id)
				&& *published != resource.baked_at()
			{
				*published = resource.baked_at();

				let update = crate::resource::ResourceUpdate::new(id.clone(), resource.class().to_string());
				hot_reload.listeners.retain(|listener| listener.send(update.clone()).is_ok());
			}
		}

		// Keep `id` marked `Running` across rerun dispatch so intervening edits queue another rerun instead of racing.
		let rerun = {
			let mut hot_reload = self.manager.hot_reload.lock();

			match hot_reload.reloads.get(&id) {
				Some(RootReload::Rerun) => {
					hot_reload.reloads.insert(id.clone(), RootReload::Running);

					true
				}
				Some(RootReload::Running) | None => {
					hot_reload.reloads.remove(&id);

					false
				}
			}
		};

		if rerun {
			self.dispatch_reload(id);
		}
	}

	/// Runs a bake with an explicit owner, inheriting the root memory lease for dependencies.
	pub(super) async fn dispatch_bake_in_scope(
		&self,
		id: &str,
		mode: BakeMode,
		origin: BakeOrigin<'s>,
	) -> Result<BakeOutcome, LoadMessages> {
		// An excluded asset fails before any freshness check, so even a stored resource is never rebaked or reused.
		if self.manager.is_excluded(id) {
			let message = format!(
				"Asset '{id}' is excluded from baking. The most likely cause is that a `assets.exclude` pattern matches it while an application or another asset still uses it. Stop using the asset, or remove its pattern from `assets.exclude`. See {}.",
				online_docs_url(EXCLUDED_ASSETS_DOCS_PATH)
			);

			log::warn!("{message}");

			#[cfg(debug_assertions)]
			{
				let id = ResourceId::new(id);

				self.manager.resource_trace.clear(id);

				self.manager.resource_trace.record(id, ResourceTraceLevel::Error, message);

				self.manager.persist_resource_trace(id);
			}

			return Err(LoadMessages::Excluded { asset: id.to_owned() });
		}

		// Waiting on a bake that waits on this one would never end.
		if origin.waits_on(id) {
			log::warn!(
				"Asset '{id}' depends on itself through another asset. The most likely cause is a reference that leads back to it, such as a material that names itself as its parent. Remove one reference of the cycle."
			);

			return Err(LoadMessages::FailedToBake {
				asset: id.to_owned(),
				error: LoadErrors::DependencyCycle,
			});
		}

		// What the store held when this request came, which the bake that answers it must have seen.
		let requested_at = self.manager.store_generation.load(Ordering::Acquire);

		// Bind the listener first so the registry lock is released before waiting on the leader.
		let listener = self
			.manager
			.in_flight_bakes
			.lock()
			.get(id)
			.map(announcement::Announcement::listener);

		if let Some(notification) = listener
			&& let Some(result) = self.follow(id, notification, requested_at).await
		{
			return result;
		}

		let is_root = matches!(origin, BakeOrigin::Root | BakeOrigin::Background);

		// Counting starts before admission, so roots still waiting for memory keep the flush from running early.
		let root = is_root.then(|| RootInFlight::enter(self));
		let result = self.admit_and_bake(id, mode, origin, requested_at).await;

		// The root that leaves last returns once the flush is done, so its caller finds every stored resource durable.
		if let Some(flushed) = root.and_then(RootInFlight::leave) {
			let _ = flushed.await;
		}

		result
	}

	/// Admits a bake and runs it as the leader, or waits for the leader that already runs it.
	async fn admit_and_bake(
		&self,
		id: &str,
		mode: BakeMode,
		origin: BakeOrigin<'s>,
		requested_at: u64,
	) -> Result<BakeOutcome, LoadMessages> {
		let is_root = matches!(origin, BakeOrigin::Root | BakeOrigin::Background);

		let (dependency_memory, mut ancestors) = match origin {
			BakeOrigin::Dependency { memory, ancestors } => (memory, ancestors),
			BakeOrigin::Root | BakeOrigin::Background => (None, Vec::new()),
		};
		ancestors.push(id.to_owned());
		// Retry followers whose leader observed an older store, retaining the root admission rule.
		let (notification, registry_cleanup, memory) = loop {
			let memory = match (is_root, &self.manager.bake_memory_budget) {
				(true, Some(budget)) => Some(budget.acquire().await),
				_ => dependency_memory.clone(),
			};
			match self.manager.register_bake(id) {
				InFlightBakeRole::Leader(notification, cleanup) => break (notification, cleanup, memory),
				InFlightBakeRole::Follower(notification) => {
					drop(memory);
					if let Some(result) = self.follow(id, notification, requested_at).await {
						return result;
					}
				}
			}
		};

		let id = id.to_owned();

		let task = self.spawn(move |workers| async move {
			// The task owns cleanup before it first runs, so a parent that stops waiting can't leave the entry behind.
			let _registry_cleanup = registry_cleanup;

			// Dependencies inherit their admitted root's lease and use separate arenas without another admission wait.
			let allocator = BakeAllocator::in_tree(memory);

			let result = workers.ensure_baked_uncoalesced(&id, mode, &ancestors, &allocator).await;

			// A root that reused a current resource wrote nothing, so it doesn't ask for the flush.
			if is_root && matches!(result, Ok(BakeOutcome::Baked) | Err(_)) {
				workers.manager.unflushed.store(true, Ordering::Release);
			}

			let _ = notification.announce(result.clone());

			result
		});

		task.await.map_err(|_| LoadMessages::ExecutionUnavailable)?
	}

	/// Awaits the leader's result, or returns `None` if the leader checked against a store older than `requested_at`.
	async fn follow(
		&self,
		id: &str,
		notification: announcement::Listener<Result<BakeOutcome, LoadMessages>>,
		requested_at: u64,
	) -> Option<Result<BakeOutcome, LoadMessages>> {
		let result = match notification.listen().await {
			Ok(result) => result,
			Err(_) => return Some(Err(LoadMessages::ExecutionUnavailable)),
		};
		(!self.checked_before(id, requested_at)).then_some(result)
	}

	/// True if `id`'s cached check queried a store older than `generation` and may have missed newer resources.
	fn checked_before(&self, id: &str, generation: u64) -> bool {
		self.manager
			.checked
			.lock()
			.get(id)
			.is_some_and(|(_, checked_at, _)| checked_at.is_some_and(|checked_at| checked_at < generation))
	}

	/// Runs `body` inside one shared flush scope so intermediate root completions (such as between `bake_ids` and
	/// `bake_assembled`) do not trigger a premature durable `persist()` before the entire batch finishes.
	pub async fn batch_flush<T>(&self, body: impl AsyncFnOnce() -> T) -> T {
		let root = RootInFlight::enter(self);
		let result = body().await;
		if let Some(flushed) = root.leave() {
			let _ = flushed.await;
		}
		result
	}

	/// Persists stored resources on a worker so abandoned callers still flush before workers stop (crash before flush rolls back cleanly).
	fn flush(&self) -> utils::r#async::oneshot::Receiver<()> {
		self.spawn(|workers| async move {
			if let Err(error) = workers.manager.resource_storage_backend.persist().await {
				log::warn!("{error}");
			}
		})
	}

	/// Returns sorted non-excluded resource IDs matching `query` plus their set fingerprint after freshening each match.
	///
	/// A match whose source was deleted is left out. The store keeps it until something removes it, and it can't bake again,
	/// so it would fail every bake that gathers it.
	pub(in crate::asset) async fn query_matches(
		&self,
		query: &crate::resource::storage_backend::Query,
		origin: BakeOrigin<'s>,
	) -> Result<(Vec<String>, u64), ()> {
		use utils::r#async::StreamExt as _;

		let page = self
			.manager
			.resource_storage_backend
			.query(query.clone())
			.await
			.map_err(|_| ())?;
		let mut ids = page
			.items
			.into_iter()
			.map(|(stored, _)| stored.id().to_owned())
			// The bake that asks never matches itself: making itself current would wait on its own bake.
			.filter(|id| !self.manager.is_excluded(id) && !origin.waits_on(id))
			.collect::<Vec<_>>();
		ids.sort_unstable();

		let checks = ids.into_iter().map(|id| {
			let origin = origin.clone();

			async move {
				// The dispatch is boxed because a freshness check that runs a query re-enters the dispatcher.
				let baked = Box::pin(self.dispatch_bake_in_scope(&id, BakeMode::IfStale, origin)).await;
				let stored = self
					.manager
					.resource_storage_backend
					.read_metadata(ResourceId::new(&id))
					.await;

				match (baked, stored) {
					(Ok(_), Some(resource)) => Some((id, resource_fingerprint(&resource))),
					(Ok(_), None) => None,
					(Err(_), _) => {
						let base = ResourceId::new(&id).get_base();
						let version = self.manager.storage_backend.version(ResourceId::new(base.as_ref())).await;
						let deleted = version.is_ok_and(|version| version == AssetVersion::missing());
						(!deleted).then_some((id, MISSING_RESOURCE))
					}
				}
			}
		});

		let matches = utils::r#async::stream::iter(checks)
			.buffered(INPUT_CHECK_CONCURRENCY)
			.filter_map(|entry| async move { entry })
			.collect::<Vec<_>>()
			.await;

		let fingerprint = set_fingerprint(matches.iter().map(|(id, fingerprint)| (id.as_str(), *fingerprint)));

		Ok((matches.into_iter().map(|(id, _)| id).collect(), fingerprint))
	}

	/// Runs one asset handler invocation directly without in-flight coalescing.
	async fn bake_uncoalesced(
		&self,
		id: &str,
		forced: bool,
		ancestors: &[String],
		allocator: &BakeAllocator<'s>,
	) -> Result<(), LoadMessages> {
		let id = ResourceId::new(id);

		#[cfg(debug_assertions)]
		{
			self.manager.resource_trace.clear(id);

			self.manager.persist_resource_trace(id);
		}

		let asset_type = id.get_asset_type();

		let Some(asset_handler) = self
			.manager
			.asset_handlers
			.iter()
			.find(|handler| handler.can_handle(asset_type))
		else {
			let message = format!(
				"No asset handler found for '{}'. The most likely cause is an unsupported file extension or missing handler registration. See {}.",
				id.as_ref(),
				online_docs_url(ASSETS_DOCS_PATH)
			);

			log::warn!("{message}");

			#[cfg(debug_assertions)]
			{
				self.manager.resource_trace.record(id, ResourceTraceLevel::Error, message);

				self.manager.persist_resource_trace(id);
			}

			return Err(LoadMessages::NoAssetHandler);
		};

		let start_time = std::time::Instant::now();
		// Every return from here on is the end of a bake; the run records it as failed unless it succeeded below.
		// `ancestors` ends with `id`; the rest are the IDs waiting on this bake.
		let run = self
			.manager
			.bakes
			.begin(id.as_ref(), &ancestors[..ancestors.len().saturating_sub(1)]);

		self.manager.begin_provenance(id.as_ref());

		// Everything the handler observes during this invocation becomes the provenance of what it stores.
		let inputs = Mutex::new(Vec::new());
		let outputs = Mutex::new(Vec::new());

		let tracking_storage_backend = TrackingStorageBackend {
			inner: self.manager.storage_backend.as_ref(),
			manager: self.manager,
			inputs: &inputs,
		};

		let context = BakeContext {
			asset_manager: self.manager,
			workers: self,
			asset_storage_backend: &tracking_storage_backend,
			allocator,
			requested: id,
			outputs: &outputs,
			ancestors,
			forced,
		};

		context.setting(&asset_handler.setting_name());

		let bake = async { asset_handler.bake(context, id).await };
		#[cfg(debug_assertions)]
		let baked = super::workers::try_asset_operation(bake).await.unwrap_or_else(|message| {
			self.manager.resource_trace.record(id, ResourceTraceLevel::Error, message);
			Err(LoadErrors::FailedToProcess)
		});
		#[cfg(not(debug_assertions))]
		let baked = bake.await;

		// Verify the handler stored `id` itself and strip it from `outputs` (which lists only secondary outputs).
		let result = baked.and_then(|()| {
			let mut outputs = outputs.lock();
			let index = outputs
				.binary_search_by(|output| output.as_str().cmp(id.as_ref()))
				.map_err(|_| LoadErrors::RequestedNotStored)?;
			outputs.remove(index);
			Ok(())
		});

		let result = match result {
			Ok(()) => Ok(()),
			Err(LoadErrors::FailedToStore) => {
				#[cfg(debug_assertions)]
				self.manager.resource_trace.record(
					id,
					ResourceTraceLevel::Error,
					"Failed to store the requested resource. The resource storage backend likely rejected a resource write."
						.to_string(),
				);

				Err(LoadMessages::FailedToStore {
					asset: id.to_string(),
					error: format!(
						"Failed to store asset {:#?}. The resource storage backend likely rejected a resource write.",
						id
					),
				})
			}
			Err(error) => {
				#[cfg(debug_assertions)]
				if !self.manager.resource_trace.has_error(id) {
					self.manager.resource_trace.record(
						id,
						ResourceTraceLevel::Error,
						format!(
							"Could not bake asset '{}'. Cause: {} Fix: {} See {}.",
							id.as_ref(),
							error.message(),
							error.fix(),
							online_docs_url(ASSETS_DOCS_PATH)
						),
					);
				}

				Err(LoadMessages::FailedToBake {
					asset: id.to_string(),
					error,
				})
			}
		};

		#[cfg(debug_assertions)]
		self.manager.persist_resource_trace(id);

		result?;

		let mut outputs = outputs.into_inner();
		let mut inputs = inputs.into_inner();
		// What the bake read back of its own resources is no input: it is the result.
		inputs.retain(
			|input| !matches!(input, BakeInput::Resource { id: read, .. } if read == id.as_ref() || outputs.binary_search(read).is_ok()),
		);

		// Only bakes of `id` change its outputs, and one runs at a time.
		let previous = self
			.manager
			.read_provenance(id.as_ref())
			.map(|provenance| provenance.outputs)
			.unwrap_or_default();
		for output in previous.iter().filter(|output| outputs.binary_search(output).is_err()) {
			self.manager.release_output(id.as_ref(), output).await;
		}

		// Write provenance last so only fully completed bakes count as current.
		self.manager.update_provenance(id.as_ref(), &mut |record| {
			record.inputs = Some(std::mem::take(&mut inputs));
			record.outputs = std::mem::take(&mut outputs);
			true
		});

		log::trace!("Baked '{:#?}' resource in {:#?}", id, start_time.elapsed());
		run.succeeded();

		Ok(())
	}

	/// Ensures `id` is current according to `mode` without consulting the in-flight registry.
	async fn ensure_baked_uncoalesced(
		&self,
		id: &str,
		mode: BakeMode,
		ancestors: &[String],
		allocator: &BakeAllocator<'s>,
	) -> Result<BakeOutcome, LoadMessages> {
		let epoch = self.manager.epoch.load(Ordering::Acquire);

		// A forced rebuild builds each resource once per process, then treats it like any other.
		let forced = mode == BakeMode::Forced && !self.manager.stored_in_process(id);
		let check = mode == BakeMode::IfStale || (mode == BakeMode::Forced && !forced);

		if check
			&& let Some((checked_at, store_generation, result)) = self.manager.checked.lock().get(id)
			&& *checked_at == epoch
			&& store_generation.is_none_or(|generation| generation == self.manager.store_generation.load(Ordering::Acquire))
		{
			return result.clone().map(|()| BakeOutcome::Current);
		}

		let generation_before = self.manager.store_generation.load(Ordering::Acquire);
		let result = self
			.ensure_baked_unchecked(id, mode, forced, check, ancestors, allocator)
			.await;

		// A provisional answer depends on a bake that hasn't decided its own freshness, so it isn't remembered.
		if matches!(result, Ok(BakeOutcome::Provisional)) {
			return result;
		}

		// Query-dependent bakes stay cached only while `store_generation` is unchanged.
		let observes_store = self
			.manager
			.read_provenance_without_outputs(id)
			.as_ref()
			.and_then(Provenance::inputs)
			.is_some_and(|inputs| inputs.iter().any(|input| matches!(input, BakeInput::Query { .. })));
		let store_generation = observes_store.then_some(generation_before);

		self.manager
			.checked
			.lock()
			.insert(id.to_owned(), (epoch, store_generation, result.clone().map(|_| ())));

		result
	}

	/// Does the work of [`Self::ensure_baked_uncoalesced`] once no earlier check of `id` in this epoch answers it.
	async fn ensure_baked_unchecked(
		&self,
		id: &str,
		mode: BakeMode,
		forced: bool,
		check: bool,
		ancestors: &[String],
		allocator: &BakeAllocator<'s>,
	) -> Result<BakeOutcome, LoadMessages> {
		let provenance = self.manager.read_provenance_without_outputs(id);
		let origin = || BakeOrigin::Dependency {
			memory: allocator.shared_lease(),
			ancestors: ancestors.to_vec(),
		};

		// The IDs whose bakes store this resource: those on record, or the one the handler names for a new resource.
		let producers = match &provenance {
			Some(provenance) if provenance.inputs.is_some() => Cow::Borrowed(&[][..]),
			Some(provenance) if !provenance.producers.is_empty() => Cow::Borrowed(&provenance.producers[..]),
			_ => Cow::Owned(self.manager.named_producer(id).into_iter().collect()),
		};

		// Secondary outputs without own inputs delegate freshness to their producer bake.
		if !producers.is_empty() {
			let stored = async || {
				self.manager
					.resource_storage_backend
					.read_metadata(ResourceId::new(id))
					.await
					.is_some()
			};

			match producers.iter().find(|producer| !ancestors.contains(producer)) {
				Some(producer) => {
					// The dispatch is boxed because the producer's bake re-enters this function for its own dependencies.
					let outcome = Box::pin(self.dispatch_bake_in_scope(producer, mode, origin())).await?;

					if stored().await {
						return Ok(outcome);
					}
				}
				// All producers are ancestors deciding freshness; reuse provisionally until they resolve.
				None if stored().await => return Ok(BakeOutcome::Provisional),
				None => {}
			}
			// No producer stores the resource anymore, so only a bake of the ID itself can.
		}

		if check
			&& let Some(inputs) = provenance.as_ref().and_then(Provenance::inputs)
			&& self
				.manager
				.resource_storage_backend
				.read_metadata(ResourceId::new(id))
				.await
				.is_some()
		{
			match self.first_changed_input(inputs, origin).await {
				Ok(outcome) => return Ok(outcome),
				Err(changed) => log::info!(
					"Re-baking stale asset '{id}'. Its input '{changed}' changed since the stored resource was produced."
				),
			}
		}

		self.bake_uncoalesced(id, forced, ancestors, allocator)
			.await
			.map(|()| BakeOutcome::Baked)
	}

	/// Checks all `inputs` concurrently, returning current/provisional status or the first changed input key.
	async fn first_changed_input(
		&self,
		inputs: &[BakeInput],
		origin: impl Fn() -> BakeOrigin<'s>,
	) -> Result<BakeOutcome, String> {
		use utils::r#async::StreamExt as _;

		let checks = inputs.iter().map(|input| {
			let origin = &origin;

			async move { (input, self.input_changed(input, origin).await) }
		});

		// Inputs are independent; bound the pressure on metadata and workers, and stop after the first change.
		let mut checks = std::pin::pin!(utils::r#async::stream::iter(checks).buffer_unordered(INPUT_CHECK_CONCURRENCY));

		let mut outcome = BakeOutcome::Current;
		while let Some((input, check)) = checks.next().await {
			match check {
				InputCheck::Unchanged => {}
				InputCheck::Provisional => outcome = BakeOutcome::Provisional,
				InputCheck::Changed => return Err(input.key()),
			}
		}

		Ok(outcome)
	}

	/// Checks if one recorded input still matches, freshening referenced resources first.
	async fn input_changed(&self, input: &BakeInput, origin: &impl Fn() -> BakeOrigin<'s>) -> InputCheck {
		let changed = match input {
			BakeInput::Source { id, version } => source_changed(id, version, self.manager).await,
			BakeInput::Resource { id, fingerprint } => {
				// The dispatch is boxed because the dependency's own check re-enters this function.
				let baked = Box::pin(self.dispatch_bake_in_scope(id, BakeMode::IfStale, origin())).await;
				let current = match baked {
					Ok(_) => self
						.manager
						.resource_storage_backend
						.read_metadata(ResourceId::new(id))
						.await
						.map_or(MISSING_RESOURCE, |resource| resource_fingerprint(&resource)),
					Err(_) => MISSING_RESOURCE,
				};

				if current == *fingerprint && baked == Ok(BakeOutcome::Provisional) {
					return InputCheck::Provisional;
				}

				current != *fingerprint
			}
			BakeInput::Query {
				class,
				predicates,
				fingerprint,
			} => {
				let query = BakeInput::recorded_query(class, predicates);

				!matches!(self.query_matches(&query, origin()).await, Ok((_, current)) if current == *fingerprint)
			}
			BakeInput::Listing { pattern, fingerprint } => {
				!matches!(self.manager.source_listing(pattern).await, Ok((_, current)) if current == *fingerprint)
			}
			BakeInput::Setting { name, fingerprint } if name == SHADER_COMPILER_SETTING => {
				self.manager.shader_compiler_fingerprint().await != *fingerprint
			}
			BakeInput::Setting { .. } | BakeInput::Parameter { .. } | BakeInput::ParameterScope { .. } => {
				self.manager.configuration_changed(input)
			}
		};

		if changed { InputCheck::Changed } else { InputCheck::Unchanged }
	}
}

impl AssetManager {
	/// Returns the fingerprint for `name` (store-computed for [`STORE_SETTING`], declared value, or `0`).
	pub(in crate::asset) fn setting(&self, name: &str) -> u64 {
		if name == STORE_SETTING {
			return self.resource_storage_backend.settings_fingerprint();
		}

		self.settings.get(name).copied().unwrap_or(0)
	}

	/// Returns whether `input` is a setting or parameters whose value differs from the recorded one. The caller checks
	/// the shader compiler's setting, which must be awaited, and every other kind of input itself.
	fn configuration_changed(&self, input: &BakeInput) -> bool {
		match input {
			BakeInput::Setting { name, fingerprint } => self.setting(name) != *fingerprint,
			BakeInput::Parameter { name, fingerprint } => {
				parameter_fingerprint(self.parameters[..].get_parameter(name)) != *fingerprint
			}
			BakeInput::ParameterScope { prefix, fingerprint } => {
				parameters_fingerprint(parameters_under(&self.parameters, prefix)) != *fingerprint
			}
			BakeInput::Source { .. } | BakeInput::Resource { .. } | BakeInput::Query { .. } | BakeInput::Listing { .. } => {
				false
			}
		}
	}

	/// Walks provenance records (without baking) to check if `id` and its dependencies match current app settings and parameters (excluding shader toolchain) so stale-while-revalidate can safely serve it.
	#[cfg(debug_assertions)]
	pub(crate) fn baked_under_current_settings(&self, id: &str) -> bool {
		let mut pending = vec![id.to_owned()];
		// Resources several records were baked from, such as a shared shader module, are walked once.
		let mut visited = HashSet::default();

		while let Some(id) = pending.pop() {
			if visited.contains(&id) {
				continue;
			}
			let provenance = self.read_provenance_without_outputs(&id);
			visited.insert(id);
			// A resource without a record is answered as stored; its bake records what it reads.
			let Some(provenance) = provenance else {
				continue;
			};

			match provenance.inputs {
				Some(inputs) => {
					for input in inputs {
						match input {
							BakeInput::Resource { id, .. } => pending.push(id),
							BakeInput::Setting { name, .. } if name == SHADER_COMPILER_SETTING => {}
							input if self.configuration_changed(&input) => return false,
							_ => {}
						}
					}
				}
				// A resource only its producers store was baked under their settings.
				None => pending.extend(provenance.producers),
			}
		}

		true
	}

	/// Lazily hashes the shader compiler identity (`0` if unidentified) so non-shader bakes don't invoke the toolchain.
	pub(in crate::asset) async fn shader_compiler_fingerprint(&self) -> u64 {
		use std::hash::Hasher as _;

		let Ok(identity) = self.shader_compiler.identity().await else {
			return 0;
		};
		let mut hasher = crate::asset::provenance::fingerprint_hasher();
		hasher.write(identity.as_bytes());

		// Zero is reserved for an unidentified toolchain.
		hasher.finish().max(1)
	}

	/// Returns whether this manager stored the resource `id` since it was created.
	pub(in crate::asset) fn stored_in_process(&self, id: &str) -> bool {
		self.stored.lock().contains(id)
	}

	/// Records that this manager stored the resource `id`, so a forced rebuild builds it only once.
	pub(in crate::asset) fn mark_stored_in_process(&self, id: &str) {
		self.stored.lock().insert(id.to_owned());
		self.store_generation.fetch_add(1, Ordering::AcqRel);
	}

	/// Returns the IDs of the source assets the glob `pattern` matches, sorted, and the fingerprint of that list.
	pub(in crate::asset) async fn source_listing(&self, pattern: &str) -> Result<(Vec<String>, u64), ()> {
		let epoch = self.epoch.load(Ordering::Acquire);
		let pattern = Glob::new(pattern);
		let matching = |sources: &[String]| {
			sources
				.iter()
				.filter(|source| pattern.matches(source))
				.cloned()
				.collect::<Vec<_>>()
		};

		// Share one directory walk per epoch and filter under the lock to avoid cloning the full list.
		let cached = match &*self.sources.lock() {
			Some((listed_at, sources)) if *listed_at == epoch => Some(matching(sources)),
			_ => None,
		};

		let ids = match cached {
			Some(ids) => ids,
			None => {
				let mut sources = self
					.storage_backend
					.discover()
					.await
					.map_err(|_| ())?
					.into_iter()
					.map(crate::asset::AssetSource::into_id)
					.collect::<Vec<_>>();
				sources.sort_unstable();

				let ids = matching(&sources);
				*self.sources.lock() = Some((epoch, sources));

				ids
			}
		};

		let fingerprint = set_fingerprint(ids.iter().map(|id| (id.as_str(), 0)));

		Ok((ids, fingerprint))
	}

	/// Registers one requested resource before it is submitted to a worker.
	fn register_bake(&self, id: &str) -> InFlightBakeRole<'_> {
		let mut registry = self.in_flight_bakes.lock();

		match registry.entry(id.to_owned()) {
			Occupied(entry) => InFlightBakeRole::Follower(entry.get().listener()),
			Vacant(entry) => {
				let (announcer, announcement) = announcement::Announcement::new();

				entry.insert(announcement);

				let registry_cleanup = InFlightBakeCleanup {
					manager: self,
					id: id.to_owned(),
				};

				InFlightBakeRole::Leader(announcer, registry_cleanup)
			}
		}
	}

	/// Copies the latest in-memory trace into development resource storage for external tools.
	#[cfg(debug_assertions)]
	fn persist_resource_trace(&self, id: ResourceId<'_>) {
		if let Err(error) = self
			.resource_storage_backend
			.replace_trace(id, &self.resource_trace.items(id.as_ref()))
		{
			log::warn!(
				"Failed to store the resource trace for '{}'. The most likely cause is that development resource storage is not writable. Error: {}",
				id.as_ref(),
				error
			);
		}
	}

	/// Returns the ID the handler of `id` names as the one whose bake stores it, if any.
	fn named_producer(&self, id: &str) -> Option<String> {
		let id = ResourceId::new(id);
		let handler = self
			.asset_handlers
			.iter()
			.find(|handler| handler.can_handle(id.get_asset_type()))?;
		handler.producer(id)
	}

	/// Returns the version of source `id`, reusing an earlier lookup from the current epoch.
	pub(in crate::asset) async fn source_version(&self, id: ResourceId<'_>) -> Result<AssetVersion, asset::SourceError> {
		let Some(base) = id.try_get_base() else {
			return Ok(AssetVersion::missing());
		};
		let key = base.as_ref();
		let epoch = self.epoch.load(Ordering::Acquire);
		{
			let cache = self.source_versions.lock();
			if cache.0 == epoch
				&& let Some(version) = cache.1.get(key)
			{
				return Ok(version.clone());
			}
		}
		let version = self.storage_backend.version_in_epoch(id, epoch).await?;
		if self.epoch.load(Ordering::Acquire) == epoch {
			let mut cache = self.source_versions.lock();
			if cache.0 < epoch {
				cache.0 = epoch;
				cache.1.clear();
			}
			if cache.0 == epoch {
				cache.1.insert(key.to_owned(), version.clone());
			}
		}
		Ok(version)
	}

	/// Returns whether this manager was promised immutable sources for its whole lifetime via [`Self::verify_once`].
	pub(in crate::asset) fn is_verify_once(&self) -> bool {
		self.verify_once
	}

	/// Reads stored provenance for `id`, treating unreadable records as missing so `id` rebakes.
	fn read_provenance(&self, id: &str) -> Option<Provenance> {
		match self.resource_storage_backend.read_provenance(ResourceId::new(id)) {
			Ok(provenance) => provenance,
			Err(error) => {
				log::warn!("{error}");

				None
			}
		}
	}

	/// Reads stored provenance for `id` without scanning its secondary-output rows, for freshness checks that only
	/// inspect `inputs` and `producers`.
	fn read_provenance_without_outputs(&self, id: &str) -> Option<Provenance> {
		match self
			.resource_storage_backend
			.read_provenance_without_outputs(ResourceId::new(id))
		{
			Ok(provenance) => provenance,
			Err(error) => {
				log::warn!("{error}");

				None
			}
		}
	}

	/// Atomically updates `id`'s provenance; `update` returns whether it mutated the record.
	fn update_provenance(&self, id: &str, update: &mut dyn FnMut(&mut Provenance) -> bool) {
		if let Err(error) = self.resource_storage_backend.update_provenance(ResourceId::new(id), update) {
			log::warn!("{error}");
		}
	}

	/// Links a reused content-addressed `output` to `producer` in provenance without re-storing it.
	pub(in crate::asset) fn add_reused_output(&self, producer: &str, output: &str) {
		// A rebake reuses what its previous bake already tied, so it reads first and writes nothing.
		if self
			.read_provenance_without_outputs(output)
			.is_some_and(|record| record.producers.binary_search_by(|id| id.as_str().cmp(producer)).is_ok())
		{
			return;
		}
		self.update_provenance(producer, &mut |record| record.add_output(output));
		self.update_provenance(output, &mut |record| record.add_producer(producer));
	}

	/// Clears `id`'s recorded inputs before baking so an interrupted bake stays stale instead of looking current.
	fn begin_provenance(&self, id: &str) {
		if self
			.read_provenance_without_outputs(id)
			.is_some_and(|provenance| provenance.inputs.is_some())
		{
			self.update_provenance(id, &mut |record| record.inputs.take().is_some());
		}
	}

	/// Detaches `producer` from an unreferenced `output` and atomically deletes it if no other producer or direct bake owns it.
	async fn release_output(&self, producer: &str, output: &str) {
		let deleted = self
			.resource_storage_backend
			.delete(ResourceId::new(output), &mut |record| {
				record.producers.retain(|id| id != producer);
				// A resource that was also baked by request keeps its own record and stays.
				record.producers.is_empty() && record.inputs.is_none()
			})
			.await;
		match deleted {
			Ok(true) => {
				log::info!("Removed resource '{output}'. The latest bake of '{producer}' no longer stores it.");
				self.store_generation.fetch_add(1, Ordering::AcqRel);
			}
			Ok(false) => {}
			Err(error) => log::warn!("{error}"),
		}
	}
}

/// Erases the worker-scope lifetime from [`BakeContext`] so handlers only carry one lifetime.
pub(crate) trait BakeDispatch {
	/// Makes `id` current on the workers, as a dependency of the bake `origin` names.
	fn bake<'b>(
		&'b self,
		id: &'b str,
		mode: BakeMode,
		origin: BakeOrigin<'b>,
	) -> BoxedFuture<'b, Result<BakeOutcome, LoadMessages>>;

	/// Returns the stored resources `query` matches after making each current; see [`AssetWorkers::query_matches`].
	fn query_matches<'b>(
		&'b self,
		query: &'b crate::resource::storage_backend::Query,
		origin: BakeOrigin<'b>,
	) -> BoxedFuture<'b, Result<(Vec<String>, u64), ()>>;

	/// Makes `id`, which the resource `linker` links, current on the workers without anyone waiting for it.
	fn link(&self, id: String, linker: &str);
}

impl BakeDispatch for AssetWorkers<'_> {
	fn bake<'b>(
		&'b self,
		id: &'b str,
		mode: BakeMode,
		origin: BakeOrigin<'b>,
	) -> BoxedFuture<'b, Result<BakeOutcome, LoadMessages>> {
		// Boxed, because a dependency's bake re-enters this dispatch for its own dependencies.
		Box::pin(self.dispatch_bake_in_scope(id, mode, origin.rebind(self.manager)))
	}

	fn query_matches<'b>(
		&'b self,
		query: &'b crate::resource::storage_backend::Query,
		origin: BakeOrigin<'b>,
	) -> BoxedFuture<'b, Result<(Vec<String>, u64), ()>> {
		Box::pin(AssetWorkers::query_matches(self, query, origin.rebind(self.manager)))
	}

	fn link(&self, id: String, linker: &str) {
		let linker = linker.to_owned();
		// Nobody waits on the bake: whoever requests the resource follows it, and the workers finish it before they stop.
		drop(self.spawn(move |workers| async move {
			let result = workers.dispatch_bake_in_scope(&id, BakeMode::IfStale, BakeOrigin::Background).await;
			// The dispatch already warned about an excluded asset.
			if let Err(error) = result
				&& !matches!(error, LoadMessages::Excluded { .. })
			{
				log::warn!(
					"Resource '{id}', which '{linker}' links, could not be baked: {error:?}. The most likely cause is an error its own bake reports, or a wrong ID in '{linker}'. Fix the errors the bake of '{id}' reports, or the ID in '{linker}'."
				);
			}
		}));
	}
}

/// The `InputCheck` enum says how one recorded input of a bake stands now.
enum InputCheck {
	Unchanged,
	/// Unchanged if the bake waiting on this check finds itself current; see [`BakeOutcome::Provisional`].
	Provisional,
	Changed,
}

/// Returns source IDs from `provenance` (in [`Provenance::inputs`] order) that changed or disappeared, without needing bake settings.
pub async fn stale_sources<'a>(provenance: &'a Provenance, storage_backend: &dyn StorageBackend) -> Vec<&'a str> {
	use utils::r#async::StreamExt as _;

	let checks = provenance
		.inputs()
		.unwrap_or_default()
		.iter()
		.filter_map(|input| Some((input.source_id()?, input.source_version()?)))
		.map(|(id, version)| async move { source_changed_uncached(id, version, storage_backend).await.then_some(id) });

	utils::r#async::stream::iter(checks)
		.buffered(INPUT_CHECK_CONCURRENCY)
		.filter_map(|stale| async move { stale })
		.collect()
		.await
}

/// True if `id` differs from `recorded`, using the manager's per-epoch version cache.
async fn source_changed(id: &str, recorded: &AssetVersion, manager: &AssetManager) -> bool {
	let id = ResourceId::new(id);

	let Ok(current) = manager.source_version(id).await else {
		return true;
	};

	match recorded.compare(&current) {
		VersionChange::Unchanged => false,
		VersionChange::Changed => true,
		VersionChange::ContentDecides(recorded) => manager.storage_backend.content_hash(id).await != Ok(recorded),
	}
}

/// True if `id` differs from `recorded` (reads content only when metadata changed with same size).
async fn source_changed_uncached(id: &str, recorded: &AssetVersion, storage_backend: &dyn StorageBackend) -> bool {
	let id = ResourceId::new(id);

	let Ok(current) = storage_backend.version(id).await else {
		return true;
	};

	match recorded.compare(&current) {
		VersionChange::Unchanged => false,
		VersionChange::Changed => true,
		VersionChange::ContentDecides(recorded) => storage_backend.content_hash(id).await != Ok(recorded),
	}
}

/// Returns the fingerprint of the BESL code this crate was built with.
fn shader_code_fingerprint() -> u64 {
	use std::hash::Hasher as _;

	let mut hasher = crate::asset::provenance::fingerprint_hasher();
	hasher.write(env!("BESL_CODE_HASH").as_bytes());
	hasher.finish()
}

/// Bounds how many inputs one freshness check examines at once.
const INPUT_CHECK_CONCURRENCY: usize = 8;

const ASSETS_DOCS_PATH: &str = "reference/assets";
const EXCLUDED_ASSETS_DOCS_PATH: &str = "reference/assets#excluded-assets";

#[cfg(test)]
pub mod tests;

use std::{
	borrow::Cow,
	collections::hash_map::Entry::{Occupied, Vacant},
	num::NonZeroUsize,
	ops::Deref,
	sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use announcement;
use utils::{
	Glob,
	hash::{HashMap, HashSet},
	sync::Mutex,
};

use super::bake_state::{BakeReporter, BakeTracker};
#[cfg(debug_assertions)]
use super::resource_trace::{ResourceTrace, ResourceTraceLevel};
use super::{
	StorageBackend,
	bake_memory::{BakeAllocator, BakeMemoryBudget, MemoryLease},
	handler::{AssetHandler, BakeContext, TrackingStorageBackend, implementations::models::gltf},
	validation::ResourceValidator,
	workers::AssetWorkers,
};
use crate::asset::settings::SettingChange;
use crate::{
	Link, Model, PostProcess, ProcessedAsset,
	asset::{
		self, ResourceId,
		handler::{
			DynAssetHandler, LoadErrors, PROGRAM_TRANSFORM_SETTING, SHADER_CODE_SETTING, SHADER_COMPILER_SETTING,
			STORE_SETTING, program_generator_setting,
		},
		intercept::BakeInterceptor,
		post_process::{DynPostProcess, post_process_setting},
		provenance::{
			BakeInput, MISSING_RESOURCE, Provenance, parameter_fingerprint, parameters_fingerprint, resource_fingerprint,
			set_fingerprint,
		},
		storage_backend::{AssetVersion, VersionChange},
	},
	r#async::BoxedFuture,
	online_docs_url,
	parameters::{Parameter, Parameters as _, parameters_under},
	processing::processors::{Preview, image::ImageProcessor, preview_rgba8},
	resource::{self, StorageBackend as ResourceStorageBackend},
	shader::program::{PlatformShaderCompilerAdapter, ProgramGenerator, ProgramTransform, ShaderCompiler},
};
