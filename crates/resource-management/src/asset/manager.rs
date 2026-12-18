/// The `AssetManager` struct selects asset handlers and bakes source assets into resource storage.
///
/// Register each source format with [`Self::add_asset_handler`], then bake inside [`Self::with_workers`], whose body
/// asks the [`AssetWorkers`] it receives for bakes, or install the manager on a [`crate::ResourceManager`] for debug
/// loading. The manager owns both stores, so dropping it after its last [`Self::with_workers`] call closes them.
/// See the [assets guide](/docs/develop/resource-management/assets)
/// for supported source families and processing behavior.
pub struct AssetManager {
	asset_handlers: Vec<Box<dyn DynAssetHandler>>,
	/// The project rules every resource must pass before it is stored.
	pub(in crate::asset) resource_validators: Vec<Box<dyn ResourceValidator>>,
	/// The image pipeline every handler that produces images shares.
	pub(in crate::asset) image_processor: ImageProcessor,
	/// The generator of each material domain, such as `World` or `UI`, that every handler that bakes materials turns
	/// the BEMX graphs of that domain into programs with.
	pub(in crate::asset) program_generators: HashMap<String, Box<dyn ProgramGenerator>>,
	/// The renderer's adaptation every standalone BESL program goes through before it links.
	pub(in crate::asset) program_transform: Option<Box<dyn ProgramTransform>>,
	pub(in crate::asset) impostor_baker: Option<Box<dyn crate::asset::impostor::ImpostorBaker>>,
	/// The compiler every handler that bakes shaders compiles them with.
	pub(in crate::asset) shader_compiler: Box<dyn ShaderCompiler>,
	/// The BESL built-ins every shader a handler bakes links against, built once for the manager.
	pub(in crate::asset) besl_builtins: besl::Builtins,
	/// The caller that receives the intermediate products a bake emits, if any asked for them.
	pub(in crate::asset) interceptor: Option<Box<dyn BakeInterceptor>>,
	/// The post-processes every stored resource of their class goes through, in installation order.
	pub(in crate::asset) post_processes: Vec<Box<dyn DynPostProcess>>,
	storage_backend: Box<dyn DynStorageBackend>,
	pub(in crate::asset) resource_storage_backend: Box<dyn DynResourceStorageBackend>,
	/// The bake of each ID that runs now, which later requests for the ID wait on instead of baking it again.
	in_flight_bakes: Mutex<HashMap<String, announcement::Announcement<Result<BakeOutcome, LoadMessages>>>>,
	bake_memory_budget: Option<BakeMemoryBudget>,
	/// The bakes running and ended, reported to the reporter set with [`AssetManager::set_bake_reporter`].
	bakes: BakeTracker,
	/// The root bakes callers are waiting on, whether admitted yet or not. The last one to finish makes what they
	/// stored durable with one flush; see [`RootInFlight`].
	roots_in_flight: AtomicUsize,
	/// Whether a root stored anything since the last flush, so a bake that reused every resource doesn't flush.
	unflushed: AtomicBool,
	/// The fingerprint of every declared setting, by name. See [`AssetManager::declare_setting`].
	settings: HashMap<String, u64>,
	/// Counts the times source files may have changed. A freshness check holds until the count moves.
	epoch: AtomicU64,
	/// Whether sources hold still for this manager's whole life, so no request discards earlier checks.
	verify_once: bool,
	/// Counts the resources stored and removed. A freshness check of a bake that ran a query holds until the count
	/// moves, because what the query matches may have changed.
	store_generation: AtomicU64,
	/// The epoch each ID was last made current in and how that went, so a resource many others use is checked once.
	/// A check that depends on what the store holds also keeps the store generation it was made at.
	checked: Mutex<HashMap<String, (u64, Option<u64>, Result<(), LoadMessages>)>>,
	/// The IDs of the resources this manager stored, so a forced rebuild builds each only once.
	stored: Mutex<std::collections::HashSet<String>>,
	/// The source IDs the asset storage listed, sorted, and the epoch it listed them in.
	sources: Mutex<Option<(u64, Vec<String>)>>,
	/// The patterns of asset IDs that are never baked, from the project's `assets.exclude`.
	excluded: Vec<Glob>,
	/// Whether discovery lists an asset, from [`AssetManager::set_discovery_filter`]. Without one it lists every asset.
	discovery_filter: Option<Box<dyn Fn(&str) -> bool + Send + Sync>>,
	/// The resources assembled from what the store holds, which a full bake bakes last. See
	/// [`AssetManager::set_assembled_resources`].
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
	/// A root that nobody waits on, started by something that already discarded the earlier freshness checks: a root
	/// the manager checks again after source files changed, or a resource a bake [links](crate::Link). It is a
	/// [`Self::Root`], except that it keeps the checks, so a level that links a thousand meshes doesn't check each
	/// dependency a thousand times.
	Background,
	/// A dependency of a running bake or freshness check; it shares the parent's memory lease and leaves durability
	/// to the root. `ancestors` are the IDs waiting on it, outermost first, which it never waits on in turn.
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

/// The `RootInFlight` struct counts one root bake as in flight for as long as its caller waits on it.
///
/// A durable flush waits for the disk, and on some systems for the whole drive cache, so the manager flushes once
/// when the last root a caller requested finishes, rather than once per root, so concurrent bakes don't stall behind
/// flushes of payloads other roots are still writing.
struct RootInFlight<'w, 's> {
	workers: &'w AssetWorkers<'s>,
	/// Whether the root left through [`Self::leave`], whose caller waits for the flush.
	left: bool,
}

impl<'w, 's> RootInFlight<'w, 's> {
	fn enter(workers: &'w AssetWorkers<'s>) -> Self {
		workers.manager.roots_in_flight.fetch_add(1, Ordering::AcqRel);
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
	/// The stored resource was reused, and is current if the bake waiting on this check finds itself current: the
	/// resource, or one it is baked from, is stored by that bake, whose own freshness is still being decided.
	Provisional,
	/// The resource was baked and stored.
	Baked,
}

impl AssetManager {
	/// Creates an asset manager that bakes the sources in `storage_backend` into `resource_storage_backend`, and owns
	/// both.
	///
	/// Next, register all required formats with [`Self::add_asset_handler`], then bake inside [`Self::with_workers`].
	pub fn new<AS, RS>(storage_backend: AS, resource_storage_backend: RS) -> AssetManager
	where
		AS: StorageBackend + 'static,
		RS: ResourceStorageBackend + 'static,
	{
		Self::from_boxed(Box::new(storage_backend), Box::new(resource_storage_backend))
	}

	/// Creates an asset manager over stores another owner handed over, such as the ones [`Self::into_storage`] returns.
	pub fn from_boxed(
		storage_backend: Box<dyn DynStorageBackend>,
		resource_storage_backend: Box<dyn DynResourceStorageBackend>,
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
			epoch: AtomicU64::new(0),
			verify_once: false,
			store_generation: AtomicU64::new(0),
			checked: Mutex::new(HashMap::default()),
			stored: Mutex::new(Default::default()),
			sources: Mutex::new(None),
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
	pub fn into_storage(self) -> (Box<dyn DynStorageBackend>, Box<dyn DynResourceStorageBackend>) {
		(self.storage_backend, self.resource_storage_backend)
	}

	/// Returns the store this manager bakes into, to read back what it baked, such as after a dry run.
	pub fn resource_storage(&self) -> &dyn DynResourceStorageBackend {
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

	/// Bakes `id` in a worker scope of its own; see [`AssetWorkers::bake`]. Tests that bake several IDs at once open one
	/// scope with [`Self::with_workers`] instead.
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
	pub(crate) async fn bake_if_not_exists<M: Model>(&self, id: &str) -> Result<ReferenceModel<M>, LoadMessages> {
		self.with_workers(async |workers| workers.bake_if_not_exists(id).await)
	}

	/// Returns the stored `id` record after baking it when stale, in a worker scope of its own. Only the watcher tests,
	/// which need development builds, read it.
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

	/// Sets the soft memory budget shared by concurrent asset bakes.
	///
	/// The manager reserves capacity for each independent bake tree and charges retained arena growth
	/// to this budget. Active work can exceed the budget so it can finish and release memory without deadlocking.
	/// Configure the budget before calling [`Self::with_workers`].
	pub fn set_bake_memory_budget(&mut self, byte_budget: NonZeroUsize) {
		self.bake_memory_budget = Some(BakeMemoryBudget::new(byte_budget.get()));
	}

	/// Reports this manager's bakes to `reporter`: its [`BakeState`](super::bake_state::BakeState) each time a bake starts or ends.
	///
	/// Set it before calling [`Self::with_workers`]. The engine sets one in debug builds, which turns
	/// bakes into the `bakes` [debug data stream](/docs/reference/resource-management#bake-stream).
	pub fn set_bake_reporter(&mut self, reporter: Box<dyn BakeReporter>) {
		self.bakes = BakeTracker::new(reporter);
	}

	/// Declares the fingerprint of a setting that shapes bakes and isn't a file or a stored resource, such as the
	/// identity of a bake service or a store option.
	///
	/// A bake that reads the setting through [`BakeContext::setting`] records the fingerprint, so its resources go stale
	/// when a later manager declares another one. Declare every setting before calling [`Self::with_workers`]. The installers of bake services, such as [`Self::set_program_generator`], declare the service's identity
	/// themselves.
	pub fn declare_setting(&mut self, name: &str, fingerprint: u64) {
		self.settings.insert(name.to_owned(), fingerprint);
	}

	/// Promises that no source file changes while this manager lives, so each resource is checked for freshness once
	/// however many roots use it.
	///
	/// A tool that bakes a project in one run, such as BELD, calls it. A manager that serves requests while sources
	/// are edited must not.
	pub fn verify_once(&mut self) {
		self.verify_once = true;
	}

	/// Sets the patterns of asset IDs that are never baked, usually the project's `assets.exclude`.
	///
	/// Every bake request for a matching ID fails with [`LoadMessages::Excluded`], including a dependency of another
	/// asset. [`Self::discover`] still lists matching assets, so a caller can check them against its own selection
	/// with [`Self::is_excluded`] before baking. Configure it before calling [`Self::with_workers`].
	pub fn set_excluded_assets(&mut self, patterns: Vec<Glob>) {
		self.excluded = patterns;
	}

	/// Sets which assets [`Self::discover`] lists: those for which `filter` returns `true`.
	///
	/// A renderer installs one when its configuration leaves out a feature, so a full bake skips the engine assets
	/// only that feature uses. Unlike [`Self::set_excluded_assets`], an asset the filter rejects still bakes when it is
	/// asked for by ID or another asset needs it. Configure it before calling [`Self::with_workers`].
	pub fn set_discovery_filter(&mut self, filter: impl Fn(&str) -> bool + Send + Sync + 'static) {
		self.discovery_filter = Some(Box::new(filter));
	}

	/// Sets the resources assembled from what the store holds, such as shaders gathered from every baked material.
	///
	/// A tool that bakes a whole project, such as BELD, bakes them with [`AssetWorkers::bake_if_stale`] after every other bake,
	/// so what they gather is stored. Each one's handler must record the set it gathers as an input, so a resource whose
	/// set didn't change stays current. Configure them before calling [`Self::with_workers`].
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

	/// Registers a handler for one family of source assets.
	///
	/// After all handlers are registered, install this manager on a
	/// [`crate::ResourceManager`] in a debug build or call [`AssetWorkers::bake`].
	pub fn add_asset_handler<T: AssetHandler + Send + Sync + 'static>(&mut self, asset_handler: T) {
		let asset_handler: Box<dyn DynAssetHandler> = Box::new(asset_handler);
		// The handler's options are an input of every bake it runs.
		self.declare_setting(&asset_handler.setting_name(), asset_handler.identity());
		self.asset_handlers.push(asset_handler);
	}

	/// Registers a project rule that every baked resource must pass before it is stored.
	///
	/// Validators run in registration order for each resource a bake stores, including generated dependencies. The
	/// first rejection fails that bake with [`LoadErrors::ValidationFailed`] and nothing is stored for the resource.
	/// Resources reused as current aren't checked again; force a rebuild to check a store against a new rule.
	///
	/// Next, bake inside [`Self::with_workers`].
	pub fn add_resource_validator<T: ResourceValidator + 'static>(&mut self, validator: T) {
		self.resource_validators.push(Box::new(validator));
	}

	/// Replaces the image processor every handler that produces images bakes with.
	///
	/// A new manager processes images on the CPU. Install a processor with GPU backends here once, instead of on each
	/// image-producing handler, so every source format bakes images the same way.
	pub fn set_image_processor(&mut self, image_processor: ImageProcessor) {
		self.image_processor = image_processor;
	}

	/// Installs the generator every material handler turns the BEMX graphs of the material domain `domain` into shader
	/// programs with, replacing the one installed for that domain before.
	///
	/// A `.bema` material names its domain, such as `World` for the scene renderer or `UI` for the user interface, and
	/// glTF and FBX materials are `World` materials. Install each renderer's generator once, so all materials of its
	/// domain target it with one instance. A material whose domain has no generator fails to bake.
	pub fn set_program_generator<G: ProgramGenerator + 'static>(&mut self, domain: &str, generator: G) {
		self.declare_setting(&program_generator_setting(domain), generator.identity());
		self.program_generators.insert(domain.to_string(), Box::new(generator));
	}

	/// Installs the transform every standalone BESL program goes through after its modules attach and before it
	/// links.
	pub fn set_program_transform<T: ProgramTransform + 'static>(&mut self, transform: T) {
		self.declare_setting(PROGRAM_TRANSFORM_SETTING, transform.identity());
		self.program_transform = Some(Box::new(transform));
	}

	/// Installs the baker that draws the [impostor](/docs/reference/rendering/impostors) of every model whose BEAD file asks for
	/// one. Without one, such a model fails to bake.
	pub fn set_impostor_baker<B: crate::asset::impostor::ImpostorBaker + 'static>(&mut self, baker: B) {
		self.declare_setting(crate::asset::impostor::IMPOSTOR_BAKER_SETTING, baker.identity());
		self.impostor_baker = Some(Box::new(baker));
	}

	/// Replaces the platform compiler every shader bakes with, so tests can bake shaders without a platform toolchain.
	#[cfg(test)]
	pub(crate) fn set_shader_compiler<C: ShaderCompiler + 'static>(&mut self, compiler: C) {
		self.shader_compiler = Box::new(compiler);
	}

	/// Installs a post-process that every resource of its model's class goes through after a handler bakes it and
	/// before it is stored, after the post-processes of the class installed before it.
	///
	/// Install it in the application's baking configuration, before calling [`Self::with_workers`]. Its identity is
	/// an input of every resource of the class, so installing or reconfiguring it makes them stale.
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

	/// Installs the interceptor that receives the intermediate products bakes emit, such as the BESL source of every
	/// shader.
	///
	/// See [`BakeInterceptor`] for how products are named. A bake without an interceptor emits nothing and pays only a
	/// branch per product.
	pub fn set_interceptor(&mut self, interceptor: Box<dyn BakeInterceptor>) {
		self.interceptor = Some(interceptor);
	}

	/// Reports whether a source directory can be read when the storage backend exposes paths.
	#[cfg(debug_assertions)]
	pub(crate) fn source_directory_accessible(&self, path: &std::path::Path) -> Option<bool> {
		self.storage_backend.directory_accessible(path)
	}

	/// Returns the development trace populated by this manager's latest resource bakes.
	///
	/// Next, call [`ResourceTrace::items`] with a requested resource ID.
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

	/// Returns the discoverable source IDs supported by the registered asset handlers.
	///
	/// Next, pass each ID to [`AssetWorkers::bake`] to produce its resource output.
	pub async fn discover(&self) -> Result<Vec<String>, String> {
		let mut ids = self
			.storage_backend
			.discover()
			.await?
			.into_iter()
			.filter(|source| self.should_discover(source.id(), source.has_sidecar()))
			.map(crate::asset::AssetSource::into_id)
			.collect::<Vec<_>>();

		ids.sort_unstable();

		Ok(ids)
	}

	/// Lists the ID of every source asset the storage backend holds, whether or not a handler bakes it, in ID order.
	///
	/// Development tools that open sources, such as an editor's material graphs, list them with it. Next, read one with
	/// [`Self::read_source`].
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

	/// Reads the source asset `id` as the storage backend holds it. Next, write a changed version back with
	/// [`Self::write_source`].
	pub async fn read_source(&self, id: &str) -> Result<Vec<u8>, String> {
		let bytes = self.storage_backend.resolve(ResourceId::new(id), &std::alloc::Global).await.map_err(|error| {
			error.describe(id, || {
				format!(
					"Source asset '{id}' could not be read. The most likely cause is that no file has this ID, spelled with this case, under the asset directory. List the source assets to find its ID."
				)
			})
		})?;
		Ok(bytes.to_vec())
	}

	/// Replaces the source asset `id` with `contents`, creating it when missing.
	///
	/// In a development build, the watcher then bakes again what read the file, as after any source change.
	pub async fn write_source(&self, id: &str, contents: &[u8]) -> Result<(), String> {
		self.storage_backend.write(id, contents).await
	}

	/// Returns what the standalone image source `id`, such as `textures/rock_albedo.png`, bakes with: its semantic, its
	/// settings from its sidecar and directory defaults over its semantic's defaults, and whether it has a sidecar.
	///
	/// Tools show these before changing one with [`Self::set_image_setting`].
	pub async fn image_settings(&self, id: &str) -> Result<asset::ResolvedImageSettings, String> {
		let unreadable = || {
			format!(
				"The settings of image '{id}' could not be read. The most likely cause is a BEAD file beside it, or above it, that isn't valid JSON5. Fix the file the bake log names."
			)
		};
		let url = ResourceId::new(id);
		let semantic = crate::processing::processors::image::guess_semantic_from_name(url.get_base());
		let backend = &self.storage_backend;
		let spec = backend
			.load_sidecar(url)
			.await
			.map_err(|error| error.describe(id, unreadable))?;
		let sidecar_id = format!("{id}.bead");
		let sidecar = backend
			.load_bead(ResourceId::new(&sidecar_id))
			.await
			.map_err(|error| error.describe(&sidecar_id, unreadable))?
			.is_some();
		let settings = asset::parse_image_settings(spec.as_ref(), asset::IMAGE_SETTINGS_KEY, semantic)
			.map_err(|error| format!("{} {error}", unreadable()))?;
		Ok(asset::ResolvedImageSettings {
			semantic,
			settings,
			sidecar,
		})
	}

	/// Sets `setting` in the sidecar of the standalone image source `id`, creating the sidecar when it's missing and
	/// keeping its other keys, so the next bake of the image uses it.
	///
	/// The sidecar is written as JSON, so comments it held are lost.
	pub async fn set_image_setting(&self, id: &str, setting: asset::ImageSetting) -> Result<(), String> {
		let sidecar_id = format!("{id}.bead");
		let backend = &self.storage_backend;
		let sidecar = backend.load_bead(ResourceId::new(&sidecar_id)).await.map_err(|error| {
			error.describe(&sidecar_id, || {
				format!(
					"The sidecar '{sidecar_id}' could not be read. The most likely cause is a file that isn't valid JSON5. Fix or delete the file, then change the setting again."
				)
			})
		})?;
		let sidecar = asset::with_image_setting(sidecar, setting)?;
		let text = serde_json::to_string_pretty(&sidecar).map_err(|error| {
			format!("The sidecar '{sidecar_id}' could not be written ({error}). The most likely cause is a value JSON can't hold. Report it as a bug.")
		})?;
		backend.write(&sidecar_id, text.as_bytes()).await
	}

	/// Adds a requested root resource to the ones checked again when source files change.
	///
	/// `baked_at` is when the record the requester read was stored. A later check publishes the root once its stored
	/// record is newer, so a root that is already tracked keeps the time it was last published at.
	#[cfg(debug_assertions)]
	pub(crate) fn track_resource(&self, id: &str, baked_at: u64) {
		let mut hot_reload = self.hot_reload.lock();

		if !hot_reload.tracked.contains_key(id) {
			hot_reload.tracked.insert(id.to_owned(), baked_at);
		}
	}

	/// Starts debounced watching of the directories the source store names, and calls `changed` from the watcher's thread
	/// each time a batch of files changed.
	///
	/// The owner of this manager keeps the returned watcher for as long as it serves requests, and answers each call of
	/// `changed` with [`AssetWorkers::reload_changed`]. Returns `None` when the source store exposes no local directory
	/// or the platform watcher is unavailable.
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

/// The `SourceWatcher` struct keeps the watch [`AssetManager::watch`] started on the source directories; dropping it
/// stops the watch.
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
	/// The roots requested so far, each checked again when source files change, with when the record last published
	/// for each was stored.
	tracked: HashMap<String, u64>,
	/// Each root being checked; a root missing from the map is idle.
	reloads: HashMap<String, RootReload>,
	/// Who receives each published root; one that hung up is dropped.
	listeners: Vec<flume::Sender<crate::resource::ResourceUpdate>>,
}

/// Marks `root` as checked and returns whether a check has to start, or, when one already runs, marks it to run again
/// once it finishes instead of running two at once.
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
	/// Bakes the asset at `id` without checking for an existing stored resource.
	///
	/// Its dependencies are still reused when current. To rebuild them too, call [`Self::rebuild`].
	///
	/// Next, read the stored output through [`AssetManager::resource_storage`] or a [`crate::ResourceManager`].
	pub async fn bake(&self, id: &str) -> Result<(), LoadMessages> {
		self.dispatch_bake_in_scope(id, BakeMode::Always, BakeOrigin::Root)
			.await
			.map(|_| ())
	}

	/// Bakes the asset at `id` only when its resource is missing or an input of its latest bake changed.
	///
	/// The inputs are everything the bake observed: source files, the resources it was baked from, queries, source
	/// listings, and declared settings. The [freshness reference](/docs/reference/resource-management#freshness) lists
	/// them.
	///
	/// Next, read the stored output through [`AssetManager::resource_storage`] or a [`crate::ResourceManager`].
	pub async fn bake_if_stale(&self, id: &str) -> Result<(), LoadMessages> {
		self.dispatch_bake_in_scope(id, BakeMode::IfStale, BakeOrigin::Root)
			.await
			.map(|_| ())
	}

	/// Bakes the asset at `id` and every resource it is baked from, whatever the store holds.
	///
	/// Each resource is rebuilt once per manager, so roots that share dependencies don't rebuild them twice. Nothing
	/// outside the root's dependencies is rebuilt.
	///
	/// Next, read the stored output through [`AssetManager::resource_storage`] or a [`crate::ResourceManager`].
	pub async fn rebuild(&self, id: &str) -> Result<(), LoadMessages> {
		self.dispatch_bake_in_scope(id, BakeMode::Forced, BakeOrigin::Root)
			.await
			.map(|_| ())
	}

	/// Returns the stored asset, after baking it when it is missing or stale; see [`Self::bake_if_stale`].
	pub async fn bake_if_not_exists<M: Model>(&self, id: &str) -> Result<ReferenceModel<M>, LoadMessages> {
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

	/// Marks every tracked root for one freshness check after source files changed.
	///
	/// A watcher batch only says that something changed. Which resources that makes stale is decided by the same
	/// check every request runs, so no path has to be matched to an asset.
	///
	/// Call it each time the callback given to [`AssetManager::watch`] runs. The checks run on the workers.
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

	/// Makes the tracked root `id` current in the background, and publishes it once its stored record is newer than the
	/// one last published.
	///
	/// A request that answered with the stored record calls it, so the requester learns of the fresh bake through its
	/// [`crate::resource::ResourceUpdateListener`].
	#[cfg(debug_assertions)]
	pub(crate) fn refresh(&self, id: &str) {
		// The check stands in for the root request that would have waited for it, so it starts from fresh checks as that
		// request would.
		if !self.manager.verify_once {
			self.manager.epoch.fetch_add(1, Ordering::AcqRel);
		}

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

	/// Makes one tracked root current and publishes it when its stored record is newer than the one last published.
	///
	/// The record decides, not whether this check ran the bake: roots that share a resource, such as a material
	/// variant and the material's shader, rebuild it once in whichever check reaches it first, and every one of them
	/// still has to be published.
	#[cfg(debug_assertions)]
	async fn reload_resource(self, id: String) {
		// Enter the shared bake registry so a resource several changed roots use is rebuilt once.
		let current = self
			.dispatch_bake_in_scope(&id, BakeMode::IfStale, BakeOrigin::Background)
			.await
			.is_ok();

		if current && let Some((resource, _)) = self.manager.resource_storage_backend.read(ResourceId::new(&id)).await {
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

		// The root stays running across the rerun's dispatch, so a change in between marks it again instead of starting a
		// second check.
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

		// Without a caller's promise that sources hold still, each root request starts from fresh checks. A running
		// watcher is no such promise: it only brings a check forward, so the next request finds a change it missed.
		if matches!(origin, BakeOrigin::Root) && !self.manager.verify_once {
			self.manager.epoch.fetch_add(1, Ordering::AcqRel);
		}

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

	/// Waits for the leader of `id`'s bake and returns its result, or `None` when the leader checked against the store
	/// from before `requested_at`, so the caller must wait again or lead.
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

	/// Returns whether the last check of `id` ran a query against the store from before `generation`, so it may miss
	/// resources a request made at `generation` relies on, such as a variant stored just before its shader was asked
	/// for.
	fn checked_before(&self, id: &str, generation: u64) -> bool {
		self.manager
			.checked
			.lock()
			.get(id)
			.is_some_and(|(_, checked_at, _)| checked_at.is_some_and(|checked_at| checked_at < generation))
	}

	/// Makes every resource stored so far durable with one flush, instead of one flush per stored resource.
	///
	/// The flush runs on an asset worker, so a root whose caller stopped waiting still flushes before the workers stop.
	/// Await the returned receiver to wait for it. A failure leaves this bake's resources usable in this process; they may only be lost if the process then crashes.
	/// A crash before the flush loses only resources that the next bake rebuilds, because storage rolls back to its
	/// last durable state.
	fn flush(&self) -> utils::r#async::oneshot::Receiver<()> {
		self.spawn(|workers| async move {
			if let Err(error) = workers.manager.resource_storage_backend.persist().await {
				log::warn!("{error}");
			}
		})
	}

	/// Returns the IDs of the stored resources `query` matches, sorted, and the fingerprint of the match set, after
	/// making each match current.
	///
	/// A match that fails to bake stays in the list with the fingerprint of a missing resource. A match its bake no
	/// longer stores, and a resource of an excluded asset, are left out.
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
				let stored = self.manager.resource_storage_backend.read(ResourceId::new(&id)).await;

				match (baked, stored) {
					(Ok(_), Some((resource, _))) => Some((id, resource_fingerprint(&resource))),
					(Ok(_), None) => None,
					(Err(_), _) => Some((id, MISSING_RESOURCE)),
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

	/// Runs one asset handler invocation without consulting the in-flight registry.
	///
	/// Call this method directly when no coalescing is desired.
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

		// The handler stores every resource it produces alike, so the request is answered only when one of them has the
		// requested ID. That ID leaves the outputs, which list only the other resources the request's record owns.
		let result = asset_handler.bake(context, id).await.and_then(|()| {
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
			|input| !matches!(input, BakeInput::Resource { id: read, .. } if read == id.as_ref() || outputs.contains(read)),
		);

		// Only bakes of `id` change its outputs, and one runs at a time.
		let previous = self.manager.read_provenance(id.as_ref()).map(|provenance| provenance.outputs).unwrap_or_default();
		for output in previous.iter().filter(|output| outputs.binary_search(output).is_err()) {
			self.manager.release_output(id.as_ref(), output).await;
		}

		// The record is written last, so only a bake that stored everything counts as current. The store already tied
		// each output to `id` when it stored it.
		self.manager.update_provenance(id.as_ref(), &mut |record| {
			record.inputs = Some(std::mem::take(&mut inputs));
			record.outputs = std::mem::take(&mut outputs);
			true
		});

		log::trace!("Baked '{:#?}' resource in {:#?}", id, start_time.elapsed());
		run.succeeded();

		Ok(())
	}

	/// Makes `id` current, baking what the mode and the freshness check call for, without consulting the in-flight
	/// registry.
	///
	/// `ancestors` are the IDs waiting on this one, outermost first and ending with `id`.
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

		// A bake that ran a query observed the store, so its check only holds while the store holds the same resources.
		// The generation is read after the bake, which counts what the bake itself stored.
		let observes_store = self
			.manager
			.read_provenance(id)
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
		let provenance = self.manager.read_provenance(id);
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

		// A resource that only another ID's bake stores is made current by that bake: its own ID may not be enough to
		// rebuild it, such as a material a model takes from one of its detail-level files.
		if !producers.is_empty() {
			let stored = async || {
				self.manager
					.resource_storage_backend
					.read(ResourceId::new(id))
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
				// Every producer waits on this check, so what it stored stands until its own freshness is decided. If it
				// then bakes, it stores the resource again and asks for whatever is baked from it again.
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
				.read(ResourceId::new(id))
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

	/// Returns how the inputs of a bake stand: current, provisionally current, or the key of the first input found to
	/// have changed. `origin` builds the origin of the checks that make the resources an input names current.
	async fn first_changed_input(
		&self,
		inputs: &[BakeInput],
		origin: impl Fn() -> BakeOrigin<'s>,
	) -> Result<BakeOutcome, String> {
		use utils::r#async::StreamExt as _;

		let checks = inputs.iter().map(|input| {
			let origin = origin();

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

	/// Returns whether one recorded input still has the fingerprint the bake recorded.
	///
	/// Checking an input that names stored resources first makes those resources current, which may bake them.
	async fn input_changed(&self, input: &BakeInput, origin: BakeOrigin<'s>) -> InputCheck {
		let changed = match input {
			BakeInput::Source { id, version } => source_changed(id, version, self.manager.storage_backend.as_ref()).await,
			BakeInput::Resource { id, fingerprint } => {
				// The dispatch is boxed because the dependency's own check re-enters this function.
				let baked = Box::pin(self.dispatch_bake_in_scope(id, BakeMode::IfStale, origin)).await;
				let current = match baked {
					Ok(_) => self
						.manager
						.resource_storage_backend
						.read(ResourceId::new(id))
						.await
						.map_or(MISSING_RESOURCE, |(resource, _)| resource_fingerprint(&resource)),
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

				!matches!(self.query_matches(&query, origin).await, Ok((_, current)) if current == *fingerprint)
			}
			BakeInput::Listing { pattern, fingerprint } => {
				!matches!(self.manager.source_listing(pattern).await, Ok((_, current)) if current == *fingerprint)
			}
			BakeInput::Setting { name, fingerprint } if name == SHADER_COMPILER_SETTING => {
				self.manager.shader_compiler_fingerprint().await != *fingerprint
			}
			BakeInput::Setting { name, fingerprint } => self.manager.setting(name) != *fingerprint,
		};

		if changed { InputCheck::Changed } else { InputCheck::Unchanged }
	}
}

impl AssetManager {
	/// Returns the fingerprint of the setting `name`: the store's own for [`STORE_SETTING`], else the declared one, or
	/// `0` when nobody declared it.
	pub(in crate::asset) fn setting(&self, name: &str) -> u64 {
		if name == STORE_SETTING {
			return self.resource_storage_backend.settings_fingerprint();
		}

		self.settings.get(name).copied().unwrap_or(0)
	}

	/// Returns whether the stored `id` was baked under the settings this manager runs with, so a request that doesn't
	/// wait for bakes may answer with it.
	///
	/// A refreshing request calls it before it answers with a stored record. Settings describe how the running
	/// application is configured, such as the render features a shader is adapted to, so a record baked under other
	/// values may not work with the code that requests it, even for the moment its fresh bake takes. The walk follows
	/// the resources the record was baked from and the producers that store it, because a pipeline doesn't read the
	/// transform its shaders went through. It reads records only and never bakes. The shader toolchain is left out:
	/// what an older toolchain compiled still fits the application.
	#[cfg(debug_assertions)]
	pub(crate) fn baked_under_current_settings(&self, id: &str) -> bool {
		let mut pending = vec![id.to_owned()];
		// Resources several records were baked from, such as a shared shader module, are walked once.
		let mut visited = std::collections::HashSet::new();

		while let Some(id) = pending.pop() {
			if visited.contains(&id) {
				continue;
			}
			let provenance = self.read_provenance(&id);
			visited.insert(id);
			// A resource without a record is answered as stored; its bake records what it reads.
			let Some(provenance) = provenance else {
				continue;
			};

			match provenance.inputs {
				Some(inputs) => {
					for input in inputs {
						match input {
							BakeInput::Setting { name, fingerprint } => {
								if name != SHADER_COMPILER_SETTING && self.setting(&name) != fingerprint {
									return false;
								}
							}
							BakeInput::Resource { id, .. } => pending.push(id),
							BakeInput::Source { .. } | BakeInput::Query { .. } | BakeInput::Listing { .. } => {}
						}
					}
				}
				// A resource only its producers store was baked under their settings.
				None => pending.extend(provenance.producers),
			}
		}

		true
	}

	/// Returns the fingerprint of the toolchain shaders compile with, or `0` when it can't be identified.
	///
	/// It isn't declared like other settings because identifying the toolchain may run it, which a bake that compiles
	/// no shader shouldn't wait for.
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

		// Walking the asset directory is costly, so every listing between two source changes shares one walk. The
		// matches are taken under the lock, so the cached walk is never copied.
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

	/// Reads what the store remembers about how `id` came to be stored. A record that can't be read counts as none,
	/// so the resource bakes again.
	fn read_provenance(&self, id: &str) -> Option<Provenance> {
		match self.resource_storage_backend.read_provenance(ResourceId::new(id)) {
			Ok(provenance) => provenance,
			Err(error) => {
				log::warn!("{error}");

				None
			}
		}
	}

	/// Changes what the store remembers about how `id` came to be stored, in one step no other change interleaves with.
	/// `update` returns whether it changed the record.
	fn update_provenance(&self, id: &str, update: &mut dyn FnMut(&mut Provenance) -> bool) {
		if let Err(error) = self.resource_storage_backend.update_provenance(ResourceId::new(id), update) {
			log::warn!("{error}");
		}
	}

	/// Ties `output`, which the bake of `producer` reuses instead of storing, to that bake: the producer among the
	/// output's producers and the output among the producer's outputs, as the store does for a resource it stores.
	pub(in crate::asset) fn add_reused_output(&self, producer: &str, output: &str) {
		// A rebake reuses what its previous bake already tied, so it reads first and writes nothing.
		if self
			.read_provenance(output)
			.is_some_and(|record| record.producers.binary_search_by(|id| id.as_str().cmp(producer)).is_ok())
		{
			return;
		}
		self.update_provenance(producer, &mut |record| record.add_output(output));
		self.update_provenance(output, &mut |record| record.add_producer(producer));
	}

	/// Marks the bake of `id` as unfinished before its handler runs, so a bake that fails or is interrupted after
	/// storing some of its resources leaves `id` stale instead of a mix that counts as current.
	fn begin_provenance(&self, id: &str) {
		if self.read_provenance(id).is_some_and(|provenance| provenance.inputs.is_some()) {
			self.update_provenance(id, &mut |record| record.inputs.take().is_some());
		}
	}

	/// Drops the finished bake of `producer` from the producers of `output`, which that bake no longer stores, and
	/// deletes `output` in the same write when nothing else keeps it, so a bake that stores it meanwhile keeps it.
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

/// The `BakeDispatch` trait lets a [`BakeContext`] queue the bakes its handler asks for on the workers it runs on.
///
/// The workers outlive every context they lend themselves to, and the trait keeps that longer lifetime out of
/// [`BakeContext`]'s type, so handlers name one lifetime.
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

/// Returns the IDs of the source files a bake recorded that changed or no longer exist.
///
/// A resource is stale when any input of its bake changed; this checks the source files among them, which a tool can
/// do without the bake's settings. Pass the provenance of the resource, from
/// [`ReadStorageBackend::read_provenance`](crate::resource::ReadStorageBackend::read_provenance), and the asset storage
/// backend of the source directory it was baked from, such as a
/// [`FileStorageBackend`](crate::asset::FileStorageBackend). The IDs keep the order of [`Provenance::inputs`].
pub async fn stale_sources<'a>(provenance: &'a Provenance, storage_backend: &dyn DynStorageBackend) -> Vec<&'a str> {
	use utils::r#async::StreamExt as _;

	let checks = provenance
		.inputs()
		.unwrap_or_default()
		.iter()
		.filter_map(|input| Some((input.source_id()?, input.source_version()?)))
		.map(|(id, version)| async move { source_changed(id, version, storage_backend).await.then_some(id) });

	utils::r#async::stream::iter(checks)
		.buffered(INPUT_CHECK_CONCURRENCY)
		.filter_map(|stale| async move { stale })
		.collect()
		.await
}

/// Returns whether the source file `id` differs from the `recorded` version of it.
///
/// The file's content is only read when its metadata changed and its size didn't.
async fn source_changed(id: &str, recorded: &AssetVersion, storage_backend: &dyn DynStorageBackend) -> bool {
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
use utils::{Glob, hash::HashMap, sync::Mutex};

use super::bake_state::{BakeReporter, BakeTracker};
#[cfg(debug_assertions)]
use super::resource_trace::{ResourceTrace, ResourceTraceLevel};
use super::{
	StorageBackend,
	bake_memory::{BakeAllocator, BakeMemoryBudget, MemoryLease},
	handler::{AssetHandler, BakeContext, TrackingStorageBackend},
	validation::ResourceValidator,
	workers::AssetWorkers,
};
use crate::{
	Model, PostProcess, ProcessedAsset, ReferenceModel,
	asset::{
		self, DynStorageBackend, ResourceId,
		handler::{
			DynAssetHandler, LoadErrors, PROGRAM_TRANSFORM_SETTING, SHADER_CODE_SETTING, SHADER_COMPILER_SETTING,
			STORE_SETTING, program_generator_setting,
		},
		intercept::BakeInterceptor,
		post_process::{DynPostProcess, post_process_setting},
		provenance::{BakeInput, MISSING_RESOURCE, Provenance, resource_fingerprint, set_fingerprint},
		storage_backend::{AssetVersion, VersionChange},
	},
	r#async::BoxedFuture,
	online_docs_url,
	processing::processors::image::ImageProcessor,
	resource::{self, DynStorageBackend as DynResourceStorageBackend, StorageBackend as ResourceStorageBackend},
	shader::program::{PlatformShaderCompilerAdapter, ProgramGenerator, ProgramTransform, ShaderCompiler},
};
