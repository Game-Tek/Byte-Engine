/// The `AssetHandler` trait provides source types for asset baking.
///
/// See the [assets guide](/docs/develop/resource-management/assets)
/// before implementing a new source-format handler.
pub trait AssetHandler {
	fn can_handle(&self, r#type: &str) -> bool;

	/// Returns whether recursive asset discovery should include a source handled by this implementation.
	fn should_discover(&self, _id: ResourceId<'_>, _has_sidecar: bool) -> bool {
		true
	}

	/// Returns a fingerprint of the handler's configuration: every option set on it that changes what it bakes, such
	/// as whether a model handler generates lightmap UVs.
	///
	/// The asset manager records it as a setting of every bake the handler runs, so reconfiguring the handler makes its
	/// resources stale. A handler without options keeps the default.
	fn identity(&self) -> u64 {
		0
	}

	/// Names the ID whose bake stores `id`, for a resource that is cheaper to store along with others than to bake
	/// alone, such as one of the many meshes of a USD layer.
	///
	/// The asset manager asks when the store has no provenance for `id`. It bakes the named ID instead, and runs
	/// [`Self::bake`] for `id` only when that didn't store it. The default bakes every ID by itself.
	fn producer(&self, _id: ResourceId<'_>) -> Option<String> {
		None
	}

	/// Bakes the source `url` names and stores every resource it produces through `context`, which must include one
	/// under `url`.
	fn bake<'a>(&'a self, context: BakeContext<'a>, url: ResourceId<'a>) -> impl Future<Output = Result<(), LoadErrors>>;
}

/// The `DynAssetHandler` trait lets the asset manager keep handlers of different types in one list.
///
/// Every [`AssetHandler`] implements it; register handlers with
/// [`AssetManager::add_asset_handler`](crate::asset::manager::AssetManager::add_asset_handler).
pub trait DynAssetHandler: Send + Sync {
	fn can_handle(&self, r#type: &str) -> bool;

	fn should_discover(&self, id: ResourceId<'_>, has_sidecar: bool) -> bool;

	fn identity(&self) -> u64;

	fn producer(&self, id: ResourceId<'_>) -> Option<String>;

	/// Returns the name of the setting that holds [`Self::identity`], which names the handler's type.
	fn setting_name(&self) -> String;

	fn bake<'a>(&'a self, context: BakeContext<'a>, url: ResourceId<'a>) -> BoxedFuture<'a, Result<(), LoadErrors>>;

	/// Returns the handler as [`std::any::Any`], so a test reads what its own handler recorded.
	#[cfg(test)]
	fn as_any(&self) -> &dyn std::any::Any;
}

impl<T: AssetHandler + Send + Sync + 'static> DynAssetHandler for T {
	fn can_handle(&self, r#type: &str) -> bool {
		AssetHandler::can_handle(self, r#type)
	}

	fn should_discover(&self, id: ResourceId<'_>, has_sidecar: bool) -> bool {
		AssetHandler::should_discover(self, id, has_sidecar)
	}

	fn identity(&self) -> u64 {
		AssetHandler::identity(self)
	}

	fn producer(&self, id: ResourceId<'_>) -> Option<String> {
		AssetHandler::producer(self, id)
	}

	fn setting_name(&self) -> String {
		format!("handler:{}", std::any::type_name::<T>())
	}

	fn bake<'a>(&'a self, context: BakeContext<'a>, url: ResourceId<'a>) -> BoxedFuture<'a, Result<(), LoadErrors>> {
		Box::pin(AssetHandler::bake(self, context, url))
	}

	#[cfg(test)]
	fn as_any(&self) -> &dyn std::any::Any {
		self
	}
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadErrors {
	FailedToProcess,
	AssetCouldNotBeRead,
	AssetCouldNotBeLoaded,
	UnsupportedType,
	FailedToStore,
	/// The handler returned without storing a resource under the requested ID.
	RequestedNotStored,
	/// A dependency matches an excluded pattern, so it is never baked.
	DependencyExcluded,
	/// A [`ResourceValidator`](crate::asset::validation::ResourceValidator) rejected a resource before it was stored.
	ValidationFailed,
	/// The asset is baked from a resource that is baked from the asset.
	DependencyCycle,
	/// The process had no free file handle to open a source with.
	OutOfFileHandles,
}

impl LoadErrors {
	/// Returns whether the source itself may be at fault: it's missing or unreadable.
	///
	/// A handler that explains a failed read with the likely cause in the source, such as a misspelled ID, explains
	/// only these. Other failures, such as running out of file handles, were reported where they happened and pass
	/// through unchanged.
	pub fn blames_source(&self) -> bool {
		matches!(self, Self::AssetCouldNotBeRead)
	}
}

impl From<asset::SourceError> for LoadErrors {
	fn from(error: asset::SourceError) -> Self {
		match error {
			asset::SourceError::OutOfFileHandles => Self::OutOfFileHandles,
			asset::SourceError::Missing | asset::SourceError::Unreadable => Self::AssetCouldNotBeRead,
		}
	}
}

// Only debug builds bake assets and record why a bake failed.
#[cfg(debug_assertions)]
impl LoadErrors {
	/// Returns the developer-facing cause for this asset loading failure.
	pub(crate) const fn message(&self) -> &'static str {
		match self {
			Self::FailedToProcess => "The source asset could not be processed.",
			Self::AssetCouldNotBeRead => "The source asset could not be read.",
			Self::AssetCouldNotBeLoaded => "The source asset could not be loaded.",
			Self::UnsupportedType => "The source asset type is unsupported.",
			Self::FailedToStore => "The baked resource could not be stored.",
			Self::RequestedNotStored => "The asset handler finished without storing the requested resource.",
			Self::DependencyExcluded => "A dependency of the source asset matches `assets.exclude`, so it is never baked.",
			Self::DependencyCycle => "The asset depends on a resource that depends on the asset.",
			Self::ValidationFailed => "A project resource validator rejected the baked resource.",
			Self::OutOfFileHandles => "The process ran out of file handles, so a source file could not be opened.",
		}
	}

	/// Returns the recovery step most likely to resolve this asset loading failure.
	pub(crate) const fn fix(&self) -> &'static str {
		match self {
			Self::AssetCouldNotBeRead => {
				"Check the asset ID and configured assets directory. Engine asset IDs start with 'byte_engine/'."
			}
			Self::FailedToProcess | Self::AssetCouldNotBeLoaded => {
				"Check the source asset and its dependencies for invalid or unsupported data."
			}
			Self::UnsupportedType => "Use a supported asset type or register an asset handler for it.",
			Self::FailedToStore => "Check that the resource destination is writable, then retry.",
			Self::RequestedNotStored => {
				"Request an ID the asset bakes, such as a fragment its container lists; `beld bake --dry-run --format json` shows them."
			}
			Self::DependencyExcluded => {
				"Stop using the excluded dependency, which the warning before this error names, or remove its pattern from `assets.exclude`."
			}
			Self::DependencyCycle => {
				"Remove one reference of the cycle, which the warning before this error names, such as a material that names itself as its parent."
			}
			Self::ValidationFailed => {
				"Change the source asset so the resource passes the validator named in the resource trace."
			}
			Self::OutOfFileHandles => {
				"Raise the open file limit before you start the application, such as with `ulimit -n 10240`. If it happens again with a high limit, the engine leaks files."
			}
		}
	}
}

/// The `TrackingStorageBackend` struct records every source resolved during one asset bake.
///
/// It records a source's version only after a successful read whose version matched on both sides of the read.
pub(crate) struct TrackingStorageBackend<'a> {
	pub(in crate::asset) inner: &'a dyn asset::DynStorageBackend,
	/// The inputs the bake observed so far, kept sorted by key so they persist deterministically.
	pub(in crate::asset) inputs: &'a Mutex<Vec<BakeInput>>,
}

impl TrackingStorageBackend<'_> {
	/// Runs `read` between two version checks of `id` and records its version, rejecting the result when `id` changed
	/// during the read.
	///
	/// `content` returns the bytes `read` produced, when it produced the file's bytes, so the recorded version carries
	/// their hash and a later change of the modification time alone doesn't make the resource stale.
	///
	/// A read that fails because `id` doesn't exist records `id` as missing, so creating it later rebakes the resource.
	/// Handlers that look for optional files, such as the two files a BESL module may live in, rely on this.
	async fn tracked<T, F: Future<Output = Result<T, asset::SourceError>>>(
		&self,
		id: ResourceId<'_>,
		read: impl FnOnce() -> F,
		content: impl for<'r> FnOnce(&'r T) -> Option<&'r [u8]>,
	) -> Result<T, asset::SourceError> {
		let before = self.inner.version(id).await?;
		let resolved = match read().await {
			Ok(resolved) => resolved,
			Err(error) => {
				if before == AssetVersion::missing() {
					self.record(id, before);
				}
				return Err(error);
			}
		};
		let after = self.inner.version(id).await?;

		if before != after {
			log::warn!(
				"Asset changed while it was being read. The most likely cause is that '{}' was saved during the bake; retry the request.",
				id.as_ref()
			);

			return Err(asset::SourceError::Unreadable);
		}

		// A source this bake already read keeps the hash it recorded while its size and modification time stand, which
		// is what a freshness check trusts too. A parser that reads one file many times, like a USD stage composed in
		// parts, then hashes it once.
		let recorded = recorded_source(&self.inputs.lock(), id.get_base().as_ref()).cloned();
		let version = match (content(&resolved), recorded) {
			(Some(_), Some(recorded)) if recorded.holds_content_of(&after) => return Ok(resolved),
			(Some(bytes), _) => after.with_content(bytes),
			(None, _) => after,
		};
		self.record(id, version);

		Ok(resolved)
	}

	/// Records `version` as what the bake observed of the source file `id` names, whatever fragment `id` carries.
	pub(in crate::asset) fn record(&self, id: ResourceId<'_>, version: AssetVersion) {
		upsert_input(
			&mut self.inputs.lock(),
			BakeInput::Source {
				id: id.get_base().as_ref().to_string(),
				version,
			},
		);
	}
}

impl asset::StorageBackend for TrackingStorageBackend<'_> {
	fn directory_accessible(&self, path: &std::path::Path) -> Option<bool> {
		self.inner.directory_accessible(path)
	}

	async fn resolve<'a>(
		&'a self,
		url: ResourceId<'a>,
		allocator: &'a dyn Allocator,
	) -> Result<AssetStorageBytes<'a>, asset::SourceError> {
		self.tracked(url, || self.inner.resolve(url, allocator), |bytes| Some(bytes.as_slice()))
			.await
	}

	async fn load_bead<'a>(&'a self, id: ResourceId<'a>) -> Result<Option<BEADType>, asset::SourceError> {
		// Track absence as well as content, so creating a sidecar or directory default invalidates the baked resource.
		self.tracked(id, || self.inner.load_bead(id), |_| None).await
	}

	fn version<'a>(
		&'a self,
		url: ResourceId<'a>,
	) -> impl std::future::Future<Output = Result<AssetVersion, asset::SourceError>> + 'a {
		self.inner.version(url)
	}
}

/// The `SourceReader` struct lets blocking code on a bake's own thread read source assets through the bake, so each
/// read is recorded as an input of the resource.
///
/// [`BakeContext::with_source_thread`] hands one to the work it runs. Read with [`Self::read`].
#[derive(Clone)]
pub struct SourceReader {
	requests: flume::Sender<SourceRequest>,
}

/// The `SourceRequest` struct carries one read from a [`SourceReader`] to the bake that answers it.
struct SourceRequest {
	id: String,
	reply: flume::Sender<Result<Vec<u8>, LoadErrors>>,
}

impl SourceReader {
	/// Returns the bytes of the source asset `id`, blocking until the bake has read them.
	pub fn read(&self, id: &str) -> Result<Vec<u8>, LoadErrors> {
		let (reply, response) = flume::bounded(1);
		self.requests
			.send(SourceRequest { id: id.to_string(), reply })
			.map_err(|_| LoadErrors::AssetCouldNotBeRead)?;
		response.recv().map_err(|_| LoadErrors::AssetCouldNotBeRead)?
	}
}

/// The `BakeContext` struct provides format handlers with the shared facilities used during one asset bake.
#[derive(Clone, Copy)]
pub struct BakeContext<'a> {
	pub(in crate::asset) asset_manager: &'a AssetManager,
	/// The workers this bake runs on, which bake what it asks for.
	pub(in crate::asset) workers: &'a dyn BakeDispatch,
	pub(in crate::asset) asset_storage_backend: &'a TrackingStorageBackend<'a>,
	pub(in crate::asset) allocator: &'a BakeAllocator<'a>,
	/// The ID this bake was asked for.
	pub(in crate::asset) requested: ResourceId<'a>,
	/// The IDs of the resources this bake stored, sorted.
	pub(in crate::asset) outputs: &'a Mutex<Vec<String>>,
	/// The IDs waiting on this bake, outermost first, ending with the requested ID. A dependency of this bake never
	/// waits on one of them.
	pub(in crate::asset) ancestors: &'a [String],
	/// Whether this bake belongs to a forced rebuild, so its dependencies are rebuilt too.
	pub(in crate::asset) forced: bool,
}

impl<'a> BakeContext<'a> {
	/// Adds a detail item to this resource's development trace, and to the terminal log at the debug level, which
	/// most runs leave hidden.
	///
	/// Use it for what a bake did as expected and only someone studying that bake wants to read. The trace keeps it as
	/// an informational item.
	pub fn debug(&self, message: impl fmt::Display) {
		self.log(log::Level::Debug, message);
	}

	/// Adds an informational item to this resource's development trace and terminal log.
	pub fn info(&self, message: impl fmt::Display) {
		self.log(log::Level::Info, message);
	}

	/// Adds a warning item to this resource's development trace and terminal log.
	pub fn warn(&self, message: impl fmt::Display) {
		self.log(log::Level::Warn, message);
	}

	/// Adds an error item to this resource's development trace and terminal log.
	///
	/// The item remains available when the handler returns an error and does not
	/// store the requested resource.
	pub fn error(&self, message: impl fmt::Display) {
		self.log(log::Level::Error, message);
	}

	/// Writes one message to the terminal log and, in development builds, to this resource's trace.
	fn log(&self, level: log::Level, message: impl fmt::Display) {
		#[cfg(debug_assertions)]
		let message = message.to_string();

		log::log!(level, "{message}");

		#[cfg(debug_assertions)]
		self.asset_manager.resource_trace.record(
			self.requested,
			match level {
				log::Level::Error => ResourceTraceLevel::Error,
				log::Level::Warn => ResourceTraceLevel::Warn,
				log::Level::Info | log::Level::Debug | log::Level::Trace => ResourceTraceLevel::Info,
			},
			message,
		);
	}

	/// Resolves only the requested source bytes with the bake allocator.
	pub async fn resolve<'b>(&'b self, id: ResourceId<'b>) -> Result<AssetStorageBytes<'b>, LoadErrors> {
		self.asset_storage_backend
			.resolve(id, self.allocator)
			.await
			.map_err(LoadErrors::from)
	}

	/// Loads optional BEAD settings, the directory `.bead` defaults merged under the source's sidecar, and records the
	/// presence or absence of each file as a bake dependency.
	///
	/// Call this only when the handler consumes sidecar settings, then read the source with [`Self::resolve`].
	pub async fn load_sidecar(&self, id: ResourceId<'_>) -> Result<Option<BEADType>, LoadErrors> {
		self.asset_storage_backend.load_sidecar(id).await.map_err(LoadErrors::from)
	}

	/// Returns whether the source asset `id` exists, without reading it, and records its version as a bake dependency.
	///
	/// Use it to choose among optional files: an absent file is recorded as missing, so creating it later makes the
	/// resource stale, and a present one rebakes the resource when it changes.
	pub async fn source_exists(&self, id: ResourceId<'_>) -> Result<bool, LoadErrors> {
		let version = self.asset_storage_backend.inner.version(id).await.map_err(LoadErrors::from)?;
		let exists = version != AssetVersion::missing();
		self.asset_storage_backend.record(id, version);
		Ok(exists)
	}

	/// Returns the IDs of every stored resource `query` matches, sorted, after making each of them current.
	///
	/// The matches are recorded as an input of this bake, so the resource goes stale when a match appears, disappears,
	/// or bakes to a different result. Resources of [excluded](crate::asset::manager::AssetManager::set_excluded_assets)
	/// assets don't match.
	///
	/// Next, read the matches with [`Self::bake_dependencies`].
	pub async fn query_resources(&self, query: crate::resource::storage_backend::Query) -> Result<Vec<String>, LoadErrors> {
		let (ids, fingerprint) = self
			.workers
			.query_matches(&query, self.dependency_origin())
			.await
			.map_err(|_| LoadErrors::FailedToProcess)?;
		upsert_input(
			&mut self.asset_storage_backend.inputs.lock(),
			BakeInput::query(&query, fingerprint),
		);
		Ok(ids)
	}

	/// Returns the fingerprint of the setting `name`, and records the setting as an input of this bake, so the
	/// resource goes stale when the declared value changes.
	///
	/// Call it for everything that shapes the bake and isn't a file or a stored resource, such as the identity of a
	/// service the handler bakes with. Declare the value with
	/// [`AssetManager::declare_setting`](crate::asset::manager::AssetManager::declare_setting). A name nobody declared
	/// has the fingerprint `0`.
	pub fn setting(&self, name: &str) -> u64 {
		let fingerprint = self.asset_manager.setting(name);
		upsert_input(
			&mut self.asset_storage_backend.inputs.lock(),
			BakeInput::Setting {
				name: name.to_string(),
				fingerprint,
			},
		);
		fingerprint
	}

	/// Starts making the resource `id` current on the asset workers and returns a [`Link`] to it at once, for a model
	/// that only stores the ID, such as the image a material variant samples or a mesh a level places.
	///
	/// This bake doesn't wait for the linked bake, doesn't record the linked resource as an input, and isn't failed by
	/// it. A resource this bake stores itself isn't baked again. When the bake reads the resource's contents, call
	/// [`Self::bake_dependency`] instead. See [links](/docs/reference/resource-management#links).
	pub fn link(&self, id: &str) -> Link {
		if !self.stores(id) {
			self.workers.link(id.to_owned(), self.requested.as_ref());
		}
		Link::new(id)
	}

	/// Returns whether this bake stores `id` itself: the requested ID, or a resource it already stored. Asking the
	/// workers for one would wait on this very bake.
	fn stores(&self, id: &str) -> bool {
		id == self.requested.as_ref() || self.outputs.lock().binary_search_by(|output| output.as_str().cmp(id)).is_ok()
	}

	/// Bakes a referenced source asset on the asset workers when necessary and returns its stored model.
	///
	/// Concurrent calls from one handler bake on separate workers, each in its own arena.
	pub async fn bake_dependency<M: Model>(&self, id: &str) -> Result<ReferenceModel<M>, LoadErrors> {
		Ok(self.bake_dependencies(&[id.to_owned()], 1).await?.remove(0))
	}

	/// Bakes independent dependencies on the asset workers while bounding active requests.
	///
	/// Results preserve the input order. Each dependency is recorded as an input of this bake with the fingerprint of
	/// the resource it read, so this resource goes stale when the dependency bakes to a different result. A dependency
	/// that fails is recorded as missing before the error returns, so a handler that carries on without it bakes again
	/// once the dependency works.
	pub async fn bake_dependencies<M: Model>(
		&self,
		ids: &[String],
		max_concurrency: usize,
	) -> Result<Vec<ReferenceModel<M>>, LoadErrors> {
		use utils::r#async::StreamExt as _;

		let mode = if self.forced {
			crate::asset::manager::BakeMode::Forced
		} else {
			crate::asset::manager::BakeMode::IfStale
		};

		let requests = ids.iter().map(|id| async move {
			// A resource this bake stored itself is read as stored.
			if !self.stores(id) && let Err(error) = self.workers.bake(id, mode, self.dependency_origin()).await {
				self.record_dependency(id, MISSING_RESOURCE);
				return Err(dependency_load_error(error));
			}

			let Some((resource, _)) = self.asset_manager.resource_storage_backend.read(ResourceId::new(id)).await else {
				self.record_dependency(id, MISSING_RESOURCE);
				return Err(LoadErrors::FailedToProcess);
			};
			// What the bake reads back of its own resources is dropped from its inputs when it finishes.
			self.record_dependency(id, resource_fingerprint(&resource));

			Ok(resource.into())
		});

		// Buffered, not unordered, so the results keep the order of `ids`.
		utils::r#async::stream::iter(requests)
			.buffered(max_concurrency.max(1))
			.collect::<Vec<_>>()
			.await
			.into_iter()
			.collect()
	}

	/// Records the stored resource `id`, whose fingerprint is `fingerprint`, as an input of this bake.
	fn record_dependency(&self, id: &str, fingerprint: u64) {
		upsert_input(
			&mut self.asset_storage_backend.inputs.lock(),
			BakeInput::Resource {
				id: id.to_string(),
				fingerprint,
			},
		);
	}

	/// Returns the origin of the bakes this bake asks for: they share its memory scope and never ask it to bake
	/// itself.
	fn dependency_origin(&self) -> crate::asset::manager::BakeOrigin<'a> {
		crate::asset::manager::BakeOrigin::Dependency {
			memory: self.allocator.shared_lease(),
			ancestors: self.ancestors.to_vec(),
		}
	}

	/// Solves a dependency [`Self::bake_dependency`] or [`Self::bake_dependencies`] returned into its runtime resource,
	/// for a handler that reads what it baked, like a motion database that samples its clips.
	///
	/// Fails when the stored resource is of another class than `M`'s, or doesn't solve.
	///
	/// Every stored resource the solve reads, such as the skeleton of a clip, is recorded as an input of this bake.
	pub async fn solve<M: StoredModel>(&self, dependency: ReferenceModel<M>) -> Result<Reference<M::Resource>, LoadErrors> {
		let storage = self.recording_storage();
		let storage: &dyn resource::DynReadStorageBackend = &storage;
		let (stored, reader) = storage.read(dependency.id()).await.ok_or(LoadErrors::FailedToProcess)?;
		if stored.class() != M::get_class() {
			return Err(LoadErrors::FailedToProcess);
		}
		M::solve_stored(stored, reader, storage)
			.await
			.map_err(|_| LoadErrors::FailedToProcess)
	}

	/// Returns the class of the stored resource `id`, such as `Image` or `Mesh`, for a handler that reads resources of
	/// any class, like the thumbnail handler. `None` when nothing is stored under `id`.
	///
	/// Bake `id` with [`Self::bake_dependency`] first, which records it as an input: this only reads what is stored.
	pub async fn stored_class(&self, id: &str) -> Option<String> {
		let (resource, _) = self.asset_manager.resource_storage_backend.read(ResourceId::new(id)).await?;
		Some(resource.class().to_string())
	}

	/// Reads the stored resource `id` as the runtime would, for a handler that reads what an earlier bake stored, like a
	/// level's lightmap reading the level's meshes.
	///
	/// Bake `id` with [`Self::bake_dependency`] first: this only reads what is already stored. The resource and every
	/// resource its solve reads, such as a mesh's materials, are recorded as inputs of this bake, so the resource goes
	/// stale when one of them bakes to a different result.
	pub async fn request<T: crate::Resource>(&self, id: &str) -> Result<Reference<T>, LoadErrors>
	where
		T::Model: StoredModel<Resource = T>,
	{
		let storage = self.recording_storage();
		let storage: &dyn resource::DynReadStorageBackend = &storage;
		let (stored, reader) = storage.read(ResourceId::new(id)).await.ok_or(LoadErrors::FailedToProcess)?;
		T::Model::solve_stored(stored, reader, storage)
			.await
			.map_err(|_| LoadErrors::FailedToProcess)
	}

	/// Runs `work` on a thread of its own with a resource manager over the resources this bake stores, and returns what
	/// it returns, for work that blocks, like a lightmap bake that traces rays on the GPU through the runtime's own
	/// loading code.
	///
	/// While the thread runs, this bake answers the manager's requests, recording each resource read as an input, as
	/// [`Self::request`] does. The manager only reads, so bake what `work` reads with [`Self::bake_dependency`] first.
	/// The bake waits for the thread to end, so nothing it started outlives it.
	pub async fn with_resource_thread<R: Send + 'static>(
		&self,
		name: &str,
		work: impl FnOnce(crate::ResourceManager) -> R + Send + 'static,
	) -> Result<R, LoadErrors> {
		let (requests, received) = flume::unbounded();
		let (result, finished) = utils::r#async::oneshot::channel();
		let thread = std::thread::Builder::new()
			.name(name.into())
			.spawn(move || {
				let _ = result.send(work(crate::ResourceManager::remote(requests)));
			})
			.map_err(|error| {
				self.error(format_args!(
					"The bake couldn't start its thread '{name}'. The most likely cause is that the system ran out of threads: {error}"
				));
				LoadErrors::FailedToProcess
			})?;

		// The thread drops its manager before it sends its result, which ends the serving.
		let storage = self.recording_storage();
		resource::resource_manager::serve(&storage, None, &received, None).await;
		let result = finished.await;
		// The thread sent its result as its last step, so joining it doesn't wait for more work.
		let joined = thread.join();

		match (result, joined) {
			(Ok(result), Ok(())) => Ok(result),
			_ => {
				self.error(format_args!(
					"The bake's thread '{name}' stopped unexpectedly. The most likely cause is a panic, which the log above names."
				));
				Err(LoadErrors::FailedToProcess)
			}
		}
	}

	/// Runs `work` on a thread of its own with a [`SourceReader`] that reads source assets through this bake, and
	/// returns what it returns, for a parser that reads the files a source names as it goes and can't wait on a future,
	/// like a USD stage composing its layers.
	///
	/// While the thread runs, this bake answers the reader's requests with [`Self::resolve`], so every source it reads
	/// is recorded as an input. The bake waits for the thread to end, so nothing it started outlives it.
	pub async fn with_source_thread<R: Send + 'static>(
		&self,
		name: &str,
		work: impl FnOnce(SourceReader) -> R + Send + 'static,
	) -> Result<R, LoadErrors> {
		let (requests, received) = flume::unbounded::<SourceRequest>();
		let (result, finished) = utils::r#async::oneshot::channel();
		let thread = std::thread::Builder::new()
			.name(name.into())
			.spawn(move || {
				let _ = result.send(work(SourceReader { requests }));
			})
			.map_err(|error| {
				self.error(format_args!(
					"The bake couldn't start its thread '{name}'. The most likely cause is that the system ran out of threads: {error}"
				));
				LoadErrors::FailedToProcess
			})?;

		// The thread drops its reader before it sends its result, which ends the requests.
		while let Ok(request) = received.recv_async().await {
			let bytes = self
				.resolve(ResourceId::new(&request.id))
				.await
				.map(|bytes| bytes.as_ref().to_vec());
			// A reader that stopped waiting has nothing left to answer.
			let _ = request.reply.send(bytes);
		}
		let result = finished.await;
		let joined = thread.join();

		match (result, joined) {
			(Ok(result), Ok(())) => Ok(result),
			_ => {
				self.error(format_args!(
					"The bake's thread '{name}' stopped unexpectedly. The most likely cause is a panic, which the log above names."
				));
				Err(LoadErrors::FailedToProcess)
			}
		}
	}

	/// Returns a reader of the resource store that records every resource read through it as an input of this bake.
	fn recording_storage(&self) -> RecordingStorage<'a> {
		RecordingStorage {
			inner: self.asset_manager.resource_storage_backend.as_ref(),
			inputs: self.asset_storage_backend.inputs,
		}
	}

	/// Returns the IDs of the source assets `pattern` matches, in ascending order, for a handler that selects sources
	/// by pattern, like a motion database's clips.
	///
	/// `pattern` is a [`Glob`](utils::Glob). The matches are recorded as an input of this bake, so the resource goes
	/// stale when a matching source appears or disappears.
	pub async fn source_ids(&self, pattern: &str) -> Result<Vec<String>, LoadErrors> {
		let (ids, fingerprint) = self
			.asset_manager
			.source_listing(pattern)
			.await
			.map_err(|_| LoadErrors::AssetCouldNotBeRead)?;
		upsert_input(
			&mut self.asset_storage_backend.inputs.lock(),
			BakeInput::Listing {
				pattern: pattern.to_string(),
				fingerprint,
			},
		);
		Ok(ids)
	}

	/// Returns a stored resource that the handler may reference instead of producing it again, and records it as an
	/// output of this bake.
	///
	/// Use it for content-addressed IDs, where the ID changes whenever anything that affects the content changes, or for
	/// a resource a dependency of this bake stores, once [`Self::bake_dependency`] made that one current. Generated material shaders use it with
	/// [`PreparedBeslShader::cache_key`](crate::shader::program::PreparedBeslShader::cache_key).
	/// A forced rebuild only reuses what it stored itself, so it regenerates everything once.
	pub(crate) async fn reusable_resource(&self, id: ResourceId<'_>) -> Option<SerializableResource> {
		if self.forced && !self.asset_manager.stored_in_process(id.as_ref()) {
			return None;
		}
		let (resource, _) = self.asset_manager.resource_storage_backend.read(id).await?;
		self.record_output(resource.id());
		if resource.id() != self.requested.as_ref() {
			self.asset_manager.add_reused_output(self.requested.as_ref(), resource.id());
		}

		Some(resource)
	}

	/// Reserves exact resource storage before a processor starts writing its payload.
	///
	/// This incremental authoring path always stores bytes uncompressed. Use
	/// [`Self::store`] when the complete payload is available.
	///
	/// Write exactly `size` bytes through [`resource::ResourceTransaction::write_all`], then pass the
	/// transaction to [`Self::commit`].
	pub async fn begin_resource(
		&self,
		id: ResourceId<'_>,
		size: usize,
	) -> Result<resource::ResourceTransaction<'_>, LoadErrors> {
		self.asset_manager
			.resource_storage_backend
			.begin_resource(id, size)
			.await
			.map_err(|_| LoadErrors::FailedToStore)
	}

	/// Commits a resource of this bake once its transaction wrote the declared payload, and returns its metadata for
	/// parent resources to reference.
	///
	/// Post-processes and validates `resource` first; a rejected transaction is dropped, which discards its payload.
	pub async fn commit(
		&self,
		transaction: resource::ResourceTransaction<'_>,
		mut resource: ProcessedAsset,
	) -> Result<SerializableResource, LoadErrors> {
		// Incremental transactions store bytes uncompressed, so the reserved size is the decoded payload size. The
		// handler has already written the payload; dropping a rejected transaction discards it, so nothing is published.
		self.prepare(&mut resource, transaction.expected_size())?;
		self.commit_validated(transaction, resource).await
	}

	/// Commits a resource that already passed the project validators, and records it.
	async fn commit_validated(
		&self,
		transaction: resource::ResourceTransaction<'_>,
		resource: ProcessedAsset,
	) -> Result<SerializableResource, LoadErrors> {
		let stored = transaction
			.commit(resource, self.allocator)
			.await
			.map_err(|_| LoadErrors::FailedToStore)?;

		Ok(self.record_stored(stored))
	}

	/// Stores a resource of this bake, the requested one or any other it produces, such as a mesh's material, and
	/// returns its metadata for parent resources to reference.
	pub async fn store(&self, mut resource: ProcessedAsset, data: &[u8]) -> Result<SerializableResource, LoadErrors> {
		self.prepare(&mut resource, data.len())?;

		let stored = self
			.asset_manager
			.resource_storage_backend
			.store_in(resource, data, self.allocator)
			.await
			.map_err(|_| LoadErrors::FailedToStore)?;

		Ok(self.record_stored(stored))
	}

	/// Stores a resource of this bake from an owned payload, moving large buffers directly into asynchronous file writes.
	pub async fn store_owned<T: compio::buf::IoBuf>(
		&self,
		mut resource: ProcessedAsset,
		data: T,
	) -> Result<SerializableResource, LoadErrors> {
		// Validate the decoded size before CPU compression changes what the transaction reserves.
		self.prepare(&mut resource, data.buf_len())?;

		let id = ResourceId::new(resource.id());
		let storage = self.asset_manager.resource_storage_backend.as_ref();
		let transaction = resource::storage_backend::write_complete_owned_resource(
			data,
			resource.streams.as_deref(),
			storage.cpu_compression_policy(&resource),
			|size| storage.begin_resource(id, size),
		)
		.await
		.map_err(|_| LoadErrors::FailedToStore)?;

		self.commit_validated(transaction, resource).await
	}

	/// Stores several resources of this bake with one write of the store's index.
	///
	/// Call it from a bake that stores many small resources, such as every mesh of a file: the index takes one write at
	/// a time and each write has a fixed cost, so a write for each resource makes that the limit of the whole bake.
	/// Pass at most [`STORE_GROUP_RESOURCES`] at once, so the payloads waiting to be published stay few.
	///
	/// Either every resource is published or none is, and one that fails its validators fails the group.
	pub async fn store_group<T: compio::buf::IoBuf>(&self, resources: Vec<(ProcessedAsset, T)>) -> Result<(), LoadErrors> {
		use utils::r#async::StreamExt as _;

		let storage = self.asset_manager.resource_storage_backend.as_ref();
		// Each payload waits on the disk, so several are written at once. They're published together afterwards.
		let writes = resources.into_iter().map(|(mut resource, data)| async move {
			self.prepare(&mut resource, data.buf_len())?;
			let transaction = resource::storage_backend::write_complete_owned_resource(
				data,
				resource.streams.as_deref(),
				storage.cpu_compression_policy(&resource),
				|size| storage.begin_resource(ResourceId::new(resource.id()), size),
			)
			.await
			.map_err(|_| LoadErrors::FailedToStore)?;
			Ok((transaction, resource))
		});
		let written: Vec<Result<_, LoadErrors>> = utils::r#async::stream::iter(writes)
			.buffered(PAYLOAD_WRITES_AT_ONCE)
			.collect()
			.await;
		let written = written.into_iter().collect::<Result<Vec<_>, _>>()?;

		let stored = resource::ResourceTransaction::commit_all(written, self.allocator)
			.await
			.map_err(|_| LoadErrors::FailedToStore)?;
		for stored in stored {
			self.record_stored(stored);
		}
		Ok(())
	}

	/// Readies a resource of this bake to be stored: runs its post-processes, names this bake as its producer when it
	/// isn't the requested resource, and runs the project validators on the result.
	fn prepare(&self, resource: &mut ProcessedAsset, payload_size: usize) -> Result<(), LoadErrors> {
		// Post-processes change the resource first, so validators judge what is stored.
		self.post_process(resource)?;
		if resource.id() != self.requested.as_ref() {
			resource.set_producer(self.requested.as_ref());
		}
		self.validate(resource, payload_size)
	}

	/// Runs the project validators on a resource before it is stored, and records a rejection in this bake's trace.
	fn validate(&self, resource: &ProcessedAsset, payload_size: usize) -> Result<(), LoadErrors> {
		for validator in &self.asset_manager.resource_validators {
			if let Err(message) = validator.validate(resource, payload_size) {
				self.error(format_args!("Rejected resource '{}'. {message}", resource.id()));

				return Err(LoadErrors::ValidationFailed);
			}
		}

		Ok(())
	}

	/// Runs the manager's post-processes of `resource`'s class over it, in installation order, and records their
	/// identities as an input of this bake.
	///
	/// [`Self::store`], [`Self::store_owned`], and [`Self::commit`] call it through `prepare`, before the project
	/// validators, the places every stored resource passes through, so no handler can skip it. The setting is recorded
	/// even when the class has no post-process, so installing the first one makes the resource stale.
	fn post_process(&self, resource: &mut ProcessedAsset) -> Result<(), LoadErrors> {
		self.setting(&post_process_setting(resource.class()));
		for post_process in &self.asset_manager.post_processes {
			if post_process.class() == resource.class() {
				post_process.process(self, resource)?;
			}
		}
		Ok(())
	}

	/// Records `stored` as stored by this manager and as an output of this bake.
	fn record_stored(&self, stored: SerializableResource) -> SerializableResource {
		self.record_output(stored.id());
		// The store decides how an image's payload is encoded, so its options are an input of every bake that stores one.
		if stored.class() == "Image" {
			self.setting(STORE_SETTING);
		}
		self.asset_manager.mark_stored_in_process(stored.id());

		stored
	}

	/// Records `id` as a resource this bake stored, keeping the list sorted. The manager checks the requested ID is
	/// among them once the bake returns.
	fn record_output(&self, id: &str) {
		insert_sorted(&mut self.outputs.lock(), id);
	}

	pub(crate) fn asset_storage_backend(&self) -> &'a dyn asset::DynStorageBackend {
		self.asset_storage_backend
	}

	/// Returns the image processor shared by every handler that produces images.
	///
	/// Decode pixels into an [`ImageSource`](crate::processing::processors::image::ImageSource), then call
	/// [`ImageProcessor::process_in`] instead of building an image resource by hand, so every source format gets the
	/// same mips, compression, and packing.
	pub fn image_processor(&self) -> &'a ImageProcessor {
		&self.asset_manager.image_processor
	}

	/// Returns the allocator shared by source resolution, processing, and resource storage for this bake.
	pub fn allocator(&self) -> &'a dyn Allocator {
		self.allocator
	}

	/// Returns the program generator of the material domain `domain`, such as `World`, which every handler that bakes
	/// materials of that domain shares.
	///
	/// Reports the error and fails when the manager has none for it. Next, build the material's program with
	/// [`ProgramGenerator::generate`].
	pub fn program_generator(&self, domain: &str) -> Result<&'a dyn ProgramGenerator, LoadErrors> {
		// The generator shapes every program it builds, so its identity is an input of each bake that takes it.
		self.setting(&program_generator_setting(domain));
		self.asset_manager.program_generators.get(domain).map(Box::as_ref).ok_or_else(|| {
			let mut domains = self.asset_manager.program_generators.keys().map(String::as_str).collect::<Vec<_>>();
			domains.sort_unstable();
			self.error(format_args!(
				"Material domain '{domain}' has no program generator. The most likely cause is a misspelt `domain`, or an asset manager configured without that renderer's generator. Set `domain` to one of [{}], or install a generator with `AssetManager::set_program_generator`, as `configure_default_baking` does. See {}.",
				domains.join(", "),
				crate::online_docs_url("reference/assets/bema")
			));
			LoadErrors::FailedToProcess
		})
	}

	/// Returns the domain and the program generator of every domain that assembles the shader `id`, a `.uber` resource
	/// ID, the ones whose [`ProgramGenerator::assembles`] claims it, in domain name order.
	///
	/// Reports the error and fails when no generator does.
	pub fn assembling_generators(&self, id: &str) -> Result<Vec<(&'a str, &'a dyn ProgramGenerator)>, LoadErrors> {
		let mut found = self
			.asset_manager
			.program_generators
			.iter()
			.filter(|(_, generator)| generator.assembles(id))
			.map(|(domain, generator)| (domain.as_str(), generator.as_ref()))
			.collect::<Vec<_>>();
		if found.is_empty() {
			self.error(format_args!(
				"No program generator assembles '{id}'. The most likely cause is a `.uber` resource named by a renderer whose generator isn't installed. Install that renderer's generator with `AssetManager::set_program_generator`, as `configure_default_baking` does."
			));
			return Err(LoadErrors::FailedToProcess);
		}
		// The order picks the generator that builds the shader, so it must not follow the map's.
		found.sort_unstable_by_key(|(domain, _)| *domain);
		for (domain, _) in &found {
			self.setting(&program_generator_setting(domain));
		}
		Ok(found)
	}

	/// Returns the renderer's transform for standalone BESL programs, or `None` when the manager has none.
	pub fn program_transform(&self) -> Option<&'a dyn ProgramTransform> {
		// Recorded even without a transform, so installing one later makes the shader stale.
		self.setting(PROGRAM_TRANSFORM_SETTING);
		self.asset_manager.program_transform.as_deref()
	}

	/// Returns the baker that draws impostors, or `None` when the manager has none.
	pub fn impostor_baker(&self) -> Option<&'a dyn crate::asset::impostor::ImpostorBaker> {
		// Recorded even without a baker, so installing one later makes models with impostors stale.
		self.setting(crate::asset::impostor::IMPOSTOR_BAKER_SETTING);
		self.asset_manager.impostor_baker.as_deref()
	}

	/// Emits an intermediate product of this bake to the manager's
	/// [`BakeInterceptor`](crate::asset::intercept::BakeInterceptor), if one wants `name`.
	///
	/// `name` is the ID of the resource the product belongs to, a `.`, and the usual file extension of its format, such
	/// as `wood.bema#shader.besl`; see [`crate::asset::intercept`]. `produce` runs only when an interceptor wants the
	/// product, so emitting one is free for a bake nobody intercepts.
	pub fn intercept(&self, name: impl fmt::Display, produce: impl FnOnce() -> Vec<u8>) {
		let Some(interceptor) = &self.asset_manager.interceptor else {
			return;
		};
		let name = name.to_string();
		if interceptor.wants(&name) {
			interceptor.receive(name, produce());
		}
	}

	/// Links `program` against the manager's BESL built-ins without lowering it, for bakes that run it in the VM.
	pub(crate) fn lex(&self, program: besl::parser::Node<'_>) -> Result<besl::Program<'a>, besl::CompilationError> {
		besl::lex(&self.asset_manager.besl_builtins, program)
	}

	/// Links and lowers `program` without compiling it, for shaders whose resource ID hashes their lowered source.
	///
	/// While an interceptor is installed, the result keeps the program's BESL source, which [`Self::compile_prepared`]
	/// emits once the ID is known. Next, name the shader, then call [`Self::compile_prepared`].
	pub(crate) fn prepare_shader(
		&self,
		program: besl::parser::Node<'_>,
		settings: &ShaderGenerationSettings,
	) -> Result<PreparedBeslShader, String> {
		// Linking and lowering are BESL's, so a change of its code is an input of every shader.
		self.setting(SHADER_CODE_SETTING);
		let source = self.asset_manager.interceptor.is_some().then(|| besl::write(&program));
		let mut prepared = prepare_besl_shader(&self.asset_manager.besl_builtins, program, settings)?;
		prepared.keep_source(source);
		Ok(prepared)
	}

	/// Describes the toolchain of the manager's shader compiler, which shader cache keys hash so a binary is only reused
	/// by the toolchain that produced it. Next, key a prepared shader with [`PreparedBeslShader::cache_key`].
	pub(crate) async fn shader_compiler_identity(&self) -> Result<String, String> {
		self.asset_manager.shader_compiler.identity().await
	}

	/// Compiles `shader` with the manager's shader compiler into the shader `id`. Every shader a bake compiles goes
	/// through here.
	///
	/// Before compiling, it emits the shader's BESL source as the `<id>.besl` product, and the platform source it lowered
	/// to as `<id>.msl`, `<id>.hlsl`, or `<id>.glsl`, in the platform's shading language. After compiling, it emits the
	/// binary as `<id>.metallib` or `<id>.spv`, so tools that inspect compiled shaders, such as pipeline statistics, read
	/// exactly what the bake stored.
	pub(crate) async fn compile_prepared(
		&self,
		id: &str,
		mut shader: PreparedBeslShader,
	) -> Result<(Shader, Box<[u8]>), String> {
		if let Some(source) = shader.take_source() {
			self.intercept(format_args!("{id}.besl"), || source.into_bytes());
		}
		let language = PlatformShaderLanguage::current_platform();
		self.intercept(format_args!("{id}.{}", language.extension()), || {
			shader.platform_source().as_bytes().to_vec()
		});
		// The fingerprint is awaited before the inputs are locked, so the lock is never held across the wait.
		let compiler = self.asset_manager.shader_compiler_fingerprint().await;
		upsert_input(
			&mut self.asset_storage_backend.inputs.lock(),
			BakeInput::Setting {
				name: SHADER_COMPILER_SETTING.to_string(),
				fingerprint: compiler,
			},
		);
		let (shader, binary) = self.asset_manager.shader_compiler.compile(shader, id).await?;
		if let Some(extension) = language.binary_extension() {
			self.intercept(format_args!("{id}.{extension}"), || binary.to_vec());
		}
		Ok((shader, binary))
	}

	/// Prepares and compiles `program` into the shader named by `settings`, for shaders whose ID is known up front.
	pub(crate) async fn compile_shader(
		&self,
		program: besl::parser::Node<'_>,
		settings: ShaderGenerationSettings,
	) -> Result<(Shader, Box<[u8]>), String> {
		let shader = self.prepare_shader(program, &settings)?;
		self.compile_prepared(&settings.name, shader).await
	}
}

/// The `RecordingStorage` struct lets a handler read stored resources through the runtime's own loading code while
/// the bake records each one it reads as an input.
///
/// A handler that loads a mesh the way the renderer does also reads the mesh's materials and their images. Those reads
/// don't go through [`BakeContext::bake_dependency`], so this reader records them. It stores nothing: every write
/// fails.
struct RecordingStorage<'a> {
	inner: &'a dyn resource::DynStorageBackend,
	inputs: &'a Mutex<Vec<BakeInput>>,
}

impl RecordingStorage<'_> {
	/// Records the stored resource as an input, with the fingerprint of what was read.
	fn record(&self, stored: &SerializableResource) {
		upsert_input(
			&mut self.inputs.lock(),
			BakeInput::Resource {
				id: stored.id().to_string(),
				fingerprint: resource_fingerprint(stored),
			},
		);
	}
}

impl resource::ReadStorageBackend for RecordingStorage<'_> {
	fn list(&self) -> impl Future<Output = Result<Vec<SerializableResource>, String>> {
		self.inner.list()
	}

	async fn read<'a>(
		&'a self,
		id: ResourceId<'a>,
	) -> Option<(SerializableResource, resource::resource_handler::MultiResourceReader)> {
		let read = self.inner.read(id).await?;
		self.record(&read.0);
		Some(read)
	}

	async fn query(
		&self,
		query: resource::storage_backend::Query,
	) -> Result<
		resource::storage_backend::QueryPage<(SerializableResource, resource::resource_handler::MultiResourceReader)>,
		resource::storage_backend::QueryError,
	> {
		let page = self.inner.query(query).await?;
		for (stored, _) in &page.items {
			self.record(stored);
		}
		Ok(page)
	}

	fn read_provenance(&self, id: ResourceId<'_>) -> Result<Option<crate::asset::Provenance>, String> {
		self.inner.read_provenance(id)
	}
}

impl resource::WriteStorageBackend for RecordingStorage<'_> {
	async fn clear(&self) -> Result<(), String> {
		Err(READ_ONLY_DURING_BAKE.to_string())
	}

	async fn delete<'a>(
		&'a self,
		_: ResourceId<'a>,
		_: &'a mut dyn FnMut(&mut crate::asset::Provenance) -> bool,
	) -> Result<bool, String> {
		Err(READ_ONLY_DURING_BAKE.to_string())
	}

	#[expect(
		clippy::manual_async_fn,
		reason = "an `async fn` would capture the id's lifetime, which the trait's future must not outlive"
	)]
	fn begin_resource<'a>(
		&'a self,
		_: ResourceId<'_>,
		_: usize,
	) -> impl Future<Output = Result<resource::ResourceTransaction<'a>, ()>> + 'a {
		// Storing goes through the bake context, which records what the bake stored.
		async { Err(()) }
	}

	fn update_provenance(
		&self,
		_: ResourceId<'_>,
		_: &mut dyn FnMut(&mut crate::asset::Provenance) -> bool,
	) -> Result<(), String> {
		Err(READ_ONLY_DURING_BAKE.to_string())
	}
}

impl resource::StorageBackend for RecordingStorage<'_> {}

/// The error of a write through the reader a handler reads stored resources with.
/// The most resources a bake passes to [`BakeContext::store_group`] at once. A larger group gains little, since most
/// of a write's fixed cost is already shared, and holds more payloads before any is published.
pub(crate) const STORE_GROUP_RESOURCES: usize = 256;

/// How many payloads of a group are written to the store at once.
const PAYLOAD_WRITES_AT_ONCE: usize = 8;

const READ_ONLY_DURING_BAKE: &str = "The resource store is read-only through a bake's reads. The most likely cause is a handler that stores or deletes through a resource manager it got from `BakeContext::with_resource_thread`. Store resources with `BakeContext::store`.";

/// Returns the setting that holds the identity of the manager's [`ProgramGenerator`] for the material domain `domain`.
pub(crate) fn program_generator_setting(domain: &str) -> String {
	format!("program-generator:{domain}")
}
/// The setting that holds the identity of the manager's [`ProgramTransform`].
pub(crate) const PROGRAM_TRANSFORM_SETTING: &str = "program-transform";
/// The setting that holds the fingerprint of the BESL code every shader links and lowers with.
pub(crate) const SHADER_CODE_SETTING: &str = "shader-code";
/// The setting that holds the fingerprint of the toolchain every shader compiles with.
pub(crate) const SHADER_COMPILER_SETTING: &str = "shader-compiler";
/// The setting that holds the options of the resource store that change a stored payload.
pub(crate) const STORE_SETTING: &str = "store";

/// Maps a failed dependency bake to the error its parent handler returns.
fn dependency_load_error(error: crate::asset::manager::LoadMessages) -> LoadErrors {
	match error {
		crate::asset::manager::LoadMessages::FailedToStore { .. } => LoadErrors::FailedToStore,
		crate::asset::manager::LoadMessages::Excluded { .. } => LoadErrors::DependencyExcluded,
		crate::asset::manager::LoadMessages::FailedToBake {
			error: LoadErrors::DependencyCycle,
			..
		} => LoadErrors::DependencyCycle,
		_ => LoadErrors::FailedToProcess,
	}
}

use std::{alloc::Allocator, fmt, future::Future};

use utils::sync::Mutex;

#[cfg(debug_assertions)]
use crate::asset::resource_trace::ResourceTraceLevel;
use crate::asset::{
	AssetStorageBytes, BEADType, ResourceId, StorageBackend as _,
	bake_memory::BakeAllocator,
	manager::{AssetManager, BakeDispatch},
	post_process::post_process_setting,
	provenance::{BakeInput, MISSING_RESOURCE, insert_sorted, recorded_source, resource_fingerprint, upsert_input},
	storage_backend::AssetVersion,
};
use crate::{
	Link, Model, ProcessedAsset, Reference, ReferenceModel, SerializableResource, StoredModel, asset,
	r#async::BoxedFuture,
	processing::processors::image::ImageProcessor,
	resource,
	resources::shading::material::Shader,
	shader::{
		besl::backends::platform::PlatformShaderLanguage,
		generator::ShaderGenerationSettings,
		program::{PreparedBeslShader, ProgramGenerator, ProgramTransform, prepare_besl_shader},
	},
};
