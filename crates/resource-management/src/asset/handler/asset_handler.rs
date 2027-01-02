/// Format-specific source asset baker; see the [assets guide](/docs/develop/resource-management/assets).
pub trait AssetHandler {
	fn can_handle(&self, r#type: &str) -> bool;

	/// Returns every class a source file of `type` can bake to under its own ID, such as `Mesh` and `Animation` for a
	/// model file.
	///
	/// [`AssetManager::assets`](crate::asset::manager::AssetManager::assets) lists files that never baked by it, and
	/// leaves out what a deleted file of the type once baked. The default names none, so such files are listed only
	/// by what the store holds.
	fn classes(&self, _type: &str) -> &'static [&'static str] {
		&[]
	}

	/// Names the extensions, in lowercase, of the files a tool may bring into a project for this handler to bake, such as
	/// when they're dropped on the editor. The default names none, which suits sources that are written inside a project.
	///
	/// Implement [`Self::outline`] too for a format whose files name others.
	fn imports(&self) -> &'static [&'static str] {
		&[]
	}

	/// Whether a companion file can name further dependencies, even if it cannot be imported on its own.
	fn reads_dependencies(&self, extension: &str) -> bool {
		self.imports().iter().any(|imported| imported.eq_ignore_ascii_case(extension))
	}

	/// Reads `bytes`, a file outside the project with one of the extensions [`Self::imports`] names, to say what it holds
	/// and which files must come with it.
	///
	/// The error is the likely cause and a fix, in whole sentences, for a file that could never bake. The default takes
	/// every file and says nothing. [`AssetManager::check_file`](crate::asset::manager::AssetManager::check_file) asks.
	fn outline(&self, _name: ResourceId<'_>, _bytes: &[u8]) -> Result<Outline, String> {
		Ok(Outline::default())
	}

	/// Draws the source image in `bytes` as a picture for a person to look at, whose longer side is at most `longest` pixels.
	///
	/// The default decodes the formats [`preview_rgba8`] reads. Override it for a source that bakes to an image but isn't
	/// one. [`AssetManager::preview`](crate::asset::manager::AssetManager::preview) asks.
	fn preview(&self, bytes: &[u8], longest: u32) -> Result<Preview, String> {
		preview_rgba8(bytes, longest)
	}

	/// Returns whether recursive asset discovery should include a source handled by this implementation.
	fn should_discover(&self, _id: ResourceId<'_>, _has_sidecar: bool) -> bool {
		true
	}

	/// Fingerprint of handler options that affect output, recorded as a bake setting so option changes invalidate cached resources.
	fn identity(&self) -> u64 {
		0
	}

	/// Names the settings this handler's bakes ignore, such as for the options it was built with, as paths such as `lightmap_uvs` or `image.compression`.
	///
	/// A tool leaves them out, so declare a setting here wherever the bake skips it. The asset manager hands them on in
	/// [`ModelSource::ignored`](crate::asset::ModelSource::ignored) and
	/// [`ResolvedImageSettings::ignored`](crate::asset::ResolvedImageSettings::ignored), and
	/// [`is_ignored`](crate::asset::settings::is_ignored) checks a setting against them. The default ignores none.
	fn ignored_settings(&self) -> &'static [&'static str] {
		&[]
	}

	/// Names the ID whose bake stores `id`, for a resource that is cheaper to store along with others than to bake
	/// alone, such as one of the many meshes of a USD layer.
	///
	/// The asset manager asks when the store has no provenance for `id`. It bakes the named ID instead, and runs
	/// [`Self::bake`] for `id` only when that didn't store it. The default bakes every ID by itself.
	fn producer(&self, _id: ResourceId<'_>) -> Option<String> {
		None
	}

	/// Bakes `url` and stores its outputs via `context` (must store a resource under `url`).
	fn bake<'a>(&'a self, context: BakeContext<'a>, url: ResourceId<'a>) -> impl Future<Output = Result<(), LoadErrors>>;
}

/// Type-erased [`AssetHandler`] registered via [`AssetManager::add_asset_handler`](crate::asset::manager::AssetManager::add_asset_handler).
pub trait DynAssetHandler: Send + Sync {
	fn can_handle(&self, r#type: &str) -> bool;

	fn classes(&self, r#type: &str) -> &'static [&'static str];

	fn imports(&self) -> &'static [&'static str];

	fn reads_dependencies(&self, extension: &str) -> bool;

	fn outline(&self, name: ResourceId<'_>, bytes: &[u8]) -> Result<Outline, String>;

	fn preview(&self, bytes: &[u8], longest: u32) -> Result<Preview, String>;

	fn should_discover(&self, id: ResourceId<'_>, has_sidecar: bool) -> bool;

	fn identity(&self) -> u64;

	fn ignored_settings(&self) -> &'static [&'static str];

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

	fn classes(&self, r#type: &str) -> &'static [&'static str] {
		AssetHandler::classes(self, r#type)
	}

	fn imports(&self) -> &'static [&'static str] {
		AssetHandler::imports(self)
	}

	fn reads_dependencies(&self, extension: &str) -> bool {
		AssetHandler::reads_dependencies(self, extension)
	}

	fn outline(&self, name: ResourceId<'_>, bytes: &[u8]) -> Result<Outline, String> {
		AssetHandler::outline(self, name, bytes)
	}

	fn preview(&self, bytes: &[u8], longest: u32) -> Result<Preview, String> {
		AssetHandler::preview(self, bytes, longest)
	}

	fn should_discover(&self, id: ResourceId<'_>, has_sidecar: bool) -> bool {
		AssetHandler::should_discover(self, id, has_sidecar)
	}

	fn identity(&self) -> u64 {
		AssetHandler::identity(self)
	}

	fn ignored_settings(&self) -> &'static [&'static str] {
		AssetHandler::ignored_settings(self)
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
	/// True when the source itself is missing/unreadable so handlers can add source-specific diagnostics (skipping infra errors like EMFILE).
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

/// Wraps a storage backend to record consistent pre/post-read source versions for bake provenance.
pub(crate) struct TrackingStorageBackend<'a> {
	pub(in crate::asset) inner: &'a dyn asset::StorageBackend,
	pub(in crate::asset) manager: &'a AssetManager,
	/// The inputs the bake observed so far, kept sorted by key so they persist deterministically.
	pub(in crate::asset) inputs: &'a Mutex<Vec<BakeInput>>,
}

impl TrackingStorageBackend<'_> {
	/// Reads `id`'s version using the manager's per-epoch cache when sources are immutable (`verify_once`), or live
	/// otherwise so mid-read edits are still detected.
	async fn read_version(&self, id: ResourceId<'_>) -> Result<AssetVersion, asset::SourceError> {
		if self.manager.is_verify_once() {
			self.manager.source_version(id).await
		} else {
			self.inner.version(id).await
		}
	}

	/// Brackets `read` with version checks (failing if `id` changed mid-read), attaches content hash when `content` yields bytes, and records missing files so later creation triggers rebake.
	async fn tracked<T, F: Future<Output = Result<T, asset::SourceError>>>(
		&self,
		id: ResourceId<'_>,
		read: impl FnOnce() -> F,
		content: impl for<'r> FnOnce(&'r T) -> Option<&'r [u8]>,
	) -> Result<T, asset::SourceError> {
		let before = self.read_version(id).await?;
		self.tracked_with_before(id, before, read, content).await
	}

	/// Completes a tracked read using an already-fetched `before` version, verifying no mid-read edit occurred and
	/// recording the observed input.
	async fn tracked_with_before<T, F: Future<Output = Result<T, asset::SourceError>>>(
		&self,
		id: ResourceId<'_>,
		before: AssetVersion,
		read: impl FnOnce() -> F,
		content: impl for<'r> FnOnce(&'r T) -> Option<&'r [u8]>,
	) -> Result<T, asset::SourceError> {
		let resolved = match read().await {
			Ok(resolved) => resolved,
			Err(error) => {
				if before == AssetVersion::missing() {
					self.record(id, before);
				}
				return Err(error);
			}
		};
		let after = if self.manager.is_verify_once() {
			before
		} else {
			let after = self.inner.version(id).await?;
			if before != after {
				log::warn!(
					"Asset changed while it was being read. The most likely cause is that '{}' was saved during the bake; retry the request.",
					id.as_ref()
				);

				return Err(asset::SourceError::Unreadable);
			}
			after
		};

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

	fn resolve<'a>(
		&'a self,
		url: ResourceId<'a>,
		allocator: &'a dyn Allocator,
	) -> BoxedFuture<'a, Result<AssetStorageBytes<'a>, asset::SourceError>> {
		Box::pin(async move {
			self.tracked(url, || self.inner.resolve(url, allocator), |bytes| Some(bytes.as_slice()))
				.await
		})
	}

	fn load_bead<'a>(&'a self, id: ResourceId<'a>) -> BoxedFuture<'a, Result<Option<BEADType>, asset::SourceError>> {
		// Track absence as well as content, so creating a sidecar or directory default invalidates the baked resource.
		Box::pin(async move {
			// Short-circuit absent `.bead` files after one version probe instead of attempting a read.
			let before = self.read_version(id).await?;
			if before == AssetVersion::missing() {
				self.record(id, before);
				return Ok(None);
			}
			let bytes = self
				.tracked_with_before(
					id,
					before,
					|| self.inner.resolve(id, &std::alloc::Global),
					|bytes| Some(bytes.as_slice()),
				)
				.await?;
			let text = std::str::from_utf8(&bytes).map_err(|_| asset::SourceError::Unreadable)?;
			let parsed = asset::parse_json(text).map_err(|_| asset::SourceError::Unreadable)?;
			Ok(Some(parsed))
		})
	}

	fn version<'a>(&'a self, url: ResourceId<'a>) -> BoxedFuture<'a, Result<AssetVersion, asset::SourceError>> {
		Box::pin(self.read_version(url))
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
			.send(SourceRequest {
				id: id.to_string(),
				reply,
			})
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
	/// Active ancestor IDs (outermost first, ending with `requested`) used to detect dependency cycles.
	pub(in crate::asset) ancestors: &'a [String],
	/// Whether this bake belongs to a forced rebuild, so its dependencies are rebuilt too.
	pub(in crate::asset) forced: bool,
}

impl<'a> BakeContext<'a> {
	/// Logs a debug-level detail to the terminal and as an info item in the resource trace.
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

	/// Logs an error to the terminal and resource trace (preserved even if the bake fails).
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

	/// Loads merged directory/sidecar BEAD settings and tracks presence/absence of each file as a bake input.
	pub async fn load_sidecar(&self, id: ResourceId<'_>) -> Result<Option<BEADType>, LoadErrors> {
		self.asset_storage_backend.load_sidecar(id).await.map_err(LoadErrors::from)
	}

	/// Checks if source `id` exists without reading it, recording presence or absence for staleness tracking.
	pub async fn source_exists(&self, id: ResourceId<'_>) -> Result<bool, LoadErrors> {
		let version = self.asset_storage_backend.read_version(id).await.map_err(LoadErrors::from)?;
		let exists = version != AssetVersion::missing();
		self.asset_storage_backend.record(id, version);
		Ok(exists)
	}

	/// Freshens and returns sorted non-excluded IDs matching `query`, recording the match set as a bake input.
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

	/// Returns the declared setting fingerprint (`0` if unset) and records it as a bake input; see [`AssetManager::declare_setting`](crate::asset::manager::AssetManager::declare_setting).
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

	/// Returns every parameter whose name starts with `prefix` and a `.`, and records them together as one bake input.
	///
	/// Use it for a nested object in `config.json` whose keys the handler doesn't know. When it does, read each one with
	/// [`Parameters::get_parameter`], so a change to the others leaves the resource current.
	pub fn parameters_under(&self, prefix: &str) -> impl Iterator<Item = &'a Parameter> {
		let parameters = &self.asset_manager.parameters;
		upsert_input(
			&mut self.asset_storage_backend.inputs.lock(),
			BakeInput::ParameterScope {
				prefix: prefix.to_string(),
				fingerprint: parameters_fingerprint(parameters_under(parameters, prefix)),
			},
		);
		parameters_under(parameters, prefix)
	}

	/// Schedules `id` in the background and returns a [`Link`] immediately without waiting or recording a dependency (use [`Self::bake_dependency`] to read contents).
	pub fn link<M>(&self, id: &str) -> Link<M> {
		if !self.stores(id) {
			self.workers.link(id.to_owned(), self.requested.as_ref());
		}
		Link::new(id)
	}

	/// True if `id` is owned by this bake (requesting it from workers would deadlock).
	fn stores(&self, id: &str) -> bool {
		id == self.requested.as_ref() || self.outputs.lock().binary_search_by(|output| output.as_str().cmp(id)).is_ok()
	}

	/// Bakes a dependency on asset workers if needed and returns its stored model.
	pub async fn bake_dependency<M: Model>(&self, id: &str) -> Result<Link<M>, LoadErrors> {
		Ok(self.bake_dependencies(&[id.to_owned()], 1).await?.remove(0))
	}

	/// Concurrently bakes `ids` (preserving order) and records each fingerprint (or missing on failure) as a bake input.
	pub async fn bake_dependencies<M: Model>(
		&self,
		ids: &[String],
		max_concurrency: usize,
	) -> Result<Vec<Link<M>>, LoadErrors> {
		use utils::r#async::StreamExt as _;

		let mode = if self.forced {
			crate::asset::manager::BakeMode::Forced
		} else {
			crate::asset::manager::BakeMode::IfStale
		};

		let requests = ids.iter().map(|id| async move {
			// A resource this bake stored itself is read as stored.
			if !self.stores(id) && let Err(error) = self.workers.bake(id, mode, self.dependency_origin()).await {
				self.error(format_args!(
					"Dependency '{id}' of '{}' failed to bake ({error:?}). The most likely cause is a broken source asset or shader error in '{id}'. Fix the errors reported for '{id}' and bake again.",
					self.requested.as_ref()
				));
				self.record_dependency(id, MISSING_RESOURCE);
				return Err(dependency_load_error(error));
			}

			let Some(resource) = self
				.asset_manager
				.resource_storage_backend
				.read_metadata(ResourceId::new(id))
				.await
			else {
				self.error(format_args!(
					"Dependency '{id}' of '{}' is missing from the resource store after baking. The most likely cause is that its handler did not store a resource under '{id}'. Check the handler for '{id}' and bake again.",
					self.requested.as_ref()
				));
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

	/// Builds a [`BakeOrigin::Dependency`](crate::asset::manager::BakeOrigin::Dependency) sharing this bake's memory lease and ancestors.
	fn dependency_origin(&self) -> crate::asset::manager::BakeOrigin<'a> {
		crate::asset::manager::BakeOrigin::Dependency {
			memory: self.allocator.shared_lease(),
			ancestors: self.ancestors.to_vec(),
		}
	}

	/// Solves a baked dependency into its runtime resource, recording all transitively read resources as bake inputs.
	pub async fn solve<M: StoredModel>(&self, dependency: Link<M>) -> Result<Reference<M::Resource>, LoadErrors> {
		let storage = self.recording_storage();
		let storage: &dyn resource::ReadStorageBackend = &storage;
		let (stored, reader) = storage.read(dependency.id()).await.ok_or(LoadErrors::FailedToProcess)?;
		if stored.class() != M::get_class() {
			return Err(LoadErrors::FailedToProcess);
		}
		M::solve_stored(stored, reader, storage)
			.await
			.map_err(|_| LoadErrors::FailedToProcess)
	}

	/// Reads the stored model a dependency names and records it as an input of this bake, for a bake that needs more of
	/// the dependency than its ID. Only that record becomes an input: read what it links in turn to depend on that too.
	pub async fn model<M>(&self, dependency: &Link<M>) -> Result<M, LoadErrors>
	where
		M: Model,
		M::Archived: for<'b> rkyv::bytecheck::CheckBytes<crate::ResourceHighValidator<'b>>
			+ rkyv::Deserialize<M, crate::ResourceHighDeserializer>,
	{
		let id = dependency.id();
		let Some(stored) = self.asset_manager.resource_storage_backend.read_metadata(id).await else {
			self.record_dependency(id.as_str(), MISSING_RESOURCE);
			return Err(LoadErrors::FailedToProcess);
		};
		self.record_dependency(id.as_str(), resource_fingerprint(&stored));
		if stored.class() != M::get_class() {
			return Err(LoadErrors::FailedToProcess);
		}
		crate::from_slice(stored.resource()).map_err(|_| LoadErrors::FailedToProcess)
	}

	/// Returns the stored class name of `id` (bake via [`Self::bake_dependency`] first; this only reads storage).
	pub async fn stored_class(&self, id: &str) -> Option<String> {
		let resource = self
			.asset_manager
			.resource_storage_backend
			.read_metadata(ResourceId::new(id))
			.await?;
		Some(resource.class().to_string())
	}

	/// Reads and solves already-baked `id` as the runtime would, recording all transitively read resources as bake inputs.
	pub async fn request<T: crate::Resource>(&self, id: &str) -> Result<Reference<T>, LoadErrors>
	where
		T::Model: StoredModel<Resource = T>,
	{
		let storage = self.recording_storage();
		let storage: &dyn resource::ReadStorageBackend = &storage;
		let (stored, reader) = storage.read(ResourceId::new(id)).await.ok_or(LoadErrors::FailedToProcess)?;
		T::Model::solve_stored(stored, reader, storage)
			.await
			.map_err(|_| LoadErrors::FailedToProcess)
	}

	/// Runs blocking `work` on a dedicated thread with a read-only [`crate::ResourceManager`] that records every resource read as a bake input (bake deps first).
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

	/// Returns sorted source IDs matching [`Glob`](utils::Glob) `pattern` and records the listing as a bake input.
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

	/// Reuses an existing resource (recording it as an output) unless a forced rebuild hasn't produced it yet.
	///
	/// Use it for content-addressed IDs, or for a resource a dependency of this bake stores, once
	/// [`Self::bake_dependency`] made that one current.
	pub(crate) async fn reusable_resource(&self, id: ResourceId<'_>) -> Option<SerializableResource> {
		if self.forced && !self.asset_manager.stored_in_process(id.as_ref()) {
			return None;
		}
		let resource = self.asset_manager.resource_storage_backend.read_metadata(id).await?;
		self.record_output(resource.id());
		if resource.id() != self.requested.as_ref() {
			self.asset_manager.add_reused_output(self.requested.as_ref(), resource.id());
		}

		Some(resource)
	}

	/// Reserves uncompressed incremental storage for `size` bytes; write via [`resource::ResourceTransaction::write_all`] then [`Self::commit`] (prefer [`Self::store`] for complete payloads).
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

	/// Post-processes, validates, and commits an incremental resource transaction (dropping it on failure discards the payload).
	pub async fn commit(
		&self,
		transaction: resource::ResourceTransaction<'_>,
		mut resource: ProcessedAsset,
	) -> Result<SerializableResource, LoadErrors> {
		// Incremental transactions are uncompressed, so reserved size equals decoded size; dropping discards on error.
		self.prepare(&mut resource, transaction.expected_size()).await?;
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

	/// Post-processes, validates, and stores a resource produced by this bake, returning its stored metadata.
	pub async fn store(&self, mut resource: ProcessedAsset, data: &[u8]) -> Result<SerializableResource, LoadErrors> {
		self.prepare(&mut resource, data.len()).await?;

		let stored = self
			.asset_manager
			.resource_storage_backend
			.store_in(resource, data, self.allocator)
			.await
			.map_err(|_| LoadErrors::FailedToStore)?;

		Ok(self.record_stored(stored))
	}

	/// Stores an owned `Vec<u8>` payload, letting backends with native GPU payload compression encode straight from
	/// memory without an intermediate copy or uncompressed staging file.
	pub async fn store_owned_vec(
		&self,
		mut resource: ProcessedAsset,
		data: Vec<u8>,
	) -> Result<SerializableResource, LoadErrors> {
		self.prepare(&mut resource, data.len()).await?;

		let stored = self
			.asset_manager
			.resource_storage_backend
			.store_owned_vec_in(resource, data, self.allocator)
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
		self.prepare(&mut resource, data.buf_len()).await?;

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
		// Each payload waits on the disk, so several are written at once. Each is closed as soon as it's written: bakes
		// run many groups at once, and a group that kept its payloads open would use up the process's file handles.
		// They're published together afterwards.
		let writes = resources.into_iter().map(|(mut resource, data)| async move {
			self.prepare(&mut resource, data.buf_len()).await?;
			let transaction = resource::storage_backend::write_complete_owned_resource(
				data,
				resource.streams.as_deref(),
				storage.cpu_compression_policy(&resource),
				|size| storage.begin_resource(ResourceId::new(resource.id()), size),
			)
			.await
			.map_err(|_| LoadErrors::FailedToStore)?;
			transaction.finish(resource).await.map_err(|_| LoadErrors::FailedToStore)
		});
		let written: Vec<Result<_, LoadErrors>> = utils::r#async::stream::iter(writes)
			.buffered(PAYLOAD_WRITES_AT_ONCE)
			.collect()
			.await;
		let written = written.into_iter().collect::<Result<Vec<_>, _>>()?;

		let stored =
			resource::ResourceTransaction::commit_all(written, self.allocator).map_err(|_| LoadErrors::FailedToStore)?;
		for stored in stored {
			self.record_stored(stored);
		}
		Ok(())
	}

	/// Stores several resources whose payloads were already CPU-compressed on worker threads with one write of the
	/// store's index.
	pub(crate) async fn store_group_prepared(
		&self,
		resources: Vec<(ProcessedAsset, resource::storage_backend::PreparedOwnedPayload)>,
	) -> Result<(), LoadErrors> {
		use utils::r#async::StreamExt as _;

		let storage = self.asset_manager.resource_storage_backend.as_ref();
		let writes = resources.into_iter().map(|(mut resource, payload)| async move {
			self.prepare(&mut resource, payload.decoded_size()).await?;
			let transaction = resource::storage_backend::write_prepared_owned_resource(payload, |size| {
				storage.begin_resource(ResourceId::new(resource.id()), size)
			})
			.await
			.map_err(|_| LoadErrors::FailedToStore)?;
			transaction.finish(resource).await.map_err(|_| LoadErrors::FailedToStore)
		});
		let written: Vec<Result<_, LoadErrors>> = utils::r#async::stream::iter(writes)
			.buffered(PAYLOAD_WRITES_AT_ONCE)
			.collect()
			.await;
		let written = written.into_iter().collect::<Result<Vec<_>, _>>()?;

		let stored =
			resource::ResourceTransaction::commit_all(written, self.allocator).map_err(|_| LoadErrors::FailedToStore)?;
		for stored in stored {
			self.record_stored(stored);
		}
		Ok(())
	}

	/// Returns how many worker threads the owning [`AssetManager`] is configured to use.
	pub(crate) fn worker_count(&self) -> usize {
		self.asset_manager.worker_count.get()
	}

	/// Post-processes, tags secondary outputs with this bake's producer ID, and runs project validators before storing.
	async fn prepare(&self, resource: &mut ProcessedAsset, payload_size: usize) -> Result<(), LoadErrors> {
		// Post-processes change the resource first, so validators judge what is stored.
		self.post_process(resource).await?;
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

	/// Runs class post-processes in order (via `prepare` so no store path skips them) and records the class setting even when empty.
	async fn post_process(&self, resource: &mut ProcessedAsset) -> Result<(), LoadErrors> {
		self.setting(&post_process_setting(resource.class()));
		for post_process in &self.asset_manager.post_processes {
			if post_process.class() == resource.class() {
				post_process.process(self, resource).await?;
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

	/// Records `id` in sorted outputs so the manager can verify the requested ID was stored.
	fn record_output(&self, id: &str) {
		insert_sorted(&mut self.outputs.lock(), id);
	}

	pub(crate) fn asset_storage_backend(&self) -> &'a dyn asset::StorageBackend {
		self.asset_storage_backend
	}

	/// Returns the shared [`ImageProcessor`] so all formats get consistent mips, compression, and packing via [`ImageProcessor::process_in`].
	pub fn image_processor(&self) -> &'a ImageProcessor {
		&self.asset_manager.image_processor
	}

	/// Returns the allocator shared by source resolution, processing, and resource storage for this bake.
	pub fn allocator(&self) -> &'a dyn Allocator {
		self.allocator
	}

	/// Returns the [`ProgramGenerator`] for `domain` (recording its setting), or logs an error and fails if unconfigured.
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

	/// Returns `(domain, generator)` sorted by domain for every generator whose [`ProgramGenerator::assembles`] claims `id`, or fails if none.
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

	/// Returns the standalone BESL `program` adapted by the renderer's
	/// [`ProgramTransform`](crate::shader::program::ProgramTransform), or as it is when the manager has none.
	pub fn transform_program<'p>(&self, program: besl::parser::Node<'p>) -> besl::parser::Node<'p> {
		// Recorded even without a transform, so installing one later makes the shader stale.
		self.setting(PROGRAM_TRANSFORM_SETTING);
		match &self.asset_manager.program_transform {
			Some(transform) => transform.transform(program, &mut self.parameter_recorder()),
			None => program,
		}
	}

	/// Returns the `read` function a [`ProgramGenerator`] or a
	/// [`ProgramTransform`](crate::shader::program::ProgramTransform) reports its parameters to, which records each one
	/// as an input of this bake.
	pub fn parameter_recorder(&self) -> impl FnMut(&str) + '_ {
		|name| {
			self.get_parameter(name);
		}
	}

	/// Returns the baker that draws impostors, or `None` when the manager has none.
	pub fn impostor_baker(&self) -> Option<&'a dyn crate::asset::impostor::ImpostorBaker> {
		// Recorded even without a baker, so installing one later makes models with impostors stale.
		self.setting(crate::asset::impostor::IMPOSTOR_BAKER_SETTING);
		self.asset_manager.impostor_baker.as_deref()
	}

	/// Returns the baker that draws the textures of cell proxies, or `None` when the manager has none.
	pub fn proxy_surface_baker(&self) -> Option<&'a dyn crate::asset::proxy::ProxySurfaceBaker> {
		// Recorded even without a baker, so installing one later makes proxies with baked surfaces stale.
		self.setting(crate::asset::proxy::PROXY_SURFACE_BAKER_SETTING);
		self.asset_manager.proxy_surface_baker.as_deref()
	}

	/// Lazily emits an intermediate product (`<resource_id>.<ext>`) to the [`BakeInterceptor`](crate::asset::intercept::BakeInterceptor) only if wanted.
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

	/// Links and lowers `program` without compiling (for content-addressed shader IDs), retaining BESL source only when intercepted.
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

	/// Returns the shader compiler toolchain identity hashed into [`PreparedBeslShader::cache_key`].
	pub(crate) async fn shader_compiler_identity(&self) -> Result<String, String> {
		self.asset_manager.shader_compiler.identity().await
	}

	/// Compiles `shader` for `id`, recording the compiler fingerprint and emitting `<id>.besl`, platform source, and binary to any interceptor.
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

/// A bake reads the application's parameters through its context, so each one it reads becomes an input.
///
/// Hand a part of the bake its own subtree with [`Parameters::scope`]. A name that isn't set is recorded too, so setting
/// it later makes the resource stale. For an object whose keys aren't known, use [`BakeContext::parameters_under`].
impl Parameters for BakeContext<'_> {
	fn get_parameter(&self, name: &str) -> Option<&Parameter> {
		let parameter = self.asset_manager.parameters[..].get_parameter(name);
		upsert_input(
			&mut self.asset_storage_backend.inputs.lock(),
			BakeInput::Parameter {
				name: name.to_string(),
				fingerprint: parameter_fingerprint(parameter),
			},
		);
		parameter
	}
}

/// Read-only storage wrapper that records transitive resource reads (e.g., mesh materials/images) as bake inputs.
struct RecordingStorage<'a> {
	inner: &'a dyn resource::StorageBackend,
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
	fn list(&self) -> BoxedFuture<'_, Result<Vec<SerializableResource>, String>> {
		self.inner.list()
	}

	fn read<'a>(
		&'a self,
		id: ResourceId<'a>,
	) -> BoxedFuture<'a, Option<(SerializableResource, resource::resource_handler::MultiResourceReader)>> {
		Box::pin(async move {
			let read = self.inner.read(id).await?;
			self.record(&read.0);
			Some(read)
		})
	}

	fn read_metadata<'a>(&'a self, id: ResourceId<'a>) -> BoxedFuture<'a, Option<SerializableResource>> {
		Box::pin(async move {
			let stored = self.inner.read_metadata(id).await?;
			self.record(&stored);
			Some(stored)
		})
	}

	fn query(
		&self,
		query: resource::storage_backend::Query,
	) -> BoxedFuture<
		'_,
		Result<
			resource::storage_backend::QueryPage<(SerializableResource, resource::resource_handler::MultiResourceReader)>,
			resource::storage_backend::QueryError,
		>,
	> {
		Box::pin(async move {
			let page = self.inner.query(query).await?;
			for (stored, _) in &page.items {
				self.record(stored);
			}
			Ok(page)
		})
	}

	fn query_metadata(
		&self,
		query: resource::storage_backend::Query,
	) -> BoxedFuture<
		'_,
		Result<resource::storage_backend::QueryPage<SerializableResource>, resource::storage_backend::QueryError>,
	> {
		Box::pin(async move {
			let page = self.inner.query_metadata(query).await?;
			for stored in &page.items {
				self.record(stored);
			}
			Ok(page)
		})
	}

	fn read_provenance(&self, id: ResourceId<'_>) -> Result<Option<crate::asset::Provenance>, String> {
		self.inner.read_provenance(id)
	}
}

impl resource::WriteStorageBackend for RecordingStorage<'_> {
	fn clear(&self) -> BoxedFuture<'_, Result<(), String>> {
		Box::pin(async { Err(READ_ONLY_DURING_BAKE.to_string()) })
	}

	fn delete<'a>(
		&'a self,
		_: ResourceId<'a>,
		_: &'a mut dyn FnMut(&mut crate::asset::Provenance) -> bool,
	) -> BoxedFuture<'a, Result<bool, String>> {
		Box::pin(async { Err(READ_ONLY_DURING_BAKE.to_string()) })
	}

	fn begin_resource<'a>(
		&'a self,
		_: ResourceId<'_>,
		_: usize,
	) -> BoxedFuture<'a, Result<resource::ResourceTransaction<'a>, ()>> {
		// Storing goes through the bake context, which records what the bake stored.
		Box::pin(async { Err(()) })
	}

	fn update_provenance(
		&self,
		_: ResourceId<'_>,
		_: &mut dyn FnMut(&mut crate::asset::Provenance) -> bool,
	) -> Result<(), String> {
		Err(READ_ONLY_DURING_BAKE.to_string())
	}
}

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
	provenance::{
		BakeInput, MISSING_RESOURCE, insert_sorted, parameter_fingerprint, parameters_fingerprint, recorded_source,
		resource_fingerprint, upsert_input,
	},
	storage_backend::AssetVersion,
};
use crate::{
	Link, Model, ProcessedAsset, Reference, SerializableResource, StoredModel,
	asset::{self, import::Outline},
	processing::processors::{Preview, preview_rgba8},
	r#async::BoxedFuture,
	parameters::{Parameter, Parameters, parameters_under},
	processing::processors::image::ImageProcessor,
	resource,
	resources::shading::material::Shader,
	shader::{
		besl::backends::platform::PlatformShaderLanguage,
		generator::ShaderGenerationSettings,
		program::{PreparedBeslShader, ProgramGenerator, prepare_besl_shader},
	},
};
