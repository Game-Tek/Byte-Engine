/// The `AssetSource` struct identifies one enumerable source asset and whether its BEAD sidecar exists.
#[derive(Debug, Eq, PartialEq)]
pub struct AssetSource {
	id: String,
	has_sidecar: bool,
}

impl AssetSource {
	/// Creates an enumerable source description for an asset storage backend.
	pub fn new(id: String, has_sidecar: bool) -> Self {
		Self { id, has_sidecar }
	}

	/// Returns the source resource ID.
	pub fn id(&self) -> &str {
		&self.id
	}

	/// Returns whether the source has a BEAD sidecar.
	pub fn has_sidecar(&self) -> bool {
		self.has_sidecar
	}

	/// Returns the owned source resource ID.
	pub fn into_id(self) -> String {
		self.id
	}
}

/// The `SourceError` enum tells a bake why a source asset couldn't be read, so its error names a cause the developer
/// can act on instead of a generic read failure.
///
/// [`StorageBackend`] reads return it. Turn it into a bake's [`LoadErrors`](crate::asset::handler::LoadErrors) with
/// `From`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceError {
	/// No file holds the asset under its exact ID.
	Missing,
	/// The process had no free file handle to open the asset with.
	OutOfFileHandles,
	/// The asset exists but couldn't be read, or what it holds isn't valid for what read it.
	Unreadable,
}

impl From<std::io::Error> for SourceError {
	/// Classifies the I/O error a source read failed with.
	fn from(error: std::io::Error) -> Self {
		if error.kind() == std::io::ErrorKind::NotFound {
			Self::Missing
		} else if crate::file_handles::exhausted(&error) {
			Self::OutOfFileHandles
		} else {
			Self::Unreadable
		}
	}
}

impl SourceError {
	/// Returns the error a tool reports for source `id`: `otherwise` for a missing or unreadable source, or the cause
	/// and fix of running out of file handles, which no message about the source itself would name.
	pub fn describe(self, id: &str, otherwise: impl FnOnce() -> String) -> String {
		match self {
			Self::OutOfFileHandles => format!(
				"Source asset '{id}' could not be opened, because the process ran out of file handles. {}",
				crate::file_handles::CAUSE_AND_FIX
			),
			Self::Missing | Self::Unreadable => otherwise(),
		}
	}
}

/// The `StorageBackend` trait provides source resolution and cheap version checks for asset baking.
pub trait StorageBackend: Send + Sync {
	/// Enumerates source assets when the backend exposes a discoverable asset namespace.
	///
	/// Pass the result to [`crate::asset::manager::AssetManager::should_discover`] so registered handlers select bakeable
	/// sources.
	fn discover(&self) -> BoxedFuture<'_, Result<Vec<AssetSource>, String>> {
		Box::pin(async {
			Err(
				"Asset discovery is unavailable. The most likely cause is that the storage backend does not expose an enumerable source namespace."
					.to_string(),
			)
		})
	}

	/// Returns the local directories to watch for development asset changes: with everything below them when
	/// `recursive` is set, otherwise only for their own files.
	///
	/// A watcher doesn't follow links, so a backend whose sources reach through directory links lists each link's
	/// target as well when `recursive` is set. A backend without local directories keeps the default and is never
	/// watched.
	#[cfg(debug_assertions)]
	fn watch_paths(&self, _recursive: bool) -> Vec<WatchPath> {
		Vec::new()
	}

	/// Reports whether a source directory exists and can be read when the backend exposes paths.
	fn directory_accessible(&self, _path: &Path) -> Option<bool> {
		None
	}

	/// Returns the backend as the test store, for a test that edits the sources of a manager that owns them.
	#[cfg(test)]
	fn as_test(&self) -> Option<&tests::TestStorageBackend> {
		None
	}

	/// Loads only the requested source, allocating its bytes with `allocator` unless the backend can lend them without
	/// copying. Call [`Self::load_sidecar`] explicitly for BEAD settings.
	fn resolve<'a>(&'a self, url: ResourceId<'a>, allocator: &'a dyn Allocator) -> BoxedFuture<'a, ResolveResult<'a>>;

	/// Loads the source's BEAD settings: every `.bead` directory default from the asset root down, then the source's
	/// own sidecar, each merged over the ones before it.
	///
	/// During baking, use [`crate::asset::handler::BakeContext::load_sidecar`] to record every file it consults,
	/// including absent ones. Read the source separately with [`Self::resolve`].
	fn load_sidecar<'a>(&'a self, url: ResourceId<'a>) -> BoxedFuture<'a, Result<Option<BEADType>, SourceError>> {
		Box::pin(async move {
			let Some(base) = url.try_get_base() else {
				return Ok(None);
			};
			let defaults = self.load_directory_settings(url).await?;
			let sidecar = self.load_bead(ResourceId::new(&format!("{}.bead", base.as_ref()))).await?;
			Ok(match (defaults, sidecar) {
				(Some(defaults), Some(sidecar)) => Some(merge_bead(defaults, sidecar)),
				(defaults, sidecar) => sidecar.or(defaults),
			})
		})
	}

	/// Loads the settings the source inherits: every `.bead` directory default from the asset root down to its own
	/// directory, each merged over the ones before it.
	fn load_directory_settings<'a>(&'a self, url: ResourceId<'a>) -> BoxedFuture<'a, Result<Option<BEADType>, SourceError>> {
		Box::pin(async move {
			let Some(base) = url.try_get_base() else {
				return Ok(None);
			};
			let mut settings = None;
			for path in directory_default_paths(base.as_ref()) {
				if let Some(layer) = self.load_bead(ResourceId::new(&path)).await? {
					settings = Some(match settings {
						Some(base) => merge_bead(base, layer),
						None => layer,
					});
				}
			}
			Ok(settings)
		})
	}

	/// Loads the JSON5 file at exactly `id`, or `None` when it does not exist.
	fn load_bead<'a>(&'a self, id: ResourceId<'a>) -> BoxedFuture<'a, Result<Option<BEADType>, SourceError>> {
		Box::pin(async move {
			if self.version(id).await?.source.is_none() {
				return Ok(None);
			}
			let bytes = self.resolve(id, &Global).await?;
			let text = std::str::from_utf8(&bytes).map_err(|_| SourceError::Unreadable)?;
			parse_json(text).map(Some).map_err(|_| SourceError::Unreadable)
		})
	}

	/// Returns the exact file's version, including an absent file, without reading adjacent files.
	///
	/// Return [`AssetVersion::missing`] only for missing files; propagate other access errors.
	fn version<'a>(&'a self, url: ResourceId<'a>) -> BoxedFuture<'a, Result<AssetVersion, SourceError>>;

	/// Returns the exact file's version within a bake `epoch`, allowing local backends to reuse directory scans made
	/// during the same epoch while keeping direct [`Self::version`] calls uncached.
	fn version_in_epoch<'a>(&'a self, url: ResourceId<'a>, _epoch: u64) -> BoxedFuture<'a, Result<AssetVersion, SourceError>> {
		self.version(url)
	}

	/// Returns the hash of the exact file's content, which decides whether a file whose modification time changed
	/// really changed.
	///
	/// The asset manager calls it only when a file's metadata differs from what a bake recorded.
	fn content_hash<'a>(&'a self, url: ResourceId<'a>) -> BoxedFuture<'a, Result<u64, SourceError>> {
		Box::pin(async move {
			let bytes = self.resolve(url, &Global).await?;
			Ok(content_fingerprint(&bytes))
		})
	}

	/// Replaces the source asset `id` with `contents`, creating it and its directories when missing.
	///
	/// Development tools that edit sources, such as an editor's material graphs, write through it; the asset manager's
	/// watcher then bakes again what read the file. A backend without writable sources keeps the default, which fails.
	fn write<'a>(&'a self, id: &'a str, _contents: &'a [u8]) -> BoxedFuture<'a, Result<(), String>> {
		Box::pin(async move {
			Err(format!(
				"Source asset '{id}' could not be written. The most likely cause is that the storage backend has no writable sources. Write sources through a local asset directory."
			))
		})
	}

	/// Deletes the source asset `id` for good. A missing one counts as deleted.
	///
	/// Development tools undo a file they created through it. A backend without writable sources keeps the default,
	/// which fails.
	fn remove<'a>(&'a self, id: &'a str) -> BoxedFuture<'a, Result<(), String>> {
		Box::pin(async move {
			Err(format!(
				"Source asset '{id}' could not be deleted. The most likely cause is that the storage backend has no writable sources. Delete sources through a local asset directory."
			))
		})
	}

	/// Moves the source asset `from` to `to`, in the same mount, replacing nothing else.
	///
	/// Check that `to` is free first, as [`AssetManager::rename_source`](crate::asset::manager::AssetManager::rename_source)
	/// does. A backend without writable sources keeps the default, which fails.
	fn rename<'a>(&'a self, from: &'a str, _to: &'a str) -> BoxedFuture<'a, Result<(), String>> {
		Box::pin(async move {
			Err(format!(
				"Source asset '{from}' could not be renamed. The most likely cause is that the storage backend has no writable sources. Rename sources through a local asset directory."
			))
		})
	}
}

/// Returns the directory defaults that configure the source at `base`, least specific first: the `.bead` file of the
/// asset root and of each directory down to the source's own.
///
/// The asset root is the top of the source's mount, and every path keeps the mount name, so a source in the `app`
/// mount is configured by `app:.bead`, not by the asset directory's `.bead`.
pub(super) fn directory_default_paths(base: &str) -> impl Iterator<Item = String> + '_ {
	let mount = crate::resource_id::split_mount(base).1;
	// Everything before the path below the mount: the mount name and its colon, or nothing.
	let prefix = &base[..base.len() - mount.len()];
	let directories = mount.match_indices('/').map(|(end, _)| &mount[..=end]);
	std::iter::once("")
		.chain(directories)
		.map(move |directory| format!("{prefix}{directory}.bead"))
}

/// The `WatchPath` struct names one local directory a development watcher observes for source changes.
///
/// [`StorageBackend::watch_paths`] returns them, and [`AssetManager::watch`](crate::asset::manager::AssetManager::watch)
/// watches each.
#[cfg(debug_assertions)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WatchPath {
	/// The directory to watch.
	pub path: PathBuf,
	/// Whether changes below the directory's subdirectories count, or only changes to the directory's own files.
	pub recursive: bool,
}

/// Merges `layer` over `base`. Objects merge key by key, recursively, and any other value replaces the one before it.
pub(crate) fn merge_bead(base: BEADType, layer: BEADType) -> BEADType {
	match (base, layer) {
		(BEADType::Object(mut base), BEADType::Object(layer)) => {
			for (key, value) in layer {
				let merged = match base.remove(&key) {
					Some(existing) => merge_bead(existing, value),
					None => value,
				};
				base.insert(key, merged);
			}
			BEADType::Object(base)
		}
		(_, layer) => layer,
	}
}

/// The metadata implementation used to version local source files.
pub type AssetMetadata = compio::fs::Metadata;

/// The `AssetStorageBytes` enum owns asset source storage while exposing it as a borrowed byte slice.
#[derive(Debug)]
pub enum AssetStorageBytes<'a> {
	Owned(Box<[u8]>),
	Allocated(Box<[u8], &'a dyn Allocator>),
	MappedFile(MappedFileBacking),
}

impl AssetStorageBytes<'_> {
	/// Returns the asset source bytes from the current backing storage.
	pub fn as_slice(&self) -> &[u8] {
		match self {
			AssetStorageBytes::Owned(bytes) => bytes,
			AssetStorageBytes::Allocated(bytes) => bytes,
			AssetStorageBytes::MappedFile(mapped_file) => mapped_file.as_slice(),
		}
	}
}

impl AsRef<[u8]> for AssetStorageBytes<'_> {
	fn as_ref(&self) -> &[u8] {
		self.as_slice()
	}
}

impl Deref for AssetStorageBytes<'_> {
	type Target = [u8];

	fn deref(&self) -> &Self::Target {
		self.as_slice()
	}
}

/// The `AssetFileVersion` struct captures the metadata or content identity used to compare one source file.
#[derive(
	Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub(crate) struct AssetFileVersion {
	size: u64,
	modified: Option<(u64, u32)>,
	content_hash: Option<u64>,
}

impl AssetFileVersion {
	/// Creates a version from `std::fs::Metadata` without reopening the file.
	fn from_std_metadata(metadata: &std::fs::Metadata) -> Self {
		let modified = metadata
			.modified()
			.ok()
			.and_then(|modified| modified.duration_since(UNIX_EPOCH).ok())
			.map(|modified| (modified.as_secs(), modified.subsec_nanos()));

		Self {
			size: metadata.len(),
			modified,
			content_hash: None,
		}
	}

	/// Creates a version from pre-queried size and modification timestamp (e.g., Windows `FindFirstFileExW`).
	#[cfg(target_os = "windows")]
	fn from_size_and_modified(size: u64, modified: Option<(u64, u32)>) -> Self {
		Self {
			size,
			modified,
			content_hash: None,
		}
	}

	/// Creates a version from file metadata for inexpensive debug freshness checks.
	fn from_metadata(metadata: &AssetMetadata) -> Self {
		let modified = metadata
			.modified()
			.ok()
			.and_then(|modified| modified.duration_since(UNIX_EPOCH).ok())
			.map(|modified| (modified.as_secs(), modified.subsec_nanos()));

		Self {
			size: metadata.len(),
			modified,
			content_hash: None,
		}
	}

	/// Creates a content-backed version for storage backends that do not expose file metadata.
	fn from_bytes(bytes: &[u8]) -> Self {
		Self {
			size: bytes.len() as u64,
			modified: None,
			content_hash: Some(content_fingerprint(bytes)),
		}
	}
}

/// Returns the fingerprint of source bytes, which a source's [`AssetVersion`] and its bake inputs keep beside the
/// file's size and modification time.
pub(crate) fn content_fingerprint(bytes: &[u8]) -> u64 {
	crate::resource::compression::payload_hash(bytes)
}

/// The `AssetVersion` struct preserves one requested file's identity for freshness checks.
///
/// Return this value from [`StorageBackend::version`], including when an optional file is missing.
#[derive(
	Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct AssetVersion {
	source: Option<AssetFileVersion>,
}

impl AssetVersion {
	/// Creates a version from local `std::fs::Metadata`.
	pub(crate) fn from_std_metadata(source: &std::fs::Metadata) -> Self {
		Self {
			source: Some(AssetFileVersion::from_std_metadata(source)),
		}
	}

	/// Creates a version from pre-queried size and modification timestamp.
	#[cfg(target_os = "windows")]
	pub(crate) fn from_size_and_modified(size: u64, modified: Option<(u64, u32)>) -> Self {
		Self {
			source: Some(AssetFileVersion::from_size_and_modified(size, modified)),
		}
	}

	/// Creates a version from local file metadata.
	pub fn from_metadata(source: &AssetMetadata) -> Self {
		Self {
			source: Some(AssetFileVersion::from_metadata(source)),
		}
	}

	/// Creates a version from the exact file's content.
	pub fn from_content(source: &[u8]) -> Self {
		Self {
			source: Some(AssetFileVersion::from_bytes(source)),
		}
	}

	/// Records absence so creating an explicitly requested optional file invalidates its dependents.
	pub fn missing() -> Self {
		Self { source: None }
	}

	/// Adds the hash of the file's content to a version read from metadata, so a later change of the modification
	/// time alone doesn't count as a change. A version that already carries a content hash keeps it.
	pub(crate) fn with_content(mut self, bytes: &[u8]) -> Self {
		if let Some(source) = &mut self.source
			&& source.content_hash.is_none()
		{
			source.content_hash = Some(content_fingerprint(bytes));
		}
		self
	}

	/// Returns whether this recorded version already holds the content hash of the file `current` describes: it
	/// has one, and the file's size and modification time didn't change since.
	pub(crate) fn holds_content_of(&self, current: &AssetVersion) -> bool {
		self.source.as_ref().is_some_and(|source| source.content_hash.is_some())
			&& self.compare(current) == VersionChange::Unchanged
	}

	/// Compares this recorded version with the file's `current` one, using only what both already hold.
	pub(crate) fn compare(&self, current: &AssetVersion) -> VersionChange {
		match (&self.source, &current.source) {
			(None, None) => VersionChange::Unchanged,
			(None, Some(_)) | (Some(_), None) => VersionChange::Changed,
			(Some(recorded), Some(current)) => {
				if recorded.size != current.size {
					return VersionChange::Changed;
				}
				// The same size and modification time is trusted without reading the file.
				if recorded.modified.is_some() && recorded.modified == current.modified {
					return VersionChange::Unchanged;
				}
				match (recorded.content_hash, current.content_hash) {
					(Some(recorded), Some(current)) if recorded == current => VersionChange::Unchanged,
					(Some(recorded), None) => VersionChange::ContentDecides(recorded),
					_ => VersionChange::Changed,
				}
			}
		}
	}
}

/// The `VersionChange` enum is the result of comparing a recorded source version with the current one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VersionChange {
	Unchanged,
	Changed,
	/// The metadata differs but the size doesn't, so the file is unchanged only if its content still hashes to this.
	ContentDecides(u64),
}

type ResolveResult<'a> = Result<AssetStorageBytes<'a>, SourceError>;

#[cfg(target_os = "windows")]
struct WindowsDirCache {
	epoch: Option<u64>,
	/// Cached directory listings keyed by `/`-joined relative directory path (`""` for `base_path`).
	/// `None` means the directory does not exist.
	dirs: utils::hash::HashMap<String, Option<utils::hash::HashMap<String, super::WindowsFileFindInfo>>>,
}

#[cfg(target_os = "windows")]
impl WindowsDirCache {
	fn new() -> Self {
		Self {
			epoch: None,
			dirs: utils::hash::HashMap::default(),
		}
	}
}

/// The `FileStorageBackend` struct resolves source assets relative to one local directory.
pub struct FileStorageBackend {
	base_path: PathBuf,
	/// Per-epoch Windows directory listing cache used by [`StorageBackend::version_in_epoch`] to avoid reopening parent
	/// directories on every exact-case / missing-sidecar probe.
	#[cfg(target_os = "windows")]
	dir_cache: std::sync::Mutex<WindowsDirCache>,
}

impl FileStorageBackend {
	/// Creates a local source backend rooted at `base_path`.
	pub fn new(base_path: PathBuf) -> Self {
		std::fs::create_dir_all(&base_path).expect("Failed to create base path");

		Self {
			base_path,
			#[cfg(target_os = "windows")]
			dir_cache: std::sync::Mutex::new(WindowsDirCache::new()),
		}
	}

	/// Creates a local source backend rooted at `base_path` without creating the directory, so a directory that
	/// doesn't exist reads as missing files.
	///
	/// [`super::Mounts`] reads mounts this way, so a mistyped mount path in `config.json` creates nothing.
	pub(crate) fn existing(base_path: PathBuf) -> Self {
		Self {
			base_path,
			#[cfg(target_os = "windows")]
			dir_cache: std::sync::Mutex::new(WindowsDirCache::new()),
		}
	}

	/// Creates the source directory asynchronously before returning its local backend.
	///
	/// Use [`StorageBackend::resolve`] next to read an asset relative to this directory.
	pub async fn open(base_path: PathBuf) -> std::io::Result<Self> {
		compio::fs::create_dir_all(&base_path).await?;

		Ok(Self {
			base_path,
			#[cfg(target_os = "windows")]
			dir_cache: std::sync::Mutex::new(WindowsDirCache::new()),
		})
	}

	#[cfg(target_os = "windows")]
	fn clear_dir_cache(&self) {
		let mut cache = self.dir_cache.lock().unwrap();
		cache.epoch = None;
		cache.dirs.clear();
	}

	/// Looks up one entry in `dir_path` (`dir_key` relative to `base_path`), scanning `dir_path` at most once per
	/// `epoch`.
	#[cfg(target_os = "windows")]
	fn lookup_dir_entry_cached(
		&self,
		epoch: u64,
		dir_key: &str,
		dir_path: &Path,
		name: &str,
	) -> Result<Option<super::WindowsFileFindInfo>, SourceError> {
		{
			let mut cache = self.dir_cache.lock().unwrap();
			if cache.epoch.is_none_or(|cached| cached < epoch) {
				cache.epoch = Some(epoch);
				cache.dirs.clear();
			}
			if cache.epoch == Some(epoch)
				&& let Some(listing) = cache.dirs.get(dir_key)
			{
				return Ok(listing.as_ref().and_then(|entries| entries.get(name).copied()));
			}
		}

		let listing = super::windows_read_dir_entries(dir_path).map_err(SourceError::from)?;
		let result = listing.as_ref().and_then(|entries| entries.get(name).copied());
		{
			let mut cache = self.dir_cache.lock().unwrap();
			if cache.epoch == Some(epoch) {
				cache.dirs.entry(dir_key.to_owned()).or_insert(listing);
			}
		}
		Ok(result)
	}

	/// Resolves exact-case component metadata for `relative` using the per-epoch Windows directory listing cache.
	#[cfg(target_os = "windows")]
	fn windows_find_exact_case_cached(
		&self,
		relative: &str,
		epoch: u64,
	) -> Result<Option<super::WindowsFileFindInfo>, SourceError> {
		use std::path::Component;

		let mut components = smallvec::SmallVec::<[&str; 8]>::new();
		for component in Path::new(relative).components() {
			match component {
				Component::Normal(name) => {
					let Some(name) = name.to_str() else {
						return Ok(None);
					};
					components.push(name);
				}
				Component::CurDir => {}
				_ => return Ok(None),
			}
		}
		if components.is_empty() {
			return Ok(None);
		}

		let mut dir_key = String::new();
		let mut current_dir = self.base_path.clone();
		for (index, &component) in components.iter().enumerate() {
			let Some(info) = self.lookup_dir_entry_cached(epoch, &dir_key, &current_dir, component)? else {
				return Ok(None);
			};
			if index + 1 == components.len() {
				return Ok(Some(info));
			}
			if !info.is_dir() {
				return Ok(None);
			}
			if !dir_key.is_empty() {
				dir_key.push('/');
			}
			dir_key.push_str(component);
			current_dir.push(component);
		}
		Ok(None)
	}

	#[cfg(target_os = "windows")]
	fn version_windows(&self, url: ResourceId<'_>, epoch: Option<u64>) -> Result<AssetVersion, SourceError> {
		let Some(base) = url.try_get_base() else {
			return Ok(AssetVersion::missing());
		};
		let Ok(path) = source_path(&self.base_path, base.as_ref()) else {
			return Err(SourceError::Unreadable);
		};
		let found = match epoch {
			Some(epoch) => self.windows_find_exact_case_cached(base.as_ref(), epoch)?,
			None => super::windows_find_exact_case(&self.base_path, base.as_ref())?,
		};
		let Some(info) = found else {
			return Ok(AssetVersion::missing());
		};
		if !info.is_reparse_point() {
			if info.is_dir() || info.is_device() {
				return Err(SourceError::Unreadable);
			}
			return Ok(AssetVersion::from_size_and_modified(info.size, info.modified));
		}
		// Reparse point (file symlink): verify target stays within root and stat the target.
		let metadata = match std::fs::metadata(&path) {
			Ok(metadata) => metadata,
			Err(error) => {
				return match SourceError::from(error) {
					SourceError::Missing => Ok(AssetVersion::missing()),
					error => Err(error),
				};
			}
		};
		if !metadata.is_file() {
			return Err(SourceError::Unreadable);
		}
		super::ensure_file_symlink_stays_in_root(&self.base_path, &path)?;
		Ok(AssetVersion::from_std_metadata(&metadata))
	}
}

impl StorageBackend for FileStorageBackend {
	fn discover(&self) -> BoxedFuture<'_, Result<Vec<AssetSource>, String>> {
		let root = self.base_path.clone();

		Box::pin(async move {
			// Compio does not provide directory iteration or canonicalization, so keep the complete blocking walk on one worker.
			match crate::r#async::offload(move || discover_file_sources(&root)).await {
				Ok(result) => result,
				Err(error) => {
					error.resume_unwind();
					Err("Asset discovery stopped. The most likely cause is that its blocking worker was cancelled.".to_string())
				}
			}
		})
	}

	#[cfg(debug_assertions)]
	fn watch_paths(&self, recursive: bool) -> Vec<WatchPath> {
		// The base directory, then the target of every directory link below it, such as the link to the engine's assets.
		let mut roots = vec![std::fs::canonicalize(&self.base_path).unwrap_or_else(|_| self.base_path.clone())];
		// Only the base directory's own files are watched, so the links below it don't matter and aren't walked.
		if recursive {
			let mut visited = std::collections::HashSet::from([roots[0].clone()]);
			linked_directories_in(&self.base_path, &mut visited, &mut roots);
		}
		roots.into_iter().map(|path| WatchPath { path, recursive }).collect()
	}

	fn directory_accessible(&self, path: &Path) -> Option<bool> {
		let Some(relative) = path.to_str() else {
			return Some(false);
		};
		let Ok(path) = source_path(&self.base_path, relative) else {
			return Some(false);
		};
		Some(path.is_dir() && std::fs::read_dir(path).is_ok())
	}

	fn resolve<'a>(&'a self, url: ResourceId<'a>, allocator: &'a dyn Allocator) -> BoxedFuture<'a, ResolveResult<'a>> {
		future(read_asset_from_source(url, Some(&self.base_path), allocator))
	}

	fn write<'a>(&'a self, id: &'a str, contents: &'a [u8]) -> BoxedFuture<'a, Result<(), String>> {
		let path = source_path(&self.base_path, id);
		let root = self.base_path.clone();
		let contents = contents.to_vec();
		Box::pin(async move {
			let path = path?;
			let written = path.clone();
			match crate::r#async::offload(move || {
				ensure_write_stays_within_root(&root, &written)?;
				// The asset watcher's bake may read the source at any time, so it must never see part of one.
				utils::file::write_atomically(&written, &contents)
			})
			.await
			{
				Ok(result) => {
					#[cfg(target_os = "windows")]
					self.clear_dir_cache();
					result.map_err(|error| {
						format!(
							"Source asset '{id}' could not be written to '{}'. The most likely cause is that the asset directory is read-only, the path escapes through a symlink, or the disk is full: {error}. Check the directory's permissions and free space.",
							path.display()
						)
					})
				}
				Err(error) => {
					error.resume_unwind();
					Err("Source asset write stopped. The most likely cause is that its blocking worker was cancelled.".to_string())
				}
			}
		})
	}

	fn remove<'a>(&'a self, id: &'a str) -> BoxedFuture<'a, Result<(), String>> {
		let path = source_path(&self.base_path, id);
		Box::pin(async move {
			let path = path?;
			let removed = ensure_write_stays_within_root(&self.base_path, &path).and_then(|()| std::fs::remove_file(&path));
			#[cfg(target_os = "windows")]
			self.clear_dir_cache();
			match removed {
				Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(format!(
					"Source asset '{id}' could not be deleted from '{}'. The most likely cause is that the file is read-only or open in another program: {error}. Close it there, then try again.",
					path.display()
				)),
				_ => Ok(()),
			}
		})
	}

	fn rename<'a>(&'a self, from: &'a str, to: &'a str) -> BoxedFuture<'a, Result<(), String>> {
		Box::pin(async move {
			let (source, target) = (source_path(&self.base_path, from)?, source_path(&self.base_path, to)?);
			let renamed = ensure_write_stays_within_root(&self.base_path, &source)
				.and_then(|()| ensure_write_stays_within_root(&self.base_path, &target))
				.and_then(|()| std::fs::rename(&source, &target));
			#[cfg(target_os = "windows")]
			self.clear_dir_cache();
			renamed.map_err(|error| {
				format!(
					"Source asset '{from}' could not be renamed to '{to}': {error}. The most likely cause is that the file is read-only, open in another program, or outside the asset directory through a link. Close it there, then try again."
				)
			})
		})
	}

	fn version<'a>(&'a self, url: ResourceId<'a>) -> BoxedFuture<'a, Result<AssetVersion, SourceError>> {
		#[cfg(target_os = "windows")]
		{
			future(async move { self.version_windows(url, None) })
		}

		#[cfg(not(target_os = "windows"))]
		future(async move {
			let Some(base) = url.try_get_base() else {
				return Ok(AssetVersion::missing());
			};
			let Ok(path) = source_path(&self.base_path, base.as_ref()) else {
				return Err(SourceError::Unreadable);
			};
			// Inspect metadata with `stat` before opening so FIFOs and special files never block or escape.
			let metadata = match std::fs::metadata(&path) {
				Ok(metadata) => metadata,
				Err(error) => {
					return match SourceError::from(error) {
						SourceError::Missing => Ok(AssetVersion::missing()),
						error => Err(error),
					};
				}
			};
			if !metadata.is_file() {
				return Err(SourceError::Unreadable);
			}
			super::ensure_file_symlink_stays_in_root(&self.base_path, &path)?;
			if !super::path_has_exact_case(&self.base_path, base.as_ref())? {
				return Ok(AssetVersion::missing());
			}
			Ok(AssetVersion::from_std_metadata(&metadata))
		})
	}

	#[cfg(target_os = "windows")]
	fn version_in_epoch<'a>(&'a self, url: ResourceId<'a>, epoch: u64) -> BoxedFuture<'a, Result<AssetVersion, SourceError>> {
		future(async move { self.version_windows(url, Some(epoch)) })
	}
}

/// Returns the path of the source asset `id` under `root`, or an error when the ID is empty or leaves `root`, such as
/// one with a `..` part or an absolute one.
pub(crate) fn source_path(root: &Path, id: &str) -> Result<PathBuf, String> {
	use std::path::Component;

	let relative = Path::new(id);
	if id.is_empty()
		|| id.contains('\0')
		|| !relative
			.components()
			.all(|component| matches!(component, Component::Normal(_)))
	{
		return Err(format!(
			"Source asset ID '{id}' is invalid. The most likely cause is an empty ID, an absolute path, or a `..` part that leaves the asset directory. Pass a path under the asset directory, such as `materials/floor.bemx`."
		));
	}
	Ok(root.join(relative))
}

/// Rejects writes whose target or deepest existing ancestor resolves through a symlink outside `root`.
fn ensure_write_stays_within_root(root: &Path, target: &Path) -> std::io::Result<()> {
	let canonical_root = std::fs::canonicalize(root)?;
	// Walk upward until an existing path is found so symlinked ancestors and targets are checked before creation.
	let mut existing = target;
	while !existing.exists() {
		let Some(parent) = existing.parent() else {
			break;
		};
		existing = parent;
	}
	let canonical_existing = std::fs::canonicalize(existing)?;
	if !canonical_existing.starts_with(&canonical_root) {
		return Err(std::io::Error::new(
			std::io::ErrorKind::PermissionDenied,
			"target resolves outside the asset root",
		));
	}
	if let Ok(meta) = std::fs::symlink_metadata(target)
		&& meta.file_type().is_symlink()
	{
		return Err(std::io::Error::new(
			std::io::ErrorKind::PermissionDenied,
			"refusing to write through a symbolic link",
		));
	}
	Ok(())
}

/// Adds to `roots` the target of every directory link at or below `directory`, and of the links below those targets.
///
/// `visited` holds the resolved directories walked so far, so a link cycle ends. A directory that can't be read is
/// skipped: discovery reports it, and the watcher covers what is left.
#[cfg(debug_assertions)]
fn linked_directories_in(directory: &Path, visited: &mut std::collections::HashSet<PathBuf>, roots: &mut Vec<PathBuf>) {
	let Ok(entries) = std::fs::read_dir(directory) else {
		return;
	};

	for entry in entries.flatten() {
		let path = directory.join(entry.file_name());
		let Ok(file_type) = entry.file_type() else {
			continue;
		};
		let linked = file_type.is_symlink();
		if !(file_type.is_dir() || (linked && path.is_dir())) {
			continue;
		}
		let Ok(resolved) = std::fs::canonicalize(&path) else {
			continue;
		};
		if !visited.insert(resolved.clone()) {
			continue;
		}
		if linked {
			roots.push(resolved.clone());
		}
		linked_directories_in(&resolved, visited, roots);
	}
}

/// Finds local source files without revisiting an active symlink ancestor.
fn discover_file_sources(root: &Path) -> Result<Vec<AssetSource>, String> {
	let canonical_root = std::fs::canonicalize(root).map_err(|error| {
		format!(
			"Failed to resolve assets directory '{}'. The most likely cause is that the directory does not exist or cannot be accessed. Error: {error}",
			root.display()
		)
	})?;
	let mut active_directories = std::collections::HashSet::from([canonical_root.clone()]);
	let mut sources = Vec::new();

	discover_file_sources_in(root, root, &canonical_root, &mut active_directories, &mut sources)?;

	Ok(sources)
}

/// Returns whether `file_type` is a symbolic link or Windows directory junction/reparse point.
fn is_link_entry(file_type: std::fs::FileType) -> bool {
	if file_type.is_symlink() {
		return true;
	}
	#[cfg(target_os = "windows")]
	{
		use std::os::windows::fs::FileTypeExt as _;
		if file_type.is_symlink_dir() || file_type.is_symlink_file() {
			return true;
		}
	}
	false
}

/// Adds files from one directory while preserving the logical path used to enter symlinked directories.
fn discover_file_sources_in(
	root: &Path,
	directory: &Path,
	canonical_directory: &Path,
	active_directories: &mut std::collections::HashSet<PathBuf>,
	sources: &mut Vec<AssetSource>,
) -> Result<(), String> {
	let entries = std::fs::read_dir(directory).map_err(|error| {
		format!(
			"Failed to scan assets directory '{}'. The most likely cause is that the directory cannot be read. Error: {error}",
			directory.display()
		)
	})?;

	let mut files: Vec<(std::ffi::OsString, PathBuf)> = Vec::new();
	let mut directories: Vec<(std::ffi::OsString, PathBuf, bool)> = Vec::new();
	let mut bead_files: utils::hash::HashSet<std::ffi::OsString> = utils::hash::HashSet::default();

	for entry in entries {
		let entry = entry.map_err(|error| {
			format!(
				"Failed to read an entry in assets directory '{}'. The most likely cause is that the directory changed during discovery. Error: {error}",
				directory.display()
			)
		})?;
		let file_name = entry.file_name();
		let path = directory.join(&file_name);
		let file_type = entry.file_type().map_err(|error| {
			format!(
				"Failed to inspect asset path '{}'. The most likely cause is that the path changed during discovery. Error: {error}",
				path.display()
			)
		})?;
		let is_link = is_link_entry(file_type);
		let (is_directory, is_file) = if is_link {
			let metadata = std::fs::metadata(&path).map_err(|error| {
				format!(
					"Failed to follow asset symlink '{}'. The most likely cause is a broken link or inaccessible target. Error: {error}",
					path.display()
				)
			})?;

			(metadata.is_dir(), metadata.is_file())
		} else {
			(file_type.is_dir(), file_type.is_file())
		};

		if is_directory {
			directories.push((file_name, path, is_link));
		} else if is_file {
			// Track `.bead` files in this directory so sidecar checks avoid a per-file `stat` syscall.
			if Path::new(&file_name)
				.extension()
				.is_some_and(|extension| extension.eq_ignore_ascii_case("bead"))
			{
				bead_files.insert(file_name.clone());
			}
			files.push((file_name, path));
		}
	}

	let mut sidecar_name = std::ffi::OsString::new();
	for (file_name, path) in files {
		let Some(relative_path) = path.strip_prefix(root).ok() else {
			continue;
		};
		let Some(id) = resource_id_path(relative_path) else {
			log::warn!(
				"Skipping asset path '{}'. The most likely cause is a non-UTF-8 path that cannot be represented as a resource ID.",
				path.display()
			);
			continue;
		};
		let resource_id = ResourceId::new(&id);

		if resource_id.get_extension().eq_ignore_ascii_case("bead") && resource_id.get_asset_type().eq_ignore_ascii_case("bead")
		{
			continue;
		}

		let has_sidecar = if !bead_files.is_empty() && !resource_id.get_extension().eq_ignore_ascii_case("bead") {
			sidecar_name.clear();
			sidecar_name.push(&file_name);
			sidecar_name.push(".bead");
			bead_files.contains(&sidecar_name)
		} else {
			false
		};

		sources.push(AssetSource::new(id, has_sidecar));
	}

	for (file_name, path, is_link) in directories {
		// Only symlinked directories can redirect to an ancestor; normal subdirectories keep `canonical_directory/name`.
		let child_canonical = if is_link {
			std::fs::canonicalize(&path).map_err(|error| {
				format!(
					"Failed to resolve asset directory '{}'. The most likely cause is a broken symlink or inaccessible directory. Error: {error}",
					path.display()
				)
			})?
		} else {
			canonical_directory.join(&file_name)
		};

		if !active_directories.insert(child_canonical.clone()) {
			log::warn!("Skipping cyclic asset directory link '{}'.", path.display());
			continue;
		}

		let result = discover_file_sources_in(root, &path, &child_canonical, active_directories, sources);
		active_directories.remove(&child_canonical);
		result?;
	}

	Ok(())
}

/// Converts a relative local path to a resource ID that uses `/` separators.
fn resource_id_path(path: &Path) -> Option<String> {
	let mut id = String::new();

	for component in path.components() {
		let component = component.as_os_str().to_str()?;

		if !id.is_empty() {
			id.push('/');
		}

		id.push_str(component);
	}

	Some(id)
}

#[cfg(test)]
pub mod tests {
	use std::{
		alloc::Global,
		collections::HashMap,
		fs::{self, FileTimes, OpenOptions},
		io::Write,
		sync::Mutex,
		time::{Duration, SystemTime, UNIX_EPOCH},
	};

	use super::{AssetSource, AssetStorageBytes, AssetVersion, FileStorageBackend, ResolveResult, StorageBackend};
	use crate::{ResourceId, tests::ASSETS_PATH};

	/// The `TestStorageBackend` struct provides in-memory source files with an asset-directory fallback for tests.
	///
	/// A test edits the sources of a manager that owns it through
	/// [`AssetManager::test_sources`](crate::asset::manager::AssetManager::test_sources).
	pub struct TestStorageBackend(Mutex<HashMap<String, Box<[u8]>>>);

	impl TestStorageBackend {
		pub fn new() -> Self {
			Self(Mutex::new(HashMap::default()))
		}

		pub fn add_file(&self, name: &'static str, data: &[u8]) {
			self.0.lock().unwrap().insert(name.to_string(), data.into());
		}

		pub fn remove_file(&self, name: &str) {
			self.0.lock().unwrap().remove(name);
		}
	}

	impl StorageBackend for TestStorageBackend {
		fn as_test(&self) -> Option<&TestStorageBackend> {
			Some(self)
		}

		fn discover(&self) -> super::BoxedFuture<'_, Result<Vec<super::AssetSource>, String>> {
			let files = self.0.lock().unwrap();
			let sources = files
				.keys()
				.filter_map(|id| {
					let resource_id = ResourceId::new(id);

					if resource_id.get_extension().eq_ignore_ascii_case("bead")
						&& resource_id.get_asset_type().eq_ignore_ascii_case("bead")
					{
						return None;
					}

					let sidecar = std::path::Path::new(id).with_added_extension("bead");
					let has_sidecar = !resource_id.get_extension().eq_ignore_ascii_case("bead")
						&& files.contains_key(sidecar.to_str().unwrap());
					Some(super::AssetSource::new(id.clone(), has_sidecar))
				})
				.collect();

			Box::pin(async move { Ok(sources) })
		}

		fn resolve<'a>(
			&'a self,
			url: ResourceId<'a>,
			allocator: &'a dyn std::alloc::Allocator,
		) -> super::BoxedFuture<'a, ResolveResult<'a>> {
			Box::pin(async move {
				let Some(base) = url.try_get_base() else {
					return Err(super::SourceError::Missing);
				};
				let mocked = self.0.lock().unwrap().get(base.as_ref()).cloned();
				if let Some(bytes) = mocked {
					return Ok(AssetStorageBytes::Owned(bytes));
				}
				super::read_asset_from_source(url, Some(std::path::Path::new(ASSETS_PATH)), allocator).await
			})
		}

		fn write<'a>(&'a self, id: &'a str, contents: &'a [u8]) -> super::BoxedFuture<'a, Result<(), String>> {
			self.0.lock().unwrap().insert(id.to_string(), contents.into());
			Box::pin(async { Ok(()) })
		}

		fn version<'a>(&'a self, url: ResourceId<'a>) -> super::BoxedFuture<'a, Result<super::AssetVersion, super::SourceError>> {
			Box::pin(async move {
				let Some(base) = url.try_get_base() else {
					return Ok(super::AssetVersion::missing());
				};
				if let Some(bytes) = self.0.lock().unwrap().get(base.as_ref()) {
					return Ok(super::AssetVersion::from_content(bytes));
				}
				FileStorageBackend::existing(ASSETS_PATH.into()).version(url).await
			})
		}
	}

	fn temporary_asset_directory() -> std::path::PathBuf {
		std::env::temp_dir().join(format!(
			"byte-engine-asset-storage-{}-{}",
			std::process::id(),
			SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
		))
	}

	#[crate::r#async::test]
	async fn file_storage_backend_discovers_nested_sources_and_sidecar_presence() {
		let directory = temporary_asset_directory();
		fs::create_dir_all(directory.join("nested")).unwrap();
		fs::create_dir_all(directory.join("lighting")).unwrap();
		fs::write(directory.join("root.test"), []).unwrap();
		fs::write(directory.join("nested/source.bin"), []).unwrap();
		fs::write(directory.join("nested/source.bin.bead"), b"{}").unwrap();
		fs::write(directory.join("lighting/studio.environment.bead"), b"{}").unwrap();

		let storage_backend = FileStorageBackend::new(directory.clone());
		let mut sources = storage_backend.discover().await.unwrap();
		sources.sort_by(|left, right| left.id().cmp(right.id()));

		assert_eq!(
			sources,
			[
				AssetSource::new("lighting/studio.environment.bead".to_string(), false),
				AssetSource::new("nested/source.bin".to_string(), true),
				AssetSource::new("root.test".to_string(), false),
			]
		);

		fs::remove_dir_all(directory).unwrap();
	}

	/// Asset IDs are case-sensitive on every platform: an ID whose case differs from the file's, in its name or in a
	/// directory, is missing, even where the file system would open it.
	#[crate::r#async::test]
	async fn a_written_source_reads_back_and_ids_cannot_leave_the_directory() {
		let directory = temporary_asset_directory();
		let storage_backend = FileStorageBackend::new(directory.clone());

		storage_backend.write("materials/floor.bemx", b"{ nodes: [] }").await.unwrap();
		let bytes = storage_backend
			.resolve(ResourceId::new("materials/floor.bemx"), &Global)
			.await
			.unwrap();
		assert_eq!(&*bytes, b"{ nodes: [] }");
		// Writing again replaces the file, without leaving its staging file behind.
		storage_backend.write("materials/floor.bemx", b"{}").await.unwrap();
		assert_eq!(fs::read(directory.join("materials/floor.bemx")).unwrap(), b"{}");
		assert_eq!(fs::read_dir(directory.join("materials")).unwrap().count(), 1);

		for id in ["", "../outside.bemx", "materials/../../outside.bemx", "/tmp/outside.bemx"] {
			assert!(storage_backend.write(id, b"{}").await.is_err(), "{id:?}");
		}
		assert!(!directory.parent().unwrap().join("outside.bemx").exists());

		// Deleting follows the same rules, and a file that is already gone counts as deleted.
		storage_backend.remove("materials/floor.bemx").await.unwrap();
		assert!(!directory.join("materials/floor.bemx").exists());
		storage_backend.remove("materials/floor.bemx").await.unwrap();
		assert!(storage_backend.remove("../outside.bemx").await.is_err());

		fs::remove_dir_all(directory).unwrap();
	}

	#[crate::r#async::test]
	async fn file_storage_backend_ids_are_case_sensitive_and_may_lack_an_extension() {
		let directory = temporary_asset_directory();
		fs::create_dir_all(directory.join("Rocks")).unwrap();
		fs::write(directory.join("Rocks/rock_Basecolor.jpg"), b"pixels").unwrap();
		fs::write(directory.join("skeleton"), b"buffer-bytes").unwrap();

		let storage_backend = FileStorageBackend::new(directory.clone());
		let bytes = storage_backend.resolve(ResourceId::new("skeleton"), &Global).await.unwrap();
		assert_eq!(bytes.as_slice(), b"buffer-bytes");
		let exact = ResourceId::new("Rocks/rock_Basecolor.jpg");
		assert_ne!(storage_backend.version(exact).await, Ok(AssetVersion::missing()));
		assert!(storage_backend.resolve(exact, &Global).await.is_ok());

		for id in ["Rocks/rock_BaseColor.jpg", "rocks/rock_Basecolor.jpg"] {
			let id = ResourceId::new(id);
			assert_eq!(storage_backend.version(id).await, Ok(AssetVersion::missing()), "{id:?}");
			assert!(storage_backend.resolve(id, &Global).await.is_err(), "{id:?}");
		}

		fs::remove_dir_all(directory).unwrap();
	}

	/// A directory that's a symbolic link, as an application's `byte_engine` often is, holds its files under the link's
	/// own name, whatever the directory it leads to is called.
	#[cfg(unix)]
	#[crate::r#async::test]
	async fn ids_through_a_linked_directory_are_case_sensitive() {
		let directory = temporary_asset_directory();
		fs::create_dir_all(directory.join("Elsewhere/Rocks")).unwrap();
		fs::write(directory.join("Elsewhere/Rocks/rock.jpg"), b"pixels").unwrap();
		let assets = directory.join("assets");
		fs::create_dir_all(&assets).unwrap();
		std::os::unix::fs::symlink(directory.join("Elsewhere"), assets.join("engine")).unwrap();

		let storage_backend = FileStorageBackend::new(assets);
		let exact = ResourceId::new("engine/Rocks/rock.jpg");
		assert_ne!(storage_backend.version(exact).await, Ok(AssetVersion::missing()));
		for id in [
			"Engine/Rocks/rock.jpg",
			"engine/rocks/rock.jpg",
			"engine/Rocks/Rock.jpg",
			"Elsewhere/Rocks/rock.jpg",
			"engine/Rocks/moss.jpg",
		] {
			let id = ResourceId::new(id);
			assert_eq!(storage_backend.version(id).await, Ok(AssetVersion::missing()), "{id:?}");
		}

		fs::remove_dir_all(directory).unwrap();
	}

	#[crate::r#async::test]
	async fn file_storage_backend_resolves_compound_bead_types_without_a_second_sidecar() {
		let directory = temporary_asset_directory();
		fs::create_dir_all(&directory).unwrap();
		fs::write(directory.join("studio.environment.bead"), b"environment").unwrap();
		fs::write(directory.join("studio.environment.bead.bead"), b"{ ignored: true }").unwrap();

		let storage_backend = FileStorageBackend::new(directory.clone());
		let bytes = storage_backend
			.resolve(ResourceId::new("studio.environment.bead"), &Global)
			.await
			.expect("the compound BEAD declaration should resolve");

		assert_eq!(bytes.as_slice(), b"environment");

		let version = storage_backend
			.version(ResourceId::new("studio.environment.bead"))
			.await
			.expect("the compound BEAD declaration should have source metadata");

		assert!(version.source.is_some());

		fs::remove_dir_all(directory).unwrap();
	}

	#[crate::r#async::test]
	async fn file_asset_versions_cover_size_modification_time_and_sidecar_presence() {
		let directory = temporary_asset_directory();
		fs::create_dir_all(&directory).unwrap();
		let source_path = directory.join("shader.bin");
		fs::write(&source_path, b"same").unwrap();
		let storage_backend = FileStorageBackend::new(directory.clone());

		let first = storage_backend
			.version(ResourceId::new("shader.bin"))
			.await
			.expect("source metadata should be available");

		assert_eq!(first.source.as_ref().unwrap().size, 4);

		let mut source = OpenOptions::new().write(true).truncate(true).open(&source_path).unwrap();
		source.write_all(b"size").unwrap();
		source
			.set_times(FileTimes::new().set_modified(SystemTime::now() + Duration::from_secs(2)))
			.unwrap();
		let modified = storage_backend
			.version(ResourceId::new("shader.bin"))
			.await
			.expect("modified source metadata should be available");

		assert_ne!(first, modified);

		fs::write(directory.join("shader.bin.bead"), b"{}").unwrap();
		let with_sidecar = storage_backend
			.version(ResourceId::new("shader.bin"))
			.await
			.expect("sidecar metadata should be available");

		assert_eq!(modified, with_sidecar);

		fs::remove_dir_all(directory).unwrap();
	}

	#[crate::r#async::test]
	async fn version_in_epoch_matches_live_metadata_and_refreshes_on_epoch_change() {
		let directory = temporary_asset_directory();
		fs::create_dir_all(directory.join("Nested/Sub")).unwrap();
		let file_path = directory.join("Nested/Sub/Tex.png");
		fs::write(&file_path, b"pixels-1").unwrap();

		let backend = FileStorageBackend::new(directory.clone());
		let exact = ResourceId::new("Nested/Sub/Tex.png");

		let live = backend.version(exact).await.expect("live version should succeed");
		let cached = backend
			.version_in_epoch(exact, 1)
			.await
			.expect("cached version should succeed");
		let std_meta = fs::metadata(&file_path).unwrap();
		assert_eq!(live, AssetVersion::from_std_metadata(&std_meta));
		assert_eq!(cached, live);

		// Wrong case, missing files, and wildcards report missing; directories report unreadable.
		for missing in [
			"nested/Sub/Tex.png",
			"Nested/sub/Tex.png",
			"Nested/Sub/tex.png",
			"Nested/Sub/Tex.png.bead",
			"Nested/Sub/*.png",
			"MissingDir/Tex.png",
		] {
			assert_eq!(
				backend.version_in_epoch(ResourceId::new(missing), 1).await,
				Ok(AssetVersion::missing()),
				"{missing}"
			);
		}
		assert_eq!(
			backend.version_in_epoch(ResourceId::new("Nested/Sub"), 1).await,
			Err(super::SourceError::Unreadable)
		);

		// Updating the file and advancing the epoch surfaces the new size and timestamp.
		fs::write(&file_path, b"updated-pixels-1234").unwrap();
		let refreshed = backend
			.version_in_epoch(exact, 2)
			.await
			.expect("new epoch should refresh version");
		assert_eq!(refreshed.source.as_ref().unwrap().size, 19);
		assert_ne!(refreshed, cached);

		// Writing through the backend refreshes even within the same epoch.
		backend.write("Nested/Sub/Tex.png", b"via-write").await.unwrap();
		let after_write = backend
			.version_in_epoch(exact, 2)
			.await
			.expect("write should invalidate epoch cache");
		assert_eq!(after_write.source.as_ref().unwrap().size, 9);

		fs::remove_dir_all(directory).unwrap();
	}

	#[crate::r#async::test]
	async fn sidecars_are_explicit_optional_json5_reads() {
		let backend = TestStorageBackend::new();
		let id = ResourceId::new("explicit.test#fragment");
		backend.add_file("explicit.test", b"source");
		assert!(backend.load_sidecar(id).await.unwrap().is_none());
		backend.add_file("explicit.test.bead", b"{ value: 3, }");
		assert_eq!(backend.load_sidecar(id).await.unwrap().unwrap()["value"], 3);
		backend.add_file("explicit.test.bead", b"invalid json5");
		assert_eq!(backend.resolve(id, &Global).await.unwrap().as_slice(), b"source");
		assert!(backend.load_sidecar(id).await.is_err());
		backend.remove_file("explicit.test.bead");
		assert!(backend.load_sidecar(id).await.unwrap().is_none());
	}

	#[crate::r#async::test]
	async fn directory_defaults_merge_under_the_sidecar_from_the_root_down() {
		let backend = TestStorageBackend::new();
		let id = ResourceId::new("anims/run/clip.fbx#animation");
		backend.add_file("anims/run/clip.fbx", b"source");
		backend.add_file(".bead", b"{ root: true, images: { mips: false } }");
		backend.add_file(
			"anims/.bead",
			b"{ skeleton: 'rig.fbx#skeleton', images: { compression: false } }",
		);
		backend.add_file("anims/run/.bead", b"{ skeleton: 'runner.fbx#skeleton' }");
		backend.add_file("anims/run/clip.fbx.bead", b"{ images: { mips: true } }");
		backend.add_file("other/.bead", b"{ unrelated: true }");

		let settings = backend.load_sidecar(id).await.unwrap().unwrap();
		assert_eq!(
			settings,
			super::parse_json("{ root: true, skeleton: 'runner.fbx#skeleton', images: { mips: true, compression: false } }")
				.unwrap()
		);

		backend.remove_file("anims/run/clip.fbx.bead");
		backend.remove_file("anims/run/.bead");
		assert_eq!(
			backend.load_sidecar(id).await.unwrap().unwrap()["skeleton"],
			"rig.fbx#skeleton"
		);
		assert_eq!(
			backend.load_sidecar(ResourceId::new("loose.fbx")).await.unwrap().unwrap()["root"],
			true
		);
		backend.add_file("anims/.bead", b"invalid json5");
		assert!(backend.load_sidecar(id).await.is_err());
	}
	/// A watcher doesn't follow links, so the engine's assets, which a project links, need a root of their own.
	#[cfg(all(unix, debug_assertions))]
	#[test]
	fn the_targets_of_directory_links_are_watched_too() {
		let nonce = format!(
			"{}-{}",
			std::process::id(),
			SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
		);
		let root = std::env::temp_dir().join(format!("watch-roots-test-{nonce}"));
		let engine = std::env::temp_dir().join(format!("watch-roots-engine-test-{nonce}"));
		fs::create_dir_all(root.join("materials")).unwrap();
		fs::create_dir_all(engine.join("rendering")).unwrap();
		std::os::unix::fs::symlink(&engine, root.join("byte_engine")).unwrap();
		// A link back into the project must not be walked forever.
		std::os::unix::fs::symlink(&root, engine.join("project")).unwrap();

		let roots = FileStorageBackend::new(root.clone())
			.watch_paths(true)
			.into_iter()
			.map(|watched| {
				assert!(watched.recursive);
				watched.path
			})
			.collect::<Vec<_>>();

		assert_eq!(roots, [fs::canonicalize(&root).unwrap(), fs::canonicalize(&engine).unwrap()]);

		fs::remove_dir_all(root).unwrap();
		fs::remove_dir_all(engine).unwrap();
	}

	#[crate::r#async::test]
	async fn traversal_empty_mount_and_special_files_are_rejected_without_hanging() {
		let directory = temporary_asset_directory();
		let assets = directory.join("assets");
		fs::create_dir_all(&assets).unwrap();
		fs::write(directory.join("secret.txt"), b"outside-secret").unwrap();

		let backend = FileStorageBackend::new(assets.clone());

		for bad in ["", "#", "#frag", "app:", "../secret.txt", "nested/../../secret.txt", "/etc/passwd"] {
			let id = ResourceId::new(bad);
			assert!(backend.resolve(id, &Global).await.is_err(), "resolve({bad:?}) must fail");
		}
		for traversal in ["../secret.txt", "nested/../../secret.txt", "/etc/passwd"] {
			assert_eq!(
				backend.version(ResourceId::new(traversal)).await,
				Err(super::SourceError::Unreadable),
				"version({traversal:?}) must reject traversal"
			);
			assert_eq!(backend.directory_accessible(std::path::Path::new(traversal)), Some(false));
		}
		for empty in ["", "#", "app:"] {
			assert_eq!(
				backend.version(ResourceId::new(empty)).await,
				Ok(AssetVersion::missing()),
				"version({empty:?}) must not panic"
			);
		}

		#[cfg(unix)]
		{
			// File symlink pointing outside `base_path` must be rejected for read, version, and write.
			std::os::unix::fs::symlink(directory.join("secret.txt"), assets.join("escaped.txt")).unwrap();
			assert_eq!(
				backend.resolve(ResourceId::new("escaped.txt"), &Global).await.err(),
				Some(super::SourceError::Unreadable)
			);
			assert_eq!(
				backend.version(ResourceId::new("escaped.txt")).await,
				Err(super::SourceError::Unreadable)
			);
			assert!(backend.write("escaped.txt", b"overwrite").await.is_err());
			assert_eq!(fs::read(directory.join("secret.txt")).unwrap(), b"outside-secret");

			// A named pipe (FIFO) must be rejected immediately via stat without blocking on open.
			let fifo = assets.join("hang.fifo");
			if std::process::Command::new("mkfifo")
				.arg(&fifo)
				.status()
				.is_ok_and(|status| status.success())
			{
				assert_eq!(
					backend.resolve(ResourceId::new("hang.fifo"), &Global).await.err(),
					Some(super::SourceError::Unreadable)
				);
				assert_eq!(
					backend.version(ResourceId::new("hang.fifo")).await,
					Err(super::SourceError::Unreadable)
				);
			}
		}

		fs::remove_dir_all(directory).unwrap();
	}
}

use std::{
	alloc::{Allocator, Global},
	hash::Hasher,
	ops::Deref,
	path::{Path, PathBuf},
	time::UNIX_EPOCH,
};

use utils::hash::FxHasher;

use super::{BEADType, ResourceId, parse_json, read_asset_from_source};
use crate::{
	r#async::{BoxedFuture, File as AsyncFile, future},
	resource::reader::MappedFileBacking,
};
