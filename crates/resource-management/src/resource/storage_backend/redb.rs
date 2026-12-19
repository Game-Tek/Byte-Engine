//! Store resource metadata in Redb and binary payloads in companion files.
//!
//! The backend hashes resource URLs into [`ResourceId`](crate::ResourceId)
//! database keys and archives [`SerializableResource`]
//! metadata with rkyv.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

mod packed_allocator;

pub use packed_allocator::PackedFragmentation;

/// The `ReDBStorageBackend` struct provides persistent storage for baked resource metadata and payloads.
///
/// Use one backend instance for a directory while it can be updated. Drop any
/// read-only backend and its returned mapped backings before opening that
/// directory for writing.
pub struct ReDBStorageBackend {
	db: RedbDatabase,
	base_path: std::path::PathBuf,
	storage_mode: ResourceStorageMode,
	image_compression: ResourceGpuCompressionPolicy,
	packed_allocator: Option<PackedResourceAllocator>,
	/// Whether the resources table was empty when this backend opened the store.
	opened_empty: bool,
	/// Suffix for the next staging file name. Name clashes with other processes or
	/// backends sharing the directory are resolved by retrying with the next value.
	next_staging_file: AtomicU64,
	/// Payload files published since the last durable commit. [`Self::sync_payloads`] writes them to the disk right
	/// before that commit, so a bake syncs its payloads once per flush instead of once per resource.
	unsynced_payloads: Mutex<Vec<std::path::PathBuf>>,
}

/// The `RedbDatabase` enum lets applications read compatible stores without writes while tools and cache recovery can update them.
enum RedbDatabase {
	Writable(redb::Database),
	ReadOnly(redb::ReadOnlyDatabase),
}

/// The `ResourceStoreOpenError` enum tells a caller why a resources directory did not open, so a tool or application
/// can report a locked, damaged, or incompatible store instead of baking into or reading from nothing.
///
/// Every variant names the resources directory. No open repairs or deletes a store it rejects; the one exception is
/// the debug-build reset of a store whose resource-management signature is missing or changed, which release builds
/// report as [`Self::Incompatible`]. Its [`Display`](std::fmt::Display) output is the complete message to show the user.
#[derive(Debug)]
pub enum ResourceStoreOpenError {
	/// Another backend, in this process or another one, holds the store's database lock.
	InUse { path: std::path::PathBuf },
	/// `resources.db` or `resources.pack` holds data that is not a valid resource store. `detail` describes the
	/// damage.
	Corrupt { path: std::path::PathBuf, detail: String },
	/// The file system refused an operation the open needs. `action` completes "could not ...".
	Io {
		path: std::path::PathBuf,
		action: &'static str,
		source: std::io::Error,
	},
	/// The store, or the requested settings, cannot be used by this engine build. `reason` is a complete message
	/// with the cause and the fix, such as a payload storage mode that differs from the store's.
	Incompatible { path: std::path::PathBuf, reason: String },
}

impl std::fmt::Display for ResourceStoreOpenError {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::InUse { path } => write!(
				f,
				"Resource store '{}' is already open. The most likely cause is that a running application, another BELD command, or another backend in this process holds its database. Close the other program or drop the other backend, then open the store again. See {}.",
				path.display(),
				crate::online_docs_url(RESOURCE_STORE_RECOVERY_DOCS_PATH)
			),
			Self::Corrupt { path, detail } => write!(
				f,
				"Resource store '{}' is corrupt or unreadable, and was left unchanged. The most likely cause is that a crash, an interrupted bake, a disk error, or another program damaged its files. Delete '{}' and bake again. See {}. Error: {detail}",
				path.display(),
				path.display(),
				crate::online_docs_url(RESOURCE_STORE_RECOVERY_DOCS_PATH)
			),
			Self::Io { path, action, source } if crate::file_handles::exhausted(source) => write!(
				f,
				"Resource store '{}' did not open because the engine could not {action}: the process ran out of file handles. {} Error: {source}",
				path.display(),
				crate::file_handles::CAUSE_AND_FIX
			),
			Self::Io { path, action, source } => write!(
				f,
				"Resource store '{}' did not open because the engine could not {action}. The most likely cause is that this process cannot access the directory or its files, or the disk is full. Check the permissions and free space of '{}', then open the store again. Error: {source}",
				path.display(),
				path.display()
			),
			Self::Incompatible { path, reason } => write!(f, "Resource store '{}' cannot be opened. {reason}", path.display()),
		}
	}
}

impl std::error::Error for ResourceStoreOpenError {
	fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
		match self {
			Self::Io { source, .. } => Some(source),
			Self::InUse { .. } | Self::Corrupt { .. } | Self::Incompatible { .. } => None,
		}
	}
}

impl ReDBStorageBackend {
	/// Opens an application resource store and synchronizes its resource-management signature.
	///
	/// Debug applications can update their resource cache and reset a store with a mismatched signature. Release
	/// applications keep a compatible store read-only and leave a mismatched one unchanged. Use
	/// [`Self::open_read_only`] when a tool must inspect a store without changing it. Use
	/// [`Self::new_writable`] when a producer must select a payload storage mode.
	///
	/// # Errors
	///
	/// Returns a [`ResourceStoreOpenError`] when the store is in use, corrupt, inaccessible, or incompatible. The
	/// backend never substitutes a temporary store; use [`MemoryStorageBackend`](super::MemoryStorageBackend) when
	/// resources must not persist.
	pub fn new(base_path: std::path::PathBuf) -> Result<Self, ResourceStoreOpenError> {
		if cfg!(debug_assertions) || validate_resource_management_signature(&base_path).is_err() {
			Self::new_writable(base_path, None, None)
		} else {
			Self::open_read_only(base_path)
		}
	}

	/// Opens a compatible resource database without modifying its directory.
	///
	/// Read-only tools use this constructor so a signature mismatch remains available for the user to inspect or replace.
	/// After handling an incompatibility, use [`Self::new_writable`] only when the user has requested a resource update.
	///
	/// # Errors
	///
	/// Returns [`ResourceStoreOpenError::Incompatible`] when another engine revision baked the store, and the other
	/// [`ResourceStoreOpenError`] variants when the store is in use, corrupt, or inaccessible.
	pub fn open_read_only(base_path: std::path::PathBuf) -> Result<Self, ResourceStoreOpenError> {
		validate_resource_management_signature(&base_path).map_err(|reason| ResourceStoreOpenError::Incompatible {
			path: base_path.clone(),
			reason,
		})?;
		let db = redb::ReadOnlyDatabase::open(base_path.join(RESOURCES_DATABASE_FILE))
			.map(RedbDatabase::ReadOnly)
			.map_err(|error| store_open_error(&base_path, "open 'resources.db'", error))?;
		let mut backend = Self {
			db,
			base_path,
			storage_mode: ResourceStorageMode::Files,
			image_compression: ResourceGpuCompressionPolicy::Disabled,
			packed_allocator: None,
			opened_empty: false,
			next_staging_file: AtomicU64::new(0),
			unsynced_payloads: Mutex::new(Vec::new()),
		};
		let settings = backend.persisted_settings()?;
		backend.storage_mode = settings.storage_mode;
		backend.image_compression = settings.image_compression;
		Ok(backend)
	}

	/// Opens a writable resource store.
	///
	/// `storage_mode` selects the payload layout: a new store uses it, or [`ResourceStorageMode::Files`] when it is
	/// `None`, and an existing store must already use it, so a bake never mixes payload layouts. `image_compression`
	/// replaces the store's native texture compression when set and keeps the persisted one when `None`.
	///
	/// Every failure is returned. Substituting a temporary database would let a bake report success and lose its output.
	///
	/// # Errors
	///
	/// Returns a [`ResourceStoreOpenError`] when the store is in use, corrupt, or inaccessible, and
	/// [`ResourceStoreOpenError::Incompatible`] when an existing store uses another payload mode or this build cannot
	/// store the requested settings. Every error leaves `resources.db` as it was.
	///
	/// A store whose resource-management signature is missing or changed is deleted and recreated in debug builds.
	/// Release builds return [`ResourceStoreOpenError::Incompatible`] for it and leave it unchanged.
	pub fn new_writable(
		base_path: std::path::PathBuf,
		requested_mode: Option<ResourceStorageMode>,
		requested_compression: Option<ResourceGpuCompressionPolicy>,
	) -> Result<Self, ResourceStoreOpenError> {
		// Reject settings this build can't store before the signature sync may reset the store.
		ResourceStorageSettings {
			storage_mode: requested_mode.unwrap_or_default(),
			image_compression: requested_compression.unwrap_or_default(),
		}
		.validate()
		.map_err(|reason| ResourceStoreOpenError::Incompatible {
			path: base_path.clone(),
			reason,
		})?;
		sync_resource_management_signature(&base_path)?;
		let writable_db = redb::Database::create(base_path.join(RESOURCES_DATABASE_FILE))
			.map_err(|error| store_open_error(&base_path, "open 'resources.db'", error))?;

		let write = begin_durable_write(&writable_db)
			.map_err(|error| store_open_error(&base_path, "start a write to 'resources.db'", error))?;
		let opened_empty = write
			.open_table(RESOURCES_TABLE)
			.is_ok_and(|resources| resources.is_empty().unwrap_or(false));
		let _ = write.open_table(RESOURCE_CLASS_INDEX_TABLE);
		let _ = write.open_table(RESOURCE_PROPERTY_INDEX_TABLE);
		let _ = write.open_table(PACKED_RESOURCE_OFFSETS_TABLE);
		let _ = write.open_table(RESOURCE_OUTPUTS_TABLE);
		for table in RECORD_TABLES {
			let _ = write.open_table(table);
		}
		let settings = {
			let mut configuration = write
				.open_table(STORE_CONFIGURATION_TABLE)
				.map_err(|error| store_open_error(&base_path, "read the store configuration", error))?;
			let (stored_mode, stored_compression) = read_configuration(&configuration, &base_path)?;
			let storage_mode = match (stored_mode, requested_mode) {
				(Some(stored), Some(requested)) if stored != requested => {
					return Err(ResourceStoreOpenError::Incompatible {
						path: base_path,
						reason: format!(
							"The store already uses '{}' payload storage, but '{}' was requested. The most likely cause is that the bake selects a different `--storage-mode` than the bake that created the store. Bake with `--storage-mode {}`, or delete the resources directory and bake again. See {}.",
							stored.as_str(),
							requested.as_str(),
							stored.as_str(),
							crate::online_docs_url(BAKING_APP_RESOURCES_DOCS_PATH)
						),
					});
				}
				(Some(stored), _) => stored,
				(None, requested) => {
					let selected = requested.unwrap_or_default();
					configuration
						.insert(STORAGE_MODE_KEY, selected.as_bytes())
						.map_err(|error| store_open_error(&base_path, "write the store configuration", error))?;
					selected
				}
			};
			let image_compression = match requested_compression {
				Some(requested) => {
					configuration
						.insert(IMAGE_COMPRESSION_KEY, requested.as_bytes())
						.map_err(|error| store_open_error(&base_path, "write the store configuration", error))?;
					requested
				}
				None => stored_compression,
			};
			let settings = ResourceStorageSettings {
				storage_mode,
				image_compression,
			};
			// Returning drops the write uncommitted, so a rejected open leaves the store configuration unchanged.
			settings.validate().map_err(|reason| ResourceStoreOpenError::Incompatible {
				path: base_path.clone(),
				reason,
			})?;
			settings
		};
		write
			.commit()
			.map_err(|error| store_open_error(&base_path, "commit the store configuration", error))?;
		let packed_allocator = match settings.storage_mode {
			ResourceStorageMode::Files => None,
			ResourceStorageMode::Packed => {
				let read = writable_db
					.begin_read()
					.map_err(|error| store_open_error(&base_path, "read 'resources.db'", error))?;
				let live_ranges = read_packed_ranges(&read).map_err(|detail| ResourceStoreOpenError::Corrupt {
					path: base_path.clone(),
					detail,
				})?;
				Some(PackedResourceAllocator::open(&base_path, live_ranges)?)
			}
		};

		Ok(ReDBStorageBackend {
			db: RedbDatabase::Writable(writable_db),
			base_path,
			storage_mode: settings.storage_mode,
			image_compression: settings.image_compression,
			packed_allocator,
			opened_empty,
			next_staging_file: AtomicU64::new(0),
			unsynced_payloads: Mutex::new(Vec::new()),
		})
	}

	fn begin_read(&self) -> Result<redb::ReadTransaction, redb::TransactionError> {
		match &self.db {
			RedbDatabase::Writable(db) => db.begin_read(),
			RedbDatabase::ReadOnly(db) => db.begin_read(),
		}
	}

	/// Writes every payload published since the last durable commit to the disk.
	///
	/// Call it right before each durable commit. That commit flushes the drive's cache, which makes these writes
	/// permanent first, so no durable record can name a payload that a crash would lose.
	async fn sync_payloads(&self) -> Result<(), String> {
		use utils::r#async::stream::{self, TryStreamExt as _};

		let mut paths = std::mem::take(&mut *self.unsynced_payloads.lock().unwrap());
		// Packed payloads all live in the pack, which one sync covers. Syncing an unchanged pack costs almost nothing.
		if self.storage_mode == ResourceStorageMode::Packed {
			paths.push(self.base_path.join(PACKED_RESOURCES_FILE));
		}

		let synced = stream::iter(paths.iter().map(Ok))
			.try_for_each_concurrent(PAYLOAD_SYNCS_IN_FLIGHT, |path| async move {
				sync_payload(path).await.map_err(|error| (path, error))
			})
			.await;
		if let Err((path, error)) = synced {
			let message = if crate::file_handles::exhausted(&error) {
				format!(
					"Failed to sync resource payload '{}', because the process ran out of file handles. {} Error: {error}",
					path.display(),
					crate::file_handles::CAUSE_AND_FIX
				)
			} else {
				format!(
					"Failed to sync resource payload '{}'. The most likely cause is that the disk is full or unavailable. Free disk space or check the resource directory, then bake again. Error: {error}",
					path.display()
				)
			};
			// Keep every payload so the next durable commit syncs them again. A file that did sync syncs again almost
			// for free.
			self.unsynced_payloads.lock().unwrap().extend(paths);
			return Err(message);
		}
		Ok(())
	}

	/// Creates and pre-sizes a unique staging file before returning it to a processor.
	async fn reserve_staged_file(&self, resource_id: ResourceId, size: usize) -> Result<ResourceWriter, ()> {
		if !matches!(&self.db, RedbDatabase::Writable(_)) {
			return Err(());
		}

		let file_size = u64::try_from(size).map_err(|_| ())?;
		loop {
			let sequence = self.next_staging_file.fetch_add(1, Ordering::Relaxed);
			let path = self.base_path.join(format!(
				"{STAGED_RESOURCE_FILE_PREFIX}-{}-{}-{sequence}.tmp",
				resource_id,
				std::process::id()
			));
			let file = match compio::fs::OpenOptions::new()
				.create_new(true)
				.read(true)
				.write(true)
				.open(&path)
				.await
			{
				Ok(file) => file,
				Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
				Err(error) => {
					// The store's write error names no cause, so this one is logged here.
					crate::file_handles::report(&error, format_args!("create the staging file '{}'", path.display()));
					return Err(());
				}
			};

			// Pre-sizing tells the OS the final extent before the processor starts
			// writing, so writes inside the reservation never grow the file.
			if file.set_len(file_size).await.is_err() {
				let _ = file.close().await;
				let _ = compio::fs::remove_file(path).await;
				return Err(());
			}

			return Ok(ResourceWriter::staged_file(file, StagedResourceFile::new(path), size));
		}
	}

	/// Opens one transaction handle and reserves its packed range through the backend slot allocator.
	async fn reserve_packed_file(&self, size: usize) -> Result<(ResourceWriter, ResourceReservation), ()> {
		if !matches!(&self.db, RedbDatabase::Writable(_)) {
			return Err(());
		}

		let packed_allocator = self.packed_allocator.as_ref().ok_or(())?;
		let file = compio::fs::OpenOptions::new()
			.truncate(false)
			.write(true)
			.open(self.base_path.join(PACKED_RESOURCES_FILE))
			.await
			.map_err(|error| {
				crate::file_handles::report(&error, format_args!("open the resource pack '{PACKED_RESOURCES_FILE}'"));
			})?;
		let range = packed_allocator
			.reserve(u64::try_from(size).map_err(|_| ())?)
			.map_err(|error| {
				log::error!("{error}");
			})?;

		Ok((
			ResourceWriter::reserved_file(file, range.offset, size),
			ResourceReservation {
				offset: range.offset,
				size: range.size,
			},
		))
	}

	/// Reads store-wide payload settings before any resource locations are interpreted.
	fn persisted_settings(&self) -> Result<ResourceStorageSettings, ResourceStoreOpenError> {
		let read = self
			.begin_read()
			.map_err(|error| store_open_error(&self.base_path, "read 'resources.db'", error))?;
		let table = read
			.open_table(STORE_CONFIGURATION_TABLE)
			.map_err(|error| store_open_error(&self.base_path, "read the store configuration", error))?;
		let (storage_mode, image_compression) = read_configuration(&table, &self.base_path)?;
		let storage_mode = storage_mode.ok_or_else(|| ResourceStoreOpenError::Corrupt {
			path: self.base_path.clone(),
			detail: "the persisted payload storage mode is missing".to_string(),
		})?;
		let settings = ResourceStorageSettings {
			storage_mode,
			image_compression,
		};
		settings.validate().map_err(|reason| ResourceStoreOpenError::Incompatible {
			path: self.base_path.clone(),
			reason,
		})?;
		Ok(settings)
	}

	/// Opens one reader whose byte zero is the start of the requested resource.
	async fn open_reader(
		&self,
		id: [u8; 16],
		resource: &SerializableResource,
		packed_offset: Option<u64>,
		packed_lease: Option<std::sync::Arc<()>>,
	) -> Option<MultiResourceReader> {
		let stored_size = u64::try_from(resource.stored_size()).ok()?;
		// Materials, variants, and other metadata-only resources have no payload, so no file is opened for them.
		if stored_size == 0 && !resource.encoding().is_gpu_backed() {
			return Some(Box::new(StoredResourceReader::new(
				ResourceReaderBacking::Buffer(Box::new([])),
				resource.encoding(),
				0,
			)));
		}
		let (file, file_size, offset) = match self.storage_mode {
			ResourceStorageMode::Files => {
				let path = resource_payload_path(&self.base_path, id, resource.hash(), resource.encoding());
				let file = AsyncFile::open(&path).await.ok()?;
				let file_size = file.metadata().await.ok()?.len();
				if file_size != stored_size {
					log::error!(
						"Resource payload size does not match its metadata. The most likely cause is a corrupt or incomplete resource file."
					);
					return None;
				}
				if resource.encoding().is_gpu_backed() {
					let mut backing = ResourceGpuBacking::new(path, resource.encoding());
					if resource.encoding() == ResourcePayloadEncoding::DirectStorageGDeflate {
						match read_gpu_payload_blocks(&file, file_size).await {
							Ok(blocks) => backing = backing.with_blocks(blocks),
							Err(message) => {
								log::error!("{message}");
								return None;
							}
						}
					}
					return Some(Box::new(StoredResourceReader::gpu(backing)));
				}
				(file, file_size, 0)
			}
			ResourceStorageMode::Packed => {
				let file = AsyncFile::open(self.base_path.join(PACKED_RESOURCES_FILE)).await.ok()?;
				let file_size = file.metadata().await.ok()?.len();
				(file, file_size, packed_offset?)
			}
		};
		let reader = StoredResourceReader::mapped(
			&file,
			file_size,
			offset,
			stored_size,
			resource.size(),
			resource.encoding(),
			packed_lease,
		)
		.ok()?;
		Some(Box::new(reader))
	}

	/// Reads one metadata snapshot and leases its packed range before a writer can retire it.
	fn read_location(&self, id: ResourceId) -> Option<(SerializableResource, Option<u64>, Option<std::sync::Arc<()>>)> {
		if let Some(allocator) = &self.packed_allocator {
			let mut state = allocator.lock_state();
			let (resource, packed_offset) = self.read_record(id)?;
			let range = PackedRange::new(packed_offset?, u64::try_from(resource.stored_size()).ok()?);
			let lease = state.lease(range).ok()?;
			return Some((resource, packed_offset, lease));
		}

		let (resource, packed_offset) = self.read_record(id)?;
		Some((resource, packed_offset, None))
	}

	/// Reads resource metadata and its optional packed offset from one redb snapshot.
	fn read_record(&self, id: ResourceId) -> Option<(SerializableResource, Option<u64>)> {
		let read = self.begin_read().ok()?;
		let table = read.open_table(RESOURCES_TABLE).ok()?;
		let resource = table
			.get(&id)
			.ok()?
			.map(|data| crate::from_slice::<SerializableResource>(data.value()).ok())??;
		let packed_offset = if self.storage_mode == ResourceStorageMode::Packed {
			read.open_table(PACKED_RESOURCE_OFFSETS_TABLE)
				.ok()?
				.get(&id)
				.ok()?
				.map(|value| value.value())
		} else {
			None
		};
		Some((resource, packed_offset))
	}

	/// Selects the one persisted encoding after CPU preparation and backend policy have both run.
	fn payload_encoding_for(&self, resource: &ProcessedAsset, encoding: ResourcePayloadEncoding) -> ResourcePayloadEncoding {
		if encoding != ResourcePayloadEncoding::Raw {
			return encoding;
		}
		match self.image_compression.encoding() {
			Some(gpu_encoding) if is_gpu_texture(self.image_compression, resource.class(), resource.serialized_metadata()) => {
				gpu_encoding
			}
			_ => encoding,
		}
	}

	/// Opens one resource reader after securing any packed range that backs it.
	async fn read_resource(&self, id: ResourceId) -> Option<(SerializableResource, MultiResourceReader)> {
		let (resource, packed_offset, packed_lease) = self.read_location(id)?;
		let resource_reader = self.open_reader(id.0, &resource, packed_offset, packed_lease).await?;

		Some((resource, resource_reader))
	}

	pub fn read_uid(&self, id: ResourceId) -> BoxedFuture<'_, Option<(SerializableResource, MultiResourceReader)>> {
		r#async::future(self.read_resource(id))
	}

	/// Measures the files of the store, so tools can report the space that no resource uses.
	///
	/// Compare [`StorageUsage::payload_files`] with the UID, hash, and encoding of each resource from
	/// [`ReadStorageBackend::list`] to find payload files that no resource records. This reads the directory and,
	/// in packed mode, every resource's metadata, so call it where blocking is acceptable.
	pub fn usage(&self) -> Result<StorageUsage, String> {
		let usage_error = |action: &str, error: &dyn std::fmt::Display| {
			format!(
				"Failed to measure the resource store: could not {action}. The most likely cause is that '{}' can't be read. Error: {error}",
				self.base_path.display()
			)
		};
		let mut usage = StorageUsage {
			database_size: std::fs::metadata(self.base_path.join(RESOURCES_DATABASE_FILE)).map_or(0, |metadata| metadata.len()),
			payload_files: Vec::new(),
			staging_files: (0, 0),
			pack: None,
		};

		for entry in std::fs::read_dir(&self.base_path).map_err(|error| usage_error("list the directory", &error))? {
			let entry = entry.map_err(|error| usage_error("read a directory entry", &error))?;
			let metadata = entry.metadata().map_err(|error| usage_error("read a file's size", &error))?;
			if !metadata.is_file() {
				continue;
			}
			let file_name = entry.file_name();
			let Some(name) = file_name.to_str() else {
				continue;
			};

			if let Some((uid, hash, encoding)) = parse_payload_name(name) {
				usage.payload_files.push(PayloadFile {
					uid,
					hash,
					encoding,
					size: metadata.len(),
				});
			} else if name.starts_with(STAGED_RESOURCE_FILE_PREFIX) {
				usage.staging_files.0 += 1;
				usage.staging_files.1 += metadata.len();
			}
		}

		if self.storage_mode == ResourceStorageMode::Packed {
			// The allocator's own reconstruction yields the free ranges, so the report matches what a bake would reuse.
			let pack_path = self.base_path.join(PACKED_RESOURCES_FILE);
			let pack_size = std::fs::metadata(&pack_path).map_or(0, |metadata| metadata.len());
			let read = self
				.begin_read()
				.map_err(|error| usage_error("read the resources database", &error))?;
			let state = packed_allocator::reconstruct_state(&pack_path, pack_size, read_packed_ranges(&read)?)?;
			usage.pack = Some(state.fragmentation());
		}

		Ok(usage)
	}

	/// Returns every recorded bake trace with its resource ID, including traces of bakes that stored no resource.
	///
	/// Debug builds record traces; a store baked by a release build has none. Call
	/// [`ReadStorageBackend::read_trace`] for one ID.
	#[cfg(debug_assertions)]
	pub fn traces(&self) -> Result<Vec<(String, Vec<ResourceTraceItem>)>, String> {
		self.records(RESOURCE_TRACES_TABLE, "traces", crate::from_slice)
	}

	/// Returns the IDs each stored resource's model names, by resource ID, for tools that follow them.
	///
	/// Debug builds record references; a store baked by a release build has none. A resource that names no other
	/// resource isn't listed.
	#[cfg(debug_assertions)]
	pub fn references(&self) -> Result<Vec<(String, Vec<String>)>, String> {
		self.records(RESOURCE_REFERENCES_TABLE, "references", crate::from_slice)
	}

	/// Returns the provenance of every resource ID that has one, by ID, for tools that explain freshness.
	///
	/// Next, pass a record to [`stale_sources`](crate::asset::manager::stale_sources) to find the sources that changed.
	pub fn provenances(&self) -> Result<Vec<(String, Provenance)>, String> {
		let mut provenances: Vec<(String, Provenance)> =
			self.records(RESOURCE_PROVENANCE_TABLE, "provenance", crate::from_slice)?;
		if !provenances.is_empty() {
			let read = self.begin_read().map_err(|error| provenance_error("read", &error))?;
			let outputs = read
				.open_table(RESOURCE_OUTPUTS_TABLE)
				.map_err(|error| provenance_error("read", &error))?;
			for (id, provenance) in &mut provenances {
				provenance.outputs = read_outputs(&outputs, ResourceId::from(id.as_str()))?;
			}
		}
		Ok(provenances)
	}

	/// Decodes every value of a per-resource record table. A missing table has none.
	fn records<T>(
		&self,
		table: redb::TableDefinition<[u8; 16], &[u8]>,
		name: &str,
		decode: impl Fn(&[u8]) -> Result<T, crate::ResourceArchiveError>,
	) -> Result<Vec<T>, String> {
		let record_error = |error: &dyn std::fmt::Display| {
			format!(
				"Failed to read resource {name}. The most likely cause is a corrupt resources database. Delete the resources directory and bake again. Error: {error}"
			)
		};
		let read = self.begin_read().map_err(|error| record_error(&error))?;
		let table = match read.open_table(table) {
			Ok(table) => table,
			Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
			Err(error) => return Err(record_error(&error)),
		};

		table
			.iter()
			.map_err(|error| record_error(&error))?
			.map(|entry| {
				let (_, value) = entry.map_err(|error| record_error(&error))?;
				decode(value.value()).map_err(|error| record_error(&error))
			})
			.collect()
	}

	/// Removes one resource from the live store when `decide` accepts its provenance record, read in the same
	/// transaction. Returns whether it removed the resource, and the resource's standalone payload path when one exists.
	fn remove_resource_record(
		&self,
		id: crate::ResourceId<'_>,
		decide: &mut dyn FnMut(&mut Provenance) -> bool,
	) -> Result<(bool, Option<std::path::PathBuf>), String> {
		// Packed metadata changes and allocator transitions share this lock so a
		// reader cannot lease a slot between its removal and retirement.
		let packed_allocator = self.packed_allocator.as_ref();
		let mut allocator_state = packed_allocator.map(|allocator| allocator.lock_state());
		let mut write = match &self.db {
			RedbDatabase::Writable(db) => {
				begin_durable_write(db).map_err(|_| "Failed to begin delete transaction".to_string())?
			}
			RedbDatabase::ReadOnly(_) => {
				return Err("Cannot delete from a read-only resources database".to_string());
			}
		};
		{
			let mut provenance = ProvenanceTables::open(&write)?;
			let mut delete = false;
			provenance.update(id.as_ref(), &mut |record| {
				delete = decide(record);
				// The record itself is deleted with the resource below; its outputs are kept apart from it.
				if delete {
					record.outputs.clear();
				}
				true
			})?;
			drop(provenance);
			if !delete {
				// A kept record is made durable with the resources of the same bake by `persist`.
				write
					.set_durability(redb::Durability::None)
					.map_err(|error| provenance_error("write", &error))?;
				write.commit().map_err(|error| provenance_error("write", &error))?;
				return Ok((false, None));
			}
		}
		let id = ResourceId::from(id.as_ref());
		let mut deleted_hash = None;
		let mut deleted_encoding = ResourcePayloadEncoding::Raw;
		let mut deleted_range = None;

		{
			let mut resources_table = write.open_table(RESOURCES_TABLE).unwrap();
			let mut class_table = write.open_table(RESOURCE_CLASS_INDEX_TABLE).unwrap();
			let mut property_table = write.open_table(RESOURCE_PROPERTY_INDEX_TABLE).unwrap();
			let mut packed_offsets = write.open_table(PACKED_RESOURCE_OFFSETS_TABLE).unwrap();

			if let Some(existing) = resources_table.get(&id).unwrap() {
				let resource: SerializableResource = crate::from_slice(existing.value()).unwrap();
				deleted_hash = Some(resource.hash());
				deleted_encoding = resource.encoding();
				if self.storage_mode == ResourceStorageMode::Packed {
					let offset = packed_offsets
						.get(&id)
						.unwrap()
						.expect("stored packed resource should have an offset")
						.value();
					deleted_range = Some(PackedRange::new(
						offset,
						u64::try_from(resource.stored_size()).expect("stored resource size should fit in u64"),
					));
				}
				remove_indexes(&mut class_table, &mut property_table, &resource, id.0);
			}
			let _ = resources_table.remove(&id);
			let _ = packed_offsets.remove(&id);
			for table in RECORD_TABLES {
				let _ = write.open_table(table).unwrap().remove(&id);
			}
		}

		write.commit().map_err(|_| "Failed to commit transaction".to_string())?;
		if let (Some(state), Some(deleted_range)) = (allocator_state.as_mut(), deleted_range) {
			state.retire(deleted_range);
		}
		drop(allocator_state);
		if let Some(allocator) = packed_allocator {
			allocator.warn_if_fragmented();
		}

		let payload_path = if self.storage_mode == ResourceStorageMode::Files {
			deleted_hash.map(|hash| resource_payload_path(&self.base_path, id.0, hash, deleted_encoding))
		} else {
			None
		};
		Ok((true, payload_path))
	}

	/// Clears backend tables in one transaction and retires every live packed range.
	fn clear_metadata(&self) -> Result<(), String> {
		let packed_allocator = self.packed_allocator.as_ref();
		let mut allocator_state = packed_allocator.map(|allocator| allocator.lock_state());
		let write = match &self.db {
			RedbDatabase::Writable(db) => {
				begin_durable_write(db).map_err(|error| resource_clear_error("begin the resource clear transaction", error))?
			}
			RedbDatabase::ReadOnly(_) => {
				return Err(
					"Cannot clear a read-only resources database. The most likely cause is that the backend was opened with `ReDBStorageBackend::open_read_only`."
						.to_string(),
				);
			}
		};
		let mut retired_ranges = Vec::new();

		{
			let mut resources_table = write
				.open_table(RESOURCES_TABLE)
				.map_err(|error| resource_clear_error("open the resources table", error))?;
			let mut class_table = write
				.open_table(RESOURCE_CLASS_INDEX_TABLE)
				.map_err(|error| resource_clear_error("open the resource class index", error))?;
			let mut property_table = write
				.open_table(RESOURCE_PROPERTY_INDEX_TABLE)
				.map_err(|error| resource_clear_error("open the resource property index", error))?;
			let mut packed_offsets = write
				.open_table(PACKED_RESOURCE_OFFSETS_TABLE)
				.map_err(|error| resource_clear_error("open the packed resource offsets", error))?;

			if self.storage_mode == ResourceStorageMode::Packed {
				for entry in resources_table
					.iter()
					.map_err(|error| resource_clear_error("iterate the resources table", error))?
				{
					let (key, value) = entry.map_err(|error| resource_clear_error("read resource metadata", error))?;
					let id = ResourceId(key.value());
					let resource: SerializableResource = crate::from_slice(value.value()).map_err(|_| {
						"Failed to clear resource metadata. The most likely cause is a corrupt resources database.".to_string()
					})?;
					let offset = packed_offsets
						.get(&id)
						.map_err(|error| resource_clear_error("read a packed resource offset", error))?
						.ok_or_else(|| {
							"Failed to clear packed resources. The most likely cause is incomplete packed resource metadata."
								.to_string()
						})?
						.value();
					retired_ranges.push(PackedRange::new(
						offset,
						u64::try_from(resource.stored_size()).map_err(|_| {
							"Failed to clear packed resources. The most likely cause is an unsupported resource size."
								.to_string()
						})?,
					));
				}
			}

			resources_table
				.retain(|_, _| false)
				.map_err(|error| resource_clear_error("clear the resources table", error))?;
			class_table
				.retain(|_, _| false)
				.map_err(|error| resource_clear_error("clear the resource class index", error))?;
			property_table
				.retain(|_, _| false)
				.map_err(|error| resource_clear_error("clear the resource property index", error))?;
			packed_offsets
				.retain(|_, _| false)
				.map_err(|error| resource_clear_error("clear the packed resource offsets", error))?;
			write
				.open_table(RESOURCE_OUTPUTS_TABLE)
				.map_err(|error| resource_clear_error("open the resource outputs", error))?
				.retain(|_, _| false)
				.map_err(|error| resource_clear_error("clear the resource outputs", error))?;
			for table in RECORD_TABLES {
				use redb::TableHandle as _;

				write
					.open_table(table)
					.map_err(|error| resource_clear_error(&format!("open the {} table", table.name()), error))?
					.retain(|_, _| false)
					.map_err(|error| resource_clear_error(&format!("clear the {} table", table.name()), error))?;
			}
		}

		write
			.commit()
			.map_err(|error| resource_clear_error("commit the resource clear transaction", error))?;
		if let Some(state) = allocator_state.as_mut() {
			for range in retired_ranges {
				state.retire(range);
			}
		}
		drop(allocator_state);
		if let Some(allocator) = packed_allocator {
			allocator.warn_if_fragmented();
		}

		Ok(())
	}

	/// Finds matching resource IDs through the narrowest available index.
	fn query_index(&self, query: &Query) -> Result<QueryPage<[u8; 16]>, QueryError> {
		let cursor = query.cursor.as_ref().map(|cursor| cursor.token.as_slice());
		let read = self.begin_read().map_err(|_| QueryError::StorageFailure)?;
		let resources_table = read.open_table(RESOURCES_TABLE).map_err(|_| QueryError::StorageFailure)?;
		let (index_definition, prefix) = if let Some((property, value)) = query.first_indexed_predicate() {
			let value = extract_string(value).ok_or(QueryError::StorageFailure)?;
			(
				RESOURCE_PROPERTY_INDEX_TABLE,
				property_index_key(&query.class, property, value, [0; 16]),
			)
		} else {
			(RESOURCE_CLASS_INDEX_TABLE, class_index_key(&query.class, [0; 16]))
		};
		let prefix = &prefix[..prefix.len() - 32];
		let index_table = read.open_table(index_definition).map_err(|_| QueryError::StorageFailure)?;

		let mut items = Vec::new();
		let mut last_key = None;
		let mut has_more = false;

		let start_key = match cursor {
			Some(cursor) if cursor > prefix => cursor,
			_ => prefix,
		};

		for entry in index_table.range(start_key..).map_err(|_| QueryError::StorageFailure)? {
			let entry = entry.map_err(|_| QueryError::StorageFailure)?;
			let key = entry.0.value();
			if !key.starts_with(prefix) {
				break;
			}

			if let Some(cursor) = cursor
				&& key <= cursor
			{
				continue;
			}

			let resource_key = entry.1.value();
			let serialized = resources_table.get(resource_key).map_err(|_| QueryError::StorageFailure)?;
			let Some(serialized) = serialized else {
				continue;
			};

			let archived = crate::archived_from_slice::<SerializableResource>(serialized.value())
				.map_err(|_| QueryError::StorageFailure)?;
			if !query.matches_archived(archived) {
				continue;
			}

			if items.len() >= query.limit {
				has_more = true;
				break;
			}

			items.push(resource_key);
			last_key = Some(key.to_vec());
		}

		Ok(QueryPage {
			items,
			cursor: if has_more { last_key.map(QueryCursor::new) } else { None },
		})
	}
}

impl ReadStorageBackend for ReDBStorageBackend {
	fn list(&self) -> impl std::future::Future<Output = Result<Vec<SerializableResource>, String>> {
		r#async::future(async {
			let read = self.begin_read().map_err(|error| resource_list_error(&error))?;
			let table = read
				.open_table(RESOURCES_TABLE)
				.map_err(|error| resource_list_error(&error))?;
			let entries = table.iter().map_err(|error| resource_list_error(&error))?;
			let mut resources = Vec::with_capacity(entries.size_hint().0);

			for entry in entries {
				let (_, metadata) = entry.map_err(|error| resource_list_error(&error))?;
				resources.push(crate::from_slice(metadata.value()).map_err(|error| resource_list_error(&error))?);
			}

			Ok(resources)
		})
	}

	fn read<'a>(
		&'a self,
		id: crate::ResourceId<'a>,
	) -> impl std::future::Future<Output = Option<(SerializableResource, MultiResourceReader)>> + 'a {
		self.read_resource(ResourceId::from(id.as_ref()))
	}

	fn query(
		&self,
		query: Query,
	) -> impl std::future::Future<Output = Result<QueryPage<(SerializableResource, MultiResourceReader)>, QueryError>> {
		r#async::future(async move {
			if query.limit == 0 {
				return Ok(QueryPage {
					items: Vec::new(),
					cursor: None,
				});
			}

			if let Some(cursor) = &query.cursor
				&& cursor.token.is_empty()
			{
				return Err(QueryError::InvalidCursor);
			}

			let page = self.query_index(&query)?;
			if page.items.is_empty() && query.cursor.is_none() {
				if self.opened_empty {
					log::warn!(
						"Query for {} resources matched nothing because the resource store was empty when opened. The most likely cause is a development run on a fresh store, which bakes resources only on first request; later runs will find them.",
						query.class
					);
				} else {
					log::info!("Query for {} resources matched nothing.", query.class);
				}
			}
			let mut items = Vec::with_capacity(page.items.len());
			for resource_key in page.items {
				items.push(
					self.read_resource(ResourceId(resource_key))
						.await
						.ok_or(QueryError::StorageFailure)?,
				);
			}

			Ok(QueryPage {
				items,
				cursor: page.cursor,
			})
		})
	}

	fn read_provenance(&self, id: crate::ResourceId<'_>) -> Result<Option<Provenance>, String> {
		let read = self.begin_read().map_err(|error| provenance_error("read", &error))?;
		let table = match read.open_table(RESOURCE_PROVENANCE_TABLE) {
			Ok(table) => table,
			// A store written before any bake recorded provenance has no table yet.
			Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
			Err(error) => return Err(provenance_error("read", &error)),
		};
		let Some(record) = table
			.get(&ResourceId::from(id.as_ref()))
			.map_err(|error| provenance_error("read", &error))?
		else {
			return Ok(None);
		};

		let (_, mut provenance) = decode_provenance(record.value())?;
		let outputs = read
			.open_table(RESOURCE_OUTPUTS_TABLE)
			.map_err(|error| provenance_error("read", &error))?;
		provenance.outputs = read_outputs(&outputs, ResourceId::from(id.as_ref()))?;
		Ok(Some(provenance))
	}

	#[cfg(debug_assertions)]
	fn read_trace<'a>(
		&'a self,
		id: crate::ResourceId<'a>,
	) -> impl std::future::Future<Output = Result<Vec<ResourceTraceItem>, String>> + 'a {
		r#async::future(async move {
			let read = self
				.begin_read()
				.map_err(|_| "Failed to begin resource trace read".to_string())?;
			let table = read
				.open_table(RESOURCE_TRACES_TABLE)
				.map_err(|_| "Failed to open resource traces table".to_string())?;
			let id = ResourceId::from(id.as_ref());
			let Some(trace) = table.get(&id).map_err(|_| "Failed to read resource trace".to_string())? else {
				return Ok(Vec::new());
			};

			crate::from_slice::<(String, Vec<ResourceTraceItem>)>(trace.value())
				.map(|(_, items)| items)
				.map_err(|_| "Failed to deserialize resource trace".to_string())
		})
	}
}

impl WriteStorageBackend for ReDBStorageBackend {
	async fn clear(&self) -> Result<(), String> {
		let payload_paths = if self.storage_mode == ResourceStorageMode::Files {
			discover_resource_payload_paths(self.base_path.clone()).await?
		} else {
			Vec::new()
		};

		self.clear_metadata()?;

		for payload_path in payload_paths {
			match compio::fs::remove_file(&payload_path).await {
				Ok(()) => {}
				Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
				Err(error) => {
					return Err(format!(
						"Failed to clear resource payload '{}'. The most likely cause is that the resource directory is not writable. Error: {error}",
						payload_path.display()
					));
				}
			}
		}

		Ok(())
	}

	async fn delete<'a>(
		&'a self,
		id: crate::ResourceId<'a>,
		decide: &'a mut dyn FnMut(&mut Provenance) -> bool,
	) -> Result<bool, String> {
		// The delete commits durably, which also makes every deferred commit before it durable.
		self.sync_payloads().await?;
		let (deleted, payload_path) = self.remove_resource_record(id, decide)?;
		if let Some(payload_path) = payload_path {
			let _ = remove_file(payload_path);
		}

		Ok(deleted)
	}

	fn cpu_compression_policy(&self, resource: &ProcessedAsset) -> ResourceCompressionPolicy {
		if is_gpu_texture(self.image_compression, resource.class(), resource.serialized_metadata()) {
			ResourceCompressionPolicy::Disabled
		} else {
			resource.compression_policy()
		}
	}

	fn begin_resource<'a>(
		&'a self,
		id: crate::ResourceId<'_>,
		size: usize,
	) -> impl Future<Output = Result<ResourceTransaction<'a>, ()>> + 'a {
		let resource_id = ResourceId::from(id.as_ref());
		async move {
			let (writer, reservation) = match self.storage_mode {
				ResourceStorageMode::Files => (self.reserve_staged_file(resource_id, size).await?, None),
				ResourceStorageMode::Packed => {
					let (writer, reservation) = self.reserve_packed_file(size).await?;
					(writer, Some(reservation))
				}
			};

			Ok(ResourceTransaction::new(self, resource_id, reservation, writer))
		}
	}

	fn settings_fingerprint(&self) -> u64 {
		use std::hash::Hasher as _;

		// Texture compression decides the encoding of every direct texture's payload. The storage mode only decides
		// where a payload lives, and a store can't change it.
		let mut hasher = utils::hash::FxHasher::with_seed(961961961961961);
		hasher.write(self.image_compression.as_bytes());
		hasher.finish()
	}

	fn update_provenance(
		&self,
		id: crate::ResourceId<'_>,
		update: &mut dyn FnMut(&mut Provenance) -> bool,
	) -> Result<(), String> {
		let mut write = match &self.db {
			RedbDatabase::Writable(db) => db.begin_write().map_err(|error| provenance_error("write", &error))?,
			RedbDatabase::ReadOnly(_) => {
				return Err(
					"Cannot write provenance to a read-only resources database. The most likely cause is that the backend was opened with `ReDBStorageBackend::open_read_only`. Open it with `ReDBStorageBackend::new_writable`."
						.to_string(),
				);
			}
		};
		// Provenance is made durable with the resources of the same bake by `persist`.
		write
			.set_durability(redb::Durability::None)
			.map_err(|error| provenance_error("write", &error))?;
		{
			let mut tables = ProvenanceTables::open(&write)?;
			if !tables.update(id.as_ref(), update)? {
				drop(tables);
				return write.abort().map_err(|error| provenance_error("write", &error));
			}
		}

		write.commit().map_err(|error| provenance_error("write", &error))
	}

	#[cfg(debug_assertions)]
	fn replace_trace(&self, id: crate::ResourceId<'_>, items: &[ResourceTraceItem]) -> Result<(), String> {
		let mut write = match &self.db {
			RedbDatabase::Writable(db) => db
				.begin_write()
				.map_err(|_| "Failed to begin resource trace write".to_string())?,
			RedbDatabase::ReadOnly(_) => {
				return Err("Cannot write traces to a read-only resources database".to_string());
			}
		};
		// Traces are made durable with the resources of the same bake by `persist`.
		write
			.set_durability(redb::Durability::None)
			.map_err(|_| "Failed to defer resource trace durability".to_string())?;
		let key = ResourceId::from(id.as_ref());
		{
			let mut table = write
				.open_table(RESOURCE_TRACES_TABLE)
				.map_err(|_| "Failed to open resource traces table".to_string())?;
			if items.is_empty() {
				table.remove(&key).map_err(|_| "Failed to clear resource trace".to_string())?;
			} else {
				// The ID is kept with the trace because a failed bake has no resource record to name it.
				let serialized = crate::to_vec(&(id.to_string(), items.to_vec()))
					.map_err(|_| "Failed to serialize resource trace".to_string())?;
				table
					.insert(&key, serialized.as_slice())
					.map_err(|_| "Failed to store resource trace".to_string())?;
			}
		}

		write.commit().map_err(|_| "Failed to commit resource trace".to_string())
	}

	/// Flushes every deferred commit to disk with one durable commit.
	///
	/// The payloads of those commits are synced first, so the flush never publishes a record whose payload could be
	/// missing after a crash.
	async fn persist(&self) -> Result<(), String> {
		let RedbDatabase::Writable(db) = &self.db else {
			return Ok(());
		};
		self.sync_payloads().await?;
		let write = begin_durable_write(db).map_err(|error| {
			format!("Failed to persist baked resources. The resource database could not begin a write. Error: {error}")
		})?;
		write.commit().map_err(|error| {
			format!(
				"Failed to persist baked resources. The most likely cause is that the disk is full or unavailable. Error: {error}"
			)
		})
	}
}

impl ResourceTransactionCommit for ReDBStorageBackend {
	fn abort_resource(&self, reservation: ResourceReservation) {
		if let Some(allocator) = &self.packed_allocator {
			allocator.abort(PackedRange::new(reservation.offset, reservation.size));
		}
	}

	/// Publishes payload locations and metadata only after each writer satisfies its exact-size reservation.
	///
	/// Each payload takes its final place and each record is serialized before the write begins, so the database's
	/// one writer is held only while the tables change. A group costs one database commit, which is what makes storing
	/// many small resources fast: a commit writes every page it changed, however little changed in each.
	fn commit_resources(
		&self,
		resources: Vec<WrittenResource>,
		allocator: &dyn std::alloc::Allocator,
	) -> Result<Vec<SerializableResource>, ()> {
		let mut prepared = Vec::with_capacity(resources.len());
		for WrittenResource {
			id: resource_id,
			reservation,
			mut resource,
			output,
		} in resources
		{
			let producer = resource.take_producer();
			let hash = output.hash();
			let size = output.size();
			let prepared_stored_size = output.stored_size();
			let encoding = self.payload_encoding_for(&resource, output.encoding());
			let packed_range = reservation.map(|reservation| PackedRange::new(reservation.offset, reservation.size));

			let stored_size = match self.storage_mode {
				ResourceStorageMode::Files => {
					if packed_range.is_some() {
						return Err(());
					}
					let destination = resource_payload_path(&self.base_path, resource_id.0, hash, encoding);
					let stored_size = match encoding {
						ResourcePayloadEncoding::MetalIoLz4 | ResourcePayloadEncoding::DirectStorageGDeflate => {
							output.persist_compressed_file(&destination, encoding, &resource)?
						}
						ResourcePayloadEncoding::Raw | ResourcePayloadEncoding::Cpu => {
							output.persist_staged_file(&destination)?;
							prepared_stored_size
						}
					};
					self.unsynced_payloads.lock().unwrap().push(destination);
					stored_size
				}
				ResourceStorageMode::Packed => {
					if packed_range.is_none() || encoding.is_gpu_backed() {
						return Err(());
					}
					output.finish_reserved_file()?;
					prepared_stored_size
				}
			};
			// The references are written in the same transaction as the record, so the two never disagree.
			#[cfg(debug_assertions)]
			let references = (!resource.references().is_empty())
				.then(|| crate::to_vec(&(resource.id().to_string(), resource.references().to_vec())))
				.transpose()
				.map_err(|_| ())?;
			#[cfg(not(debug_assertions))]
			let references = ();
			let resource = resource.into_serializable(hash, size, stored_size, encoding);
			let serialized = crate::to_vec_in(&resource, allocator).map_err(|_| ())?;
			prepared.push((resource_id, packed_range, producer, references, resource, serialized));
		}

		let packed_allocator = self.packed_allocator.as_ref();
		let mut allocator_state = packed_allocator.map(|allocator| allocator.lock_state());

		let mut write = match &self.db {
			RedbDatabase::Writable(db) => db.begin_write().map_err(|_| ())?,
			RedbDatabase::ReadOnly(_) => return Err(()),
		};
		// A durable commit per write costs a full disk flush each; `persist` makes a whole bake durable at once.
		// The records stay consistent after a crash either way, because redb rolls back to the last durable commit.
		write.set_durability(redb::Durability::None).map_err(|_| ())?;

		// The packed range each resource replaces, which is free once the write commits.
		let mut replaced_ranges = Vec::new();
		{
			let mut resources_table = write.open_table(RESOURCES_TABLE).map_err(|_| ())?;
			let mut class_table = write.open_table(RESOURCE_CLASS_INDEX_TABLE).map_err(|_| ())?;
			let mut property_table = write.open_table(RESOURCE_PROPERTY_INDEX_TABLE).map_err(|_| ())?;
			let mut packed_offsets = write.open_table(PACKED_RESOURCE_OFFSETS_TABLE).map_err(|_| ())?;
			#[cfg(debug_assertions)]
			let mut references_table = write.open_table(RESOURCE_REFERENCES_TABLE).map_err(|_| ())?;
			// Opened for the first resource that has a producer.
			let mut provenance = None;

			for (resource_id, packed_range, producer, references, resource, serialized) in &prepared {
				let mut replaced_range = None;
				if let Some(existing) = resources_table.get(resource_id).map_err(|_| ())? {
					let existing: SerializableResource = crate::from_slice(existing.value()).map_err(|_| ())?;
					if self.storage_mode == ResourceStorageMode::Packed {
						let offset = packed_offsets.get(resource_id).map_err(|_| ())?.ok_or(())?.value();
						replaced_range = Some(PackedRange::new(
							offset,
							u64::try_from(existing.stored_size()).map_err(|_| ())?,
						));
					}
					remove_indexes(&mut class_table, &mut property_table, &existing, resource_id.0);
				}
				replaced_ranges.push(replaced_range);

				resources_table.insert(resource_id, serialized.as_slice()).map_err(|_| ())?;
				if let Some(range) = packed_range {
					packed_offsets.insert(resource_id, range.offset).map_err(|_| ())?;
				} else {
					let _ = packed_offsets.remove(resource_id);
				}
				insert_indexes(&mut class_table, &mut property_table, resource, resource_id.0);

				// In the same write as the resource, so a query never finds it before the records that tie it to its
				// producer.
				if let Some(producer) = producer {
					if provenance.is_none() {
						provenance = Some(ProvenanceTables::open(&write).map_err(|error| log::warn!("{error}"))?);
					}
					let tables = provenance.as_mut().expect("the tables were just opened");
					tables.tie(resource.id(), producer).map_err(|error| log::warn!("{error}"))?;
				}

				#[cfg(debug_assertions)]
				match references {
					Some(references) => {
						references_table.insert(resource_id, references.as_slice()).map_err(|_| ())?;
					}
					None => {
						references_table.remove(resource_id).map_err(|_| ())?;
					}
				}
				#[cfg(not(debug_assertions))]
				let () = references;
			}
		}
		write.commit().map_err(|_| ())?;
		if let Some(state) = allocator_state.as_mut() {
			for ((_, packed_range, ..), replaced_range) in prepared.iter().zip(replaced_ranges) {
				if let Some(packed_range) = packed_range {
					state.publish(*packed_range, replaced_range);
				}
			}
		}
		drop(allocator_state);
		if let Some(allocator) = packed_allocator {
			allocator.warn_if_fragmented();
		}

		// File mode retains replaced content-addressed extents so a reader that
		// observed old metadata can still open its payload.
		Ok(prepared.into_iter().map(|(.., resource, _)| resource).collect())
	}
}

impl StorageBackend for ReDBStorageBackend {}

/// The `StorageUsage` struct describes the disk space a resource store occupies, so tools can find space that no
/// resource uses.
///
/// Read it with [`ReDBStorageBackend::usage`]. The default is the usage of an empty files-mode store.
#[derive(Clone, Debug, Default)]
pub struct StorageUsage {
	/// The size of the resources database in bytes.
	pub database_size: u64,
	/// Every payload file in the directory. A files-mode store writes one per payload.
	pub payload_files: Vec<PayloadFile>,
	/// The number and total size of staging files that interrupted writes left behind.
	pub staging_files: (usize, u64),
	/// The pack's size and free space in packed mode, or `None` in files mode.
	pub pack: Option<PackedFragmentation>,
}

/// The `PayloadFile` struct names one payload file by what it stores, so a tool can tell whether any resource still
/// records it.
///
/// A resource records the file when its UID, [`SerializableResource::hash`], and
/// [`SerializableResource::encoding`] all match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PayloadFile {
	/// The UID of the resource the file was written for.
	pub uid: ResourceId,
	/// The hash of the decoded payload.
	pub hash: u64,
	/// The payload encoding.
	pub encoding: ResourcePayloadEncoding,
	/// The file size in bytes.
	pub size: u64,
}

/// Selects how one resource store persists binary payloads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResourceStorageMode {
	/// Stores each resource payload in its own resource-and-content-hash-named file.
	#[default]
	Files,
	/// Stores every resource payload in reusable ranges of one shared file.
	Packed,
}

impl ResourceStorageMode {
	/// Returns the persisted name, which is also the BELD `--storage-mode` value.
	fn as_str(self) -> &'static str {
		match self {
			Self::Files => "files",
			Self::Packed => "packed",
		}
	}

	fn as_bytes(self) -> &'static [u8] {
		self.as_str().as_bytes()
	}

	fn from_bytes(bytes: &[u8]) -> Option<Self> {
		match bytes {
			b"files" => Some(Self::Files),
			b"packed" => Some(Self::Packed),
			_ => None,
		}
	}
}

/// Selects whether a file-mode store prepares ordinary textures for native GPU I/O, and which native API they target.
///
/// This policy selects the final [`ResourcePayloadEncoding`]; it is not stored as
/// separate per-resource compression state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResourceGpuCompressionPolicy {
	#[default]
	Disabled,
	/// Bakes textures for Metal I/O on macOS.
	MetalIoLz4,
	/// Bakes textures for DirectStorage GPU GDeflate decompression on Windows.
	DirectStorageGDeflate,
}

impl ResourceGpuCompressionPolicy {
	/// Returns the GPU image compression this build can store and load: Metal I/O LZ4 on macOS and DirectStorage
	/// GDeflate on Windows, both with GPU processing, and none elsewhere. [`ReDBStorageBackend::new_writable`] rejects
	/// any other choice the build can't serve.
	pub fn native() -> Self {
		if cfg!(all(target_os = "macos", feature = "gpu-processing")) {
			Self::MetalIoLz4
		} else if cfg!(all(target_os = "windows", feature = "gpu-processing")) {
			Self::DirectStorageGDeflate
		} else {
			Self::Disabled
		}
	}

	/// Returns the payload encoding textures receive under this policy, or `None` when they keep CPU encodings.
	fn encoding(self) -> Option<ResourcePayloadEncoding> {
		match self {
			Self::Disabled => None,
			Self::MetalIoLz4 => Some(ResourcePayloadEncoding::MetalIoLz4),
			Self::DirectStorageGDeflate => Some(ResourcePayloadEncoding::DirectStorageGDeflate),
		}
	}

	fn as_bytes(self) -> &'static [u8] {
		match self {
			Self::Disabled => b"none",
			Self::MetalIoLz4 => b"metal-io-lz4",
			Self::DirectStorageGDeflate => b"dstorage-gdeflate",
		}
	}

	fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
		match bytes {
			b"none" => Ok(Self::Disabled),
			b"metal-io-lz4" => Ok(Self::MetalIoLz4),
			b"dstorage-gdeflate" => Ok(Self::DirectStorageGDeflate),
			_ => Err("the persisted image compression is not recognized".to_string()),
		}
	}
}

/// The `ResourceStorageSettings` struct holds the payload layout and native texture compression one store uses, which
/// must be compatible with each other and with this build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ResourceStorageSettings {
	storage_mode: ResourceStorageMode,
	image_compression: ResourceGpuCompressionPolicy,
}

impl ResourceStorageSettings {
	fn validate(self) -> Result<(), String> {
		if self.storage_mode == ResourceStorageMode::Packed && self.image_compression != ResourceGpuCompressionPolicy::Disabled
		{
			return Err(
				"Compressed image storage requires file mode. The most likely cause is that native texture compression was combined with the current raw packed layout."
					.to_string(),
			);
		}
		#[cfg(not(all(target_os = "macos", feature = "gpu-processing")))]
		if self.image_compression == ResourceGpuCompressionPolicy::MetalIoLz4 {
			return Err(
				"Metal I/O LZ4 image compression is unavailable. The most likely cause is that BELD is not running on macOS with GPU processing enabled."
					.to_string(),
			);
		}
		#[cfg(not(all(target_os = "windows", feature = "gpu-processing")))]
		if self.image_compression == ResourceGpuCompressionPolicy::DirectStorageGDeflate {
			return Err(
				"DirectStorage GDeflate image compression is unavailable. The most likely cause is that BELD is not running on Windows with GPU processing enabled."
					.to_string(),
			);
		}
		Ok(())
	}
}

/// Reads the payload storage mode, when one is stored, and the image compression a store's configuration table holds.
fn read_configuration(
	table: &impl redb::ReadableTable<&'static str, &'static [u8]>,
	base_path: &Path,
) -> Result<(Option<ResourceStorageMode>, ResourceGpuCompressionPolicy), ResourceStoreOpenError> {
	let corrupt = |detail: String| ResourceStoreOpenError::Corrupt {
		path: base_path.to_path_buf(),
		detail,
	};
	let read = |key| {
		table
			.get(key)
			.map(|value| value.map(|value| value.value().to_vec()))
			.map_err(|error| store_open_error(base_path, "read the store configuration", error))
	};
	let storage_mode = read(STORAGE_MODE_KEY)?
		.map(|value| {
			ResourceStorageMode::from_bytes(&value)
				.ok_or_else(|| corrupt("the persisted payload storage mode is not recognized".to_string()))
		})
		.transpose()?;
	let image_compression = read(IMAGE_COMPRESSION_KEY)?
		.map(|value| ResourceGpuCompressionPolicy::from_bytes(&value))
		.transpose()
		.map_err(corrupt)?
		.unwrap_or_default();
	Ok((storage_mode, image_compression))
}

/// Reconstructs every live packed extent so allocator state needs no separate persistent journal.
fn read_packed_ranges(read: &redb::ReadTransaction) -> Result<Vec<PackedRange>, String> {
	let resources = read
		.open_table(RESOURCES_TABLE)
		.map_err(|error| packed_database_error("Packed resource metadata could not be opened", error))?;
	let offsets = read
		.open_table(PACKED_RESOURCE_OFFSETS_TABLE)
		.map_err(|error| packed_database_error("Packed resource offsets could not be opened", error))?;
	let mut ranges = Vec::new();

	for entry in resources
		.iter()
		.map_err(|error| packed_database_error("Packed resource metadata could not be scanned", error))?
	{
		let entry = entry.map_err(|error| packed_database_error("Packed resource metadata could not be scanned", error))?;
		let key = entry.0.value();
		let resource: SerializableResource = crate::from_slice(entry.1.value()).map_err(|_| {
			format!(
				"Packed resource metadata is invalid for '{}'. The most likely cause is a corrupt or incompatible resource database.",
				ResourceId(key)
			)
		})?;
		let offset = offsets
			.get(&ResourceId(key))
			.map_err(|error| {
				format!(
					"Packed resource offset could not be read for '{}': {error}. The most likely cause is a corrupt resource database.",
					resource.id()
				)
			})?
			.ok_or_else(|| {
				format!(
					"Packed resource offset is missing for '{}'. The most likely cause is an incomplete resource database.",
					resource.id()
				)
			})?
			.value();
		let size = u64::try_from(resource.stored_size()).map_err(|_| {
			format!(
				"Packed resource size is invalid for '{}'. The most likely cause is incompatible resource metadata.",
				resource.id()
			)
		})?;
		ranges.push(PackedRange::new(offset, size));
	}

	Ok(ranges)
}

fn packed_database_error(action: &str, error: impl std::fmt::Display) -> String {
	format!("{action}: {error}. The most likely cause is an incomplete or corrupt resource database.")
}

fn read_resource_cache_signature(base_path: &Path, signature_file: &str) -> Option<String> {
	std::fs::read_to_string(base_path.join(signature_file))
		.ok()
		.map(|signature| signature.trim().to_string())
}

/// Rejects a release resource store produced by a different resource schema before archived values are read.
///
/// The error is a complete message for [`ResourceStoreOpenError::Incompatible`].
fn validate_resource_management_signature(base_path: &Path) -> Result<(), String> {
	match read_resource_cache_signature(base_path, RESOURCE_MANAGEMENT_SIGNATURE_FILE) {
		Some(signature) if signature == RESOURCE_MANAGEMENT_CODE_HASH => Ok(()),
		Some(signature) => Err(format!(
			"Its resource-management signature '{signature}' does not match this engine's signature '{RESOURCE_MANAGEMENT_CODE_HASH}'. The most likely cause is that a different engine revision baked it. Delete the resources directory and bake it again with this revision's BELD. See {}.",
			crate::online_docs_url(BAKING_APP_RESOURCES_DOCS_PATH)
		)),
		None => Err(format!(
			"Its resource-management signature marker '{RESOURCE_MANAGEMENT_SIGNATURE_FILE}' is missing. The most likely cause is that the directory is not a baked resource store, or its bake did not finish. Delete the resources directory and bake it again with BELD. See {}.",
			crate::online_docs_url(BAKING_APP_RESOURCES_DOCS_PATH)
		)),
	}
}

/// Writes one cache-owner signature beside the resource database.
fn write_resource_cache_signature(
	base_path: &Path,
	signature_file: &str,
	signature: &str,
) -> Result<(), ResourceStoreOpenError> {
	std::fs::write(base_path.join(signature_file), signature).map_err(|source| ResourceStoreOpenError::Io {
		path: base_path.to_path_buf(),
		action: "write the resource-management signature",
		source,
	})
}

/// Removes every persisted value after a cache owner reports an incompatible signature. Only debug builds call it.
fn reset_resource_cache(base_path: &Path) -> Result<(), ResourceStoreOpenError> {
	std::fs::remove_dir_all(base_path).map_err(|source| ResourceStoreOpenError::Io {
		path: base_path.to_path_buf(),
		action: "delete the stale resources directory",
		source,
	})?;
	create_resources_directory(base_path)
}

fn create_resources_directory(base_path: &Path) -> Result<(), ResourceStoreOpenError> {
	std::fs::create_dir_all(base_path).map_err(|source| ResourceStoreOpenError::Io {
		path: base_path.to_path_buf(),
		action: "create the resources directory",
		source,
	})
}

/// Synchronizes the resource-management implementation marker shared by every database opener.
///
/// A matching signature leaves every file in place, so a corrupt database is reported by the open that follows. A
/// missing or changed signature beside an existing store means its values come from another schema: debug builds
/// delete the directory so on-demand baking refills it, and release builds leave it for the user to replace.
fn sync_resource_management_signature(base_path: &Path) -> Result<(), ResourceStoreOpenError> {
	create_resources_directory(base_path)?;

	let stored_signature = read_resource_cache_signature(base_path, RESOURCE_MANAGEMENT_SIGNATURE_FILE);

	if stored_signature.as_deref() == Some(RESOURCE_MANAGEMENT_CODE_HASH) {
		return Ok(());
	}

	// A new directory, with neither a marker nor a database, only needs this build's marker.
	if stored_signature.is_some() || base_path.join(RESOURCES_DATABASE_FILE).exists() {
		if !cfg!(debug_assertions) {
			return Err(ResourceStoreOpenError::Incompatible {
				path: base_path.to_path_buf(),
				reason: validate_resource_management_signature(base_path).unwrap_err(),
			});
		}
		log::info!(
			"Deleting resources at '{}' because their resource-management signature '{}' does not match this engine's signature '{}'.",
			base_path.display(),
			stored_signature.as_deref().unwrap_or("<missing>"),
			RESOURCE_MANAGEMENT_CODE_HASH
		);
		reset_resource_cache(base_path)?;
	}

	write_resource_cache_signature(base_path, RESOURCE_MANAGEMENT_SIGNATURE_FILE, RESOURCE_MANAGEMENT_CODE_HASH)
}

/// Sorts a redb failure during an open into the cause a caller can act on.
///
/// `action` completes "could not ..." for file-system failures, such as "open 'resources.db'".
fn store_open_error(base_path: &Path, action: &'static str, error: impl Into<redb::Error>) -> ResourceStoreOpenError {
	let path = base_path.to_path_buf();
	match error.into() {
		redb::Error::DatabaseAlreadyOpen => ResourceStoreOpenError::InUse { path },
		// redb reports a file without a valid header, such as one another tool wrote, as invalid data.
		redb::Error::Io(source) if source.kind() == std::io::ErrorKind::InvalidData => ResourceStoreOpenError::Corrupt {
			path,
			detail: source.to_string(),
		},
		redb::Error::Io(source) => ResourceStoreOpenError::Io { path, action, source },
		// Damaged pages, an old file format, a refused repair, and missing or mistyped tables all mean that this
		// file cannot serve as the store's database.
		error => ResourceStoreOpenError::Corrupt {
			path,
			detail: error.to_string(),
		},
	}
}

/// Begins a write whose commit reaches the disk.
///
/// The commit also saves which pages of the file are in use. A store whose program stopped without closing it then
/// opens at once; without that record, opening it reads and checks every page, which takes minutes for a large store.
fn begin_durable_write(db: &redb::Database) -> Result<redb::WriteTransaction, redb::TransactionError> {
	let mut write = db.begin_write()?;
	write.set_quick_repair(true);
	Ok(write)
}

/// The `ProvenanceTables` struct keeps the two tables that hold provenance in step within one write: the records, and the
/// outputs of each bake.
struct ProvenanceTables<'a> {
	records: redb::Table<'a, [u8; 16], &'static [u8]>,
	outputs: redb::Table<'a, [u8; 32], &'static str>,
}

impl<'a> ProvenanceTables<'a> {
	fn open(write: &'a redb::WriteTransaction) -> Result<Self, String> {
		Ok(Self {
			records: write
				.open_table(RESOURCE_PROVENANCE_TABLE)
				.map_err(|error| provenance_error("open", &error))?,
			outputs: write
				.open_table(RESOURCE_OUTPUTS_TABLE)
				.map_err(|error| provenance_error("open", &error))?,
		})
	}

	/// Changes the provenance record of `id` with `update`, starting from an empty record when it has none. Returns
	/// whether `update` reported a change; an unchanged record isn't written, and one left empty is removed.
	fn update(&mut self, id: &str, update: &mut dyn FnMut(&mut Provenance) -> bool) -> Result<bool, String> {
		let key = ResourceId::from(id);
		let (stored_id, mut record) = self.record(id)?;
		record.outputs = read_outputs(&self.outputs, key)?;
		let previous = record.outputs.clone();
		if !update(&mut record) {
			return Ok(false);
		}
		if record.outputs != previous {
			self.outputs
				.retain_in(outputs_of(key), |_, output| {
					record.outputs.binary_search_by(|kept| kept.as_str().cmp(output)).is_ok()
				})
				.map_err(|error| provenance_error("write", &error))?;
			for output in &record.outputs {
				self.outputs
					.insert(output_key(key, output), output.as_str())
					.map_err(|error| provenance_error("write", &error))?;
			}
		}
		// The outputs keep the record alive although they're stored apart from it, because it names the ID they belong to.
		if record.is_empty() {
			self.records.remove(&key).map_err(|error| provenance_error("write", &error))?;
		} else {
			self.write(&stored_id, record)?;
		}
		Ok(true)
	}

	/// Ties the resource `output` to the bake of `producer` that stored it, in the records of both.
	fn tie(&mut self, output: &str, producer: &str) -> Result<(), String> {
		let (stored_id, mut record) = self.record(output)?;
		if record.add_producer(producer) {
			self.write(&stored_id, record)?;
		}
		// A bake that stores its first resource may have no record yet.
		let key = ResourceId::from(producer);
		let known = self
			.records
			.get(&key)
			.map_err(|error| provenance_error("read", &error))?
			.is_some();
		if !known {
			self.write(producer, Provenance::default())?;
		}
		self.outputs
			.insert(output_key(key, output), output)
			.map(drop)
			.map_err(|error| provenance_error("write", &error))
	}

	/// Returns the stored record of `id` without its outputs, or an empty one, with the ID it was stored for.
	fn record(&self, id: &str) -> Result<(String, Provenance), String> {
		match self
			.records
			.get(&ResourceId::from(id))
			.map_err(|error| provenance_error("read", &error))?
		{
			Some(stored) => decode_provenance(stored.value()),
			None => Ok((id.to_owned(), Provenance::default())),
		}
	}

	fn write(&mut self, id: &str, record: Provenance) -> Result<(), String> {
		// The ID is kept with the record because a bake that didn't finish has no resource record to name it.
		let serialized = crate::to_vec(&(id.to_owned(), record)).map_err(|error| provenance_error("write", &error))?;
		self.records
			.insert(&ResourceId::from(id), serialized.as_slice())
			.map(drop)
			.map_err(|error| provenance_error("write", &error))
	}
}

/// Returns the key of the row that names `output` as a resource the bake `producer` stored.
fn output_key(producer: ResourceId, output: &str) -> [u8; 32] {
	let mut key = [0; 32];
	key[..16].copy_from_slice(&producer.0);
	key[16..].copy_from_slice(&ResourceId::from(output).0);
	key
}

/// Returns the keys of every row of the bake `producer`.
fn outputs_of(producer: ResourceId) -> std::ops::RangeInclusive<[u8; 32]> {
	let (mut first, mut last) = ([0; 32], [u8::MAX; 32]);
	first[..16].copy_from_slice(&producer.0);
	last[..16].copy_from_slice(&producer.0);
	first..=last
}

/// Returns the IDs of the resources the bake `producer` stored, sorted.
fn read_outputs(table: &impl redb::ReadableTable<[u8; 32], &'static str>, producer: ResourceId) -> Result<Vec<String>, String> {
	let mut outputs = table
		.range(outputs_of(producer))
		.map_err(|error| provenance_error("read", &error))?
		.map(|row| row.map(|(_, output)| output.value().to_owned()))
		.collect::<Result<Vec<_>, _>>()
		.map_err(|error| provenance_error("read", &error))?;
	outputs.sort_unstable();
	Ok(outputs)
}

/// Decodes a stored provenance record into the ID it was written for and the record.
fn decode_provenance(bytes: &[u8]) -> Result<(String, Provenance), String> {
	crate::from_slice(bytes).map_err(|error| provenance_error("read", &error))
}

/// Builds the error for a provenance record that couldn't be read or written.
fn provenance_error(action: &str, error: &dyn std::fmt::Display) -> String {
	format!(
		"Failed to {action} resource provenance. The most likely cause is a corrupt or unwritable resources database. Delete the resources directory and bake again. Error: {error}"
	)
}

fn resource_list_error(error: &dyn std::fmt::Display) -> String {
	format!(
		"Failed to list resources. The most likely cause is a corrupt resources database. Delete the resources directory and bake again. Error: {error}"
	)
}

fn resource_clear_error(action: &str, error: impl std::fmt::Display) -> String {
	format!(
		"Failed to {action}. The most likely cause is that the resources database is corrupt or cannot be updated. Error: {error}"
	)
}

fn resource_payload_path(base_path: &Path, key: [u8; 16], hash: u64, encoding: ResourcePayloadEncoding) -> std::path::PathBuf {
	base_path.join(format!("{}-{hash:016x}-{}", ResourceId(key), encoding.as_str()))
}

/// Enumerates backend-owned payload files on a blocking worker because Compio does not provide directory iteration.
async fn discover_resource_payload_paths(base_path: std::path::PathBuf) -> Result<Vec<std::path::PathBuf>, String> {
	match r#async::offload(move || resource_payload_paths_in(&base_path)).await {
		Ok(result) => result,
		Err(error) => {
			error.resume_unwind();
			Err(
				"Resource payload discovery stopped. The most likely cause is that its blocking worker was cancelled."
					.to_string(),
			)
		}
	}
}

/// Finds files that match the backend's content-addressed payload naming scheme.
fn resource_payload_paths_in(base_path: &Path) -> Result<Vec<std::path::PathBuf>, String> {
	let entries = std::fs::read_dir(base_path).map_err(|error| {
		format!(
			"Failed to scan resource payloads in '{}'. The most likely cause is that the resource directory cannot be read. Error: {error}",
			base_path.display()
		)
	})?;
	let mut payload_paths = Vec::new();

	for entry in entries {
		let entry = entry.map_err(|error| {
			format!(
				"Failed to read a resource directory entry. The most likely cause is that '{}' changed while it was being cleared. Error: {error}",
				base_path.display()
			)
		})?;
		let file_type = entry.file_type().map_err(|error| {
			format!(
				"Failed to inspect resource directory entry '{}'. The most likely cause is that it changed while the store was being cleared. Error: {error}",
				entry.path().display()
			)
		})?;
		let file_name = entry.file_name();
		let Some(name) = file_name.to_str() else {
			continue;
		};

		if file_type.is_file() && parse_payload_name(name).is_some() {
			payload_paths.push(entry.path());
		}
	}

	Ok(payload_paths)
}

/// Reads the resource UID, payload hash, and encoding from a payload file name written by [`resource_payload_path`].
fn parse_payload_name(name: &str) -> Option<(ResourceId, u64, ResourcePayloadEncoding)> {
	let (resource_id, remainder) = name.split_once('-')?;
	let (hash, encoding) = remainder.split_once('-')?;
	if hash.len() != 16 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
		return None;
	}
	let encoding = [
		ResourcePayloadEncoding::Raw,
		ResourcePayloadEncoding::Cpu,
		ResourcePayloadEncoding::MetalIoLz4,
		ResourcePayloadEncoding::DirectStorageGDeflate,
	]
	.into_iter()
	.find(|candidate| candidate.as_str() == encoding)?;

	Some((
		ResourceId::from_uid_hex(resource_id)?,
		u64::from_str_radix(hash, 16).ok()?,
		encoding,
	))
}

/// Selects the ordinary textures `policy` bakes for native GPU I/O. Environment images retain their multi-image CPU
/// upload path, and images whose format the native API can't load keep a CPU encoding.
fn is_gpu_texture(policy: ResourceGpuCompressionPolicy, class: &str, metadata: &[u8]) -> bool {
	policy != ResourceGpuCompressionPolicy::Disabled
		&& class == "Image"
		&& crate::from_slice::<crate::resources::image::Image>(metadata).is_ok_and(|image| {
			image.ibl.is_none()
				&& !image.cpu_readable
				// DirectStorage blocks address one layer's rows, so layered images keep a CPU encoding there.
				&& (policy != ResourceGpuCompressionPolicy::DirectStorageGDeflate
					|| (crate::resource::gpu_payload::supports_format(image.format) && image.array_layers <= 1))
		})
}

/// Reads and validates the block table at the start of a DirectStorage payload file that is `file_size` bytes long.
async fn read_gpu_payload_blocks(file: &AsyncFile, file_size: u64) -> Result<crate::resource::GpuPayloadBlocks, String> {
	use compio::buf::{IntoInner as _, IoBuf as _};
	use compio::io::AsyncReadAtExt as _;

	use crate::resource::gpu_payload;

	let read_error = |error: std::io::Error| {
		format!(
			"DirectStorage texture payload table could not be read. The most likely cause is a truncated or unreadable payload file. Error: {error}"
		)
	};
	let compio::BufResult(result, mut table) = file.read_exact_at(vec![0u8; gpu_payload::HEADER_SIZE], 0).await;
	result.map_err(read_error)?;
	let block_count = gpu_payload::parse_header(&table)?;
	let table_size = gpu_payload::table_size(block_count)
		.filter(|size| *size as u64 <= file_size)
		.ok_or(
			"DirectStorage texture payload table runs past the end of its file. The most likely cause is a truncated payload file.",
		)?;
	// The header's buffer grows to hold the block entries after it, so reading the table allocates once.
	table.resize(table_size, 0);
	let compio::BufResult(result, table) = file
		.read_exact_at(table.slice(gpu_payload::HEADER_SIZE..), gpu_payload::HEADER_SIZE as u64)
		.await;
	result.map_err(read_error)?;
	let table = table.into_inner();
	Ok(gpu_payload::parse_blocks(
		&table[gpu_payload::HEADER_SIZE..],
		block_count,
		file_size,
	)?)
}

/// Encodes the class and fixed-width UID directly into the persisted index key.
fn class_index_key(class: &str, key: [u8; 16]) -> Vec<u8> {
	let mut bytes = Vec::with_capacity(class.len() + 1 + 32);
	write!(bytes, "{class}\0{}", ResourceId(key)).expect("Writing a resource index to a Vec cannot fail");
	bytes
}

/// Encodes the property fields and UID without allocating an intermediate hexadecimal string.
fn property_index_key(class: &str, property: &str, value: &str, key: [u8; 16]) -> Vec<u8> {
	let mut bytes = Vec::with_capacity(class.len() + property.len() + value.len() + 3 + 32);
	write!(bytes, "{class}\0{property}\0{value}\0{}", ResourceId(key)).expect("Writing a resource index to a Vec cannot fail");
	bytes
}

fn extract_string(value: &QueryableValue) -> Option<&str> {
	match value {
		QueryableValue::String(value) => Some(value.as_str()),
	}
}

fn remove_indexes(
	class_table: &mut redb::Table<&[u8], [u8; 16]>,
	property_table: &mut redb::Table<&[u8], [u8; 16]>,
	resource: &SerializableResource,
	resource_key: [u8; 16],
) {
	let class_key = class_index_key(&resource.class, resource_key);
	let _ = class_table.remove(class_key.as_slice());

	for property in &resource.queryable_properties {
		let QueryableProperty { name, value } = property;
		let Some(value) = extract_string(value) else {
			continue;
		};

		let property_key = property_index_key(&resource.class, name, value, resource_key);
		let _ = property_table.remove(property_key.as_slice());
	}
}

fn insert_indexes(
	class_table: &mut redb::Table<&[u8], [u8; 16]>,
	property_table: &mut redb::Table<&[u8], [u8; 16]>,
	resource: &SerializableResource,
	resource_key: [u8; 16],
) {
	let class_key = class_index_key(&resource.class, resource_key);
	class_table.insert(class_key.as_slice(), resource_key).unwrap();

	for property in &resource.queryable_properties {
		let QueryableProperty { name, value } = property;
		let Some(value) = extract_string(value) else {
			continue;
		};

		let property_key = property_index_key(&resource.class, name, value, resource_key);
		property_table.insert(property_key.as_slice(), resource_key).unwrap();
	}
}

const RESOURCES_TABLE: redb::TableDefinition<[u8; 16], &[u8]> = redb::TableDefinition::new("resources");
const STORE_CONFIGURATION_TABLE: redb::TableDefinition<&str, &[u8]> = redb::TableDefinition::new("store-configuration");
const PACKED_RESOURCE_OFFSETS_TABLE: redb::TableDefinition<[u8; 16], u64> =
	redb::TableDefinition::new("packed-resource-offsets");
const RESOURCE_CLASS_INDEX_TABLE: redb::TableDefinition<&[u8], [u8; 16]> = redb::TableDefinition::new("resource-class-index");
const RESOURCE_PROPERTY_INDEX_TABLE: redb::TableDefinition<&[u8], [u8; 16]> =
	redb::TableDefinition::new("resource-property-index");
#[cfg(debug_assertions)]
const RESOURCE_TRACES_TABLE: redb::TableDefinition<[u8; 16], &[u8]> = redb::TableDefinition::new("resource-traces");
#[cfg(debug_assertions)]
const RESOURCE_REFERENCES_TABLE: redb::TableDefinition<[u8; 16], &[u8]> = redb::TableDefinition::new("resource-references");
/// What the store remembers about how each resource ID came to be stored: its ID and its [`Provenance`].
const RESOURCE_PROVENANCE_TABLE: redb::TableDefinition<[u8; 16], &[u8]> = redb::TableDefinition::new("resource-provenance");
/// The tables besides the resources table that hold at most one record per resource UID and lose it when the resource
/// is deleted.
#[cfg(debug_assertions)]
const RECORD_TABLES: [redb::TableDefinition<[u8; 16], &[u8]>; 3] =
	[RESOURCE_PROVENANCE_TABLE, RESOURCE_TRACES_TABLE, RESOURCE_REFERENCES_TABLE];
#[cfg(not(debug_assertions))]
const RECORD_TABLES: [redb::TableDefinition<[u8; 16], &[u8]>; 1] = [RESOURCE_PROVENANCE_TABLE];

/// The other resources each ID's bake stored, one row for each: the UID of the bake, then the UID of the resource, and
/// the resource's ID. A row for each, instead of one list in the record, keeps the cost of storing a resource the same
/// however many its bake stored before.
const RESOURCE_OUTPUTS_TABLE: redb::TableDefinition<[u8; 32], &str> = redb::TableDefinition::new("resource-outputs");

const RESOURCE_MANAGEMENT_CODE_HASH: &str = env!("RESOURCE_MANAGEMENT_CODE_HASH");
const RESOURCE_MANAGEMENT_SIGNATURE_FILE: &str = ".resource-management-version";
const STORAGE_MODE_KEY: &str = "payload-storage-mode";
const IMAGE_COMPRESSION_KEY: &str = "image-compression";
const PACKED_RESOURCES_FILE: &str = "resources.pack";
const RESOURCES_DATABASE_FILE: &str = "resources.db";
const STAGED_RESOURCE_FILE_PREFIX: &str = ".resource-write";
const BAKING_APP_RESOURCES_DOCS_PATH: &str = "use/resources/bake";
const RESOURCE_STORE_RECOVERY_DOCS_PATH: &str = "use/resources/bake#fix-a-resource-store-that-doesnt-open";

#[cfg(test)]
mod tests;

/// How many payload syncs a flush runs at once. Each sync opens and closes its file, and running several hides those
/// round trips, while the bound keeps the blocking pool's threads free for other work.
const PAYLOAD_SYNCS_IN_FLIGHT: usize = 16;

/// Writes one payload file's data to the drive.
///
/// Compio syncs with a plain `fsync` on Apple platforms, where the standard library's `sync_data` also flushes the
/// whole drive cache, once per payload. The durable commit that follows flushes that cache once for every payload.
async fn sync_payload(path: &std::path::Path) -> std::io::Result<()> {
	// Windows flushes only through a handle opened for writing; nothing is written.
	let file = match compio::fs::OpenOptions::new().write(true).open(path).await {
		Ok(file) => file,
		// The resource was replaced or deleted after it was published, so no record names this file anymore.
		Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
		Err(error) => return Err(error),
	};
	file.sync_data().await?;
	file.close().await
}

use std::{
	future::Future,
	io::Write as _,
	path::Path,
	sync::{
		Mutex,
		atomic::{AtomicU64, Ordering},
	},
};

use redb::{ReadableDatabase as _, ReadableTable, ReadableTableMetadata as _};
use utils::sync::remove_file;

use self::packed_allocator::{PackedRange, PackedResourceAllocator};
use super::transaction::ResourceReservation;
use super::{
	Query, QueryCursor, QueryError, QueryPage, ReadStorageBackend, ResourceTransaction, ResourceTransactionCommit,
	ResourceWriteOutput, ResourceWriter, StagedResourceFile, StorageBackend, WriteStorageBackend, WrittenResource,
};
#[cfg(debug_assertions)]
use crate::ResourceTraceItem;
use crate::{
	ProcessedAsset, QueryableProperty, QueryableValue, SerializableResource, asset,
	asset::Provenance,
	r#async::{self, BoxedFuture, File as AsyncFile},
	resource::{
		ResourceCompressionPolicy, ResourceGpuBacking, ResourceId, ResourcePayloadEncoding, ResourceReaderBacking,
		reader::StoredResourceReader, resource_handler::MultiResourceReader,
	},
};
