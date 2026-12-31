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
mod write_behind;

pub use packed_allocator::PackedFragmentation;
use write_behind::WriteBehind;

/// Persistent storage for baked resource metadata and payloads.
///
/// Use one backend per directory while writable; drop read-only backends and mapped backings before opening writable.
pub struct ReDBStorageBackend {
	db: RedbDatabase,
	base_path: std::path::PathBuf,
	storage_mode: ResourceStorageMode,
	image_compression: ResourceGpuCompressionPolicy,
	packed_allocator: Option<PackedResourceAllocator>,
	/// Read-only handle to `resources.pack` kept open in packed mode so reads map ranges without reopening the file.
	packed_file: Option<std::fs::File>,
	/// Whether the resources table was empty when opened.
	opened_empty: bool,
	/// Monotonic suffix for staging files; collisions retry with the next value.
	next_staging_file: AtomicU64,
	/// Payload files published since the last durable commit, synced by [`Self::sync_payloads`] before committing.
	unsynced_payloads: Mutex<Vec<std::path::PathBuf>>,
	/// Bounded background payload writer decoupling CPU/GPU baking from slow disk writes.
	write_behind: Option<WriteBehind>,
	/// Bounded pool of single-threaded DirectStorage GDeflate codecs reused across concurrent texture stores so codecs
	/// and DirectStorage DLLs are not recreated per texture, and concurrent offloaded encodes never oversubscribe CPU
	/// cores or starve GPU submission / decoding.
	#[cfg(all(target_os = "windows", feature = "gpu-processing"))]
	gdeflate_pool: (
		flume::Sender<Option<ghi::io::GDeflateEncoder>>,
		flume::Receiver<Option<ghi::io::GDeflateEncoder>>,
	),
}

/// Allows read-only access for compatible stores while tools and recovery can open writable.
enum RedbDatabase {
	Writable(redb::Database),
	ReadOnly(redb::ReadOnlyDatabase),
}

/// Why a resources directory failed to open; [`Display`](std::fmt::Display) formats the complete user message.
///
/// Rejected stores are left unchanged, except debug builds reset a missing/changed signature (release reports
/// [`Self::Incompatible`]).
#[derive(Debug)]
pub enum ResourceStoreOpenError {
	/// Another backend in this or another process holds the database lock.
	InUse { path: std::path::PathBuf },
	/// `resources.db` or `resources.pack` is not a valid resource store.
	Corrupt { path: std::path::PathBuf, detail: String },
	/// Filesystem operation failed (`action` completes `"could not ..."`).
	Io {
		path: std::path::PathBuf,
		action: &'static str,
		source: std::io::Error,
	},
	/// Store or requested settings are incompatible with this build (`reason` includes cause and fix).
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
	/// Opens an application resource store (writable in debug, read-only in release if signature matches).
	/// Use [`Self::open_read_only`] to inspect without modifying, [`Self::new_writable`] to pick storage settings,
	/// or [`MemoryStorageBackend`](super::MemoryStorageBackend) for non-persistent resources.
	///
	/// # Errors
	///
	/// Returns [`ResourceStoreOpenError`] if the store is in use, corrupt, inaccessible, or incompatible.
	pub fn new(base_path: std::path::PathBuf) -> Result<Self, ResourceStoreOpenError> {
		if cfg!(debug_assertions) || validate_resource_management_signature(&base_path).is_err() {
			Self::new_writable(base_path, None, None)
		} else {
			Self::open_read_only(base_path)
		}
	}

	/// Opens a compatible resource database read-only without modifying its directory.
	///
	/// # Errors
	///
	/// Returns [`ResourceStoreOpenError::Incompatible`] on signature mismatch, or another [`ResourceStoreOpenError`]
	/// if the store is in use, corrupt, or inaccessible.
	pub fn open_read_only(base_path: std::path::PathBuf) -> Result<Self, ResourceStoreOpenError> {
		validate_resource_management_signature(&base_path).map_err(|reason| ResourceStoreOpenError::Incompatible {
			path: base_path.clone(),
			reason,
		})?;
		let db = redb::ReadOnlyDatabase::open(base_path.join(RESOURCES_DATABASE_FILE))
			.map_err(|error| store_open_error(&base_path, "open 'resources.db'", error))?;
		let read = db
			.begin_read()
			.map_err(|error| store_open_error(&base_path, "read 'resources.db'", error))?;
		let settings = read_persisted_settings(&read, &base_path)?;
		drop(read);
		Ok(Self::from_parts(
			RedbDatabase::ReadOnly(db),
			base_path,
			settings,
			None,
			None,
			false,
		))
	}

	/// Opens a writable resource store, selecting `requested_mode` (default [`ResourceStorageMode::Files`] for new
	/// stores; must match existing stores) and updating `requested_compression` when `Some`.
	///
	/// Debug builds reset stores with missing/mismatched signatures; release builds return
	/// [`ResourceStoreOpenError::Incompatible`].
	///
	/// # Errors
	///
	/// Returns [`ResourceStoreOpenError`] without modifying `resources.db` if in use, corrupt, inaccessible, or
	/// incompatible.
	pub fn new_writable(
		base_path: std::path::PathBuf,
		requested_mode: Option<ResourceStorageMode>,
		requested_compression: Option<ResourceGpuCompressionPolicy>,
	) -> Result<Self, ResourceStoreOpenError> {
		// Validate before signature sync can reset the store.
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
			// Dropping `write` uncommitted leaves store configuration unchanged on rejection.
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

		let write_behind = match settings.storage_mode {
			ResourceStorageMode::Files => WriteBehind::new_files(),
			ResourceStorageMode::Packed => WriteBehind::new_packed(base_path.join(PACKED_RESOURCES_FILE)),
		}
		.map_err(|reason| ResourceStoreOpenError::Io {
			path: base_path.clone(),
			action: "start the background resource writer",
			source: std::io::Error::other(reason),
		})?;

		Ok(Self::from_parts(
			RedbDatabase::Writable(writable_db),
			base_path,
			settings,
			packed_allocator,
			Some(write_behind),
			opened_empty,
		))
	}

	fn from_parts(
		db: RedbDatabase,
		base_path: std::path::PathBuf,
		settings: ResourceStorageSettings,
		packed_allocator: Option<PackedResourceAllocator>,
		write_behind: Option<WriteBehind>,
		opened_empty: bool,
	) -> Self {
		let packed_file = (settings.storage_mode == ResourceStorageMode::Packed)
			.then(|| std::fs::File::open(base_path.join(PACKED_RESOURCES_FILE)).ok())
			.flatten();
		#[cfg(all(target_os = "windows", feature = "gpu-processing"))]
		let gdeflate_pool = {
			let concurrency = std::thread::available_parallelism()
				.map_or(4, std::num::NonZeroUsize::get)
				.min(16);
			let (tx, rx) = flume::bounded(concurrency);
			for _ in 0..concurrency {
				let _ = tx.try_send(None);
			}
			(tx, rx)
		};
		Self {
			db,
			base_path,
			storage_mode: settings.storage_mode,
			image_compression: settings.image_compression,
			packed_allocator,
			packed_file,
			opened_empty,
			next_staging_file: AtomicU64::new(0),
			unsynced_payloads: Mutex::new(Vec::new()),
			write_behind,
			#[cfg(all(target_os = "windows", feature = "gpu-processing"))]
			gdeflate_pool,
		}
	}

	fn writable_db(&self) -> Option<&redb::Database> {
		match &self.db {
			RedbDatabase::Writable(db) => Some(db),
			RedbDatabase::ReadOnly(_) => None,
		}
	}

	fn begin_read(&self) -> Result<redb::ReadTransaction, redb::TransactionError> {
		match &self.db {
			RedbDatabase::Writable(db) => db.begin_read(),
			RedbDatabase::ReadOnly(db) => db.begin_read(),
		}
	}

	/// Syncs payloads published since the last durable commit so no committed record outlives its payload on crash.
	async fn sync_payloads(&self) -> Result<(), String> {
		use utils::r#async::stream::{self, TryStreamExt as _};

		if let Some(write_behind) = &self.write_behind {
			let written = write_behind.drain().await?;
			self.unsynced_payloads.lock().unwrap().extend(written);
		}

		let mut paths = std::mem::take(&mut *self.unsynced_payloads.lock().unwrap());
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
			// Re-queue so the next durable commit retries all paths.
			self.unsynced_payloads.lock().unwrap().extend(paths);
			return Err(message);
		}
		Ok(())
	}

	/// Creates a unique staging file before returning it to a processor.
	async fn reserve_staged_file(&self, resource_id: ResourceId, size: usize) -> Result<ResourceWriter, ()> {
		self.writable_db().ok_or(())?;

		let _ = u64::try_from(size).map_err(|_| ())?;
		loop {
			let sequence = self.next_staging_file.fetch_add(1, Ordering::Relaxed);
			let path = self.base_path.join(format!(
				"{STAGED_RESOURCE_FILE_PREFIX}-{}-{}-{sequence}.tmp",
				resource_id,
				std::process::id()
			));
			// Write-only without an upfront `set_len`: on APFS/NTFS a separate ftruncate adds a blocking syscall per
			// resource without preallocating extents, while `ResourceWriter::finish` still enforces exact written size
			// and `StagedResourceFile::drop` deletes incomplete files on error.
			let file = match compio::fs::OpenOptions::new().create_new(true).write(true).open(&path).await {
				Ok(file) => file,
				Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
				Err(error) => {
					crate::file_handles::report(&error, format_args!("create the staging file '{}'", path.display()));
					return Err(());
				}
			};

			return Ok(ResourceWriter::staged_file(file, StagedResourceFile::new(path), size));
		}
	}

	/// Opens one transaction handle and reserves its packed range through the backend slot allocator.
	async fn reserve_packed_file(&self, size: usize) -> Result<(ResourceWriter, ResourceReservation), ()> {
		self.writable_db().ok_or(())?;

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

	/// Opens one reader whose byte zero is the start of the requested resource.
	async fn open_reader(
		&self,
		id: [u8; 16],
		resource: &SerializableResource,
		packed_offset: Option<u64>,
		packed_lease: Option<std::sync::Arc<()>>,
	) -> Option<MultiResourceReader> {
		let stored_size = u64::try_from(resource.stored_size()).ok()?;
		// Metadata-only resources have no payload file.
		if stored_size == 0 && !resource.encoding().is_gpu_backed() {
			return Some(Box::new(StoredResourceReader::new(
				ResourceReaderBacking::Buffer(Box::new([])),
				resource.encoding(),
				0,
			)));
		}
		if let Some(write_behind) = &self.write_behind {
			write_behind.wait_for(id).await;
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
						let blocks = read_gpu_payload_blocks(&file, file_size)
							.await
							.map_err(|message| log::error!("{message}"))
							.ok()?;
						backing = backing.with_blocks(blocks);
					}
					return Some(Box::new(StoredResourceReader::gpu(backing)));
				}
				(file, file_size, 0)
			}
			ResourceStorageMode::Packed => {
				if let Some(file) = &self.packed_file {
					let file_size = file.metadata().ok()?.len();
					let reader = StoredResourceReader::mapped(
						file,
						file_size,
						packed_offset?,
						stored_size,
						resource.size(),
						resource.encoding(),
						packed_lease,
					)
					.ok()?;
					return Some(Box::new(reader));
				}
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

	/// Reads resource metadata without opening any payload or packed-offset table.
	fn read_metadata_record(&self, id: ResourceId) -> Option<SerializableResource> {
		let read = self.begin_read().ok()?;
		let table = read.open_table(RESOURCES_TABLE).ok()?;
		table
			.get(&id)
			.ok()?
			.map(|data| crate::from_slice::<SerializableResource>(data.value()).ok())?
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

	/// Measures store files and (in packed mode) pack fragmentation; compare [`StorageUsage::payload_files`] with
	/// [`ReadStorageBackend::list`] to find orphaned payloads. Blocks on directory and metadata reads.
	pub fn usage(&self) -> Result<StorageUsage, String> {
		if let Some(write_behind) = &self.write_behind {
			write_behind.drain_blocking();
		}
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

	/// Returns all recorded bake traces (debug builds only; use [`ReadStorageBackend::read_trace`] for one ID).
	#[cfg(debug_assertions)]
	pub fn traces(&self) -> Result<Vec<(String, Vec<ResourceTraceItem>)>, String> {
		self.records(RESOURCE_TRACES_TABLE, "traces", crate::from_slice)
	}

	/// Returns stored resource references by ID (debug builds only; omits resources with none).
	#[cfg(debug_assertions)]
	pub fn references(&self) -> Result<Vec<(String, Vec<String>)>, String> {
		self.records(RESOURCE_REFERENCES_TABLE, "references", crate::from_slice)
	}

	/// Returns all stored provenance records; pass to [`stale_sources`](crate::asset::manager::stale_sources) to check freshness.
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

	/// Removes one resource when `decide` accepts its provenance record; returns `(removed, standalone_payload_path)`.
	fn remove_resource_record(
		&self,
		id: crate::ResourceId<'_>,
		decide: &mut dyn FnMut(&mut Provenance) -> bool,
	) -> Result<(bool, Option<std::path::PathBuf>), String> {
		// Hold allocator lock across metadata removal and retirement so readers cannot lease a dying slot.
		let packed_allocator = self.packed_allocator.as_ref();
		let mut allocator_state = packed_allocator.map(PackedResourceAllocator::lock_state);
		let mut write = begin_durable_write(
			self.writable_db()
				.ok_or_else(|| "Cannot delete from a read-only resources database".to_string())?,
		)
		.map_err(|_| "Failed to begin delete transaction".to_string())?;
		{
			let mut provenance = ProvenanceTables::open(&write)?;
			let mut delete = false;
			provenance.update(id.as_ref(), &mut |record| {
				delete = decide(record);
				if delete {
					record.outputs.clear();
				}
				true
			})?;
			drop(provenance);
			if !delete {
				// Kept records become durable on `persist`.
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

		let delete_error = |action: &str, error: &dyn std::fmt::Display| {
			format!(
				"Failed to {action} while deleting resource. The most likely cause is a corrupt or inaccessible resources database: {error}. Delete the resources directory and bake again."
			)
		};

		{
			let mut resources_table = write
				.open_table(RESOURCES_TABLE)
				.map_err(|error| delete_error("open the resources table", &error))?;
			let mut class_table = write
				.open_table(RESOURCE_CLASS_INDEX_TABLE)
				.map_err(|error| delete_error("open the resource class index table", &error))?;
			let mut property_table = write
				.open_table(RESOURCE_PROPERTY_INDEX_TABLE)
				.map_err(|error| delete_error("open the resource property index table", &error))?;
			let mut packed_offsets = write
				.open_table(PACKED_RESOURCE_OFFSETS_TABLE)
				.map_err(|error| delete_error("open the packed resource offsets table", &error))?;

			if let Some(existing) = resources_table
				.get(&id)
				.map_err(|error| delete_error("read the existing resource record", &error))?
			{
				let resource: SerializableResource = crate::from_slice(existing.value())
					.map_err(|error| delete_error("deserialize the stored resource record", &error))?;
				deleted_hash = Some(resource.hash());
				deleted_encoding = resource.encoding();
				if self.storage_mode == ResourceStorageMode::Packed {
					let offset = packed_offsets
						.get(&id)
						.map_err(|error| delete_error("read the packed resource offset", &error))?
						.ok_or_else(|| {
							"Stored packed resource has no offset entry. The most likely cause is a corrupt resources database. Delete the resources directory and bake again."
								.to_string()
						})?
						.value();
					let stored_size = u64::try_from(resource.stored_size())
						.map_err(|error| delete_error("convert the stored resource size", &error))?;
					deleted_range = Some(PackedRange::new(offset, stored_size));
				}
				update_resource_indexes(&mut class_table, &mut property_table, &resource, id.0, false);
			}
			resources_table
				.remove(&id)
				.map_err(|error| delete_error("remove the resource record", &error))?;
			packed_offsets
				.remove(&id)
				.map_err(|error| delete_error("remove the packed offset entry", &error))?;
			for table in RECORD_TABLES {
				let mut record_table = write
					.open_table(table)
					.map_err(|error| delete_error("open a resource record table", &error))?;
				record_table
					.remove(&id)
					.map_err(|error| delete_error("remove a resource record entry", &error))?;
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

		let payload_path = (self.storage_mode == ResourceStorageMode::Files)
			.then(|| deleted_hash.map(|hash| resource_payload_path(&self.base_path, id.0, hash, deleted_encoding)))
			.flatten();
		Ok((true, payload_path))
	}

	/// Clears backend tables in one transaction and retires every live packed range.
	fn clear_metadata(&self) -> Result<(), String> {
		let packed_allocator = self.packed_allocator.as_ref();
		let mut allocator_state = packed_allocator.map(PackedResourceAllocator::lock_state);
		let write = begin_durable_write(self.writable_db().ok_or_else(|| {
			"Cannot clear a read-only resources database. The most likely cause is that the backend was opened with `ReDBStorageBackend::open_read_only`."
				.to_string()
		})?)
		.map_err(|error| resource_clear_error("begin the resource clear transaction", error))?;
		let mut retired_ranges = Vec::new();

		{
			let mut resources_table = write
				.open_table(RESOURCES_TABLE)
				.map_err(|error| resource_clear_error("open the resources table", error))?;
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

			clear_table(&mut resources_table, "the resources table")?;
			clear_table(&mut packed_offsets, "the packed resource offsets")?;
			open_and_clear(&write, RESOURCE_CLASS_INDEX_TABLE, "the resource class index")?;
			open_and_clear(&write, RESOURCE_PROPERTY_INDEX_TABLE, "the resource property index")?;
			open_and_clear(&write, RESOURCE_OUTPUTS_TABLE, "the resource outputs")?;
			for table in RECORD_TABLES {
				use redb::TableHandle as _;

				open_and_clear(&write, table, &format!("the {} table", table.name()))?;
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

		let start_key = cursor.filter(|cursor| *cursor > prefix).unwrap_or(prefix);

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
			// Only the last item on a full page can become the continuation cursor.
			if items.len() == query.limit {
				last_key = Some(key.to_vec());
			}
		}

		Ok(QueryPage {
			items,
			cursor: if has_more { last_key.map(QueryCursor::new) } else { None },
		})
	}
}

impl ReadStorageBackend for ReDBStorageBackend {
	fn list(&self) -> BoxedFuture<'_, Result<Vec<SerializableResource>, String>> {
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

	fn read<'a>(&'a self, id: crate::ResourceId<'a>) -> BoxedFuture<'a, Option<(SerializableResource, MultiResourceReader)>> {
		Box::pin(self.read_resource(ResourceId::from(id.as_ref())))
	}

	fn read_metadata<'a>(&'a self, id: crate::ResourceId<'a>) -> BoxedFuture<'a, Option<SerializableResource>> {
		let id = ResourceId::from(id.as_ref());
		r#async::future(async move { self.read_metadata_record(id) })
	}

	fn query(
		&self,
		query: Query,
	) -> BoxedFuture<'_, Result<QueryPage<(SerializableResource, MultiResourceReader)>, QueryError>> {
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

	fn query_metadata(&self, query: Query) -> BoxedFuture<'_, Result<QueryPage<SerializableResource>, QueryError>> {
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
			let read = self.begin_read().map_err(|_| QueryError::StorageFailure)?;
			let table = read.open_table(RESOURCES_TABLE).map_err(|_| QueryError::StorageFailure)?;
			let mut items = Vec::with_capacity(page.items.len());
			for resource_key in page.items {
				let serialized = table
					.get(&ResourceId(resource_key))
					.map_err(|_| QueryError::StorageFailure)?
					.ok_or(QueryError::StorageFailure)?;
				items.push(crate::from_slice(serialized.value()).map_err(|_| QueryError::StorageFailure)?);
			}

			Ok(QueryPage {
				items,
				cursor: page.cursor,
			})
		})
	}

	fn read_provenance_without_outputs(&self, id: crate::ResourceId<'_>) -> Result<Option<Provenance>, String> {
		let read = self.begin_read().map_err(|error| provenance_error("read", &error))?;
		let table = match read.open_table(RESOURCE_PROVENANCE_TABLE) {
			Ok(table) => table,
			Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
			Err(error) => return Err(provenance_error("read", &error)),
		};
		let key = ResourceId::from(id.as_ref());
		let Some(record) = table.get(&key).map_err(|error| provenance_error("read", &error))? else {
			return Ok(None);
		};
		let (_, provenance) = decode_provenance(record.value())?;
		Ok(Some(provenance))
	}

	fn read_provenance(&self, id: crate::ResourceId<'_>) -> Result<Option<Provenance>, String> {
		let read = self.begin_read().map_err(|error| provenance_error("read", &error))?;
		let table = match read.open_table(RESOURCE_PROVENANCE_TABLE) {
			Ok(table) => table,
			// A store written before any bake recorded provenance has no table yet.
			Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
			Err(error) => return Err(provenance_error("read", &error)),
		};
		let key = ResourceId::from(id.as_ref());
		let Some(record) = table.get(&key).map_err(|error| provenance_error("read", &error))? else {
			return Ok(None);
		};

		let (_, mut provenance) = decode_provenance(record.value())?;
		let outputs = read
			.open_table(RESOURCE_OUTPUTS_TABLE)
			.map_err(|error| provenance_error("read", &error))?;
		provenance.outputs = read_outputs(&outputs, key)?;
		Ok(Some(provenance))
	}

	#[cfg(debug_assertions)]
	fn read_trace<'a>(&'a self, id: crate::ResourceId<'a>) -> BoxedFuture<'a, Result<Vec<ResourceTraceItem>, String>> {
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
	fn clear(&self) -> BoxedFuture<'_, Result<(), String>> {
		Box::pin(async {
			if let Some(write_behind) = &self.write_behind {
				let _ = write_behind.drain().await;
			}
			let payload_paths = if self.storage_mode == ResourceStorageMode::Files {
				discover_resource_payload_paths(self.base_path.clone()).await?
			} else {
				Vec::new()
			};

			self.clear_metadata()?;

			for payload_path in payload_paths {
				if let Err(error) = compio::fs::remove_file(&payload_path).await
					&& error.kind() != std::io::ErrorKind::NotFound
				{
					return Err(format!(
						"Failed to clear resource payload '{}'. The most likely cause is that the resource directory is not writable. Error: {error}",
						payload_path.display()
					));
				}
			}

			Ok(())
		})
	}

	fn delete<'a>(
		&'a self,
		id: crate::ResourceId<'a>,
		decide: &'a mut dyn FnMut(&mut Provenance) -> bool,
	) -> BoxedFuture<'a, Result<bool, String>> {
		Box::pin(async move {
			// The delete commits durably, which also makes every deferred commit before it durable.
			self.sync_payloads().await?;
			let (deleted, payload_path) = self.remove_resource_record(id, decide)?;
			if let Some(payload_path) = payload_path {
				let _ = remove_file(payload_path);
			}

			Ok(deleted)
		})
	}

	fn cpu_compression_policy(&self, resource: &ProcessedAsset) -> ResourceCompressionPolicy {
		if is_gpu_texture(self.image_compression, resource.class(), resource.serialized_metadata()) {
			ResourceCompressionPolicy::Disabled
		} else {
			resource.compression_policy()
		}
	}

	fn store_in<'a>(
		&'a self,
		resource: ProcessedAsset,
		data: &'a [u8],
		allocator: &'a dyn std::alloc::Allocator,
	) -> BoxedFuture<'a, Result<SerializableResource, ()>> {
		#[cfg(all(target_os = "windows", feature = "gpu-processing"))]
		if self.storage_mode == ResourceStorageMode::Files
			&& self.payload_encoding_for(&resource, ResourcePayloadEncoding::Raw)
				== ResourcePayloadEncoding::DirectStorageGDeflate
		{
			return Box::pin(self.store_direct_storage_bytes(resource, data.to_vec(), allocator));
		}

		Box::pin(async move {
			let (payload, decoded_size, hash, raw_encoding) = match crate::resource::compression::prepare(
				data,
				resource.streams.as_deref(),
				self.cpu_compression_policy(&resource),
			) {
				Some(prepared) => (
					prepared.bytes,
					prepared.decoded_size,
					prepared.decoded_hash,
					ResourcePayloadEncoding::Cpu,
				),
				None => (
					data.to_vec(),
					data.len(),
					crate::resource::compression::payload_hash(data),
					ResourcePayloadEncoding::Raw,
				),
			};
			self.store_prepared(resource, payload, decoded_size, hash, raw_encoding, allocator)
				.await
		})
	}

	fn store_owned_vec_in<'a>(
		&'a self,
		resource: ProcessedAsset,
		data: Vec<u8>,
		allocator: &'a dyn std::alloc::Allocator,
	) -> BoxedFuture<'a, Result<SerializableResource, ()>> {
		#[cfg(all(target_os = "windows", feature = "gpu-processing"))]
		if self.storage_mode == ResourceStorageMode::Files
			&& self.payload_encoding_for(&resource, ResourcePayloadEncoding::Raw)
				== ResourcePayloadEncoding::DirectStorageGDeflate
		{
			return Box::pin(self.store_direct_storage_bytes(resource, data, allocator));
		}

		Box::pin(async move {
			let (payload, decoded_size, hash, raw_encoding) = match crate::resource::compression::prepare(
				&data,
				resource.streams.as_deref(),
				self.cpu_compression_policy(&resource),
			) {
				Some(prepared) => (
					prepared.bytes,
					prepared.decoded_size,
					prepared.decoded_hash,
					ResourcePayloadEncoding::Cpu,
				),
				None => {
					let decoded_size = data.len();
					let hash = crate::resource::compression::payload_hash(&data);
					(data, decoded_size, hash, ResourcePayloadEncoding::Raw)
				}
			};
			self.store_prepared(resource, payload, decoded_size, hash, raw_encoding, allocator)
				.await
		})
	}

	fn begin_resource<'a>(
		&'a self,
		id: crate::ResourceId<'_>,
		size: usize,
	) -> BoxedFuture<'a, Result<ResourceTransaction<'a>, ()>> {
		let resource_id = ResourceId::from(id.as_ref());
		Box::pin(async move {
			let (writer, reservation) = match self.storage_mode {
				ResourceStorageMode::Files if size == 0 => {
					self.writable_db().ok_or(())?;
					(ResourceWriter::memory(0)?, None)
				}
				ResourceStorageMode::Files => (self.reserve_staged_file(resource_id, size).await?, None),
				ResourceStorageMode::Packed => {
					let (writer, reservation) = self.reserve_packed_file(size).await?;
					(writer, Some(reservation))
				}
			};

			Ok(ResourceTransaction::new(self, resource_id, reservation, writer))
		})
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
		let mut write = self
			.writable_db()
			.ok_or_else(|| {
				"Cannot write provenance to a read-only resources database. The most likely cause is that the backend was opened with `ReDBStorageBackend::open_read_only`. Open it with `ReDBStorageBackend::new_writable`."
					.to_string()
			})?
			.begin_write()
			.map_err(|error| provenance_error("write", &error))?;
		// Made durable on `persist`.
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
		let mut write = self
			.writable_db()
			.ok_or_else(|| "Cannot write traces to a read-only resources database".to_string())?
			.begin_write()
			.map_err(|_| "Failed to begin resource trace write".to_string())?;
		// Made durable on `persist`.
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
				// Keep the ID with the trace since failed bakes have no resource record.
				let serialized = crate::to_vec(&(id.to_string(), items.to_vec()))
					.map_err(|_| "Failed to serialize resource trace".to_string())?;
				table
					.insert(&key, serialized.as_slice())
					.map_err(|_| "Failed to store resource trace".to_string())?;
			}
		}

		write.commit().map_err(|_| "Failed to commit resource trace".to_string())
	}

	/// Syncs payloads and flushes all deferred commits in one durable commit.
	fn persist(&self) -> BoxedFuture<'_, Result<(), String>> {
		Box::pin(async {
			let Some(db) = self.writable_db() else {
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
		})
	}
}

impl ResourceTransactionCommit for ReDBStorageBackend {
	fn abort_resource(&self, reservation: ResourceReservation) {
		if let Some(allocator) = &self.packed_allocator {
			allocator.abort(PackedRange::new(reservation.offset, reservation.size));
		}
	}

	/// Publishes payloads and metadata in one deferred write after staging/serializing outside the write lock.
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
					match encoding {
						ResourcePayloadEncoding::MetalIoLz4 | ResourcePayloadEncoding::DirectStorageGDeflate => {
							let written = output.persist_compressed_file(&destination, encoding, &resource)?;
							self.unsynced_payloads.lock().unwrap().push(destination);
							written
						}
						ResourcePayloadEncoding::Raw | ResourcePayloadEncoding::Cpu if prepared_stored_size == 0 => 0,
						ResourcePayloadEncoding::Raw | ResourcePayloadEncoding::Cpu => {
							output.persist_staged_file(&destination)?;
							self.unsynced_payloads.lock().unwrap().push(destination);
							prepared_stored_size
						}
					}
				}
				ResourceStorageMode::Packed => {
					if packed_range.is_none() || encoding.is_gpu_backed() {
						return Err(());
					}
					output.finish_reserved_file()?;
					prepared_stored_size
				}
			};
			prepared.push(PreparedMetadataRecord::new(
				resource_id,
				packed_range,
				producer,
				resource,
				hash,
				size,
				stored_size,
				encoding,
				allocator,
			)?);
		}

		self.commit_prepared_metadata(prepared)
	}
}

/// The `PreparedMetadataRecord` struct holds one serialized resource record ready for a single Redb write transaction.
struct PreparedMetadataRecord<S> {
	resource_id: ResourceId,
	packed_range: Option<PackedRange>,
	producer: Option<String>,
	#[cfg(debug_assertions)]
	references: Option<Vec<u8>>,
	resource: SerializableResource,
	serialized: S,
}

impl<'a> PreparedMetadataRecord<Vec<u8, &'a dyn std::alloc::Allocator>> {
	/// Serializes one resource's metadata and debug references outside the Redb write lock.
	#[expect(clippy::too_many_arguments, reason = "Groups the finalized fields of one metadata record.")]
	fn new(
		resource_id: ResourceId,
		packed_range: Option<PackedRange>,
		producer: Option<String>,
		resource: ProcessedAsset,
		hash: u64,
		size: usize,
		stored_size: usize,
		encoding: ResourcePayloadEncoding,
		allocator: &'a dyn std::alloc::Allocator,
	) -> Result<Self, ()> {
		#[cfg(debug_assertions)]
		let references = (!resource.references().is_empty())
			.then(|| crate::to_vec(&(resource.id().to_string(), resource.references().to_vec())))
			.transpose()
			.map_err(|_| ())?;
		let resource = resource.into_serializable(hash, size, stored_size, encoding);
		let serialized = crate::to_vec_in(&resource, allocator).map_err(|_| ())?;
		Ok(Self {
			resource_id,
			packed_range,
			producer,
			#[cfg(debug_assertions)]
			references,
			resource,
			serialized,
		})
	}
}

impl ReDBStorageBackend {
	/// Encodes an in-memory texture payload directly to a DirectStorage GDeflate file on a blocking worker,
	/// skipping the uncompressed staging file round-trip and reusing single-threaded GDeflate codecs across calls.
	#[cfg(all(target_os = "windows", feature = "gpu-processing"))]
	async fn store_direct_storage_bytes(
		&self,
		mut resource: ProcessedAsset,
		data: Vec<u8>,
		allocator: &dyn std::alloc::Allocator,
	) -> Result<SerializableResource, ()> {
		self.writable_db().ok_or(())?;
		let resource_id = ResourceId::from(resource.id());
		let image = crate::from_slice::<crate::resources::image::Image>(resource.serialized_metadata()).map_err(|_| ())?;
		let streams = resource.streams.clone();
		let base_path = self.base_path.clone();
		let sequence = self.next_staging_file.fetch_add(1, Ordering::Relaxed);
		let size = data.len();

		/// Returns a pooled GDeflate permit (and its codec when available) even if the async store is cancelled or fails.
		struct GDeflatePermit<'a> {
			tx: &'a flume::Sender<Option<ghi::io::GDeflateEncoder>>,
			encoder: Option<ghi::io::GDeflateEncoder>,
		}
		impl Drop for GDeflatePermit<'_> {
			fn drop(&mut self) {
				let _ = self.tx.try_send(self.encoder.take());
			}
		}

		// Acquire a bounded concurrency permit asynchronously so GDeflate offloads never flood Compio's blocking pool.
		let encoder = self.gdeflate_pool.1.recv_async().await.map_err(|_| ())?;
		let mut permit = GDeflatePermit {
			tx: &self.gdeflate_pool.0,
			encoder: None,
		};
		let encoded = r#async::offload(
			move || -> Result<(u64, usize, std::path::PathBuf, Option<ghi::io::GDeflateEncoder>), ()> {
				let hash = crate::resource::compression::payload_hash(&data);
				let destination = resource_payload_path(
					&base_path,
					resource_id.0,
					hash,
					ResourcePayloadEncoding::DirectStorageGDeflate,
				);
				if let Ok(metadata) = std::fs::metadata(&destination) {
					let stored_size = usize::try_from(metadata.len()).map_err(|_| ())?;
					return Ok((hash, stored_size, destination, encoder));
				}

				let encoder = match encoder {
					Some(encoder) => encoder,
					None => ghi::io::GDeflateEncoder::with_threads(1).map_err(|error| {
						log::error!("{error}");
					})?,
				};

				let staging_path = base_path.join(format!(
					"{STAGED_RESOURCE_FILE_PREFIX}-{resource_id}-{}-{sequence}.compressed",
					std::process::id()
				));
				let written_bytes = match crate::resource::gpu_payload::write_direct_storage_payload_with_encoder(
					&staging_path,
					&image,
					streams.as_deref(),
					&data,
					&encoder,
				) {
					Ok(written) => written,
					Err(message) => {
						log::error!("{message}");
						let _ = std::fs::remove_file(&staging_path);
						return Err(());
					}
				};

				let stored_size = match std::fs::rename(&staging_path, &destination) {
					Ok(()) => usize::try_from(written_bytes).map_err(|_| ())?,
					Err(_) => match std::fs::metadata(&destination) {
						Ok(metadata) => {
							let _ = std::fs::remove_file(&staging_path);
							usize::try_from(metadata.len()).map_err(|_| ())?
						}
						Err(_) => {
							let _ = std::fs::remove_file(&staging_path);
							return Err(());
						}
					},
				};
				Ok((hash, stored_size, destination, Some(encoder)))
			},
		)
		.await
		.map_err(|error| {
			error.resume_unwind();
		})??;

		let (hash, stored_size, destination, encoder) = encoded;
		permit.encoder = encoder;
		drop(permit);
		self.unsynced_payloads.lock().unwrap().push(destination);

		let producer = resource.take_producer();
		let record = PreparedMetadataRecord::new(
			resource_id,
			None,
			producer,
			resource,
			hash,
			size,
			stored_size,
			ResourcePayloadEncoding::DirectStorageGDeflate,
			allocator,
		)?;
		let mut committed = self.commit_prepared_metadata(vec![record])?;
		committed.pop().ok_or(())
	}

	/// Routes a prepared payload through the bounded background writer when possible, or falls back to a direct
	/// staging transaction for GPU-backed encodings (such as Metal I/O LZ4).
	async fn store_prepared(
		&self,
		resource: ProcessedAsset,
		payload: Vec<u8>,
		decoded_size: usize,
		hash: u64,
		raw_encoding: ResourcePayloadEncoding,
		allocator: &dyn std::alloc::Allocator,
	) -> Result<SerializableResource, ()> {
		let encoding = self.payload_encoding_for(&resource, raw_encoding);
		if !encoding.is_gpu_backed() && self.write_behind.is_some() {
			return self
				.store_via_write_behind(resource, payload, decoded_size, hash, encoding, allocator)
				.await;
		}
		let id = crate::ResourceId::new(resource.id());
		let mut transaction = self.begin_resource(id, payload.len()).await?;
		if raw_encoding == ResourcePayloadEncoding::Cpu {
			transaction = transaction.with_compressed_payload(decoded_size, hash);
		}
		let compio::buf::BufResult(result, _) = compio::io::AsyncWriteExt::write_all(&mut transaction, payload).await;
		result.map_err(|_| ())?;
		transaction.commit(resource, allocator).await
	}

	/// Enqueues an already-prepared payload onto the bounded background writer and publishes its metadata immediately so
	/// CPU/GPU asset workers keep baking while slow storage drains in parallel.
	async fn store_via_write_behind(
		&self,
		mut resource: ProcessedAsset,
		payload: Vec<u8>,
		decoded_size: usize,
		hash: u64,
		encoding: ResourcePayloadEncoding,
		allocator: &dyn std::alloc::Allocator,
	) -> Result<SerializableResource, ()> {
		self.writable_db().ok_or(())?;
		let write_behind = self.write_behind.as_ref().ok_or(())?;
		let resource_id = ResourceId::from(resource.id());
		let stored_size = payload.len();

		let packed_range = match self.storage_mode {
			ResourceStorageMode::Files => {
				if stored_size > 0 {
					let sequence = self.next_staging_file.fetch_add(1, Ordering::Relaxed);
					let staging_path = self.base_path.join(format!(
						"{STAGED_RESOURCE_FILE_PREFIX}-{resource_id}-{}-{sequence}.tmp",
						std::process::id()
					));
					let destination = resource_payload_path(&self.base_path, resource_id.0, hash, encoding);
					write_behind
						.enqueue_file(resource_id.0, staging_path, destination, payload)
						.await?;
				}
				None
			}
			ResourceStorageMode::Packed => {
				let packed_allocator = self.packed_allocator.as_ref().ok_or(())?;
				let range = packed_allocator
					.reserve(u64::try_from(stored_size).map_err(|_| ())?)
					.map_err(|error| log::error!("{error}"))?;
				if stored_size > 0
					&& write_behind
						.enqueue_packed(resource_id.0, range.offset, payload)
						.await
						.is_err()
				{
					packed_allocator.abort(range);
					return Err(());
				}
				Some(range)
			}
		};

		let producer = resource.take_producer();
		let record = PreparedMetadataRecord::new(
			resource_id,
			packed_range,
			producer,
			resource,
			hash,
			decoded_size,
			stored_size,
			encoding,
			allocator,
		);
		let record = match record {
			Ok(record) => record,
			Err(()) => {
				if let (Some(allocator), Some(range)) = (&self.packed_allocator, packed_range) {
					allocator.abort(range);
				}
				return Err(());
			}
		};
		match self.commit_prepared_metadata(vec![record]) {
			Ok(mut committed) => committed.pop().ok_or(()),
			Err(()) => {
				if let (Some(allocator), Some(range)) = (&self.packed_allocator, packed_range) {
					allocator.abort(range);
				}
				Err(())
			}
		}
	}

	/// Publishes prepared resource metadata, indexes, packed offsets, and provenance links in one deferred write.
	fn commit_prepared_metadata<S: AsRef<[u8]>>(
		&self,
		prepared: Vec<PreparedMetadataRecord<S>>,
	) -> Result<Vec<SerializableResource>, ()> {
		let packed_allocator = self.packed_allocator.as_ref();
		let mut allocator_state = packed_allocator.map(PackedResourceAllocator::lock_state);

		let mut write = self.writable_db().ok_or(())?.begin_write().map_err(|_| ())?;
		// Deferred durability avoids per-batch fsyncs; `persist` flushes durably at bake end.
		write.set_durability(redb::Durability::None).map_err(|_| ())?;

		let mut replaced_ranges = Vec::new();
		{
			let mut resources_table = write.open_table(RESOURCES_TABLE).map_err(|_| ())?;
			let mut class_table = write.open_table(RESOURCE_CLASS_INDEX_TABLE).map_err(|_| ())?;
			let mut property_table = write.open_table(RESOURCE_PROPERTY_INDEX_TABLE).map_err(|_| ())?;
			let mut packed_offsets = write.open_table(PACKED_RESOURCE_OFFSETS_TABLE).map_err(|_| ())?;
			#[cfg(debug_assertions)]
			let mut references_table = write.open_table(RESOURCE_REFERENCES_TABLE).map_err(|_| ())?;
			let mut provenance = None;

			for record in &prepared {
				let resource_id = &record.resource_id;
				let mut replaced_range = None;
				if let Some(existing) = resources_table.get(resource_id).map_err(|_| ())? {
					let existing = crate::archived_from_slice::<SerializableResource>(existing.value()).map_err(|_| ())?;
					if self.storage_mode == ResourceStorageMode::Packed {
						let offset = packed_offsets.get(resource_id).map_err(|_| ())?.ok_or(())?.value();
						replaced_range = Some(PackedRange::new(offset, u64::from(existing.stored_size.to_native())));
					}
					remove_archived_indexes(&mut class_table, &mut property_table, existing, resource_id.0);
				}
				replaced_ranges.push(replaced_range);

				resources_table
					.insert(resource_id, record.serialized.as_ref())
					.map_err(|_| ())?;
				if let Some(range) = record.packed_range {
					packed_offsets.insert(resource_id, range.offset).map_err(|_| ())?;
				} else {
					let _ = packed_offsets.remove(resource_id);
				}
				update_resource_indexes(&mut class_table, &mut property_table, &record.resource, resource_id.0, true);

				if let Some(producer) = &record.producer {
					let tables = match provenance.as_mut() {
						Some(tables) => tables,
						None => provenance.insert(ProvenanceTables::open(&write).map_err(|error| log::warn!("{error}"))?),
					};
					tables
						.tie(record.resource.id(), producer)
						.map_err(|error| log::warn!("{error}"))?;
				}

				#[cfg(debug_assertions)]
				match &record.references {
					Some(references) => {
						references_table.insert(resource_id, references.as_slice()).map_err(|_| ())?;
					}
					None => {
						references_table.remove(resource_id).map_err(|_| ())?;
					}
				}
			}
		}
		write.commit().map_err(|_| ())?;
		if let Some(state) = allocator_state.as_mut() {
			for (record, replaced_range) in prepared.iter().zip(replaced_ranges) {
				if let Some(packed_range) = record.packed_range {
					state.publish(packed_range, replaced_range);
				}
			}
		}
		drop(allocator_state);
		if let Some(allocator) = packed_allocator {
			allocator.warn_if_fragmented();
		}

		// File mode keeps replaced content-addressed files so concurrent readers still open old metadata.
		Ok(prepared.into_iter().map(|record| record.resource).collect())
	}
}

/// Disk usage of a resource store, returned by [`ReDBStorageBackend::usage`].
#[derive(Clone, Debug, Default)]
pub struct StorageUsage {
	pub database_size: u64,
	pub payload_files: Vec<PayloadFile>,
	/// Count and total bytes of leftover staging files.
	pub staging_files: (usize, u64),
	/// Pack size and free space in packed mode, or `None` in files mode.
	pub pack: Option<PackedFragmentation>,
}

/// Metadata parsed from a payload file name; matches a resource when UID, [`SerializableResource::hash`], and
/// [`SerializableResource::encoding`] all match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PayloadFile {
	pub uid: ResourceId,
	pub hash: u64,
	pub encoding: ResourcePayloadEncoding,
	pub size: u64,
}

/// Selects how one resource store persists binary payloads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "beld", derive(clap::ValueEnum))]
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

/// Native GPU I/O texture compression policy; selects the final [`ResourcePayloadEncoding`] in file mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "beld", derive(clap::ValueEnum))]
pub enum ResourceGpuCompressionPolicy {
	#[default]
	#[cfg_attr(feature = "beld", value(name = "none"))]
	Disabled,
	/// Metal I/O LZ4, which macOS decodes while streaming textures to the GPU.
	MetalIoLz4,
	/// DirectStorage GDeflate, which Windows decompresses on the GPU while streaming textures.
	#[cfg_attr(feature = "beld", value(name = "dstorage-gdeflate"))]
	DirectStorageGDeflate,
}

impl ResourceGpuCompressionPolicy {
	/// Returns the native GPU image compression supported by this build; [`ReDBStorageBackend::new_writable`] rejects others.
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

/// Store-wide payload layout and native texture compression settings.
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

/// Reads and validates persisted store-wide settings from a read transaction.
fn read_persisted_settings(
	read: &redb::ReadTransaction,
	base_path: &Path,
) -> Result<ResourceStorageSettings, ResourceStoreOpenError> {
	let table = read
		.open_table(STORE_CONFIGURATION_TABLE)
		.map_err(|error| store_open_error(base_path, "read the store configuration", error))?;
	let (storage_mode, image_compression) = read_configuration(&table, base_path)?;
	let storage_mode = storage_mode.ok_or_else(|| ResourceStoreOpenError::Corrupt {
		path: base_path.to_path_buf(),
		detail: "the persisted payload storage mode is missing".to_string(),
	})?;
	let settings = ResourceStorageSettings {
		storage_mode,
		image_compression,
	};
	settings.validate().map_err(|reason| ResourceStoreOpenError::Incompatible {
		path: base_path.to_path_buf(),
		reason,
	})?;
	Ok(settings)
}

/// Reads the optional payload storage mode and image compression from the configuration table.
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

fn io_open_error(base_path: &Path, action: &'static str) -> impl FnOnce(std::io::Error) -> ResourceStoreOpenError {
	let path = base_path.to_path_buf();
	move |source| ResourceStoreOpenError::Io { path, action, source }
}

/// Writes one cache-owner signature beside the resource database.
fn write_resource_cache_signature(
	base_path: &Path,
	signature_file: &str,
	signature: &str,
) -> Result<(), ResourceStoreOpenError> {
	std::fs::write(base_path.join(signature_file), signature)
		.map_err(io_open_error(base_path, "write the resource-management signature"))
}

/// Resets an incompatible store directory (debug builds only).
fn reset_resource_cache(base_path: &Path) -> Result<(), ResourceStoreOpenError> {
	std::fs::remove_dir_all(base_path).map_err(io_open_error(base_path, "delete the stale resources directory"))?;
	create_resources_directory(base_path)
}

fn create_resources_directory(base_path: &Path) -> Result<(), ResourceStoreOpenError> {
	std::fs::create_dir_all(base_path).map_err(io_open_error(base_path, "create the resources directory"))
}

/// Synchronizes the resource-management signature marker; resets stale stores in debug and rejects them in release.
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

/// Maps a redb open failure to [`ResourceStoreOpenError`]; `action` completes `"could not ..."` for I/O errors.
fn store_open_error(base_path: &Path, action: &'static str, error: impl Into<redb::Error>) -> ResourceStoreOpenError {
	let path = base_path.to_path_buf();
	match error.into() {
		redb::Error::DatabaseAlreadyOpen => ResourceStoreOpenError::InUse { path },
		redb::Error::Io(source) if source.kind() == std::io::ErrorKind::InvalidData => ResourceStoreOpenError::Corrupt {
			path,
			detail: source.to_string(),
		},
		redb::Error::Io(source) => ResourceStoreOpenError::Io { path, action, source },
		error => ResourceStoreOpenError::Corrupt {
			path,
			detail: error.to_string(),
		},
	}
}

/// Begins a durable write with quick-repair enabled so crash recovery avoids full-database scans.
fn begin_durable_write(db: &redb::Database) -> Result<redb::WriteTransaction, redb::TransactionError> {
	let mut write = db.begin_write()?;
	write.set_quick_repair(true);
	Ok(write)
}

fn clear_table<K: redb::Key + 'static, V: redb::Value + 'static>(
	table: &mut redb::Table<'_, K, V>,
	label: &str,
) -> Result<(), String> {
	table
		.retain(|_, _| false)
		.map_err(|error| resource_clear_error(&format!("clear {label}"), error))
}

fn open_and_clear<K: redb::Key + 'static, V: redb::Value + 'static>(
	write: &redb::WriteTransaction,
	definition: redb::TableDefinition<'_, K, V>,
	label: &str,
) -> Result<(), String> {
	let mut table = write
		.open_table(definition)
		.map_err(|error| resource_clear_error(&format!("open {label}"), error))?;
	clear_table(&mut table, label)
}

/// Keeps the provenance records and bake-outputs tables in sync within one write transaction.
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

fn update_indexes<'a>(
	class_table: &mut redb::Table<&[u8], [u8; 16]>,
	property_table: &mut redb::Table<&[u8], [u8; 16]>,
	class: &str,
	properties: impl IntoIterator<Item = (&'a str, &'a str)>,
	resource_key: [u8; 16],
	insert: bool,
) {
	let apply = |table: &mut redb::Table<&[u8], [u8; 16]>, key: &[u8]| {
		if insert {
			table.insert(key, resource_key).unwrap();
		} else {
			let _ = table.remove(key);
		}
	};
	apply(class_table, &class_index_key(class, resource_key));
	for (name, value) in properties {
		apply(property_table, &property_index_key(class, name, value, resource_key));
	}
}

fn update_resource_indexes(
	class_table: &mut redb::Table<&[u8], [u8; 16]>,
	property_table: &mut redb::Table<&[u8], [u8; 16]>,
	resource: &SerializableResource,
	resource_key: [u8; 16],
	insert: bool,
) {
	let properties = resource
		.queryable_properties
		.iter()
		.filter_map(|QueryableProperty { name, value }| extract_string(value).map(|value| (name.as_str(), value)));
	update_indexes(class_table, property_table, &resource.class, properties, resource_key, insert);
}

/// Removes index rows for an archived resource without deserializing it.
fn remove_archived_indexes(
	class_table: &mut redb::Table<&[u8], [u8; 16]>,
	property_table: &mut redb::Table<&[u8], [u8; 16]>,
	resource: &crate::ArchivedSerializableResource,
	resource_key: [u8; 16],
) {
	use crate::resource::model::ArchivedQueryableValue;

	let properties = resource.queryable_properties.iter().map(|property| {
		let value = match &property.value {
			ArchivedQueryableValue::String(value) => value.as_str(),
		};
		(property.name.as_str(), value)
	});
	update_indexes(
		class_table,
		property_table,
		resource.class.as_str(),
		properties,
		resource_key,
		false,
	);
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
/// Stores `(id, Provenance)` per resource UID.
const RESOURCE_PROVENANCE_TABLE: redb::TableDefinition<[u8; 16], &[u8]> = redb::TableDefinition::new("resource-provenance");
/// Per-UID record tables cleared/deleted alongside `RESOURCES_TABLE`.
#[cfg(debug_assertions)]
const RECORD_TABLES: [redb::TableDefinition<[u8; 16], &[u8]>; 3] =
	[RESOURCE_PROVENANCE_TABLE, RESOURCE_TRACES_TABLE, RESOURCE_REFERENCES_TABLE];
#[cfg(not(debug_assertions))]
const RECORD_TABLES: [redb::TableDefinition<[u8; 16], &[u8]>; 1] = [RESOURCE_PROVENANCE_TABLE];

/// Per-output rows `(producer_uid || output_uid) -> output_id` so appending outputs stays O(1).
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

/// Bounded concurrent payload syncs per flush to hide open/close latency without saturating the blocking pool.
const PAYLOAD_SYNCS_IN_FLIGHT: usize = 16;

/// Syncs one payload file; uses compio's `fsync` on Apple so the following durable commit flushes the drive cache once.
async fn sync_payload(path: &std::path::Path) -> std::io::Result<()> {
	// Windows requires a writable handle to flush.
	let file = match compio::fs::OpenOptions::new().write(true).open(path).await {
		Ok(file) => file,
		// Replaced or deleted after publishing.
		Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
		Err(error) => return Err(error),
	};
	file.sync_data().await?;
	file.close().await
}

use std::{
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
	ResourceWriter, StagedResourceFile, WriteStorageBackend, WrittenResource,
};
#[cfg(debug_assertions)]
use crate::ResourceTraceItem;
use crate::{
	ProcessedAsset, QueryableProperty, QueryableValue, SerializableResource,
	asset::Provenance,
	r#async::{self, BoxedFuture, File as AsyncFile},
	resource::{
		ResourceCompressionPolicy, ResourceGpuBacking, ResourceId, ResourcePayloadEncoding, ResourceReaderBacking,
		reader::StoredResourceReader, resource_handler::MultiResourceReader,
	},
};
