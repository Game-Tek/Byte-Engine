#![feature(allocator_api)]

use resource_management::{
	Model, ProcessedAsset, ResourceId, SerializableResource,
	resource::{
		self, ReDBStorageBackend, ReadStorageBackend as _, ResourceCompressionPolicy, ResourcePayloadEncoding,
		ResourceStorageMode, ResourceStoreOpenError, WriteStorageBackend as _,
	},
};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct StoredFixture;

impl Model for StoredFixture {
	fn get_class() -> &'static str {
		"StoredFixture"
	}
}

struct TempStore(std::path::PathBuf);

impl TempStore {
	/// Names a store that doesn't exist yet, inside an empty folder of its own. Creating that folder fails when it
	/// exists, so trying again with a new timestamp gives each store its own folder without a shared counter.
	fn new() -> Self {
		loop {
			let nanos = std::time::SystemTime::now()
				.duration_since(std::time::UNIX_EPOCH)
				.unwrap()
				.as_nanos();
			let folder = std::env::temp_dir().join(format!(
				"byte-engine-packed-resource-store-{}-{nanos}",
				std::process::id()
			));
			match std::fs::create_dir(&folder) {
				Ok(()) => return Self(folder.join("store")),
				Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
				Err(error) => {
					panic!("Failed to create a test folder: {error}. The most likely cause is an unwritable temp directory.")
				}
			}
		}
	}

	fn path(&self) -> &std::path::Path {
		&self.0
	}

	fn join(&self, name: &str) -> std::path::PathBuf {
		self.0.join(name)
	}

	fn try_open_writable(&self, mode: Option<ResourceStorageMode>) -> Result<ReDBStorageBackend, ResourceStoreOpenError> {
		ReDBStorageBackend::new_writable(self.0.clone(), mode, None)
	}

	fn open_writable(&self, mode: Option<ResourceStorageMode>) -> ReDBStorageBackend {
		self.try_open_writable(mode).unwrap()
	}

	fn try_open_read_only(&self) -> Result<ReDBStorageBackend, ResourceStoreOpenError> {
		ReDBStorageBackend::open_read_only(self.0.clone())
	}

	fn open_read_only(&self) -> ReDBStorageBackend {
		self.try_open_read_only().unwrap()
	}

	fn payload_files(&self) -> Vec<std::path::PathBuf> {
		std::fs::read_dir(&self.0)
			.unwrap()
			.map(|entry| entry.unwrap().path())
			.filter(|path| is_payload_file(path))
			.collect()
	}

	fn pack_len(&self) -> u64 {
		std::fs::metadata(self.join("resources.pack")).unwrap().len()
	}

	fn write_stale(&self, extra_file: &str, extra_contents: &[u8]) -> std::path::PathBuf {
		std::fs::create_dir_all(&self.0).unwrap();
		std::fs::write(self.join(".resource-management-version"), "stale-signature").unwrap();
		std::fs::write(self.join("resources.db"), "stale database").unwrap();
		let extra = self.join(extra_file);
		std::fs::write(&extra, extra_contents).unwrap();
		extra
	}
}

impl Drop for TempStore {
	fn drop(&mut self) {
		// The store's folder holds nothing else.
		let _ = std::fs::remove_dir_all(self.0.parent().unwrap());
	}
}

async fn store_fixture(
	storage: &ReDBStorageBackend,
	id: ResourceId<'_>,
	policy: Option<ResourceCompressionPolicy>,
	payload: &[u8],
) -> SerializableResource {
	let mut asset = ProcessedAsset::new(id, StoredFixture);
	if let Some(policy) = policy {
		asset = asset.with_compression(policy);
	}
	storage.store(asset, payload).await.unwrap()
}

async fn read_bytes(storage: &ReDBStorageBackend, id: ResourceId<'_>) -> Vec<u8> {
	let (_, reader) = storage.read(id).await.unwrap();
	reader.into_backing_storage().await.unwrap().as_slice().to_vec()
}

fn incompressible_payload(size: usize) -> Vec<u8> {
	let mut state = 0x9e37_79b9_u32;
	(0..size)
		.map(|_| {
			state ^= state << 13;
			state ^= state >> 17;
			state ^= state << 5;
			state as u8
		})
		.collect()
}

fn is_payload_file(path: &std::path::Path) -> bool {
	let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
		return false;
	};
	let Some((resource_id, remainder)) = name.split_once('-') else {
		return false;
	};
	let Some((hash, encoding)) = remainder.split_once('-') else {
		return false;
	};
	resource_id.len() == 32
		&& resource_id.bytes().all(|byte| byte.is_ascii_hexdigit())
		&& hash.len() == 16
		&& hash.bytes().all(|byte| byte.is_ascii_hexdigit())
		&& matches!(encoding, "raw" | "cpu" | "metal-io-lz4")
}

#[resource_management::r#async::test]
async fn cpu_compression_metadata_survives_reopen_and_readers_only_return_decoded_bytes() {
	for storage_mode in [ResourceStorageMode::Files, ResourceStorageMode::Packed] {
		let store = TempStore::new();
		let id = ResourceId::new("compressed.fixture");
		let payload = vec![0x5a; 32 * 1024];

		{
			let storage = store.open_writable(Some(storage_mode));
			let stored = store_fixture(&storage, id, None, &payload).await;
			let raw = store_fixture(
				&storage,
				ResourceId::new("raw.fixture"),
				Some(ResourceCompressionPolicy::Disabled),
				&payload,
			)
			.await;

			assert_eq!(stored.encoding(), ResourcePayloadEncoding::Cpu);
			assert_eq!(stored.size(), payload.len());
			assert!(stored.stored_size() < payload.len() - payload.len() / 8);
			assert_eq!(stored.hash(), raw.hash());
		}

		let storage = store.open_read_only();
		let (stored, mut reader) = storage.read(id).await.unwrap();
		assert_eq!(stored.encoding(), ResourcePayloadEncoding::Cpu);
		assert_eq!(reader.encoding(), ResourcePayloadEncoding::Cpu);

		let mut partial = vec![0; payload.len() - 1];
		assert!(reader.read_into(None, partial.as_mut_slice().into()).await.is_err());
		let mut stream_destination = [0_u8; 16];
		let stream_target = vec![resource_management::resource::stream::StreamMut::new("chunk", &mut stream_destination)];
		assert!(reader.read_into(None, stream_target.into()).await.is_err());

		let mut decoded = vec![0; payload.len()];
		let loaded = reader.read_into(None, decoded.as_mut_slice().into()).await.unwrap();
		assert_eq!(loaded.buffer(), Some(payload.as_slice()));
		drop(loaded);

		// Owned destinations obey the same complete-payload contract as borrowed buffers.
		for offset in [1, 0] {
			let target = resource_management::resource::ReadTargetsMut::Box {
				buffer: vec![0; payload.len()].into_boxed_slice(),
				offset,
				size: Some(payload.len()),
			};
			let loaded = reader.read_into(None, target).await;
			if offset == 0 {
				assert_eq!(loaded.unwrap().buffer(), Some(payload.as_slice()));
			} else {
				assert!(loaded.is_err());
			}
		}

		assert_eq!(read_bytes(&storage, id).await, payload);
	}
}

#[resource_management::r#async::test]
async fn corrupt_cpu_compression_fails_without_returning_stored_bytes() {
	let store = TempStore::new();
	let id = ResourceId::new("corrupt.fixture");
	{
		let storage = store.open_writable(Some(ResourceStorageMode::Files));
		store_fixture(&storage, id, None, &vec![0x44; 16 * 1024]).await;
	}
	let payload_path = store.payload_files().into_iter().next().expect("compressed payload file");
	assert!(payload_path.extension().is_none());
	let stored_size = std::fs::metadata(&payload_path).unwrap().len() as usize;
	std::fs::write(payload_path, vec![0xff; stored_size]).unwrap();

	let storage = store.open_read_only();
	let (_, reader) = storage.read(id).await.unwrap();
	assert!(reader.into_backing_storage().await.is_err());
}

#[resource_management::r#async::test]
async fn whole_resource_controls_and_heuristics_keep_unsuitable_payloads_uncompressed() {
	let store = TempStore::new();
	let storage = store.open_writable(Some(ResourceStorageMode::Files));
	let cases = [
		(
			ResourceId::new("small.fixture"),
			vec![7; 1023],
			ResourceCompressionPolicy::Enabled,
		),
		(
			ResourceId::new("incompressible.fixture"),
			incompressible_payload(16 * 1024),
			ResourceCompressionPolicy::Enabled,
		),
		(
			ResourceId::new("disabled.fixture"),
			vec![7; 16 * 1024],
			ResourceCompressionPolicy::Disabled,
		),
	];

	for (id, payload, policy) in cases {
		let stored = store_fixture(&storage, id, Some(policy), &payload).await;
		assert_eq!(stored.encoding(), ResourcePayloadEncoding::Raw);
		assert_eq!(stored.size(), payload.len());
		assert_eq!(stored.stored_size(), payload.len());
		assert_eq!(read_bytes(&storage, id).await, payload);
	}
}

#[resource_management::r#async::test]
async fn extensionless_files_keep_distinct_encodings_for_the_same_decoded_hash() {
	let store = TempStore::new();
	let storage = store.open_writable(Some(ResourceStorageMode::Files));
	let id = ResourceId::new("encoding-change.fixture");
	let payload = vec![0x6c; 16 * 1024];
	let compressed = store_fixture(&storage, id, None, &payload).await;
	let raw = store_fixture(&storage, id, Some(ResourceCompressionPolicy::Disabled), &payload).await;

	assert_eq!(compressed.hash(), raw.hash());
	assert_eq!(compressed.encoding(), ResourcePayloadEncoding::Cpu);
	assert_eq!(raw.encoding(), ResourcePayloadEncoding::Raw);
	let payload_files = store.payload_files();
	assert_eq!(payload_files.len(), 2);
	assert!(payload_files.iter().all(|path| path.extension().is_none()));

	let (_, reader) = storage.read(id).await.unwrap();
	assert_eq!(reader.encoding(), ResourcePayloadEncoding::Raw);
	assert_eq!(reader.into_backing_storage().await.unwrap().as_slice(), payload);
}

#[resource_management::r#async::test]
async fn partial_resource_transactions_remain_uncompressed() {
	for storage_mode in [ResourceStorageMode::Files, ResourceStorageMode::Packed] {
		let store = TempStore::new();
		let storage = store.open_writable(Some(storage_mode));
		let id = ResourceId::new("partial.fixture");
		let payload = vec![0x33; 16 * 1024];
		let mut transaction = storage.begin_resource(id, payload.len()).await.unwrap();
		let midpoint = payload.len() / 2;
		transaction.write_all(&payload[..midpoint]).await.unwrap();
		transaction.write_all(&payload[midpoint..]).await.unwrap();
		let stored = transaction
			.commit(ProcessedAsset::new(id, StoredFixture), &std::alloc::Global)
			.await
			.unwrap();

		assert_eq!(stored.encoding(), ResourcePayloadEncoding::Raw);
		assert_eq!(stored.size(), payload.len());
		assert_eq!(stored.stored_size(), payload.len());
		assert_eq!(read_bytes(&storage, id).await, payload);
	}
}

#[cfg(debug_assertions)]
#[test]
fn debug_application_opener_discards_a_store_with_a_mismatched_resource_management_signature() {
	let store = TempStore::new();
	let stale_resource = store.write_stale("stale-resource", b"stale data");

	// This is the public opener used by applications. It must synchronize the marker before any stale value can be read.
	{
		let _storage = ReDBStorageBackend::new(store.path().to_path_buf()).unwrap();
	}

	assert!(
		!stale_resource.exists(),
		"a stale resource must be removed before an application can read it"
	);
	assert_ne!(
		std::fs::read_to_string(store.join(".resource-management-version"))
			.unwrap()
			.trim(),
		"stale-signature"
	);
}

/// Release builds never delete a store: a mismatched signature is reported so the user can replace the store.
#[cfg(not(debug_assertions))]
#[test]
fn release_openers_keep_a_store_with_a_mismatched_resource_management_signature() {
	let store = TempStore::new();
	let stale_resource = store.write_stale("stale-resource", b"stale data");

	assert!(matches!(
		ReDBStorageBackend::new(store.path().to_path_buf()),
		Err(ResourceStoreOpenError::Incompatible { .. })
	));
	assert!(matches!(
		store.try_open_writable(Some(ResourceStorageMode::Packed)),
		Err(ResourceStoreOpenError::Incompatible { .. })
	));

	assert_eq!(std::fs::read_to_string(&stale_resource).unwrap(), "stale data");
	assert_eq!(
		std::fs::read_to_string(store.join(".resource-management-version")).unwrap(),
		"stale-signature"
	);
}

#[cfg(debug_assertions)]
#[resource_management::r#async::test]
async fn debug_packed_store_rebuilds_after_a_resource_management_signature_change() {
	let store = TempStore::new();
	store.write_stale("resources.pack", b"stale packed payload");

	let id = ResourceId::new("rebuilt.fixture");
	let storage = store.open_writable(Some(ResourceStorageMode::Packed));
	store_fixture(&storage, id, None, b"rebuilt").await;

	assert_eq!(store.pack_len(), 7);
	let (stored, reader) = storage.read(id).await.unwrap();
	assert_eq!(stored.encoding(), ResourcePayloadEncoding::Raw);
	assert_eq!(reader.into_backing_storage().await.unwrap().as_slice(), b"rebuilt");
}

#[cfg(all(target_os = "macos", feature = "gpu-processing"))]
fn metal_image_asset(
	id: ResourceId<'_>,
	gamma: resource_management::types::Gamma,
	extent: [u32; 3],
	cpu_readable: bool,
	byte_len: usize,
) -> ProcessedAsset {
	ProcessedAsset::new(
		id,
		resource_management::resources::image::Image {
			format: resource_management::types::Formats::RGBA8,
			gamma,
			extent,
			array_layers: 1,
			mip_count: 1,
			cpu_readable,
			ibl: None,
			photometry: None,
		},
	)
	.with_streams(vec![resource_management::StreamDescription::new("mip[0]", byte_len, 0)])
}

#[cfg(all(target_os = "macos", feature = "gpu-processing"))]
#[resource_management::r#async::test]
async fn metal_texture_compression_persists_across_read_only_reopen() {
	use std::io::Write as _;

	use resource_management::{
		resource::{ResourceGpuCompressionPolicy, ResourceReaderBacking},
		types::Gamma,
	};

	let store = TempStore::new();
	let id = ResourceId::new("texture.image");
	let decoded = [3_u8; 32 * 32 * 4];
	{
		let storage = ReDBStorageBackend::new_writable(
			store.path().to_path_buf(),
			Some(ResourceStorageMode::Files),
			Some(ResourceGpuCompressionPolicy::MetalIoLz4),
		)
		.unwrap();
		storage
			.store(metal_image_asset(id, Gamma::Linear, [32, 32, 0], false, decoded.len()), &decoded)
			.await
			.unwrap();
	}

	let storage = store.open_read_only();
	let (stored, reader) = storage.read(id).await.unwrap();
	assert_eq!(stored.encoding(), ResourcePayloadEncoding::MetalIoLz4);
	let ResourceReaderBacking::Gpu(backing) = reader.into_backing_storage().await.unwrap() else {
		panic!(
			"Compressed texture reopened as CPU data. The most likely cause is that its per-resource encoding was not persisted."
		);
	};

	assert_eq!(backing.encoding(), ResourcePayloadEncoding::MetalIoLz4);
	assert!(backing.path().exists());
	assert!(backing.path().extension().is_none());
	assert_eq!(
		u64::try_from(stored.stored_size()).unwrap(),
		std::fs::metadata(backing.path()).unwrap().len()
	);
	let payload_path = backing.path().to_owned();
	drop(backing);
	drop(storage);

	std::fs::OpenOptions::new()
		.append(true)
		.open(payload_path)
		.unwrap()
		.write_all(&[0])
		.unwrap();
	let storage = store.open_read_only();
	assert!(
		storage.read(id).await.is_none(),
		"A GPU container whose physical extent disagrees with its resource metadata must not be opened."
	);
}

#[cfg(all(target_os = "macos", feature = "gpu-processing"))]
#[resource_management::r#async::test]
async fn cpu_readable_images_stay_readable_in_a_metal_compressed_store() {
	use resource_management::{resource::ResourceGpuCompressionPolicy, types::Gamma};

	let store = TempStore::new();
	let id = ResourceId::new("portrait.png");
	let decoded = [7_u8; 16 * 16 * 4];
	let storage = ReDBStorageBackend::new_writable(
		store.path().to_path_buf(),
		Some(ResourceStorageMode::Files),
		Some(ResourceGpuCompressionPolicy::MetalIoLz4),
	)
	.unwrap();
	storage
		.store(metal_image_asset(id, Gamma::SRGB, [16, 16, 0], true, decoded.len()), &decoded)
		.await
		.unwrap();

	let (stored, reader) = storage.read(id).await.unwrap();
	assert_ne!(stored.encoding(), ResourcePayloadEncoding::MetalIoLz4);
	let backing = reader.into_backing_storage().await.unwrap();
	assert_eq!(backing.try_as_slice(), Some(decoded.as_slice()));
}

#[resource_management::r#async::test]
async fn packed_mode_persists_across_writable_and_read_only_reopens() {
	let store = TempStore::new();
	let first_id = ResourceId::new("first.fixture");
	{
		let storage = store.open_writable(Some(ResourceStorageMode::Packed));
		store_fixture(&storage, first_id, None, b"first payload").await;
	}

	assert!(store.try_open_writable(Some(ResourceStorageMode::Files)).is_err());
	assert_eq!(read_bytes(&store.open_read_only(), first_id).await, b"first payload");

	// The default writable opener discovers the packed mode instead of reverting the existing store to separate files.
	let second_id = ResourceId::new("second.fixture");
	{
		let storage = store.open_writable(None);
		store_fixture(&storage, second_id, None, b"second payload").await;
	}
	assert_eq!(read_bytes(&store.open_read_only(), second_id).await, b"second payload");
}

#[resource_management::r#async::test]
async fn packed_mode_recovers_reusable_ranges_after_reopen() {
	let store = TempStore::new();
	let deleted_id = ResourceId::new("deleted.fixture");
	let retained_id = ResourceId::new("retained.fixture");
	{
		let storage = store.open_writable(Some(ResourceStorageMode::Packed));
		store_fixture(&storage, deleted_id, None, b"gone").await;
		store_fixture(&storage, retained_id, None, b"kept").await;
		storage.delete(deleted_id, &mut |_| true).await.unwrap();
	}
	assert_eq!(store.pack_len(), 8);

	let reused_id = ResourceId::new("reused.fixture");
	let storage = store.open_writable(None);
	store_fixture(&storage, reused_id, None, b"free").await;
	assert_eq!(store.pack_len(), 8);
	for (id, expected) in [(retained_id, b"kept".as_slice()), (reused_id, b"free".as_slice())] {
		assert_eq!(read_bytes(&storage, id).await, expected);
	}
}

#[resource_management::r#async::test]
async fn clear_persists_an_empty_reusable_store_without_changing_its_payload_mode() {
	for storage_mode in [ResourceStorageMode::Files, ResourceStorageMode::Packed] {
		let store = TempStore::new();
		let removed_id = ResourceId::new("removed.fixture");
		{
			let storage = store.open_writable(Some(storage_mode));
			store_fixture(&storage, removed_id, None, b"removed").await;
			storage.clear().await.unwrap();
			assert!(storage.list().await.unwrap().is_empty());
			assert!(storage.read(removed_id).await.is_none());
		}

		assert!(store.open_read_only().list().await.unwrap().is_empty());

		let incompatible_mode = match storage_mode {
			ResourceStorageMode::Files => ResourceStorageMode::Packed,
			ResourceStorageMode::Packed => ResourceStorageMode::Files,
		};
		assert!(store.try_open_writable(Some(incompatible_mode)).is_err());

		let rebuilt_id = ResourceId::new("rebuilt.fixture");
		let storage = store.open_writable(None);
		store_fixture(&storage, rebuilt_id, None, b"rebuilt").await;
		assert_eq!(read_bytes(&storage, rebuilt_id).await, b"rebuilt");
	}
}

#[resource_management::r#async::test]
async fn usage_reports_every_payload_file_and_leftover_staging_file() {
	let store = TempStore::new();
	let id = ResourceId::new("replaced.fixture");
	let storage = store.open_writable(Some(ResourceStorageMode::Files));
	let mut hashes = Vec::new();

	for size in [2048, 4096] {
		let stored = store_fixture(
			&storage,
			id,
			Some(ResourceCompressionPolicy::Disabled),
			&incompressible_payload(size),
		)
		.await;
		hashes.push(stored.hash());
	}
	std::fs::write(store.join(".resource-write-interrupted.tmp"), [0; 7]).unwrap();

	let usage = storage.usage().unwrap();
	let mut payload_files = usage
		.payload_files
		.iter()
		.map(|file| (file.uid, file.hash, file.encoding, file.size))
		.collect::<Vec<_>>();
	payload_files.sort_by_key(|file| file.3);
	let uid = resource::ResourceId::from(id.as_ref());

	// Replacing the resource keeps the first payload file, which no resource records any more.
	assert_eq!(
		payload_files,
		[
			(uid, hashes[0], ResourcePayloadEncoding::Raw, 2048),
			(uid, hashes[1], ResourcePayloadEncoding::Raw, 4096),
		]
	);
	assert_eq!(usage.staging_files, (1, 7));
	assert!(usage.database_size > 0);
	assert!(usage.pack.is_none());
}

#[resource_management::r#async::test]
async fn usage_reports_the_pack_range_a_deleted_resource_frees() {
	let store = TempStore::new();
	let storage = store.open_writable(Some(ResourceStorageMode::Packed));

	for (id, size) in [("first.fixture", 1024), ("middle.fixture", 4096), ("last.fixture", 1024)] {
		store_fixture(
			&storage,
			ResourceId::new(id),
			Some(ResourceCompressionPolicy::Disabled),
			&incompressible_payload(size),
		)
		.await;
	}
	storage.delete(ResourceId::new("middle.fixture"), &mut |_| true).await.unwrap();

	let usage = storage.usage().unwrap();
	let pack = usage.pack.unwrap();

	assert!(usage.payload_files.is_empty());
	assert_eq!(pack.file_size, 6144);
	assert_eq!(pack.free_bytes, 4096);
	assert_eq!(pack.free_slot_count, 1);
	assert_eq!(pack.largest_free_slot, 4096);
	assert!(!pack.is_excessive());
}

/// Returns the error of an open that must fail, so a test can assert on its variant.
fn open_error(opened: Result<ReDBStorageBackend, ResourceStoreOpenError>) -> ResourceStoreOpenError {
	match opened {
		Ok(_) => panic!("The resource store opened. The most likely cause is that the open fell back to another store."),
		Err(error) => error,
	}
}

#[resource_management::r#async::test]
async fn a_second_handle_on_an_open_store_reports_that_the_store_is_in_use() {
	let store = TempStore::new();
	let id = ResourceId::new("held.fixture");
	let storage = store.open_writable(None);
	store_fixture(&storage, id, None, b"held").await;

	for second in [store.try_open_writable(None), store.try_open_read_only()] {
		let error = open_error(second);
		assert!(
			matches!(&error, ResourceStoreOpenError::InUse { path: error_path } if error_path.as_path() == store.path()),
			"expected an in-use error for '{}', got: {error}",
			store.path().display()
		);
	}

	// The rejected opens did not touch the store the first handle holds.
	drop(storage);
	assert_eq!(read_bytes(&store.open_writable(None), id).await, b"held");
}

#[test]
fn a_corrupt_database_is_reported_and_left_unchanged() {
	let store = TempStore::new();
	// A store this engine baked, so the resource-management signature matches and no open resets the directory.
	drop(store.open_writable(None));
	let corrupt = vec![0xa5_u8; 4096];
	std::fs::write(store.join("resources.db"), &corrupt).unwrap();

	for opened in [store.try_open_writable(None), store.try_open_read_only()] {
		let error = open_error(opened);
		assert!(
			matches!(&error, ResourceStoreOpenError::Corrupt { path: error_path, .. } if error_path.as_path() == store.path()),
			"expected a corrupt-store error for '{}', got: {error}",
			store.path().display()
		);
		assert_eq!(
			std::fs::read(store.join("resources.db")).unwrap(),
			corrupt,
			"a rejected open must not repair, replace, or delete the database"
		);
	}
}

#[resource_management::r#async::test]
async fn a_fresh_path_opens_and_a_persisted_store_reopens() {
	let store = TempStore::new();
	assert!(!store.path().exists());
	let id = ResourceId::new("persisted.fixture");
	{
		let storage = store.open_writable(None);
		store_fixture(&storage, id, None, b"persisted").await;
	}

	assert_eq!(read_bytes(&store.open_writable(None), id).await, b"persisted");
	assert_eq!(read_bytes(&store.open_read_only(), id).await, b"persisted");
}
