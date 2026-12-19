use super::{
	PACKED_RESOURCES_FILE, RESOURCE_MANAGEMENT_CODE_HASH, RESOURCE_MANAGEMENT_SIGNATURE_FILE, ReDBStorageBackend,
	ResourceStorageMode, STAGED_RESOURCE_FILE_PREFIX, resource_payload_path, validate_resource_management_signature,
};
use crate::{
	Model, ProcessedAsset, SerializableResource,
	resource::storage_backend::{Query, QueryCursor, QueryError, ReadStorageBackend, WriteStorageBackend},
};
#[cfg(debug_assertions)]
use crate::{ResourceTraceItem, ResourceTraceLevel};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct MockMaterialModel {
	group: String,
	tag: String,
}

impl Model for MockMaterialModel {
	fn get_class() -> &'static str {
		"MockMaterial"
	}

	fn queryable_properties(&self, id: &str) -> Vec<crate::QueryableProperty> {
		vec![
			crate::QueryableProperty {
				name: "name".to_string(),
				value: crate::QueryableValue::String(id.to_string()),
			},
			crate::QueryableProperty {
				name: "group".to_string(),
				value: crate::QueryableValue::String(self.group.clone()),
			},
			crate::QueryableProperty {
				name: "tag".to_string(),
				value: crate::QueryableValue::String(self.tag.clone()),
			},
		]
	}
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct MockShaderModel {
	stage: String,
}

impl Model for MockShaderModel {
	fn get_class() -> &'static str {
		"MockShader"
	}

	fn queryable_properties(&self, id: &str) -> Vec<crate::QueryableProperty> {
		vec![
			crate::QueryableProperty {
				name: "name".to_string(),
				value: crate::QueryableValue::String(id.to_string()),
			},
			crate::QueryableProperty {
				name: "stage".to_string(),
				value: crate::QueryableValue::String(self.stage.clone()),
			},
		]
	}
}

/// Creates a fresh, empty directory under the system temp directory.
///
/// `create_dir` fails when the path already exists, so retrying with a new
/// timestamp suffix gives each caller its own directory without shared counters.
fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
	loop {
		let nanos = std::time::SystemTime::now()
			.duration_since(std::time::UNIX_EPOCH)
			.unwrap()
			.as_nanos();
		let path = std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()));
		match std::fs::create_dir(&path) {
			Ok(()) => return path,
			Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
			Err(error) => {
				panic!("Failed to create a test directory: {error}. The most likely cause is an unwritable temp directory.")
			}
		}
	}
}

fn backend_with_mode(storage_mode: ResourceStorageMode) -> ReDBStorageBackend {
	ReDBStorageBackend::new_writable(unique_temp_dir("byte-engine-redb-tests"), Some(storage_mode), None).unwrap()
}

fn backend() -> ReDBStorageBackend {
	backend_with_mode(ResourceStorageMode::Files)
}

#[crate::r#async::test]
async fn clear_removes_all_resources_and_keeps_each_storage_mode_reusable() {
	for storage_mode in [ResourceStorageMode::Files, ResourceStorageMode::Packed] {
		let backend = backend_with_mode(storage_mode);
		let first_id = crate::ResourceId::new("materials/first");
		let first = backend
			.store(
				ProcessedAsset::new(
					first_id,
					MockMaterialModel {
						group: "opaque".into(),
						tag: "first".into(),
					},
				),
				b"first-payload",
			)
			.await
			.unwrap();
		let first_payload_path = resource_payload_path(
			&backend.base_path,
			super::ResourceId::from(first_id.as_ref()).0,
			first.hash(),
			first.encoding(),
		);
		let stale_payload_path = resource_payload_path(
			&backend.base_path,
			super::ResourceId::from("stale.test").0,
			0x1234,
			crate::resource::ResourcePayloadEncoding::Raw,
		);
		if storage_mode == ResourceStorageMode::Files {
			std::fs::write(&stale_payload_path, b"stale").unwrap();
			std::fs::write(backend.base_path.join("keep-me"), b"unrelated").unwrap();
		}
		store_mock(
			&backend,
			"materials/second",
			MockMaterialModel {
				group: "transparent".into(),
				tag: "second".into(),
			},
		)
		.await;
		#[cfg(debug_assertions)]
		backend
			.replace_trace(
				crate::ResourceId::new("failed.test"),
				&[ResourceTraceItem::new(
					ResourceTraceLevel::Error,
					"Expected failure.".to_string(),
				)],
			)
			.unwrap();

		assert_eq!(backend.list().await.unwrap().len(), 2);
		backend.clear().await.unwrap();

		assert!(backend.list().await.unwrap().is_empty());
		assert!(backend.read(first_id).await.is_none());
		assert!(backend.query(Query::new("MockMaterial")).await.unwrap().items.is_empty());
		if storage_mode == ResourceStorageMode::Files {
			assert!(!first_payload_path.exists());
			assert!(!stale_payload_path.exists());
			assert_eq!(std::fs::read(backend.base_path.join("keep-me")).unwrap(), b"unrelated");
		}
		#[cfg(debug_assertions)]
		assert!(
			backend
				.read_trace(crate::ResourceId::new("failed.test"))
				.await
				.unwrap()
				.is_empty()
		);

		store_mock(
			&backend,
			"materials/rebuilt",
			MockMaterialModel {
				group: "opaque".into(),
				tag: "rebuilt".into(),
			},
		)
		.await;
		let resources = backend.list().await.unwrap();
		assert_eq!(
			resources.iter().map(SerializableResource::id).collect::<Vec<_>>(),
			["materials/rebuilt"]
		);

		std::fs::remove_dir_all(&backend.base_path).unwrap();
	}
}

#[crate::r#async::test]
async fn a_delete_decides_on_the_record_as_the_last_store_left_it() {
	// The decision a finished bake makes for a resource it no longer stores.
	fn release(producer: &str) -> impl FnMut(&mut crate::asset::Provenance) -> bool + '_ {
		move |record| {
			record.producers.retain(|id| id != producer);
			record.producers.is_empty()
		}
	}

	for storage_mode in [ResourceStorageMode::Files, ResourceStorageMode::Packed] {
		let backend = backend_with_mode(storage_mode);
		let id = crate::ResourceId::new("model.fbx#materials/0.variant");
		// Two bakes store the resource, as when `other.fbx` stores it after `model.fbx` decided it no longer does.
		for producer in ["model.fbx", "other.fbx"] {
			let mut resource = ProcessedAsset::new(
				id,
				MockMaterialModel {
					group: "opaque".into(),
					tag: "variant".into(),
				},
			);
			resource.set_producer(producer);
			backend.store(resource, b"variant").await.unwrap();
		}
		assert!(!backend.delete(id, &mut release("model.fbx")).await.unwrap());
		assert!(backend.read(id).await.is_some(), "a resource another bake stored stays");
		assert_eq!(backend.read_provenance(id).unwrap().unwrap().producers(), ["other.fbx"]);

		assert!(backend.delete(id, &mut release("other.fbx")).await.unwrap());
		assert!(backend.read(id).await.is_none());
		assert!(backend.read_provenance(id).unwrap().is_none());

		std::fs::remove_dir_all(&backend.base_path).unwrap();
	}
}

#[crate::r#async::test]
async fn a_resource_stored_with_a_producer_is_tied_to_it_in_both_records() {
	for storage_mode in [ResourceStorageMode::Files, ResourceStorageMode::Packed] {
		let backend = backend_with_mode(storage_mode);
		let id = crate::ResourceId::new("model.fbx#materials/0.variant");
		// Another bake already stores the resource, and its record says so.
		backend
			.update_provenance(id, &mut |record| record.add_producer("other.fbx"))
			.unwrap();

		for _ in 0..2 {
			let mut resource = ProcessedAsset::new(
				id,
				MockMaterialModel {
					group: "opaque".into(),
					tag: "variant".into(),
				},
			);
			resource.set_producer("model.fbx");
			backend.store(resource, b"variant").await.unwrap();
		}

		let record = backend.read_provenance(id).unwrap().unwrap();
		assert_eq!(record.producers(), ["model.fbx", "other.fbx"]);
		let producer = backend.read_provenance(crate::ResourceId::new("model.fbx")).unwrap().unwrap();
		assert_eq!(producer.outputs(), [id.as_ref()]);

		std::fs::remove_dir_all(&backend.base_path).unwrap();
	}
}

#[crate::r#async::test]
async fn a_group_is_published_in_one_write_with_the_records_that_tie_it_to_its_producer() {
	for storage_mode in [ResourceStorageMode::Files, ResourceStorageMode::Packed] {
		let backend = backend_with_mode(storage_mode);
		let ids = ["scene.usd#mesh/a", "scene.usd#mesh/b", "scene.usd#mesh/c"];
		let mut group = Vec::new();
		for id in ids {
			let resource_id = crate::ResourceId::new(id);
			let mut transaction = WriteStorageBackend::begin_resource(&backend, resource_id, id.len())
				.await
				.unwrap();
			transaction.write_all(id.as_bytes()).await.unwrap();
			let mut resource = ProcessedAsset::new(resource_id, MockShaderModel { stage: id.into() });
			resource.set_producer("scene.usd#meshes");
			group.push((transaction, resource));
		}
		for id in ids {
			assert!(
				backend.read(crate::ResourceId::new(id)).await.is_none(),
				"'{id}' before the group"
			);
		}

		let stored = crate::resource::ResourceTransaction::commit_all(group, &std::alloc::Global)
			.await
			.unwrap();

		assert_eq!(stored.iter().map(|resource| resource.id()).collect::<Vec<_>>(), ids);
		for id in ids {
			let (_, reader) = backend.read(crate::ResourceId::new(id)).await.unwrap();
			assert_eq!(reader.into_backing_storage().await.unwrap().as_slice(), id.as_bytes());
			let record = backend.read_provenance(crate::ResourceId::new(id)).unwrap().unwrap();
			assert_eq!(record.producers(), ["scene.usd#meshes"]);
		}
		let producer = backend
			.read_provenance(crate::ResourceId::new("scene.usd#meshes"))
			.unwrap()
			.unwrap();
		assert_eq!(producer.outputs(), ids);

		std::fs::remove_dir_all(&backend.base_path).unwrap();
	}
}

#[crate::r#async::test]
async fn a_group_with_an_incomplete_payload_publishes_none_of_its_resources() {
	for storage_mode in [ResourceStorageMode::Files, ResourceStorageMode::Packed] {
		let backend = backend_with_mode(storage_mode);
		let whole = crate::ResourceId::new("scene.usd#mesh/whole");
		let short = crate::ResourceId::new("scene.usd#mesh/short");
		let mut first = WriteStorageBackend::begin_resource(&backend, whole, 5).await.unwrap();
		first.write_all(b"whole").await.unwrap();
		// One byte fewer than it reserved.
		let mut second = WriteStorageBackend::begin_resource(&backend, short, 5).await.unwrap();
		second.write_all(b"shor").await.unwrap();
		let group = [(first, whole), (second, short)]
			.map(|(transaction, id)| (transaction, ProcessedAsset::new(id, MockShaderModel { stage: "mesh".into() })));

		let stored = crate::resource::ResourceTransaction::commit_all(group, &std::alloc::Global).await;

		assert!(stored.is_err());
		assert!(backend.read(whole).await.is_none());
		assert!(backend.read(short).await.is_none());

		std::fs::remove_dir_all(&backend.base_path).unwrap();
	}
}

#[crate::r#async::test]
async fn the_resources_of_one_file_are_listed_together() {
	let backend = backend();
	// Stored in turns, so only their IDs can bring the resources of a file together.
	for index in 0..8 {
		for file in ["props/crate.usd", "props/barrel.usd", "terrain.usd"] {
			store_mock(
				&backend,
				&format!("{file}#mesh/{index}"),
				MockShaderModel { stage: "mesh".into() },
			)
			.await;
		}
	}

	let listed = backend.list().await.unwrap();

	let files: Vec<&str> = listed
		.iter()
		.map(|resource| resource.id().split_once('#').unwrap().0)
		.collect();
	let mut runs = files.clone();
	runs.dedup();
	assert_eq!(files.len(), 24);
	assert_eq!(runs.len(), 3, "each file's resources should follow one another: {files:?}");

	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[crate::r#async::test]
async fn a_bakes_outputs_are_listed_apart_from_other_bakes_and_shrink_with_its_record() {
	let backend = backend_with_mode(ResourceStorageMode::Files);
	for (producer, id) in [
		("b.fbx", "b.fbx#two"),
		("a.fbx", "a.fbx#only"),
		("b.fbx", "b.fbx#one"),
		("b.fbx", "b.fbx#three"),
	] {
		let model = MockMaterialModel {
			group: "opaque".into(),
			tag: "variant".into(),
		};
		let mut resource = ProcessedAsset::new(crate::ResourceId::new(id), model);
		resource.set_producer(producer);
		backend.store(resource, b"variant").await.unwrap();
	}
	let outputs = |id| {
		backend
			.read_provenance(crate::ResourceId::new(id))
			.unwrap()
			.unwrap()
			.outputs()
			.to_vec()
	};
	assert_eq!(outputs("b.fbx"), ["b.fbx#one", "b.fbx#three", "b.fbx#two"]);

	backend
		.update_provenance(crate::ResourceId::new("b.fbx"), &mut |record| {
			record.outputs.retain(|output| output != "b.fbx#two");
			true
		})
		.unwrap();
	assert_eq!(outputs("b.fbx"), ["b.fbx#one", "b.fbx#three"]);
	assert_eq!(outputs("a.fbx"), ["a.fbx#only"]);

	let listed = backend.provenances().unwrap();
	let (_, listed) = listed.iter().find(|(id, _)| id == "b.fbx").unwrap();
	assert_eq!(listed.outputs(), ["b.fbx#one", "b.fbx#three"]);

	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[test]
fn direct_texture_selection_excludes_environment_images() {
	use crate::{
		resources::image::{Image, ImageIBL, ImageSubresource},
		types::{Formats, Gamma},
	};

	let subresource = ImageSubresource {
		format: Formats::RGBA16F,
		gamma: Gamma::Linear,
		extent: [4, 4, 0],
		mip_count: 1,
		array_layers: 6,
	};
	let ordinary = Image {
		format: Formats::RGBA8,
		gamma: Gamma::Linear,
		extent: [4, 4, 0],
		array_layers: 1,
		mip_count: 1,
		cpu_readable: false,
		ibl: None,
		photometry: None,
	};
	let environment = Image {
		ibl: Some(ImageIBL {
			diffuse_irradiance: subresource.clone(),
			prefiltered_specular: subresource,
		}),
		..ordinary.clone()
	};

	let three_channel = Image {
		format: Formats::RGB8,
		..ordinary.clone()
	};
	let metal = super::ResourceGpuCompressionPolicy::MetalIoLz4;
	let direct_storage = super::ResourceGpuCompressionPolicy::DirectStorageGDeflate;

	assert!(super::is_gpu_texture(metal, "Image", &crate::to_vec(&ordinary).unwrap()));
	assert!(!super::is_gpu_texture(metal, "Image", &crate::to_vec(&environment).unwrap()));
	assert!(!super::is_gpu_texture(
		super::ResourceGpuCompressionPolicy::Disabled,
		"Image",
		&crate::to_vec(&ordinary).unwrap()
	));
	// DirectStorage has no three-channel texture format, so those images keep a CPU encoding.
	assert!(super::is_gpu_texture(
		direct_storage,
		"Image",
		&crate::to_vec(&ordinary).unwrap()
	));
	assert!(!super::is_gpu_texture(
		direct_storage,
		"Image",
		&crate::to_vec(&three_channel).unwrap()
	));
	assert!(super::is_gpu_texture(metal, "Image", &crate::to_vec(&three_channel).unwrap()));
}

/// Stores a mipped texture in a DirectStorage store and reads its block table back through the GPU backing.
#[cfg(all(target_os = "windows", feature = "gpu-processing"))]
#[crate::r#async::test]
async fn direct_storage_store_publishes_a_gpu_backing_with_blocks() {
	use crate::{
		resource::{ResourceGpuCompressionPolicy, ResourcePayloadEncoding, ResourceReaderBacking},
		resources::image::Image,
		types::{Formats, Gamma},
	};

	if let Err(error) = ghi::io::GDeflateEncoder::new() {
		eprintln!("Skipping a DirectStorage store test: {error}");
		return;
	}
	let backend = ReDBStorageBackend::new_writable(
		unique_temp_dir("byte-engine-redb-dstorage"),
		Some(ResourceStorageMode::Files),
		Some(ResourceGpuCompressionPolicy::DirectStorageGDeflate),
	)
	.unwrap();
	let image = Image {
		format: Formats::RGBA8,
		gamma: Gamma::Linear,
		extent: [32, 16, 0],
		mip_count: 2,
		cpu_readable: false,
		ibl: None,
		photometry: None,
	};
	let data = vec![0x42u8; 32 * 16 * 4 + 16 * 8 * 4];
	let streams = vec![
		crate::StreamDescription::new("mip[0]", 32 * 16 * 4, 0),
		crate::StreamDescription::new("mip[1]", 16 * 8 * 4, 32 * 16 * 4),
	];
	let id = crate::ResourceId::new("textures/stone.png");
	let stored = WriteStorageBackend::store(&backend, ProcessedAsset::new(id, image).with_streams(streams), &data)
		.await
		.expect("The DirectStorage store should accept a plain texture");

	assert_eq!(stored.encoding(), ResourcePayloadEncoding::DirectStorageGDeflate);
	assert_eq!(stored.size(), data.len());
	let payload = resource_payload_path(
		&backend.base_path,
		super::ResourceId::from(id.as_ref()).0,
		stored.hash(),
		stored.encoding(),
	);
	assert!(payload.to_string_lossy().ends_with("-dstorage-gdeflate"));
	assert_eq!(std::fs::metadata(&payload).unwrap().len() as usize, stored.stored_size());

	let (_, reader) = backend
		.read_uid(super::ResourceId::from(id.as_ref()))
		.await
		.expect("The DirectStorage texture should be readable");
	let Ok(ResourceReaderBacking::Gpu(backing)) = reader.into_backing_storage().await else {
		panic!("A DirectStorage texture should be handed out as a GPU backing");
	};
	let blocks = backing.blocks();
	assert_eq!(blocks.len(), 2);
	assert_eq!((blocks[0].mip_level, blocks[0].row_origin, blocks[0].row_count), (0, 0, 16));
	assert_eq!((blocks[1].mip_level, blocks[1].row_origin, blocks[1].row_count), (1, 0, 8));
	// Uniform rows compress, so neither block is stored raw.
	assert!(blocks.iter().all(|block| !block.is_raw()));
	drop(backend);
}

#[crate::r#async::test]
async fn packed_transactions_reserve_early_and_commit_out_of_order() {
	let backend = backend_with_mode(ResourceStorageMode::Packed);
	let first_id = crate::ResourceId::new("first-reserved.test");
	let second_id = crate::ResourceId::new("second-reserved.test");
	let mut first = WriteStorageBackend::begin_resource(&backend, first_id, 5).await.unwrap();

	assert_eq!(
		std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
			.unwrap()
			.len(),
		5
	);

	let mut second = WriteStorageBackend::begin_resource(&backend, second_id, 6).await.unwrap();

	assert_eq!(
		std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
			.unwrap()
			.len(),
		11
	);
	assert!(backend.read(first_id).await.is_none());
	assert!(backend.read(second_id).await.is_none());

	second.write_all(b"second").await.unwrap();
	second
		.commit(
			ProcessedAsset::new(second_id, MockShaderModel { stage: "second".into() }),
			&std::alloc::Global,
		)
		.await
		.unwrap();
	first.write_all(b"first").await.unwrap();
	first
		.commit(
			ProcessedAsset::new(first_id, MockShaderModel { stage: "first".into() }),
			&std::alloc::Global,
		)
		.await
		.unwrap();

	for (id, expected) in [(first_id, b"first".as_slice()), (second_id, b"second".as_slice())] {
		let (_, reader) = backend.read(id).await.unwrap();
		let data = reader.into_backing_storage().await.unwrap();
		assert_eq!(data.as_slice(), expected);
	}

	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[crate::r#async::test]
async fn resource_transaction_enforces_exact_size_before_publication() {
	let backend = backend();
	let id = crate::ResourceId::new("exact-size.test");
	let mut short = WriteStorageBackend::begin_resource(&backend, id, 4).await.unwrap();
	short.write_all(b"abc").await.unwrap();

	assert!(
		short
			.commit(
				ProcessedAsset::new(id, MockShaderModel { stage: "short".into() }),
				&std::alloc::Global,
			)
			.await
			.is_err()
	);
	assert!(backend.read(id).await.is_none());

	let mut long = WriteStorageBackend::begin_resource(&backend, id, 4).await.unwrap();

	assert!(long.write_all(b"abcde").await.is_err());
	assert_eq!(long.written_size(), 0);
	drop(long);
	assert!(backend.read(id).await.is_none());

	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[crate::r#async::test]
async fn file_resource_hash_is_independent_of_writer_chunk_boundaries() {
	let backend = backend();
	let contiguous_id = crate::ResourceId::new("contiguous.test");
	let chunked_id = crate::ResourceId::new("chunked.test");
	let contiguous = backend
		.store(
			ProcessedAsset::new(contiguous_id, MockShaderModel { stage: "one".into() }),
			b"one logical payload",
		)
		.await
		.unwrap();
	let mut chunked = WriteStorageBackend::begin_resource(&backend, chunked_id, 19).await.unwrap();
	chunked.write_all(b"one ").await.unwrap();
	chunked.write_all(b"logical ").await.unwrap();
	chunked.write_all(b"payload").await.unwrap();
	let chunked = chunked
		.commit(
			ProcessedAsset::new(chunked_id, MockShaderModel { stage: "many".into() }),
			&std::alloc::Global,
		)
		.await
		.unwrap();

	assert_eq!(contiguous.hash(), chunked.hash());
	let (_, reader) = backend.read(chunked_id).await.unwrap();
	let data = reader.into_backing_storage().await.unwrap();
	assert_eq!(data.as_slice(), b"one logical payload");
	drop(data);
	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[crate::r#async::test]
async fn mixed_borrowed_and_large_owned_writes_store_the_payload_in_order() {
	let backend = backend_with_mode(ResourceStorageMode::Packed);
	let id = crate::ResourceId::new("direct-owned.test");
	let large = (0..(64 * 1024 + 1)).map(|index| index as u8).collect::<Vec<_>>();
	let expected = [b"prefix".as_slice(), &large, b"tail"].concat();
	let mut transaction = WriteStorageBackend::begin_resource(&backend, id, expected.len())
		.await
		.unwrap();

	transaction.write_all(b"prefix").await.unwrap();
	let compio::buf::BufResult(result, _) = compio::io::AsyncWriteExt::write_all(&mut transaction, large).await;
	result.unwrap();
	transaction.write_all(b"tail").await.unwrap();
	transaction
		.commit(
			ProcessedAsset::new(id, MockShaderModel { stage: "direct".into() }),
			&std::alloc::Global,
		)
		.await
		.unwrap();

	let (_, reader) = backend.read(id).await.unwrap();
	let stored = reader.into_backing_storage().await.unwrap();
	assert_eq!(stored.as_slice(), expected);
	drop(stored);
	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[crate::r#async::test]
async fn packed_replacements_reuse_copy_on_write_slots() {
	let backend = backend_with_mode(ResourceStorageMode::Packed);
	let id = crate::ResourceId::new("replacement.test");
	backend
		.store(ProcessedAsset::new(id, MockShaderModel { stage: "first".into() }), b"old!")
		.await
		.unwrap();
	assert_eq!(
		std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
			.unwrap()
			.len(),
		4
	);

	// The first replacement needs a separate slot because publication is
	// copy-on-write. Later equal-sized replacements alternate between slots.
	backend
		.store(ProcessedAsset::new(id, MockShaderModel { stage: "second".into() }), b"new!")
		.await
		.unwrap();
	assert_eq!(
		std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
			.unwrap()
			.len(),
		8
	);

	for (stage, payload) in [("third", b"next".as_slice()), ("fourth", b"last".as_slice())] {
		backend
			.store(ProcessedAsset::new(id, MockShaderModel { stage: stage.into() }), payload)
			.await
			.unwrap();
		assert_eq!(
			std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
				.unwrap()
				.len(),
			8
		);
	}

	let (_, reader) = backend.read(id).await.unwrap();
	let backing = reader.into_backing_storage().await.unwrap();
	assert_eq!(backing.as_slice(), b"last");
	drop(backing);

	backend.delete(id, &mut |_| true).await.unwrap();
	backend
		.store(
			ProcessedAsset::new(
				crate::ResourceId::new("after-delete.test"),
				MockShaderModel { stage: "reused".into() },
			),
			b"free",
		)
		.await
		.unwrap();
	assert_eq!(
		std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
			.unwrap()
			.len(),
		8
	);
	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[crate::r#async::test]
async fn packed_slots_wait_for_mapped_readers_before_reuse() {
	let backend = backend_with_mode(ResourceStorageMode::Packed);
	let id = crate::ResourceId::new("mapped.test");
	backend
		.store(ProcessedAsset::new(id, MockShaderModel { stage: "old".into() }), b"old!")
		.await
		.unwrap();
	let (_, reader) = backend.read(id).await.unwrap();
	let old_backing = reader.into_backing_storage().await.unwrap();

	backend
		.store(ProcessedAsset::new(id, MockShaderModel { stage: "new".into() }), b"new!")
		.await
		.unwrap();
	backend
		.store(
			ProcessedAsset::new(
				crate::ResourceId::new("while-mapped.test"),
				MockShaderModel { stage: "held".into() },
			),
			b"held",
		)
		.await
		.unwrap();

	assert_eq!(old_backing.as_slice(), b"old!");
	assert_eq!(
		std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
			.unwrap()
			.len(),
		12
	);

	drop(old_backing);
	backend
		.store(
			ProcessedAsset::new(
				crate::ResourceId::new("after-map.test"),
				MockShaderModel { stage: "free".into() },
			),
			b"free",
		)
		.await
		.unwrap();
	assert_eq!(
		std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
			.unwrap()
			.len(),
		12
	);
	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[crate::r#async::test]
async fn packed_query_readers_also_lease_their_slots() {
	let backend = backend_with_mode(ResourceStorageMode::Packed);
	let id = crate::ResourceId::new("query-mapped.test");
	let material = || MockMaterialModel {
		group: "opaque".into(),
		tag: "held".into(),
	};
	backend.store(ProcessedAsset::new(id, material()), b"old!").await.unwrap();
	let page = backend
		.query(Query::new("MockMaterial").eq("name", "query-mapped.test"))
		.await
		.unwrap();
	let (_, reader) = page.items.into_iter().next().unwrap();
	let old_backing = reader.into_backing_storage().await.unwrap();

	backend.store(ProcessedAsset::new(id, material()), b"new!").await.unwrap();
	backend
		.store(
			ProcessedAsset::new(
				crate::ResourceId::new("query-held.test"),
				MockShaderModel { stage: "held".into() },
			),
			b"held",
		)
		.await
		.unwrap();

	assert_eq!(old_backing.as_slice(), b"old!");
	assert_eq!(
		std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
			.unwrap()
			.len(),
		12
	);
	drop(old_backing);
	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[crate::r#async::test]
async fn abandoned_and_failed_packed_transactions_return_their_reservations() {
	let backend = backend_with_mode(ResourceStorageMode::Packed);
	let transaction = WriteStorageBackend::begin_resource(&backend, crate::ResourceId::new("abandoned.test"), 4)
		.await
		.unwrap();
	drop(transaction);
	let failed_id = crate::ResourceId::new("failed.test");
	let mut transaction = WriteStorageBackend::begin_resource(&backend, failed_id, 4).await.unwrap();
	transaction.write_all(b"bad").await.unwrap();
	assert!(
		transaction
			.commit(
				ProcessedAsset::new(failed_id, MockShaderModel { stage: "failed".into() }),
				&std::alloc::Global,
			)
			.await
			.is_err()
	);

	backend
		.store(
			ProcessedAsset::new(
				crate::ResourceId::new("after-failure.test"),
				MockShaderModel { stage: "reused".into() },
			),
			b"good",
		)
		.await
		.unwrap();
	assert_eq!(
		std::fs::metadata(backend.base_path.join(PACKED_RESOURCES_FILE))
			.unwrap()
			.len(),
		4
	);
	std::fs::remove_dir_all(&backend.base_path).unwrap();
}

#[test]
fn read_only_signature_validation_rejects_missing_and_stale_resource_stores() {
	let resources_path = unique_temp_dir("byte-engine-read-only-signature-tests");
	std::fs::create_dir_all(&resources_path).unwrap();

	assert!(validate_resource_management_signature(&resources_path).is_err());
	std::fs::write(resources_path.join(RESOURCE_MANAGEMENT_SIGNATURE_FILE), "stale").unwrap();

	assert!(validate_resource_management_signature(&resources_path).is_err());
	std::fs::write(
		resources_path.join(RESOURCE_MANAGEMENT_SIGNATURE_FILE),
		RESOURCE_MANAGEMENT_CODE_HASH,
	)
	.unwrap();

	assert_eq!(validate_resource_management_signature(&resources_path), Ok(()));

	std::fs::remove_dir_all(resources_path).unwrap();
}

async fn store_mock<T: Model>(backend: &ReDBStorageBackend, id: &str, resource: T) {
	let asset = ProcessedAsset::new(crate::ResourceId::new(id), resource);
	backend.store(asset, id.as_bytes()).await.unwrap();
}

async fn query_ids(backend: &ReDBStorageBackend, query: Query) -> (Vec<String>, Option<super::QueryCursor>) {
	let page = backend.query(query).await.unwrap();
	(page.items.into_iter().map(|(resource, _)| resource.id).collect(), page.cursor)
}

#[crate::r#async::test]
async fn queries_page_complete_results_and_report_malformed_cursors() {
	let backend = backend();
	for index in 0..8 {
		let tag = if index % 2 == 0 { "hero" } else { "prop" };
		store_mock(&backend, &format!("materials/{index}"), material("opaque", tag)).await;
	}

	// Later predicates filter index entries, yet every page but the last stays full and none is lost.
	let mut ids = query_all_pages(
		&backend,
		Query::new("MockMaterial").eq("group", "opaque").eq("tag", "hero"),
		2,
	)
	.await;
	ids.sort();
	assert_eq!(ids, vec!["materials/0", "materials/2", "materials/4", "materials/6"]);
	assert_eq!(query_all_pages(&backend, Query::new("MockMaterial"), 3).await.len(), 8);

	// A page that holds exactly the remaining matches has no cursor.
	let (ids, cursor) = query_ids(&backend, Query::new("MockMaterial").eq("tag", "prop").limit(4)).await;
	assert_eq!((ids.len(), cursor.is_none()), (4, true));

	let error = backend
		.query(Query::new("MockMaterial").limit(2).cursor(QueryCursor::new(Vec::new())))
		.await
		.unwrap_err();
	assert_eq!(error, QueryError::InvalidCursor);
}

#[crate::r#async::test]
async fn queries_match_whole_values_of_the_latest_stored_properties() {
	let backend = backend();
	store_mock(&backend, "materials/a", material("opaque", "hero")).await;
	store_mock(&backend, "materials/b", material("opaque", "heroic")).await;
	store_mock(&backend, "materials/c", material("opaque", "prop")).await;
	store_mock(&backend, "materials/c", material("opaque", "hero")).await;
	store_mock(&backend, "materials/d", material("opaque", "hero")).await;
	backend.delete(crate::ResourceId::new("materials/d"), &mut |_| true).await.unwrap();

	let ids = async |query: Query| {
		let mut ids = query_ids(&backend, query).await.0;
		ids.sort();
		ids
	};
	assert_eq!(
		ids(Query::new("MockMaterial").eq("name", "materials/b")).await,
		vec!["materials/b"]
	);
	assert_eq!(
		ids(Query::new("MockMaterial").eq("tag", "hero")).await,
		vec!["materials/a", "materials/c"]
	);
	assert!(ids(Query::new("MockMaterial").eq("tag", "her")).await.is_empty());
	assert!(ids(Query::new("MockMaterial").eq("tag", "prop")).await.is_empty());
	assert!(ids(Query::new("MockMaterial").eq("name", "materials/d")).await.is_empty());
}

fn material(group: &str, tag: &str) -> MockMaterialModel {
	MockMaterialModel {
		group: group.into(),
		tag: tag.into(),
	}
}

/// Drains every page of `query` with `limit` results per page, asserting no page exceeds it.
async fn query_all_pages(backend: &ReDBStorageBackend, query: Query, limit: usize) -> Vec<String> {
	let mut ids = Vec::new();
	let mut cursor = None;
	loop {
		let mut page_query = query.clone().limit(limit);
		if let Some(cursor) = cursor.take() {
			page_query = page_query.cursor(cursor);
		}
		let (page, next) = query_ids(backend, page_query).await;
		assert!(page.len() <= limit);
		ids.extend(page);
		match next {
			Some(next) => cursor = Some(next),
			None => return ids,
		}
	}
}

#[crate::r#async::test]
async fn query_does_not_match_classes_that_share_a_prefix() {
	#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
	struct MockMaterialExtraModel {
		group: String,
	}

	impl Model for MockMaterialExtraModel {
		fn get_class() -> &'static str {
			"MockMaterialExtra"
		}

		fn queryable_properties(&self, _: &str) -> Vec<crate::QueryableProperty> {
			vec![crate::QueryableProperty {
				name: "group".to_string(),
				value: crate::QueryableValue::String(self.group.clone()),
			}]
		}
	}

	let backend = backend();
	store_mock(&backend, "materials/a", material("opaque", "hero")).await;
	store_mock(&backend, "extras/a", MockMaterialExtraModel { group: "opaque".into() }).await;

	let (by_class, _) = query_ids(&backend, Query::new("MockMaterial")).await;
	let (by_property, _) = query_ids(&backend, Query::new("MockMaterial").eq("group", "opaque")).await;

	assert_eq!(by_class, vec!["materials/a"]);
	assert_eq!(by_property, vec!["materials/a"]);
}

#[crate::r#async::test]
async fn packed_stores_answer_class_and_property_queries() {
	let backend = backend_with_mode(ResourceStorageMode::Packed);
	store_mock(&backend, "materials/a", material("opaque", "hero")).await;
	store_mock(&backend, "materials/b", material("transparent", "hero")).await;

	let mut all = query_all_pages(&backend, Query::new("MockMaterial"), 1).await;
	all.sort();
	let (opaque, _) = query_ids(&backend, Query::new("MockMaterial").eq("group", "opaque")).await;

	assert_eq!(all, vec!["materials/a", "materials/b"]);
	assert_eq!(opaque, vec!["materials/a"]);
}

fn variant_for(domain: &str) -> crate::resources::shading::material::VariantModel {
	use crate::resources::shading::material::{MaterialModel, VariantModel};

	let material = MaterialModel {
		double_sided: false,
		alpha_mode: crate::types::AlphaMode::Opaque,
		displacement_bound: 0.0,
		shaders: Vec::new(),
		domain: domain.to_string(),
		parameters: Vec::new(),
		program: crate::resources::shading::material::MaterialProgram {
			graph: String::new(),
			parameters: Vec::new(),
			identity: 0,
			reads_backdrop: false,
			translucent: false,
			displaces: false,
		},
	};
	VariantModel {
		material: crate::ReferenceModel::new("materials/shared.material", 0, 0, &material, None),
		variables: Vec::new(),
		alpha_mode: crate::types::AlphaMode::Opaque,
		double_sided: false,
		displacement_bound: 0.0,
	}
}

#[cfg(debug_assertions)]
#[crate::r#async::test]
async fn references_are_stored_with_the_resource_and_removed_with_it() {
	use crate::resources::{
		shading::material::{ValueModel, VariantVariableModel},
		shading::pipeline::{Pipeline, PipelineKind},
	};

	let backend = backend();
	let mut variant = variant_for("World");
	// Two variables name the same image, which the references list once.
	for name in ["albedo", "albedo-again"] {
		variant.variables.push(VariantVariableModel {
			name: name.to_string(),
			r#type: "Texture2D".to_string(),
			value: ValueModel::Image(crate::Link::new("textures/albedo.png")),
			dynamic: false,
		});
	}
	let compute = |shader: &str| Pipeline {
		name: "compute".to_string(),
		kind: PipelineKind::Compute {
			shader: shader.to_string(),
			push_constants: Vec::new(),
		},
	};

	store_mock(&backend, "materials/hero.variant", variant).await;
	store_mock(&backend, "pipelines/replaced.pipeline", compute("shaders/first.besl")).await;
	store_mock(&backend, "pipelines/replaced.pipeline", compute("shaders/second.besl")).await;
	store_mock(&backend, "pipelines/kept.pipeline", compute("shaders/kept.besl")).await;

	let mut references = backend.references().unwrap();
	references.sort();
	assert_eq!(
		references,
		[
			(
				"materials/hero.variant".to_string(),
				vec!["materials/shared.material".to_string(), "textures/albedo.png".to_string()]
			),
			("pipelines/kept.pipeline".to_string(), vec!["shaders/kept.besl".to_string()]),
			(
				"pipelines/replaced.pipeline".to_string(),
				vec!["shaders/second.besl".to_string()]
			),
		]
	);

	backend
		.delete(crate::ResourceId::new("pipelines/replaced.pipeline"), &mut |_| true)
		.await
		.unwrap();
	assert_eq!(backend.references().unwrap().len(), 2);

	backend.clear().await.unwrap();
	assert!(backend.references().unwrap().is_empty());
}

// Windows locks the open database against other readers, so its file can't be copied there.
#[cfg(not(windows))]
#[crate::r#async::test]
async fn a_store_its_program_never_closed_opens_without_checking_every_page() {
	let backend = backend();
	store_mock(&backend, "materials/kept", material("opaque", "kept")).await;
	backend.persist().await.unwrap();
	// Stored after the last durable commit, as a program that stops in the middle of a bake leaves it.
	store_mock(&backend, "materials/unsaved", material("opaque", "unsaved")).await;

	// The copy is the store as the disk holds it while its program still has it open.
	let copy = unique_temp_dir("byte-engine-redb-tests").join("resources.db");
	std::fs::copy(backend.base_path.join("resources.db"), &copy).unwrap();
	let opened = redb::Builder::new()
		.set_repair_callback(|_| panic!("opening the store checked every page"))
		.create(&copy)
		.unwrap();

	use redb::{ReadableDatabase as _, ReadableTableMetadata as _};
	let resources = opened.begin_read().unwrap().open_table(super::RESOURCES_TABLE).unwrap();
	assert_eq!(resources.len().unwrap(), 1, "only what was made durable is there");
}

#[crate::r#async::test]
async fn variant_query_ids_match_the_material_domain() {
	let backend = backend();
	store_mock(&backend, "materials/world.variant", variant_for("World")).await;
	store_mock(&backend, "materials/ui.variant", variant_for("UI")).await;
	let resource_manager = crate::ResourceManager::new(backend);

	let page = resource_manager
		.query_ids(Query::new("Variant").eq("domain", "World"))
		.await
		.unwrap();

	assert_eq!(page.items, vec!["materials/world.variant"]);
}

#[cfg(debug_assertions)]
#[crate::r#async::test]
async fn trace_round_trips_without_creating_a_resource_and_delete_clears_it() {
	let backend = backend();
	let id = crate::ResourceId::new("broken.asset");
	let items = vec![ResourceTraceItem::new(
		ResourceTraceLevel::Error,
		"Asset is malformed. The most likely cause is invalid fixture data.".to_string(),
	)];

	backend.replace_trace(id, &items).unwrap();

	assert_eq!(backend.read_trace(id).await.unwrap(), items);
	assert_eq!(backend.traces().unwrap(), [("broken.asset".to_string(), items.clone())]);
	assert!(backend.read(id).await.is_none());
	assert!(backend.list().await.unwrap().is_empty());

	backend.delete(id, &mut |_| true).await.unwrap();

	assert!(backend.read_trace(id).await.unwrap().is_empty());
	assert!(backend.traces().unwrap().is_empty());
}
