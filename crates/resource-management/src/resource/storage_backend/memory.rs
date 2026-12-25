//! Keep baked resources in memory so a bake can run without touching the disk.

use utils::{hash::HashMap, sync::Mutex};

use super::*;
use crate::resource::reader::{ResourceReaderBacking, StoredResourceReader};

/// The `MemoryStorageBackend` struct holds baked resources and their development traces in memory, for dry-run bakes
/// and tests that must not write a resource store to disk.
///
/// An [`AssetManager`](crate::asset::manager::AssetManager) owns the store it bakes into, so read what it baked through
/// [`AssetManager::resource_storage`](crate::asset::manager::AssetManager::resource_storage) before dropping it, with
/// [`ReadStorageBackend::list`] and [`ReadStorageBackend::read`], then turn it into JSON with
/// [`crate::tools::inspect::inspect_resource`].
#[derive(Default)]
pub struct MemoryStorageBackend {
	/// Serialized resource metadata and stored payload bytes by resource ID.
	resources: Mutex<HashMap<String, (Box<[u8]>, Box<[u8]>)>>,
	/// What each resource ID's bake observed and stored, by ID.
	provenance: Mutex<HashMap<String, Provenance>>,
	#[cfg(debug_assertions)]
	traces: Mutex<HashMap<String, Vec<crate::ResourceTraceItem>>>,
}

impl MemoryStorageBackend {
	/// Creates an empty store. Pass it to [`AssetManager::new`](crate::asset::manager::AssetManager::new) as the
	/// resource storage backend.
	pub fn new() -> Self {
		Self::default()
	}
}

/// Test helpers that read stored resources without going through the asynchronous reader.
#[cfg(test)]
impl MemoryStorageBackend {
	pub fn get_resources(&self) -> Vec<ProcessedAsset> {
		self.resources
			.lock()
			.values()
			.map(|(metadata, _)| stored_asset(metadata))
			.collect()
	}

	pub fn get_resource(&self, name: ResourceId<'_>) -> Option<ProcessedAsset> {
		self.resources
			.lock()
			.get(name.as_ref())
			.map(|(metadata, _)| stored_asset(metadata))
	}

	pub fn get_resource_data_by_name(&self, name: ResourceId<'_>) -> Option<Box<[u8]>> {
		let resources = self.resources.lock();
		let (metadata, stored) = resources.get(name.as_ref())?;
		let serialized: SerializableResource = crate::from_slice(metadata).ok()?;

		match serialized.encoding() {
			crate::resource::ResourcePayloadEncoding::Raw => Some(stored.clone()),
			crate::resource::ResourcePayloadEncoding::Cpu => {
				let mut decoded = vec![0; serialized.size()].into_boxed_slice();
				crate::resource::compression::decompress_into(stored, &mut decoded).ok()?;
				Some(decoded)
			}
			crate::resource::ResourcePayloadEncoding::MetalIoLz4
			| crate::resource::ResourcePayloadEncoding::DirectStorageGDeflate => None,
		}
	}
}

/// Rebuilds the asset a test stored from its serialized metadata.
#[cfg(test)]
fn stored_asset(metadata: &[u8]) -> ProcessedAsset {
	let resource: SerializableResource = crate::from_slice(metadata).unwrap();
	ProcessedAsset {
		id: resource.id,
		class: resource.class,
		resource: resource.resource,
		streams: resource.streams,
		queryable_properties: resource.queryable_properties,
		#[cfg(debug_assertions)]
		references: Vec::new(),
		compression: crate::resource::ResourceCompressionPolicy::Enabled,
		producer: None,
	}
}

impl ReadStorageBackend for MemoryStorageBackend {
	#[cfg(test)]
	fn as_memory(&self) -> Option<&MemoryStorageBackend> {
		Some(self)
	}

	fn list(&self) -> BoxedFuture<'_, Result<Vec<SerializableResource>, String>> {
		crate::r#async::future(async {
			self.resources
				.lock()
				.values()
				.map(|(metadata, _)| {
					crate::from_slice(metadata).map_err(|error| {
						format!(
							"Failed to list resources. The most likely cause is corrupt in-memory resource metadata. Error: {error}"
						)
					})
				})
				.collect()
		})
	}

	fn read<'a>(&'a self, id: ResourceId<'a>) -> BoxedFuture<'a, Option<(SerializableResource, MultiResourceReader)>> {
		crate::r#async::future(async move {
			let (resource, data) = self.resources.lock().get(id.as_ref()).cloned()?;
			let resource: SerializableResource = crate::from_slice(&resource).ok()?;

			let resource_reader: MultiResourceReader = Box::new(StoredResourceReader::new(
				ResourceReaderBacking::Buffer(data),
				resource.encoding(),
				resource.size(),
			));

			Some((resource, resource_reader))
		})
	}

	fn read_metadata<'a>(&'a self, id: ResourceId<'a>) -> BoxedFuture<'a, Option<SerializableResource>> {
		crate::r#async::future(async move {
			let resources = self.resources.lock();
			let (metadata, _) = resources.get(id.as_ref())?;
			crate::from_slice(metadata).ok()
		})
	}

	/// Scans every resource in ID order, because a memory store holds only what one bake or test produced. The cursor
	/// is the last ID a page returned.
	fn query(
		&self,
		query: Query,
	) -> BoxedFuture<'_, Result<QueryPage<(SerializableResource, MultiResourceReader)>, QueryError>> {
		crate::r#async::future(async move {
			if query.limit == 0 {
				return Ok(QueryPage {
					items: Vec::new(),
					cursor: None,
				});
			}
			let mut ids = {
				let after = query.cursor.as_ref().map(|cursor| cursor.token.as_slice());
				let mut aligned = rkyv::util::AlignedVec::<16>::new();
				let resources = self.resources.lock();
				let mut ids = Vec::new();
				for (id, (metadata, _)) in resources.iter() {
					if after.is_some_and(|after| id.as_bytes() <= after) {
						continue;
					}
					// Archived metadata must be aligned, which the boxed bytes do not promise.
					aligned.clear();
					aligned.extend_from_slice(metadata);
					let archived =
						crate::archived_from_slice::<SerializableResource>(&aligned).map_err(|_| QueryError::StorageFailure)?;
					if query.matches_archived(archived) {
						ids.push(id.clone());
					}
				}
				ids
			};
			ids.sort_unstable();
			let cursor = (ids.len() > query.limit).then(|| QueryCursor::new(ids[query.limit - 1].clone().into_bytes()));
			ids.truncate(query.limit);

			let mut items = Vec::with_capacity(ids.len());
			for id in &ids {
				// A resource deleted since the scan is simply left out.
				if let Some(item) = ReadStorageBackend::read(self, ResourceId::new(id)).await {
					items.push(item);
				}
			}
			Ok(QueryPage { items, cursor })
		})
	}

	fn query_metadata(&self, query: Query) -> BoxedFuture<'_, Result<QueryPage<SerializableResource>, QueryError>> {
		crate::r#async::future(async move {
			if query.limit == 0 {
				return Ok(QueryPage {
					items: Vec::new(),
					cursor: None,
				});
			}
			let resources = self.resources.lock();
			let after = query.cursor.as_ref().map(|cursor| cursor.token.as_slice());
			let mut aligned = rkyv::util::AlignedVec::<16>::new();
			let mut ids = Vec::new();
			for (id, (metadata, _)) in resources.iter() {
				if after.is_some_and(|after| id.as_bytes() <= after) {
					continue;
				}
				aligned.clear();
				aligned.extend_from_slice(metadata);
				let archived =
					crate::archived_from_slice::<SerializableResource>(&aligned).map_err(|_| QueryError::StorageFailure)?;
				if query.matches_archived(archived) {
					ids.push(id.as_str());
				}
			}
			ids.sort_unstable();
			let cursor = (ids.len() > query.limit).then(|| QueryCursor::new(ids[query.limit - 1].as_bytes().to_vec()));
			ids.truncate(query.limit);

			let mut items = Vec::with_capacity(ids.len());
			for id in ids {
				if let Some((metadata, _)) = resources.get(id) {
					items.push(crate::from_slice(metadata).map_err(|_| QueryError::StorageFailure)?);
				}
			}
			Ok(QueryPage { items, cursor })
		})
	}

	fn read_provenance(&self, id: ResourceId<'_>) -> Result<Option<Provenance>, String> {
		Ok(self.provenance.lock().get(id.as_ref()).cloned())
	}

	#[cfg(debug_assertions)]
	fn read_trace<'a>(&'a self, id: ResourceId<'a>) -> BoxedFuture<'a, Result<Vec<crate::ResourceTraceItem>, String>> {
		crate::r#async::future(async move { Ok(self.traces.lock().get(id.as_ref()).cloned().unwrap_or_default()) })
	}
}

impl WriteStorageBackend for MemoryStorageBackend {
	fn clear(&self) -> BoxedFuture<'_, Result<(), String>> {
		Box::pin(async {
			self.resources.lock().clear();
			self.provenance.lock().clear();
			#[cfg(debug_assertions)]
			self.traces.lock().clear();
			Ok(())
		})
	}

	fn delete<'a>(
		&'a self,
		id: ResourceId<'a>,
		decide: &'a mut dyn FnMut(&mut Provenance) -> bool,
	) -> BoxedFuture<'a, Result<bool, String>> {
		Box::pin(async move {
			// The records lock first, as when storing, and stay locked until the resource is gone.
			let mut records = self.provenance.lock();
			let mut delete = false;
			update_record(&mut records, id.as_ref(), &mut |record| {
				delete = decide(record);
				true
			});
			if delete {
				records.remove(id.as_ref());
				self.resources.lock().remove(id.as_ref());
				#[cfg(debug_assertions)]
				self.traces.lock().remove(id.as_ref());
			}
			Ok(delete)
		})
	}

	fn begin_resource<'a>(&'a self, id: ResourceId<'_>, size: usize) -> BoxedFuture<'a, Result<ResourceTransaction<'a>, ()>> {
		let resource_id = crate::resource::ResourceId::from(id.as_ref());
		Box::pin(async move {
			let writer = ResourceWriter::memory(size)?;
			Ok(ResourceTransaction::new(self, resource_id, None, writer))
		})
	}

	fn update_provenance(&self, id: ResourceId<'_>, update: &mut dyn FnMut(&mut Provenance) -> bool) -> Result<(), String> {
		update_record(&mut self.provenance.lock(), id.as_ref(), update);
		Ok(())
	}

	#[cfg(debug_assertions)]
	fn replace_trace(&self, id: ResourceId<'_>, items: &[crate::ResourceTraceItem]) -> Result<(), String> {
		let mut traces = self.traces.lock();
		if items.is_empty() {
			traces.remove(id.as_ref());
		} else {
			traces.insert(id.to_string(), items.to_vec());
		}
		Ok(())
	}
}

impl ResourceTransactionCommit for MemoryStorageBackend {
	fn commit_resources(
		&self,
		resources: Vec<WrittenResource>,
		allocator: &dyn std::alloc::Allocator,
	) -> Result<Vec<SerializableResource>, ()> {
		// Everything that can fail runs before anything is published, so a group publishes whole or not at all.
		let mut prepared = Vec::with_capacity(resources.len());
		for WrittenResource {
			mut resource, output, ..
		} in resources
		{
			let producer = resource.take_producer();
			let hash = output.hash();
			let size = output.size();
			let stored_size = output.stored_size();
			let encoding = output.encoding();
			let data = output.into_memory()?;
			let container = resource.into_serializable(hash, size, stored_size, encoding);
			let serialized_container = crate::to_vec_in(&container, allocator).map_err(|_| ())?;
			let stored = (serialized_container.to_vec().into(), data.into_boxed_slice());
			prepared.push((producer, stored, container));
		}

		// The records lock first and stay locked, so a reader that finds a resource finds its records too.
		let mut records = self.provenance.lock();
		let mut stored_resources = self.resources.lock();
		let mut containers = Vec::with_capacity(prepared.len());
		for (producer, stored, container) in prepared {
			if let Some(producer) = &producer {
				update_record(&mut records, container.id(), &mut |record| record.add_producer(producer));
				update_record(&mut records, producer, &mut |record| record.add_output(container.id()));
			}
			stored_resources.insert(container.id().to_string(), stored);
			containers.push(container);
		}

		Ok(containers)
	}
}

/// Applies `update` to the record of `id` in `records`, starting from an empty one, and removes a record it leaves empty.
fn update_record(records: &mut HashMap<String, Provenance>, id: &str, update: &mut dyn FnMut(&mut Provenance) -> bool) {
	match records.get_mut(id) {
		Some(record) => {
			if update(record) && record.is_empty() {
				records.remove(id);
			}
		}
		None => {
			let mut record = Provenance::default();
			if update(&mut record) && !record.is_empty() {
				records.insert(id.to_owned(), record);
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use std::alloc::Global;

	use super::*;

	#[crate::r#async::test]
	async fn zero_limit_query_on_non_empty_memory_store_returns_empty_without_underflow() {
		let store = MemoryStorageBackend::new();
		let asset = ProcessedAsset::new_with_serialized("item", "test_class", vec![1, 2, 3]);
		store.store_in(asset, &[1, 2, 3], &Global).await.unwrap();

		let mut query = Query::new("test_class");
		query.limit = 0;

		let page = store.query(query.clone()).await.unwrap();
		assert!(page.items.is_empty());
		assert!(page.cursor.is_none());

		let meta_page = store.query_metadata(query).await.unwrap();
		assert!(meta_page.items.is_empty());
		assert!(meta_page.cursor.is_none());
	}
}
