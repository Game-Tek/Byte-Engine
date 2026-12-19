use std::hash::Hasher;

use serde::{Serialize, ser::SerializeStruct};

use crate::{
	DataStorage, LoadResults, Model, Resource, ResourceId, StreamDescription,
	resource::{ReadTargets, ReadTargetsMut, resource_handler::MultiResourceReader},
	to_vec,
};

#[derive(Debug)]
/// The `Reference` struct provides metadata, runtime state, and deferred binary data for a loaded resource.
///
/// Use the size metadata to reserve destination memory before loading the binary
/// data. Await [`ResourceManager::request`](crate::ResourceManager::request) to
/// obtain a reader that supplies the resource data.
/// Inspect typed metadata through [`Self::resource`], then await [`Self::load`]
/// if the consuming system also needs the binary payload.
pub struct Reference<T: Resource> {
	pub id: String,
	pub hash: u64,
	pub size: usize,
	pub resource: T,
	reader: Option<MultiResourceReader>,
	streams: Option<Vec<StreamDescription>>,
}

impl<'a, T: Resource + 'a> Serialize for Reference<T> {
	fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
	where
		S: serde::Serializer,
	{
		let mut state = serializer.serialize_struct("TypedDocument", 3)?;

		state.serialize_field("id", &self.id)?;
		state.serialize_field("hash", &self.hash)?;
		state.serialize_field("class", &self.resource.get_class())?;

		state.end()
	}
}

impl<'a, T: Resource + 'a> Reference<T> {
	/// Creates an in-memory resource reference without deferred binary payload data.
	///
	/// Use this for resources constructed directly by an application or test. The
	/// resulting reference cannot load binary data because it has no reader.
	/// Next, pass it to APIs that consume only [`Self::resource`].
	pub fn in_memory(id: impl Into<String>, resource: T) -> Self {
		Self {
			id: id.into(),
			hash: 0,
			size: 0,
			resource,
			reader: None,
			streams: None,
		}
	}

	/// Builds a reference from the record storage returned for it, keeping `reader` for its binary data.
	///
	/// [`StoredModel`](crate::StoredModel) implementations call this once they have solved the record's model.
	pub fn from_stored(stored: crate::SerializableResource, resource: T, reader: MultiResourceReader) -> Self {
		Reference {
			id: stored.id,
			hash: stored.hash,
			size: stored.size,
			resource,
			reader: Some(reader),
			streams: stored.streams,
		}
	}

	pub fn id(&self) -> &str {
		&self.id
	}

	pub fn hash(&self) -> u64 {
		self.hash
	}

	pub fn resource(&self) -> &T {
		&self.resource
	}

	pub fn resource_mut(&mut self) -> &mut T {
		&mut self.resource
	}

	/// Returns the named decoded ranges in the resource's binary data.
	pub fn streams(&self) -> Option<&[StreamDescription]> {
		self.streams.as_deref()
	}

	/// Returns whether the deferred data must be loaded through native GPU resource I/O.
	pub fn is_gpu_backed(&self) -> bool {
		self.encoding().is_gpu_backed()
	}

	/// Returns the storage and delivery encoding recorded for the deferred payload.
	///
	/// [`Self::load`] always decodes this encoding before returning bytes.
	pub fn encoding(&self) -> crate::resource::ResourcePayloadEncoding {
		self.reader.as_ref().map(|reader| reader.encoding()).unwrap_or_default()
	}

	/// Returns whether loading requires full-resource CPU decompression.
	pub fn requires_cpu_decompression(&self) -> bool {
		self.encoding().requires_cpu_decompression()
	}

	pub fn into_resource(self) -> T {
		self.resource
	}

	pub fn consume_reader(&mut self) -> MultiResourceReader {
		self.reader.take().unwrap()
	}

	pub fn map(self, f: impl FnOnce(T) -> T) -> Self {
		Reference {
			resource: f(self.resource),
			..self
		}
	}

	/// Loads the resource's binary data into the selected read target.
	///
	/// If `read_target` requests backing storage, the reader serves resource-owned bytes directly.
	/// File-backed resources use mapped files when the storage backend supports them. If direct
	/// backing storage is unavailable, the resource falls back to an owned buffer. CPU-compressed
	/// resources require one exact post-decompression buffer, named streams, or reader-owned backing
	/// storage; partial ranges are rejected.
	///
	/// Await this method, then pass the returned [`ReadTargets`] to the renderer,
	/// audio system, or other consumer together with the metadata from
	/// [`Self::resource`].
	pub async fn load<'s>(&'s mut self, read_target: ReadTargetsMut<'a>) -> Result<ReadTargets<'a>, LoadResults> {
		let reader = self.reader.take().ok_or(LoadResults::NoReadTarget)?;

		if matches!(read_target, ReadTargetsMut::BackingStorage) {
			let encoding = reader.encoding();
			return match reader.into_backing_storage().await {
				Ok(backing) => Ok(ReadTargets::Backing(backing)),
				// A compressed reader already attempted the complete decode. Retrying
				// into a second allocation would repeat both allocation and decompression.
				Err(_) if encoding.requires_cpu_decompression() => Err(LoadResults::LoadFailed),
				Err(mut reader) => {
					let read_target = ReadTargetsMut::create_buffer(self.size);
					reader
						.read_into(self.streams.as_deref(), read_target)
						.await
						.map_err(|_| LoadResults::LoadFailed)
				}
			};
		}

		let mut reader = reader;
		reader
			.read_into(self.streams.as_deref(), read_target)
			.await
			.map_err(|_| LoadResults::LoadFailed)
	}
}

impl<T: Resource> std::hash::Hash for Reference<T> {
	fn hash<H: Hasher>(&self, state: &mut H) {
		self.id.hash(state);
		self.hash.hash(state);
		self.size.hash(state);
		self.resource.get_class().hash(state);
	}
}

#[derive(Debug, serde::Deserialize, Serialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
/// The `ReferenceModel` struct stores the serializable form of a [`Reference`].
///
/// Await [`Solver::solve`](crate::Solver::solve) before you load binary data or
/// access dependent resources.
pub struct ReferenceModel<T: Model> {
	id: String,
	hash: u64,
	size: usize,
	pub(crate) resource: DataStorage, // TODO: remove this visibility and use proper methods
	#[serde(skip)]
	#[rkyv(with = rkyv::with::Skip)]
	phantom: std::marker::PhantomData<T>,
	streams: Option<Vec<StreamDescription>>,
}

impl<T: Model> Clone for ReferenceModel<T> {
	fn clone(&self) -> Self {
		Self {
			id: self.id.clone(),
			hash: self.hash,
			size: self.size,
			resource: self.resource.clone(),
			phantom: std::marker::PhantomData,
			streams: self.streams.clone(),
		}
	}
}

impl<T: Model> ReferenceModel<T> {
	pub fn new(id: &str, hash: u64, size: usize, resource: &T, streams: Option<Vec<StreamDescription>>) -> Self {
		Self::new_serialized(id, hash, size, to_vec(resource).unwrap(), streams)
	}

	pub fn new_serialized(
		id: &str,
		hash: u64,
		size: usize,
		resource: DataStorage,
		streams: Option<Vec<StreamDescription>>,
	) -> Self {
		ReferenceModel {
			id: id.to_string(),
			hash,
			size,
			resource,
			phantom: std::marker::PhantomData,
			streams,
		}
	}

	pub fn id(&self) -> ResourceId<'_> {
		ResourceId::new(&self.id)
	}

	/// Returns the stored class of the referenced resource, which is always its model's class.
	pub fn class(&self) -> &'static str {
		T::get_class()
	}
}

/// The `Link` struct lets a resource name another resource by its ID alone, so the named resource is stored once
/// however many resources name it.
///
/// A handler gets one from [`BakeContext::link`](crate::BakeContext::link), which starts the named resource's bake
/// and returns at once, and stores it in its model where it only needs the ID, such as the image a material variant
/// samples. That link isn't an input of the bake that stores it.
///
/// A model also holds one for a dependency its bake read but its consumers request themselves, such as the material
/// variants of a mesh. That dependency is an input, which
/// [`BakeContext::bake_dependency`](crate::BakeContext::bake_dependency) records. Solving a model leaves its links as
/// IDs either way. See [links](/docs/reference/resource-management#links).
///
/// Next, request the linked resource through [`ResourceManager::request`](crate::ResourceManager::request) with
/// [`Self::id`] when your system needs it.
#[derive(
	Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
#[serde(transparent)]
pub struct Link {
	id: String,
}

impl Link {
	/// Names `id` without starting its bake. Use it for a model laid out apart from its bake, such as a level's links,
	/// whose handler then starts each one with [`BakeContext::link`](crate::BakeContext::link), and for a dependency
	/// the bake already read, such as a mesh's material variants. Every other link comes from `BakeContext::link`, so
	/// every stored link had its bake started.
	pub(crate) fn new(id: impl Into<String>) -> Self {
		Self { id: id.into() }
	}

	/// Returns the ID of the linked resource.
	pub fn id(&self) -> ResourceId<'_> {
		ResourceId::new(&self.id)
	}
}
