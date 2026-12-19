use std::hash::Hasher;

use serde::{Serialize, ser::SerializeStruct};

use crate::{
	LoadResults, Model, Resource, ResourceId, StreamDescription,
	resource::{ReadTargets, ReadTargetsMut, resource_handler::MultiResourceReader},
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

/// The `Link` struct lets a resource name another resource by its ID alone, typed by the class it names.
///
/// `Link<VariantModel>` names a material variant; a plain `Link` names a resource of any class, for a list that mixes
/// classes, such as the resources a level places. A model stores a link as the ID string and nothing else of the named
/// resource, so resources that share one never copy it.
///
/// A handler gets one from [`BakeContext::bake_dependency`](crate::BakeContext::bake_dependency), which waits for the
/// named resource and makes it an input of the bake, or from [`BakeContext::link`](crate::BakeContext::link), which
/// starts the named resource's bake and returns at once. See [links](/docs/reference/resource-management#links).
///
/// Next, await [`Solver::solve`](crate::Solver::solve) to load the named resource, or request it through
/// [`ResourceManager::request`](crate::ResourceManager::request) with [`Self::id`] when your system needs it.
pub struct Link<M = ()> {
	id: String,
	/// The class the link names. A function pointer, so the link is `Send` and `Sync` whatever the model is.
	class: std::marker::PhantomData<fn() -> M>,
}

impl<M> Link<M> {
	/// Names `id` without starting its bake, for a resource built in memory or a model laid out apart from its bake,
	/// such as a level's links, whose handler then starts each one with
	/// [`BakeContext::link`](crate::BakeContext::link). A handler takes every other link from its
	/// [`BakeContext`](crate::BakeContext), so a stored link names a resource whose bake was started.
	pub fn new(id: impl Into<String>) -> Self {
		Self {
			id: id.into(),
			class: std::marker::PhantomData,
		}
	}

	/// Returns the ID of the linked resource.
	pub fn id(&self) -> ResourceId<'_> {
		ResourceId::new(&self.id)
	}

	/// Returns the ID of the linked resource as text, for a key, a comparison, or a message.
	pub fn as_str(&self) -> &str {
		&self.id
	}

	/// Names the same resource as a link of class `N`, for code that learned the class another way, such as from
	/// [`BakeContext::stored_class`](crate::BakeContext::stored_class).
	pub fn cast<N>(self) -> Link<N> {
		Link::new(self.id)
	}
}

/// A link reads as the ID it names, so it passes wherever a resource ID string is expected, such as
/// [`ResourceManager::request`](crate::ResourceManager::request).
impl<M> std::ops::Deref for Link<M> {
	type Target = str;

	fn deref(&self) -> &str {
		&self.id
	}
}

impl<M: Model> Link<M> {
	/// Returns the stored class of the linked resource, which is its model's class.
	pub fn class(&self) -> &'static str {
		M::get_class()
	}
}

// The implementations below are written out instead of derived so none of them asks anything of `M`: a model can link
// its own class, as a fused pipeline links its step pipelines, and a derive's bound on `M` would never resolve.

impl<M> std::fmt::Debug for Link<M> {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_tuple("Link").field(&self.id).finish()
	}
}

impl<M> std::fmt::Display for Link<M> {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str(&self.id)
	}
}

impl<M> Clone for Link<M> {
	fn clone(&self) -> Self {
		Self::new(self.id.clone())
	}
}

impl<M> PartialEq for Link<M> {
	fn eq(&self, other: &Self) -> bool {
		self.id == other.id
	}
}

impl<M> Eq for Link<M> {}

impl<M> std::hash::Hash for Link<M> {
	fn hash<H: Hasher>(&self, state: &mut H) {
		self.id.hash(state);
	}
}

impl<M> Serialize for Link<M> {
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		serializer.serialize_str(&self.id)
	}
}

impl<'de, M> serde::Deserialize<'de> for Link<M> {
	fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
		String::deserialize(deserializer).map(Self::new)
	}
}

// A link is archived as its ID string, so the archive holds nothing else of it.

impl<M> rkyv::Archive for Link<M> {
	type Archived = rkyv::string::ArchivedString;
	type Resolver = rkyv::string::StringResolver;

	fn resolve(&self, resolver: Self::Resolver, out: rkyv::Place<Self::Archived>) {
		self.id.resolve(resolver, out);
	}
}

impl<M, S: rkyv::rancor::Fallible + ?Sized> rkyv::Serialize<S> for Link<M>
where
	String: rkyv::Serialize<S>,
{
	fn serialize(&self, serializer: &mut S) -> Result<Self::Resolver, S::Error> {
		rkyv::Serialize::serialize(&self.id, serializer)
	}
}

impl<M, D: rkyv::rancor::Fallible + ?Sized> rkyv::Deserialize<Link<M>, D> for rkyv::string::ArchivedString {
	fn deserialize(&self, _: &mut D) -> Result<Link<M>, D::Error> {
		Ok(Link::new(self.as_str()))
	}
}
