//! Load, cache, and bake engine resources from local or remote storage.
//!
//! Start with the [resource management reference](/docs/reference/resource-management)
//! to choose between development-time asset baking and runtime resource loading.

#![feature(stmt_expr_attributes)]
#![feature(future_join)]
#![feature(portable_simd)]
#![feature(allocator_ext)]
// Existing resource code favors explicit asset pipeline APIs and allocator-aware buffers; these lint classes are tracked as style debt, not warning output.
#![allow(
	clippy::await_holding_lock,
	clippy::bool_assert_comparison,
	clippy::cognitive_complexity,
	clippy::duplicate_mod,
	clippy::empty_line_after_outer_attr,
	clippy::excessive_nesting,
	clippy::extra_unused_lifetimes,
	clippy::format_in_format_args,
	clippy::identity_op,
	clippy::if_same_then_else,
	clippy::items_after_test_module,
	clippy::module_inception,
	clippy::needless_borrow,
	clippy::needless_lifetimes,
	clippy::needless_range_loop,
	clippy::new_without_default,
	clippy::mutable_key_type,
	clippy::question_mark,
	clippy::result_unit_err,
	clippy::tabs_in_doc_comments,
	clippy::to_string_trait_impl,
	clippy::too_many_arguments,
	clippy::too_many_lines,
	clippy::type_complexity,
	clippy::unused_unit,
	clippy::wrong_self_convention,
	unused_imports
)]

use std::alloc::Allocator;

pub(crate) use utils::online_docs_url;

pub mod r#async;
pub mod asset;
mod file_handles;
pub mod formats;
pub mod parameters;
pub mod processing;
pub mod resource;
pub mod resource_id;
pub mod resources;
pub mod shader;
pub mod tools;
pub mod types;

pub use asset::handler::{AssetHandler, BakeContext};
pub use asset::post_process::PostProcess;
#[cfg(debug_assertions)]
pub use asset::{ResourceTrace, ResourceTraceItem, ResourceTraceLevel};
#[cfg(feature = "gpu-processing")]
pub use processing::gpu_worker::GpuWorkerError;
pub use resource::model::Model;
pub use resource::model::{QueryableProperty, QueryableValue};
pub use resource::reference::Reference;
pub use resource::reference::Link;
pub use resource::Resource;
pub use resource::resource_manager::{RequestError, ResourceManager};
pub use resource_id::ResourceId;
pub use resource::solver::{Solver, StoredModel};
pub use resource::stream::Stream;

pub(crate) type DataStorage = Vec<u8>;

pub type ResourceArchiveError = rkyv::rancor::Error;

/// The `ResourceArchive` trait identifies values that the engine can store in its resource archive format.
pub trait ResourceArchive:
	Sized
	+ rkyv::Archive
	+ for<'a> rkyv::Serialize<ResourceHighSerializer<'a, rkyv::ser::writer::IoWriter<Vec<u8>>>>
	+ for<'a, 'b> rkyv::Serialize<ResourceHighSerializer<'a, rkyv::ser::writer::IoWriter<Vec<u8, &'b dyn Allocator>>>>
{
}

impl<T> ResourceArchive for T where
	T: rkyv::Archive
		+ for<'a> rkyv::Serialize<ResourceHighSerializer<'a, rkyv::ser::writer::IoWriter<Vec<u8>>>>
		+ for<'a, 'b> rkyv::Serialize<ResourceHighSerializer<'a, rkyv::ser::writer::IoWriter<Vec<u8, &'b dyn Allocator>>>>
{
}

type ResourceHighSerializer<'a, W> =
	rkyv::api::high::HighSerializer<W, rkyv::ser::allocator::ArenaHandle<'a>, ResourceArchiveError>;

pub(crate) type ResourceHighDeserializer = rkyv::api::high::HighDeserializer<ResourceArchiveError>;

pub(crate) type ResourceHighValidator<'a> = rkyv::api::high::HighValidator<'a, ResourceArchiveError>;

/// Serializes a resource archive value directly into a byte vector for storage.
pub(crate) fn to_vec<T: ResourceArchive>(value: &T) -> Result<Vec<u8>, ResourceArchiveError> {
	rkyv::api::high::to_bytes_in::<_, ResourceArchiveError>(value, rkyv::ser::writer::IoWriter::new(Vec::new()))
		.map(rkyv::ser::writer::IoWriter::into_inner)
}

/// Serializes a resource archive value directly into a byte vector backed by `allocator`.
pub(crate) fn to_vec_in<'a, T: ResourceArchive>(
	value: &T,
	allocator: &'a dyn Allocator,
) -> Result<Vec<u8, &'a dyn Allocator>, ResourceArchiveError> {
	rkyv::api::high::to_bytes_in::<_, ResourceArchiveError>(
		value,
		rkyv::ser::writer::IoWriter::new(Vec::new_in(allocator)),
	)
	.map(rkyv::ser::writer::IoWriter::into_inner)
}

/// Deserializes a resource archive value into an owned Rust value.
pub(crate) fn from_slice<T>(bytes: &[u8]) -> Result<T, ResourceArchiveError>
where
	T: ResourceArchive,
	<T as rkyv::Archive>::Archived:
		for<'a> rkyv::bytecheck::CheckBytes<ResourceHighValidator<'a>> + rkyv::Deserialize<T, ResourceHighDeserializer>,
{
	rkyv::from_bytes::<T, ResourceArchiveError>(bytes)
}

/// Borrows a validated archived resource value directly from storage bytes.
pub(crate) fn archived_from_slice<T>(bytes: &[u8]) -> Result<&<T as rkyv::Archive>::Archived, ResourceArchiveError>
where
	T: ResourceArchive,
	<T as rkyv::Archive>::Archived: for<'a> rkyv::bytecheck::CheckBytes<ResourceHighValidator<'a>>,
{
	rkyv::access::<<T as rkyv::Archive>::Archived, ResourceArchiveError>(bytes)
}

// https://www.yosoygames.com.ar/wp/2018/03/vertex-formats-part-1-compression/

/// The `ProcessedAsset` struct carries a handler's baked metadata and binary data to resource storage.
#[derive(Debug, Clone)]
pub struct ProcessedAsset {
	/// The stable, public resource ID.
	id: String,
	/// The resource class, such as `Texture`, `Mesh`, or `Material`.
	class: String,
	/// The serialized resource metadata.
	resource: DataStorage,
	streams: Option<Vec<StreamDescription>>,
	queryable_properties: Vec<QueryableProperty>,
	/// The IDs the model names, each once, which debug storage records for tools.
	#[cfg(debug_assertions)]
	references: Vec<String>,
	compression: resource::ResourceCompressionPolicy,
	/// The ID of the bake that stores this resource besides the one it was asked for, if any. The store records it in
	/// the same write that publishes the resource; see [`Self::take_producer`].
	producer: Option<String>,
}

impl ProcessedAsset {
	/// Creates processed metadata for one runtime resource with CPU compression enabled.
	///
	/// Next, attach any named ranges with [`Self::with_streams`] or change the
	/// compression policy with [`Self::with_compression`] before passing the
	/// resource to [`WriteStorageBackend::store`](resource::WriteStorageBackend::store).
	pub fn new<T: Model>(id: ResourceId<'_>, resource: T) -> Self {
		ProcessedAsset {
			id: id.to_string(),
			class: T::get_class().to_string(),
			resource: to_vec(&resource).unwrap(),
			streams: None,
			queryable_properties: resource.queryable_properties(id.as_ref()),
			#[cfg(debug_assertions)]
			references: unique_references(resource.references()),
			compression: resource::ResourceCompressionPolicy::Enabled,
			producer: None,
		}
	}

	/// Replaces the metadata with `model`, keeping the ID, streams, and compression policy, so a
	/// [post-process](crate::PostProcess) can change a resource a handler already serialized.
	pub(crate) fn replace_model<T: Model>(&mut self, model: T) {
		debug_assert_eq!(
			T::get_class(),
			self.class,
			"a post-process replaced a resource with a model of another class"
		);
		self.resource = to_vec(&model).unwrap();
		self.queryable_properties = model.queryable_properties(&self.id);
		#[cfg(debug_assertions)]
		{
			self.references = unique_references(model.references());
		}
	}

	/// Returns the IDs the model names, each once, in the order the model first names them.
	#[cfg(debug_assertions)]
	pub(crate) fn references(&self) -> &[String] {
		&self.references
	}

	/// Names `producer` as the bake that stores this resource as one of its other outputs.
	///
	/// A query can find the resource as soon as it is stored, so the record that sends a request for it to its
	/// producer must appear with it, not when the producer's bake ends.
	pub(crate) fn set_producer(&mut self, producer: &str) {
		self.producer = Some(producer.to_owned());
	}

	/// Takes the ID of the bake that stores this resource besides the one it was asked for, if any.
	///
	/// A storage backend records it in the same write that publishes the resource: the producer among the resource's
	/// producers, and the resource among the producer's outputs.
	pub fn take_producer(&mut self) -> Option<String> {
		self.producer.take()
	}

	/// Returns the stable ID that storage must publish for this resource.
	pub fn id(&self) -> &str {
		&self.id
	}

	/// Returns the resource class used by storage policy decisions.
	pub fn class(&self) -> &str {
		&self.class
	}

	pub(crate) fn serialized_metadata(&self) -> &[u8] {
		&self.resource
	}

	/// Returns the named decoded ranges that native GPU encoders lay out independently.
	#[cfg_attr(
		not(all(target_os = "windows", feature = "gpu-processing")),
		allow(dead_code, reason = "Only Windows bakes DirectStorage payloads.")
	)]
	pub(crate) fn streams(&self) -> Option<&[StreamDescription]> {
		self.streams.as_deref()
	}

	/// Returns whether whole-resource storage may apply CPU compression.
	pub fn compression_policy(&self) -> resource::ResourceCompressionPolicy {
		self.compression
	}

	/// Moves processed metadata into a serializable resource container.
	pub fn into_serializable(
		self,
		hash: u64,
		size: usize,
		stored_size: usize,
		encoding: resource::ResourcePayloadEncoding,
	) -> SerializableResource {
		SerializableResource {
			id: self.id,
			hash,
			class: self.class,
			size,
			stored_size,
			encoding,
			resource: self.resource,
			streams: self.streams,
			queryable_properties: self.queryable_properties,
			baked_at: unix_time_nanos(),
		}
	}

	/// Creates processed metadata from already serialized bytes, so tests can store resources whose metadata is invalid.
	#[cfg(test)]
	pub(crate) fn new_with_serialized(id: &str, class: &str, resource: DataStorage) -> Self {
		ProcessedAsset {
			id: id.to_string(),
			class: class.to_string(),
			resource,
			streams: None,
			queryable_properties: vec![QueryableProperty {
				name: "name".to_string(),
				value: QueryableValue::String(id.to_string()),
			}],
			#[cfg(debug_assertions)]
			references: Vec::new(),
			compression: resource::ResourceCompressionPolicy::Enabled,
			producer: None,
		}
	}

	/// Attaches named decoded ranges that consumers select with [`Reference::load`], whatever the payload encoding.
	pub fn with_streams(mut self, streams: Vec<StreamDescription>) -> Self {
		self.streams = Some(streams);

		self
	}

	/// Selects whether whole-resource store calls may apply CPU compression.
	///
	/// Compression is enabled by default. Partial [`ResourceTransaction`](resource::ResourceTransaction)
	/// writes remain uncompressed regardless of this setting.
	pub fn with_compression(mut self, compression: resource::ResourceCompressionPolicy) -> Self {
		self.compression = compression;
		self
	}
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
/// The `StreamDescription` struct identifies one named range in decoded resource bytes.
pub struct StreamDescription {
	/// The subresource name, such as `Vertex` or `Index`.
	name: String,
	/// The subresource size.
	size: usize,
	/// The subresource offset.
	offset: usize,
	/// The size of each of the subresource's elements, when it is an array of like elements.
	element_size: Option<std::num::NonZeroU16>,
}

impl StreamDescription {
	/// Creates a stream description while preserving ownership of a generated name.
	pub fn new(name: impl Into<String>, size: usize, offset: usize) -> Self {
		StreamDescription {
			name: name.into(),
			size,
			offset,
			element_size: None,
		}
	}

	/// Records that the stream is an array of like elements of `element_size` bytes each, such as positions, which the
	/// store then compresses element against element.
	///
	/// `element_size` is a multiple of 4, at most 256, that the stream's size is a multiple of. See
	/// [array streams](/docs/reference/resource-store#array-streams).
	pub fn with_element_size(mut self, element_size: usize) -> Self {
		debug_assert!(
			resource::array::is_supported(self.size, element_size),
			"Stream `{}` of {} bytes can't hold elements of {element_size} bytes. The most likely cause is an element size that isn't a multiple of 4 or doesn't divide the stream's size. Record the size of one whole element.",
			self.name,
			self.size
		);
		self.element_size = u16::try_from(element_size).ok().and_then(std::num::NonZeroU16::new);
		self
	}

	pub fn name(&self) -> &str {
		&self.name
	}

	pub fn size(&self) -> usize {
		self.size
	}

	pub fn offset(&self) -> usize {
		self.offset
	}

	/// Returns the size of each element, when the stream is an array of like elements.
	pub fn element_size(&self) -> Option<usize> {
		self.element_size.map(|size| usize::from(size.get()))
	}
}

#[derive(Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
/// The `SerializableResource` struct persists runtime metadata and the explicit encoding of its binary payload.
pub struct SerializableResource {
	/// The stable, public resource ID.
	id: String,
	hash: u64,
	/// The resource class, such as `Texture`, `Mesh`, or `Material`.
	class: String,
	/// Number of bytes clients receive after CPU decompression.
	size: usize,
	/// Number of bytes occupied by the encoded payload in storage.
	stored_size: usize,
	encoding: resource::ResourcePayloadEncoding,
	resource: DataStorage,
	streams: Option<Vec<StreamDescription>>,
	queryable_properties: Vec<QueryableProperty>,
	/// When the resource was stored, in nanoseconds since the Unix epoch.
	baked_at: u64,
}

/// Keeps the first occurrence of each referenced ID, so a model that names a resource twice records it once.
#[cfg(debug_assertions)]
fn unique_references(references: Vec<&str>) -> Vec<String> {
	let mut seen = utils::hash::HashSet::with_capacity_and_hasher(references.len(), Default::default());
	let mut unique: Vec<String> = Vec::with_capacity(references.len());
	for id in references {
		if seen.insert(id) {
			unique.push(id.to_string());
		}
	}
	unique
}

/// Returns the current time in nanoseconds since the Unix epoch, the unit of [`SerializableResource::baked_at`].
///
/// Tools subtract `baked_at` from it to tell how long ago a resource was baked.
pub fn unix_time_nanos() -> u64 {
	std::time::SystemTime::now()
		.duration_since(std::time::UNIX_EPOCH)
		.map_or(0, |elapsed| u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX))
}

impl SerializableResource {
	/// Returns when the resource was stored, in nanoseconds since the Unix epoch.
	pub fn baked_at(&self) -> u64 {
		self.baked_at
	}

	pub fn id(&self) -> &str {
		&self.id
	}

	pub fn uid(&self) -> String {
		resource::ResourceId::from(self.id.as_str()).to_hex()
	}

	pub fn hash(&self) -> u64 {
		self.hash
	}

	pub fn class(&self) -> &str {
		&self.class
	}

	/// Returns the decoded payload size clients must allocate before loading.
	pub fn size(&self) -> usize {
		self.size
	}

	/// Returns the physical encoded payload size used for files and packed allocation.
	pub fn stored_size(&self) -> usize {
		self.stored_size
	}

	/// Returns the explicit storage and delivery encoding for this resource payload.
	pub fn encoding(&self) -> resource::ResourcePayloadEncoding {
		self.encoding
	}

	pub fn resource(&self) -> &[u8] {
		&self.resource
	}

	pub fn streams(&self) -> Option<&[StreamDescription]> {
		self.streams.as_deref()
	}

	pub fn queryable_properties(&self) -> &[QueryableProperty] {
		&self.queryable_properties
	}
}

impl<M> From<SerializableResource> for Link<M> {
	/// Names the stored resource, keeping only its ID.
	fn from(val: SerializableResource) -> Self {
		Link::new(val.id)
	}
}

/// The `LoadResults` enum identifies failures that can occur while loading a resource.
#[derive(Debug)]
pub enum LoadResults {
	/// The resource could not be loaded.
	LoadFailed,
	/// No read target was set for the resource.
	NoReadTarget,
}

#[cfg(test)]
mod tests {

	/// The path to the asset fixtures used by tests.
	pub const ASSETS_PATH: &str = "../../assets";
}
