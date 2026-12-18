//! Define runtime resources and connect them to storage, readers, and the resource manager.

pub mod resource_manager;

pub(crate) mod array;
pub(crate) mod compression;

pub mod gpu_payload;

pub mod resource_handler;

pub mod storage_backend;

pub mod resource_id;

pub mod reader;
pub mod model;
pub mod reference;
pub mod solver;
pub mod stream;

pub use compression::{ResourceCompressionPolicy, ResourcePayloadEncoding};
pub use gpu_payload::{GpuPayloadBlock, GpuPayloadBlocks};
pub use reader::read_target::{ReadTargets, ReadTargetsMut};
pub use reader::{ResourceGpuBacking, ResourceReaderBacking};
pub use resource_id::ResourceId;
pub use resource_manager::{Refreshes, Requests, ResourceUpdate, ResourceUpdateListener};
pub use storage_backend::redb::{
	PackedFragmentation, PayloadFile, ReDBStorageBackend, ResourceGpuCompressionPolicy, ResourceStorageMode,
	ResourceStoreOpenError, StorageUsage,
};
pub use storage_backend::{
	DynReadStorageBackend, DynStorageBackend, DynWriteStorageBackend, MemoryStorageBackend, ReadStorageBackend,
	ResourceTransaction, StorageBackend, WriteStorageBackend,
};

use crate::Model;

/// The `Resource` trait connects a runtime resource to its serializable model and public class.
pub trait Resource: Send + Sync {
	/// Returns the stable resource class used for storage and deserialization.
	fn get_class(&self) -> &'static str {
		<Self::Model as Model>::get_class()
	}

	type Model: Model;
}
