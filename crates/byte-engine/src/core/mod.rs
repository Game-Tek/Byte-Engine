//! Shared ownership, messaging, factories, and lane primitives.
//!
//! Use [`factory::Factory`] when systems need stable creation handles and a
//! stream of created values. Use [`messaging::channel::DefaultChannel`] for general
//! broadcast messages and consume them through [`messaging::listener::Listener`].
//! Long-lived shared objects should be exposed through [`EntityHandle`].

pub mod entity;
pub mod execution;
pub mod factory;
pub mod handle;
// Only the headed console reads the kept lines, and a Tracy build sends records to Tracy instead.
#[cfg_attr(any(not(feature = "headed"), feature = "tracy"), allow(dead_code))]
pub(crate) mod log_capture;
pub mod messaging;
pub mod metrics;
pub mod standalone;

pub mod machine;

pub use entity::Entity;
pub use entity::EntityHandle;
pub use factory::Creator;
