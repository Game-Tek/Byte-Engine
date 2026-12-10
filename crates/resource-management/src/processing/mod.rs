//! Turning decoded source data into engine resource representations, on the CPU or on a GPU worker.

pub mod processors;
pub mod ibl;
#[cfg(feature = "gpu-processing")]
pub(super) mod gpu_worker;
#[cfg(all(debug_assertions, feature = "gpu-thumbnails"))]
pub(crate) mod thumbnail;
