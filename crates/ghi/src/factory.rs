//! The `factory` module exposes detached GPU resource types for public cross-platform consumers.

#[cfg(target_os = "windows")]
pub use crate::backends::dx12::factory::*;
#[cfg(target_os = "macos")]
pub use crate::backends::metal::factory::*;
#[cfg(target_os = "linux")]
pub use crate::backends::vulkan::factory::*;
