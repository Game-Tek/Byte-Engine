//! The platform graphics backends. Each target compiles one: DX12 on Windows, Metal on macOS, and Vulkan on Linux.

#[cfg(target_os = "windows")]
pub mod dx12;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "linux")]
pub mod vulkan;

/// The OpenXR runtime the Vulkan and DX12 backends share for XR displays.
#[cfg(all(feature = "xr", any(target_os = "linux", target_os = "windows")))]
pub(crate) mod openxr;
