//! Provide the BESL compute kernels that premultiply and triangle-resize flipbook frames on the GPU before mip
//! generation and block compression.

/// The BESL source of the same-size straight-alpha premultiplication compute kernel.
pub(crate) const PREPARE_PREMULTIPLY_KERNEL: &str = include_str!("prepare_premultiply.besl");

/// The BESL source of the horizontal premultiply-and-triangle-resize pass into linear `RGBA16F`.
pub(crate) const PREPARE_RESIZE_H_KERNEL: &str = include_str!("prepare_resize_h.besl");

/// The BESL source of the vertical triangle-resize and sRGB-encode pass into `RGBA8`.
pub(crate) const PREPARE_RESIZE_V_KERNEL: &str = include_str!("prepare_resize_v.besl");

/// Workgroup edge length for the 2D frame preparation dispatches.
pub(crate) const PREPARE_WORKGROUP_SIZE: u32 = 8;

/// Flag bit indicating source bytes are BGRA8 rather than RGBA8.
pub(crate) const PREPARE_FLAG_SWIZZLE_BGRA: u32 = 1;

/// Flag bit indicating source alpha should be ignored and treated as opaque (1.0).
pub(crate) const PREPARE_FLAG_FORCE_OPAQUE: u32 = 2;
