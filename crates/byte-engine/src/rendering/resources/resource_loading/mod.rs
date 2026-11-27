//! Resource Manager to GHI utilities for loader lanes.
//!
//! [`crate::rendering::resources::loading`] owns request coalescing, lanes, the loader timeline, and completed residency
//! events and upload staging. This module owns ordinary sampled-texture loading, which lanes build on.
//!
//! Most pipelines request an image through the Resource Manager and call [`load_texture`]. Keep request identity,
//! bindless slots, samplers, and resident publication in the renderer-specific
//! [`crate::rendering::resources::loading::LoadPipeline`] implementation.

pub(crate) mod texture;

pub use texture::load_texture;
