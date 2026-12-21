//! Cell proxy surfaces: the GPU bake that records the surfaces a cell's proxy stands for, and the CPU work that turns
//! what its rays read into the proxy's textures.
//!
//! The [levels reference](/docs/reference/assets/levels#baked-surfaces) specifies both.

pub(crate) mod bake;
pub(crate) mod surface;

#[cfg(test)]
mod tests;
