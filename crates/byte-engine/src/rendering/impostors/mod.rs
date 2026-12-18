//! Octahedral impostors: the GPU bake that draws a mesh's atlas, and the CPU work that turns what it read back into
//! atlas layers.
//!
//! The [impostors reference](/docs/reference/rendering/impostors) specifies both.

pub(crate) mod atlas;
pub(crate) mod bake;
