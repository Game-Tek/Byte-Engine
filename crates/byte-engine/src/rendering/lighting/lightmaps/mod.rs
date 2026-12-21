//! Baked lightmaps: the GPU path tracer that bakes a level's indirect diffuse light into one image.
//!
//! BELD runs the bake when it bakes a `.lightmap.bead` asset. The bake reads the level, meshes, and materials the
//! renderer reads, prepares them with the visibility pipeline's own code, and traces them with the materials'
//! closest-hit shaders, so the light it stores lines up with what the renderer draws. The renderer then reads the image
//! through the [`Lightmap`](crate::rendering::Lightmap) component a level's `lightmap` kind publishes.

pub(crate) mod atlas;
pub(crate) mod bead;
pub(crate) mod gpu;
mod guides;
pub(crate) mod scene;
#[cfg(test)]
mod tests;
pub(crate) mod texels;
