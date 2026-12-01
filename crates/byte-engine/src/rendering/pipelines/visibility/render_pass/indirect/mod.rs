//! The indirect lighting passes: ambient occlusion, screen-space and surfel global illumination, probes, ray hits, reflections, and subsurface scattering.

pub(super) mod ambient_occlusion;
pub(super) mod probe_gi;
pub(super) mod ray_hits;
pub(super) mod reflections;
pub(super) mod ssgi;
pub(super) mod subsurface;
pub(super) mod surfel_gi;
