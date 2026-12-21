//! Material data and the shaders generated from it: material parameters, the shader generator, and the features it switches on.

pub(super) mod features;
pub(crate) mod material_parameters;
pub(super) mod shader_generator;

/// What the impostor bake draws with: the coverage shaders its masked pass tests, and the bake shader and its arm keys.
pub(crate) use features::{COVERAGE_SHADERS, IMPOSTOR_BAKE_SHADER, PROXY_TRANSFER_HIT_SHADER};
pub(crate) use shader_generator::{MESHLET_DRAW_PUSH_CONSTANT_MEMBERS, impostor_bake_arm_key, proxy_transfer_arm_key};
