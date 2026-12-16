//! Shader generation shared by the pipelines: the common generator, material parameters, set layouts, lookup textures, and the shader VM test harness.

pub mod common_shader_generator;
pub(crate) mod lookup_textures;
pub(super) mod material_parameter;
pub mod set_layout;
#[cfg(test)]
pub(crate) mod shader_vm_test;
