pub(crate) mod artifact;
pub mod besl;
pub mod generator;
#[cfg(target_os = "linux")]
pub mod glsl_compile;
/// The order backends declare a program's nodes in.
pub mod graph;
pub(crate) mod hlsl_shader_compiler;
#[cfg(target_os = "macos")]
pub mod msl_shader_compiler;
pub mod pixel_chain;
pub mod program;

pub use generator::Settings as ShaderGenerationSettings;
