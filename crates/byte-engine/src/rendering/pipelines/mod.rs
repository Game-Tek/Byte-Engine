//! Scene rendering strategies installed into the renderer.
//!
//! Use [`simple`] for diagnostics and early prototypes. Use [`visibility`] for
//! the main material, lighting, and visibility-buffer pipeline configured by
//! `crate::application::graphics::GraphicsApplication::setup_pbr_visibility_shading_render_pipeline`.

pub mod simple;
pub mod visibility;
pub(super) mod pipeline_compilation;
pub mod pipeline_manager;

pub use simple::SimplePipelineManager;
pub use visibility::VisibilityPipelineManager;
