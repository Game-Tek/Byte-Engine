//! Reusable post-scene rendering passes.
//!
//! Tone mapping, color correction, depth of field, bloom, film grain, lens flare, motion blur, LUT processing, sky rendering, height fog, and utility passes in
//! this module implement [`crate::rendering::RenderPass`]. Install them through
//! `crate::rendering::renderer::Renderer` or the corresponding helpers in
//! `crate::application::graphics`.

pub mod anti_aliasing;
pub mod camera_effects;
pub(crate) mod debug_view;

pub mod height_fog;
pub mod sky;
pub mod tone_mapping;

