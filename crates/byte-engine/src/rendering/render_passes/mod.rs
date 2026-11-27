//! Reusable post-scene rendering passes.
//!
//! Tone mapping, color correction, depth of field, bloom, film grain, lens flare, motion blur, LUT processing, sky rendering, height fog, and utility passes in
//! this module implement [`crate::rendering::RenderPass`]. Install them through
//! `crate::rendering::renderer::Renderer` or the corresponding helpers in
//! `crate::application::graphics`.

pub(crate) mod debug_view;

pub mod aces;
pub mod agx;
pub mod bloom;
pub mod color_correction;
pub mod depth_of_field;
pub mod film_grain;
pub mod hable;
pub mod height_fog;
pub mod lens_flare;
pub mod lut;
pub mod motion_blur;
pub mod sky;
pub mod smaa;
pub mod srgb_display;
pub mod taa;

pub mod image_transform;
