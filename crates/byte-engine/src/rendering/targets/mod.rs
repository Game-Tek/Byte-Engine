//! What a renderer draws into and from where: cameras, views, sinks, windows, render images, render targets, and screen queries.

/// Camera state used to derive scene views.
pub mod camera;
/// Projection and view matrix construction for cameras and lights.
pub mod view;
/// Per-output render target state passed to render passes.
pub mod sink;
pub mod window;
pub mod xr_display;
pub mod render_image;
pub(crate) mod render_targets;
pub mod screen_query;
