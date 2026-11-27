//! Application lifecycle and composition.
//!
//! Use [`BaseApplication`] when building a custom runtime that only needs parameter
//! handling and frame-local storage. Headed applications should start with
//! `GraphicsApplication` and choose either `GraphicsApplication::default_setup` or individual
//! graphics setup functions.
//!
//! The `triangle` example demonstrates the standard setup path, while the
//! `window` example demonstrates selecting only one setup component.

pub mod application;
pub use application::BaseApplication;
// The parameters live with the asset pipeline, so BELD resolves them the same way without the engine. Inline them so
// the engine's API documents them where applications read them.
#[doc(inline)]
pub use resource_management::parameters::{self, Parameter, ParameterError};

#[cfg(feature = "headed")]
pub mod graphics;
