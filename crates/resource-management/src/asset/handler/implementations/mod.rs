//! Source-format implementations of [`super::AssetHandler`].

pub(crate) use crate::ResourceId;
pub(crate) use crate::asset::{
	ANIMATION_FRAGMENT_PREFIX, BEADType, ContainerRequest, DEFAULT_ANIMATION_FRAGMENT, MATERIAL_FRAGMENT_PREFIX,
	SKELETON_FRAGMENT, commit_mesh, declare_clip_events, declare_root_bone, generated_skeleton_id, handler, manager,
	ignored_mesh_settings, mesh_settings, missing_generated_material, names_generated_material, sanitize_material_name, store_imported_image,
	store_model, store_model_owned,
};
pub(crate) use crate::asset::{impostor::commit_model_mesh, impostor_settings};

pub mod audio;
pub mod environment;
pub mod font;
pub mod images;
pub mod models;
pub mod sequence;
pub mod shaders;
#[cfg(all(debug_assertions, feature = "gpu-thumbnails"))]
pub mod thumbnail;

pub use audio::audio_graph::*;
pub use shaders::bema::*;
pub use shaders::besl::*;
pub use environment::*;
pub use images::exr::*;
pub use models::fbx::*;
pub use images::flipbook::*;
pub use font::*;
pub use shaders::fusion::*;
pub use models::gltf::*;
pub use images::ies::*;
pub use models::level::*;
pub use images::lut::*;
pub use audio::ogg::*;
pub use shaders::particles::*;
pub use shaders::pipeline::*;
pub use models::prefab::*;
pub use models::terrain::*;
pub use models::usd::UsdAssetHandler;
pub use audio::wav::*;
#[cfg(all(debug_assertions, feature = "gpu-thumbnails"))]
pub use thumbnail::*;

pub use images::image::*;
