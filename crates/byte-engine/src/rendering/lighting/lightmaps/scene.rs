//! The meshes and lights of a level, as the lightmap bake traces them.
//!
//! The bake in `crate::gameplay::level::lightmap` spawns the level and fills a [`LevelScene`], so the tracer reads the
//! same components the renderer reads when the level spawns in an application.

use crate::rendering::pipelines::visibility::layout::shader_data::LightData;
use crate::rendering::scene::renderable::mesh::MeshSource;
use crate::simulation::space::Transform;

/// The `LevelScene` struct is everything a lightmap bake reads from its level.
///
/// `crate::gameplay::level::lightmap::collect_level` makes it. The bake lights every primitive of [`Self::meshes`] that has lightmap UVs, and stores
/// [`Self::holder`] so the renderer finds the entities again when the level spawns.
pub(crate) struct LevelScene {
	/// The spawn index of the entity that holds the `lightmap` kind naming the lightmap being baked.
	pub(crate) holder: u32,
	/// Every mesh entity, in ascending spawn index.
	pub(crate) meshes: Vec<SceneMesh>,
	/// Every light, encoded as the renderer uploads it, without shadow maps.
	pub(crate) lights: Vec<LightData>,
}

/// The `SceneMesh` struct is one mesh entity of a level: where it spawns and what it draws.
pub(crate) struct SceneMesh {
	/// The entity's spawn index.
	pub(crate) entity: u32,
	pub(crate) source: MeshSource,
	/// The entity's world transform; identity when it has none, as the renderer draws it.
	pub(crate) transform: Transform,
}
