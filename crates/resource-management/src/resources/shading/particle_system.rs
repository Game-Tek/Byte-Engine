//! Baked GPU particle systems.

use crate::{Link, resources::{image::flipbook::FlipbookModel, shading::pipeline::Pipeline}};

/// The `ParticleSystem` struct lets the renderer run a particle system authored as a `.particles` asset.
///
/// Baking the asset also stores the system's generated shaders and the two pipelines named here, so the renderer
/// only sizes buffers from this record and requests the pipelines by ID. Request it with
/// [`crate::ResourceManager::request`], then request [`Self::simulate_pipeline`] and [`Self::draw_pipeline`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ParticleSystem {
	/// How many particles of this system can be alive at once.
	pub capacity: u32,
	/// The longest a particle can live, in seconds. An emitter's slot is reused only this long after its emitter is
	/// removed, once its last particle has died.
	pub longest_life: f32,
	/// Particles spawned per second by an emitter that does not set its own rate.
	pub rate: f32,
	/// Particles spawned once when an emitter that does not set its own burst is published.
	pub burst: u32,
	/// Whether the particles are opaque and lit by the scene, so the renderer draws them before additive systems and
	/// binds the scene's environment for them.
	pub lit: bool,
	/// Whether the simulation bounces particles off the first view's depth, so the renderer binds that depth for it.
	pub collides: bool,
	/// The ID of the compute pipeline that spawns, moves, and packs this system's particles.
	pub simulate_pipeline: Link<Pipeline>,
	/// The ID of the raster pipeline that draws this system's particles.
	pub draw_pipeline: Link<Pipeline>,
	/// The ID of the raster pipeline that draws this system's particles and also writes their motion into a sink's
	/// `Velocity`, between its color and depth attachments. Only lit systems have one: emissive particles leave the
	/// motion of what is behind them.
	pub motion_draw_pipeline: Option<Link<Pipeline>>,
	/// The ID of the [`crate::resources::image::flipbook::Flipbook`] whose frames the draw pipeline samples, or `None`
	/// when the particles draw the shape's own coverage. Load its image as a texture array and bind it as `flipbook`.
	#[serde(default)]
	pub flipbook: Option<Link<FlipbookModel>>,
}

super::super::impl_direct_resource!(ParticleSystem, "ParticleSystem", references = particle_system_references);

/// Lists the simulate pipeline, the draw pipeline, the motion draw pipeline when the system has one, then the flipbook
/// when it has one.
fn particle_system_references(system: &ParticleSystem) -> Vec<&str> {
	[
		Some(system.simulate_pipeline.as_str()),
		Some(system.draw_pipeline.as_str()),
		system.motion_draw_pipeline.as_ref().map(Link::as_str),
		system.flipbook.as_ref().map(Link::as_str),
	]
	.into_iter()
	.flatten()
	.collect()
}
