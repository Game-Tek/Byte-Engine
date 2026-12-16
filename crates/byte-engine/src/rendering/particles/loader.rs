use resource_management::resources::{image::flipbook::Flipbook, shading::particle_system::ParticleSystem};

use crate::core::EntityHandle;
use crate::rendering::resources::{
	loading::{LoadError, LoadPipeline, LoaderLane},
	resource_loading::texture::load_texture,
};

/// The `LoadedParticleSystem` struct carries one system's record to the render thread with the GPU image its draw
/// samples, so the system draws only once everything it reads is resident.
pub(crate) struct LoadedParticleSystem {
	pub(crate) system: ParticleSystem,
	/// The flipbook's frames as one texture array, when the system has a flipbook.
	pub(crate) flipbook: Option<ghi::implementation::DetachedImage>,
}

/// The `ParticleSystemLoader` struct reads baked particle systems on the loading thread, so the render thread never
/// waits for a `.particles` asset to bake or load.
///
/// `crate::application::graphics::GraphicsApplication::setup_particles` spawns it; the [`super::ParticleManager`] requests systems by ID
/// through its client.
pub(crate) struct ParticleSystemLoader {
	pub(crate) resources: EntityHandle<resource_management::ResourceManager>,
}

impl LoadPipeline for ParticleSystemLoader {
	type Key = String;
	type Request = String;
	type Resident = LoadedParticleSystem;

	fn key(request: &Self::Request) -> Self::Key {
		request.clone()
	}

	/// Reads one system's record and uploads its flipbook's frames. Its pipelines compile separately, through the
	/// renderer's pipeline compiler.
	async fn load(&self, id: String, lane: &mut LoaderLane<Self>) -> Result<LoadedParticleSystem, LoadError> {
		let system = self
			.resources
			.request::<ParticleSystem>(&id)
			.await
			.map(resource_management::Reference::into_resource)
			.map_err(|error| LoadError(format!("Particle system '{id}' could not be loaded. {error}")))?;
		let flipbook = match &system.flipbook {
			Some(flipbook_id) => {
				let flipbook = self
					.resources
					.request::<Flipbook>(flipbook_id)
					.await
					.map_err(|error| {
						LoadError(format!(
							"Particle system '{id}' flipbook '{flipbook_id}' could not be loaded. {error}"
						))
					})?
					.into_resource();
				Some(load_texture(flipbook.image, flipbook_id, 0, lane).await?)
			}
			None => None,
		};
		Ok(LoadedParticleSystem { system, flipbook })
	}
}
