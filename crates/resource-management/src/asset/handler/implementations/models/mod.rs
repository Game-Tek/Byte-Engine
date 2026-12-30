//! Asset handlers that bake scenes and geometry: FBX, glTF, OpenUSD, prefabs, levels, and terrain.

mod cells;
pub mod fbx;
pub mod gltf;
pub mod prefab;
pub mod level;
pub mod terrain;
pub mod usd;

use crate::asset::import::Held;

/// Counts what a model file outside the project holds, for its handler's
/// [`outline`](crate::asset::handler::AssetHandler::outline).
fn model_holds(meshes: usize, clips: usize, embedded: usize) -> Vec<Held> {
	let kinds = [
		(meshes, "mesh", "meshes"),
		(clips, "clip", "clips"),
		(embedded, "embedded texture", "embedded textures"),
	];
	kinds
		.into_iter()
		.filter(|(count, ..)| *count > 0)
		.map(|(count, one, many)| Held { count, one, many })
		.collect()
}

#[cfg(test)]
pub(crate) mod test_helpers {
	use crate::{
		asset::{
			ResourceId,
			handler::{AssetHandler, implementations::shaders::bema::tests::MinimalTestShaderGenerator},
			manager::AssetManager,
			storage_backend::tests::TestStorageBackend as AssetTestStorageBackend,
		},
		resource::storage_backend::MemoryStorageBackend,
	};

	/// Encodes an RGBA8 PNG of `width` by `height` pixels for embedding in model fixtures.
	pub(crate) fn generated_rgba8_png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
		let mut png = Vec::new();
		{
			let mut encoder = png::Encoder::new(&mut png, width, height);
			encoder.set_color(png::ColorType::Rgba);
			encoder.set_depth(png::BitDepth::Eight);
			let mut writer = encoder.write_header().expect("generated PNG header should encode");
			writer.write_image_data(pixels).expect("generated PNG pixels should encode");
		}
		png
	}

	/// Creates an in-memory asset storage populated with `files`.
	pub(crate) fn asset_storage(files: &[(&'static str, &[u8])]) -> AssetTestStorageBackend {
		let storage = AssetTestStorageBackend::new();
		for &(path, bytes) in files {
			storage.add_file(path, bytes);
		}
		storage
	}

	/// Installs `handler` and the minimal World test program generator on `asset_manager`.
	pub(crate) fn model_asset_manager_over<H: AssetHandler + Send + Sync + 'static>(
		mut asset_manager: AssetManager,
		handler: H,
	) -> AssetManager {
		asset_manager.set_program_generator("World", MinimalTestShaderGenerator);
		asset_manager.add_asset_handler(handler);
		asset_manager
	}

	/// Builds an asset manager over `files` with `handler` and the minimal World test program generator.
	pub(crate) fn model_asset_manager<H: AssetHandler + Send + Sync + 'static>(
		files: &[(&'static str, &[u8])],
		handler: H,
	) -> AssetManager {
		model_asset_manager_over(AssetManager::new(asset_storage(files), MemoryStorageBackend::new()), handler)
	}

	/// Returns a new manager over the stores `asset_manager` baked into, as a later application run would be.
	pub(crate) fn next_run_with<H: AssetHandler + Send + Sync + 'static>(asset_manager: AssetManager, handler: H) -> AssetManager {
		let (sources, resources) = asset_manager.into_storage();
		model_asset_manager_over(AssetManager::from_boxed(sources, resources), handler)
	}

	/// Fetches and deserializes stored resource `id` from `asset_manager`'s memory storage.
	pub(crate) fn stored_model<T>(asset_manager: &AssetManager, id: &str) -> T
	where
		T: crate::ResourceArchive,
		<T as rkyv::Archive>::Archived: for<'a> rkyv::bytecheck::CheckBytes<crate::ResourceHighValidator<'a>>
			+ rkyv::Deserialize<T, crate::ResourceHighDeserializer>,
	{
		let resource = asset_manager
			.memory_storage()
			.get_resource(ResourceId::new(id))
			.unwrap_or_else(|| panic!("expected stored resource '{id}'"));
		crate::from_slice(&resource.resource).unwrap_or_else(|error| panic!("resource '{id}' should deserialize: {error:?}"))
	}

	pub(crate) fn assert_within<const N: usize>(actual: [f32; N], expected: [f32; N], epsilon: f32) {
		for index in 0..N {
			assert!(
				(actual[index] - expected[index]).abs() < epsilon,
				"component {index} differs: actual {actual:?}, expected {expected:?}"
			);
		}
	}

	pub(crate) fn assert_close<const N: usize>(actual: [f32; N], expected: [f32; N]) {
		assert_within(actual, expected, 1.0e-6);
	}

	pub(crate) fn assert_near<const N: usize>(actual: [f32; N], expected: [f32; N]) {
		assert_within(actual, expected, 1.0e-5);
	}

	pub(crate) fn assert_matrix_close(actual: math::AffineMatrix, expected: math::AffineMatrix) {
		for column in 0..4 {
			assert_close(actual.columns()[column], expected.columns()[column]);
		}
	}
}
