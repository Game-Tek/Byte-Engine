//! Persisted frame sequences played at a fixed frame rate.
//!
//! Author a `.flipbook` file that declares the rate and the ordered images, give a PNG or JPEG atlas a `spritesheet`
//! key in its BEAD file, or bake a `.mov` or `.mp4` video:
//!
//! ```json
//! { "frames_per_second": 12, "images": ["char/run0.png", "char/run1.png"] }
//! ```
//!
//! Request the baked [`Flipbook`] by the source's ID, load its layered [`Flipbook::image`] as one texture array, and
//! pick a layer with the frame rate, for example through `byte_engine::animation::flipbook::Flipbook::frame_index`.

use crate::{Reference, ReferenceModel, Solver, resource, resources::image::Image, resource::solver::SolveError};

/// The `Flipbook` struct lets a renderer request a whole frame sequence and its playback rate by one resource ID.
///
/// The frames are the layers of one image, so a renderer binds a single texture array and selects a frame by layer.
/// The image arrives solved, so the renderer loads it without requesting it by name.
#[derive(Debug, serde::Serialize)]
pub struct Flipbook {
	/// The number of frames shown per second. Baking rejects zero.
	pub frames_per_second: u32,
	/// The frames as the layers of one image, in playback order. Its `array_layers` is the frame count, never zero.
	pub image: Reference<Image>,
}

/// The `FlipbookModel` struct persists a flipbook with the exact baked frame image it plays.
#[derive(Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct FlipbookModel {
	pub frames_per_second: u32,
	pub image: ReferenceModel<Image>,
}
super::super::impl_resource_model!(Flipbook, FlipbookModel, "Flipbook", references = flipbook_references);

/// Lists the frame image the flipbook plays.
fn flipbook_references(flipbook: &FlipbookModel) -> Vec<&str> {
	vec![flipbook.image.id().as_str()]
}

impl crate::StoredModel for FlipbookModel {
	type Resource = Flipbook;

	/// Restores the flipbook and solves its frame image.
	fn solve_stored<'de>(
		stored: crate::SerializableResource,
		reader: crate::resource::resource_handler::MultiResourceReader,
		storage_backend: &'de dyn resource::DynReadStorageBackend,
	) -> crate::r#async::BoxedFuture<'de, Result<Reference<Flipbook>, SolveError>> {
		crate::r#async::future(async move {
			let FlipbookModel { frames_per_second, image } = crate::from_slice(&stored.resource).map_err(|error| SolveError::DeserializationFailed(error.to_string()))?;

			let image = image.solve(storage_backend).await?;

			Ok(Reference::from_stored(
				stored,
				Flipbook { frames_per_second, image },
				reader,
			))
		})
	}
}
