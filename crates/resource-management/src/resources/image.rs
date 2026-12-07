//! Baked images and the image resources built from them: mip chains, flipbooks, color lookup tables, and vector
//! images.

pub mod flipbook;
pub mod lut;
pub mod mips;
pub mod vector;

use crate::types::{Formats, Gamma};

/// The stream name for the original image's base mip.
pub const IMAGE_BASE_MIP_STREAM_NAME: &str = "mip[0]";

/// The stream name for the environment's diffuse irradiance image.
pub const IBL_DIFFUSE_IRRADIANCE_STREAM_NAME: &str = "ibl.diffuse_irradiance.mip[0]";

/// Number of perceptual-roughness levels baked for specular image-based lighting.
pub const IBL_PREFILTERED_SPECULAR_MIP_COUNT: u32 = 8;

pub(crate) const IBL_PREFILTERED_SPECULAR_STREAM_PREFIX: &str = "ibl.prefiltered_specular.mip";

/// Returns the stream name for one roughness-prefiltered specular mip.
pub fn ibl_prefiltered_specular_stream_name(mip_level: u32) -> String {
	format!("{IBL_PREFILTERED_SPECULAR_STREAM_PREFIX}[{mip_level}]")
}

/// The `ImageSubresource` struct provides upload metadata for one image in a parent image's binary streams.
///
/// Extent uses zero for each unused trailing dimension. A two-dimensional
/// subresource therefore stores `[width, height, 0]`.
#[derive(
	Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Clone, PartialEq, Eq,
)]
pub struct ImageSubresource {
	pub format: Formats,
	pub gamma: Gamma,
	pub extent: [u32; 3],
	/// Number of mip levels stored for this subresource, including its base level.
	pub mip_count: u32,
	/// Number of independently addressable image layers. Cubemaps use six.
	#[serde(default = "default_array_layers")]
	pub array_layers: u32,
}

fn default_array_layers() -> u32 {
	1
}

/// The `ImageIBL` struct groups the baked image-based-lighting maps derived from an environment image.
#[derive(
	Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Clone, PartialEq, Eq,
)]
pub struct ImageIBL {
	pub diffuse_irradiance: ImageSubresource,
	/// Roughness maps linearly to mip level from zero through `mip_count - 1`.
	pub prefiltered_specular: ImageSubresource,
}

/// The `ImagePhotometry` struct preserves the calibration needed to use a normalized intensity map as a physical light profile.
///
/// IES intensity maps encode LM-63 Type C angles as `u = horizontal_angle / 360°` and
/// `v = vertical_angle / 180°`. Multiply the linear `R16F` sample by
/// [`Self::intensity_scale_candela`] to recover luminous intensity in candela.
#[derive(Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Clone, PartialEq)]
pub struct ImagePhotometry {
	/// Candela represented by an intensity-map sample of `1.0`.
	pub intensity_scale_candela: f32,
}

/// The `Image` struct stores the metadata needed to upload a baked texture to the GPU.
///
/// Extent uses zero for each unused trailing dimension. A two-dimensional
/// image therefore stores `[width, height, 0]`.
#[derive(Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Clone)]
pub struct Image {
	pub format: Formats,
	pub gamma: Gamma,
	pub extent: [u32; 3],
	/// Number of layers of the same extent and format. Every image has one, except a flipbook's frame image, which
	/// holds one layer per frame. Each `mip[N]` stream stores every layer of level `N`, in layer order.
	#[serde(default = "default_array_layers")]
	pub array_layers: u32,
	/// Number of mip levels stored in the accompanying data buffer, including the base level.
	#[serde(default = "default_mip_count")]
	pub mip_count: u32,
	/// Whether the application reads the texels on the CPU, so the store must keep them in an encoding the CPU can
	/// read instead of a GPU-only one. Set from the image's `cpu_readable` setting.
	#[serde(default)]
	pub cpu_readable: bool,
	/// Baked lighting maps stored as named binary subresources of this image.
	#[serde(default)]
	pub ibl: Option<ImageIBL>,
	/// Calibration metadata present when this image is a normalized photometric intensity map.
	#[serde(default)]
	pub photometry: Option<ImagePhotometry>,
}

fn default_mip_count() -> u32 {
	1
}

super::impl_direct_resource!(Image, "Image");

#[cfg(test)]
mod tests {
	use super::{Image, ImageIBL, ImageSubresource};
	use crate::{
		ProcessedAsset, ReferenceModel, Resource, ResourceId, Solver,
		resource::{WriteStorageBackend, storage_backend::MemoryStorageBackend},
		resource::solver::SolveError,
		types::{Formats, Gamma},
	};

	#[crate::r#async::test]
	async fn image_reference_solve_restores_metadata_and_binary_reader() {
		let image = Image {
			format: Formats::BC7SRGB,
			gamma: Gamma::SRGB,
			extent: [8, 4, 0],
			array_layers: 1,
			mip_count: 4,
			cpu_readable: false,
			ibl: Some(ImageIBL {
				diffuse_irradiance: ImageSubresource {
					format: Formats::RGBA16F,
					gamma: Gamma::Linear,
					extent: [32, 16, 0],
					mip_count: 1,
					array_layers: 1,
				},
				prefiltered_specular: ImageSubresource {
					format: Formats::RGBA16F,
					gamma: Gamma::Linear,
					extent: [128, 64, 0],
					mip_count: 8,
					array_layers: 1,
				},
			}),
			photometry: None,
		};
		let model = ReferenceModel::new("texture.image", 99, 3, &image, None);
		let storage = MemoryStorageBackend::new();
		let stored = storage
			.store(ProcessedAsset::new(ResourceId::new("texture.image"), image), &[1, 2, 3])
			.await
			.unwrap();

		let reference = model.solve(&storage).await.expect("stored image metadata");

		assert_eq!(reference.id(), "texture.image");
		// The hash describes the stored payload, so it comes from the record rather than the requesting model.
		assert_eq!(reference.hash(), stored.hash());
		assert_eq!(reference.size, 3);
		assert_eq!(reference.resource.format, Formats::BC7SRGB);
		assert_eq!(reference.resource.gamma, Gamma::SRGB);
		assert_eq!(reference.resource.extent, [8, 4, 0]);
		assert_eq!(reference.resource.mip_count, 4);
		let ibl = reference.resource.ibl.as_ref().expect("stored IBL metadata");

		assert_eq!(ibl.diffuse_irradiance.extent, [32, 16, 0]);
		assert_eq!(ibl.prefiltered_specular.extent, [128, 64, 0]);
		assert_eq!(ibl.prefiltered_specular.mip_count, 8);
		assert_eq!(reference.resource.get_class(), "Image");
	}

	#[crate::r#async::test]
	async fn image_reference_solve_distinguishes_missing_and_malformed_storage() {
		let image = Image {
			format: Formats::RGBA8,
			gamma: Gamma::Linear,
			extent: [1, 1, 0],
			array_layers: 1,
			mip_count: 1,
			cpu_readable: false,
			ibl: None,
			photometry: None,
		};
		let missing = ReferenceModel::new("missing.image", 0, 0, &image, None);

		assert!(matches!(
			missing.solve(&MemoryStorageBackend::new()).await,
			Err(SolveError::UnreadableDependency { id }) if id == "missing.image"
		));

		let storage = MemoryStorageBackend::new();
		storage
			.store(
				ProcessedAsset::new_with_serialized("broken.image", "Image", vec![1, 2, 3]),
				&[],
			)
			.await
			.unwrap();
		let broken = ReferenceModel::new("broken.image", 0, 0, &image, None);

		assert!(matches!(
			broken.solve(&storage).await,
			Err(SolveError::DeserializationFailed(_))
		));
	}
}
