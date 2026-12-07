//! Loading of an environment's image-based light, which the visibility loader lights scenes with and the lightmap
//! bake lights the paths that leave its scene with.

use super::*;

/// The `EnvironmentMaps` struct is an environment's image-based light once uploaded: its diffuse irradiance cube, its
/// roughness-prefiltered specular cube, and the illuminance it delivers to an upward-facing surface.
pub(crate) struct EnvironmentMaps {
	pub(crate) irradiance_image: ghi::implementation::DetachedImage,
	pub(crate) specular_image: ghi::implementation::DetachedImage,
	/// Lux, or zero when the map can't be calibrated.
	pub(crate) upward_illuminance: f32,
}

/// Loads the diffuse and roughness-prefiltered IBL streams of environment `id` and transfers them through `lane` as
/// one batch.
///
/// The visibility loader lights scenes with them, and the lightmap bake lights the paths that leave its scene.
pub(crate) async fn load_environment_maps<P: LoadPipeline>(
	resource_manager: &ResourceManager,
	id: &str,
	lane: &LoaderLane<P>,
) -> Result<EnvironmentMaps, LoadError> {
	let docs = crate::online_docs_url("reference/assets#environment-maps");
	let mut reference: Reference<ResourceImage> = resource_manager.request(id).await.map_err(|error| {
		LoadError(format!(
			"Visibility could not load environment {id}. {error}\nEnvironment maps must come from a `.environment.bead` asset. See {docs}."
		))
	})?;
	let ibl = reference.resource().ibl.clone().ok_or_else(|| {
		LoadError(format!(
			"Visibility environment maps are missing for {id}. The most likely cause is that the selected resource is a plain image instead of a standalone `.environment.bead` asset. See {docs}."
		))
	})?;
	let (diffuse, specular) = (&ibl.diffuse_irradiance, &ibl.prefiltered_specular);
	let linear = resource_management::types::Gamma::Linear;
	let available_specular_mips =
		resource_management::resources::image::mips::mip_level_count(specular.extent[0], specular.extent[1]).unwrap_or(0);
	if diffuse.mip_count != 1
		|| specular.mip_count as usize != IBL_SPECULAR_LEVEL_COUNT
		|| diffuse.gamma != linear
		|| specular.gamma != linear
		|| diffuse.array_layers != 6
		|| specular.array_layers != 6
		|| diffuse.extent[2] != 0
		|| specular.extent[2] != 0
		|| (available_specular_mips as usize) < IBL_SPECULAR_LEVEL_COUNT
	{
		return Err(LoadError(format!(
			"Visibility environment IBL metadata is unsupported for {id}. The most likely cause is that the baked image does not contain one linear six-layer diffuse map and {IBL_SPECULAR_LEVEL_COUNT} linear six-layer specular levels."
		)));
	}
	let diffuse_format = diffuse.format.ghi();
	let specular_format = specular.format.ghi();
	let diffuse_extent = Extent::from(diffuse.extent);
	let specular_extent = Extent::from(specular.extent);

	let layout_failure = || {
		LoadError(format!(
			"Visibility environment layout is unsupported for {id}. The most likely cause is a baked extent or format the upload path cannot describe."
		))
	};
	// Lay every level out back to back in one lease so the environment transfers as one batch.
	let mut byte_count = 0;
	let mut layout = |format, extent| {
		let upload = TextureUploadLayout::new(format, extent, 6, byte_count);
		byte_count += upload.as_ref().map_or(0, |upload| upload.copy.padded_size);
		upload
	};
	let diffuse_upload = layout(diffuse_format, diffuse_extent).ok_or_else(layout_failure)?;
	let mut specular_uploads: [TextureUploadLayout; IBL_SPECULAR_LEVEL_COUNT] = std::array::from_fn(|_| diffuse_upload);
	for (level, upload) in specular_uploads.iter_mut().enumerate() {
		*upload = layout(specular_format, specular_extent.mip(level as u32)).ok_or_else(layout_failure)?;
	}
	let mut staging = lane.staging().allocate(byte_count, 256).await.ok_or_else(|| {
		LoadError(format!(
			"Visibility environment {id} exceeds the GPU upload arena. The most likely cause is that its complete padded IBL data is larger than the configured upload capacity."
		))
	})?;

	let specular_stream_names: [String; IBL_SPECULAR_LEVEL_COUNT] =
		std::array::from_fn(|level| resource_management::resources::image::ibl_prefiltered_specular_stream_name(level as u32));
	{
		let mut allocator = utils::BufferAllocator::new(staging.bytes_mut());
		let mut streams = SmallVec::<[_; 16]>::new();
		let names = std::iter::once(resource_management::resources::image::IBL_DIFFUSE_IRRADIANCE_STREAM_NAME)
			.chain(specular_stream_names.iter().map(String::as_str));
		for (name, upload) in names.zip(std::iter::once(&diffuse_upload).chain(&specular_uploads)) {
			let region = &mut allocator.take(upload.copy.padded_size)[..upload.copy.compact_size];
			streams.push(resource_management::resource::stream::StreamMut::new(name, region));
		}
		load_image_streams(&mut reference, streams).await.map_err(|error| {
			LoadError(format!(
				"Visibility environment load failed for {id}. The most likely cause is missing, corrupt, or mismatched IBL stream data. Error: {error}"
			))
		})?;
	}
	// Measure before packing rows, while the diffuse cube is still tightly packed face after face.
	let upward_illuminance = if diffuse_format == ghi::Formats::RGBA16F {
		upward_illuminance(
			&staging.bytes_mut()[diffuse_upload.offset..diffuse_upload.offset + diffuse_upload.copy.compact_size],
			diffuse_extent.width(),
			diffuse_extent.height(),
		)
	} else {
		log::warn!(
			"Visibility environment {id} can't be calibrated to an illuminance. The most likely cause is a diffuse irradiance map that isn't RGBA16F, so its own values are used."
		);
		0.0
	};
	for upload in std::iter::once(&diffuse_upload).chain(&specular_uploads) {
		upload
			.copy
			.pack_rows(&mut staging.bytes_mut()[upload.offset..upload.offset + upload.copy.padded_size]);
	}

	let cube = |name: String, format, extent, mip_levels, regions| ImageUpload {
		description: ImageDescription {
			name,
			format,
			extent,
			mip_levels,
			array_layers: 6,
			cube: true,
		},
		regions,
	};
	let [irradiance_image, specular_image] = lane
		.upload(
			staging,
			[
				cube(
					format!("{id} diffuse irradiance"),
					diffuse_format,
					diffuse_extent,
					1,
					smallvec::smallvec![diffuse_upload.region(0)],
				),
				cube(
					format!("{id} prefiltered specular"),
					specular_format,
					specular_extent,
					IBL_SPECULAR_LEVEL_COUNT as u32,
					specular_uploads
						.iter()
						.enumerate()
						.map(|(mip_level, upload)| upload.region(mip_level as u32))
						.collect(),
				),
			],
			SmallVec::new(),
		)
		.await?;

	Ok(EnvironmentMaps {
		irradiance_image,
		specular_image,
		upward_illuminance,
	})
}
