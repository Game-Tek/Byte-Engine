//! Baking debug thumbnails of images, materials, variants, and meshes.

use crate::{
	BakeContext, ProcessedAsset, Reference, ResourceId, StreamDescription,
	asset::handler::{AssetHandler, LoadErrors},
	processing::thumbnail::{
		ThumbnailRenderer, ThumbnailRequest, append_mesh, append_texture,
		material::{ParameterValue, material_program},
		mesh_camera,
	},
	resource::{ReadTargets, ReadTargetsMut, ResourceCompressionPolicy},
	resources::{
		geometry::mesh::{Mesh, MeshModel},
		image::Image,
		shading::material::{Material, MaterialModel, ValueModel, Variant, VariantModel},
		thumbnail::{THUMBNAIL_BYTES, THUMBNAIL_EXTENT, THUMBNAIL_PIXELS_STREAM, Thumbnail, encode_thumbnail, thumbnail_source},
	},
};

/// The most images a material thumbnail's dependencies bake at once.
const IMAGE_CONCURRENCY: usize = 8;

/// The `ThumbnailAssetHandler` struct lets debug builds bake a picture of any baked image, material, variant, or mesh,
/// so tools such as BELD and the editor's explorer can show resources without a renderer.
///
/// `configure_default_baking` registers it in debug builds. Request a resource's thumbnail by
/// [`thumbnail_id`](crate::resources::thumbnail::thumbnail_id); BELD's full bake requests every one. It owns the GPU
/// worker that draws them, which starts with the first thumbnail.
#[derive(Default)]
pub struct ThumbnailAssetHandler {
	renderer: ThumbnailRenderer,
}

impl AssetHandler for ThumbnailAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type.eq_ignore_ascii_case("thumbnail")
	}

	/// Thumbnails have no source files, so discovery never finds one.
	fn should_discover(&self, _: ResourceId<'_>, _: bool) -> bool {
		false
	}

	/// Bakes the source and what its picture reads, draws the picture on the GPU, and stores it under `id`.
	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let fail = |cause: &dyn std::fmt::Display| {
			context.warn(format_args!(
				"Thumbnail '{}' could not be drawn. {cause} See {}.",
				id.as_ref(),
				utils::online_docs_url("reference/assets#thumbnails")
			));
			LoadErrors::FailedToProcess
		};
		let source = thumbnail_source(id.as_ref())
			.ok_or_else(|| fail(&"Its ID names no source. The most likely cause is an ID that is only `.thumbnail`."))?;

		// The class decides what the picture shows; any model types the bake, which only stores the ID.
		context.bake_dependency::<Image>(&source).await?;
		let class = context.stored_class(&source).await.ok_or_else(|| {
			fail(&format_args!(
				"Its source '{source}' wasn't stored. The most likely cause is a source that failed to bake."
			))
		})?;

		let mut input = Vec::new();
		let request = match class.as_str() {
			"Image" => {
				let (image, payload) = load::<Image>(&context, &source).await?;
				let texture = append_texture(
					image.resource(),
					image.streams().unwrap_or_default(),
					&payload,
					THUMBNAIL_EXTENT,
					&mut input,
				)
				.map_err(|cause| fail(&cause))?;
				ThumbnailRequest::Texture(texture)
			}
			"Material" => {
				context.bake_dependency::<MaterialModel>(&source).await?;
				let material = context.request::<Material>(&source).await?;
				if let Some(parameter) = material.resource().program.unset_parameter(&material.resource().parameters) {
					return Err(fail(&format_args!(
						"Its source '{source}' gives its parameter '{parameter}' no value. The most likely cause is a model's material, which leaves its values to its variants. Request the thumbnail of a variant instead."
					)));
				}
				material_request(&context, material.resource(), &[], &mut input)
					.await
					.map_err(|cause| fail(&cause))?
			}
			"Variant" => {
				context.bake_dependency::<VariantModel>(&source).await?;
				let variant = context.request::<Variant>(&source).await?;
				let variant = variant.resource();
				let overrides = variant
					.variables
					.iter()
					.map(|variable| (variable.name.clone(), parameter_value(&variable.value)))
					.collect::<Vec<_>>();
				material_request(&context, variant.material.resource(), &overrides, &mut input)
					.await
					.map_err(|cause| fail(&cause))?
			}
			"Mesh" => {
				context.bake_dependency::<MeshModel>(&source).await?;
				let (mesh, payload) = load::<Mesh>(&context, &source).await?;
				let mesh = mesh.resource();
				let bounds = mesh.bounding_box().ok_or_else(|| {
					fail(&"The mesh has no primitives. The most likely cause is a mesh whose geometry was all removed.")
				})?;
				let (vertices, indices, draws) = append_mesh(mesh, &payload, &mut input).map_err(|cause| fail(&cause))?;
				ThumbnailRequest::Mesh {
					vertices,
					indices,
					draws,
					camera: mesh_camera(bounds.min().to_array(), bounds.max().to_array()),
				}
			}
			class => {
				return Err(fail(&format_args!(
					"Its source '{source}' is a `{class}`, which has no thumbnail. The most likely cause is a thumbnail requested for a resource other than an image, material, variant, or mesh."
				)));
			}
		};

		let picture = self.renderer.render(request, input).await.map_err(|cause| fail(&cause))?;
		let pixels = encode_thumbnail(&picture);
		let thumbnail = Thumbnail {
			source,
			extent: [THUMBNAIL_EXTENT, THUMBNAIL_EXTENT],
		};
		let asset = ProcessedAsset::new(id, thumbnail).with_streams(vec![StreamDescription::new(
			THUMBNAIL_PIXELS_STREAM,
			THUMBNAIL_BYTES,
			0,
		)])
		// BC7 is already a quarter of the RGBA size, and LZ4 saves little on it, so the pixels are stored as they are.
		.with_compression(ResourceCompressionPolicy::Disabled);
		context.store(asset, &pixels).await.map(drop)
	}
}

/// Builds the request that draws a material on a sphere: its program with the variant's values over the material's,
/// and the images the program samples, baked and appended to `input`.
async fn material_request(
	context: &BakeContext<'_>,
	material: &Material,
	overrides: &[(String, ParameterValue)],
	input: &mut Vec<u8>,
) -> Result<ThumbnailRequest, String> {
	let graph = material.program.graph()?;
	// A variant's value takes the place of its material's.
	let mut parameters = overrides.to_vec();
	for parameter in &material.parameters {
		if !parameters.iter().any(|(name, _)| *name == parameter.name) {
			parameters.push((parameter.name.clone(), parameter_value(&parameter.value)));
		}
	}
	let program = material_program(&material.domain, &graph, &parameters)?;

	// A material only links its images, so they may still be baking; the picture reads them, so make them current.
	context
		.bake_dependencies::<Image>(&program.images, IMAGE_CONCURRENCY)
		.await
		.map_err(|_| {
			"An image the material samples couldn't be baked. The most likely cause is a missing or broken image file."
				.to_string()
		})?;
	let mut textures = Vec::with_capacity(program.images.len());
	for image in &program.images {
		let (reference, payload) = load::<Image>(context, image).await.map_err(|_| {
			format!("The image '{image}' the material samples couldn't be read. The most likely cause is a failed bake of it.")
		})?;
		textures.push(append_texture(
			reference.resource(),
			reference.streams().unwrap_or_default(),
			&payload,
			program.image_side,
			input,
		)?);
	}
	Ok(ThumbnailRequest::Material {
		source: program.source,
		textures,
	})
}

/// Returns the value a material program reads for a parameter or variant variable.
fn parameter_value(value: &ValueModel) -> ParameterValue {
	match value {
		ValueModel::Scalar(value) => ParameterValue::Components(vec![*value]),
		ValueModel::Vector2(value) => ParameterValue::Components(value.to_vec()),
		ValueModel::Vector3(value) => ParameterValue::Components(value.to_vec()),
		ValueModel::Vector4(value) => ParameterValue::Components(value.to_vec()),
		ValueModel::Image(image) => ParameterValue::Image(image.id().as_ref().to_string()),
	}
}

/// Reads the stored resource `id` and its whole decoded payload.
async fn load<T: crate::Resource>(context: &BakeContext<'_>, id: &str) -> Result<(Reference<T>, Vec<u8>), LoadErrors>
where
	T::Model: crate::StoredModel<Resource = T>,
{
	let mut reference = context.request::<T>(id).await?;
	let size = reference.size;
	let payload = match reference
		.load(ReadTargetsMut::create_buffer(size))
		.await
		.map_err(|_| LoadErrors::AssetCouldNotBeLoaded)?
	{
		ReadTargets::Box(buffer) => buffer.into_vec(),
		targets => targets.buffer().ok_or(LoadErrors::AssetCouldNotBeLoaded)?.to_vec(),
	};
	Ok((reference, payload))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{
		asset::{
			handler::implementations::{
				images::image::ImageAssetHandler, models::gltf::GLTFAssetHandler,
				shaders::bema::tests::MinimalTestShaderGenerator,
			},
			manager::AssetManager,
			storage_backend::tests::TestStorageBackend,
		},
		r#async,
		resource::MemoryStorageBackend,
		resources::thumbnail::{decode_thumbnail, thumbnail_id},
	};

	/// Encodes a 4x4 RGBA8 PNG of one color.
	fn solid_png(color: [u8; 4]) -> Vec<u8> {
		let mut png = Vec::new();
		let mut encoder = png::Encoder::new(&mut png, 4, 4);
		encoder.set_color(png::ColorType::Rgba);
		encoder.set_depth(png::BitDepth::Eight);
		encoder
			.write_header()
			.and_then(|mut writer| writer.write_image_data(&color.repeat(16)))
			.expect("The test PNG should encode.");
		png
	}

	/// Builds a glTF cube with normals whose material samples `texture.png`.
	fn textured_cube_gltf() -> (Vec<u8>, Vec<u8>) {
		let mut positions = Vec::<f32>::new();
		let mut normals = Vec::<f32>::new();
		let mut indices = Vec::<u16>::new();
		for axis in 0..3 {
			for sign in [-1.0f32, 1.0] {
				let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
				let base = (positions.len() / 3) as u16;
				for corner in [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]] {
					let mut position = [0.0; 3];
					position[axis] = sign;
					position[u] = corner[0];
					position[v] = corner[1];
					let mut normal = [0.0; 3];
					normal[axis] = sign;
					positions.extend_from_slice(&position);
					normals.extend_from_slice(&normal);
				}
				// Counter-clockwise seen from outside, whichever side the face is on.
				match sign > 0.0 {
					true => indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]),
					false => indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]),
				}
			}
		}
		let mut binary = bytemuck::cast_slice::<f32, u8>(&positions).to_vec();
		let normals_offset = binary.len();
		binary.extend_from_slice(bytemuck::cast_slice(&normals));
		let indices_offset = binary.len();
		binary.extend_from_slice(bytemuck::cast_slice(&indices));
		let vertex_count = positions.len() / 3;
		let document = serde_json::json!({
			"asset": { "version": "2.0" },
			"scene": 0,
			"scenes": [{ "nodes": [0] }],
			"nodes": [{ "name": "Cube", "mesh": 0 }],
			"meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 }, "indices": 2, "material": 0 }] }],
			"materials": [{ "name": "Painted", "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 }, "metallicFactor": 0.0 } }],
			"textures": [{ "source": 0 }],
			"images": [{ "uri": "texture.png" }],
			"buffers": [{ "uri": "cube.bin", "byteLength": binary.len() }],
			"bufferViews": [
				{ "buffer": 0, "byteOffset": 0, "byteLength": normals_offset },
				{ "buffer": 0, "byteOffset": normals_offset, "byteLength": indices_offset - normals_offset },
				{ "buffer": 0, "byteOffset": indices_offset, "byteLength": binary.len() - indices_offset }
			],
			"accessors": [
				{ "bufferView": 0, "componentType": 5126, "count": vertex_count, "type": "VEC3", "min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0] },
				{ "bufferView": 1, "componentType": 5126, "count": vertex_count, "type": "VEC3" },
				{ "bufferView": 2, "componentType": 5123, "count": indices.len(), "type": "SCALAR" }
			]
		});
		(
			serde_json::to_vec(&document).expect("The test glTF should serialize."),
			binary,
		)
	}

	/// Returns the RGBA bytes of pixel (x, y) of a stored thumbnail, decoded from its BC7 blocks.
	fn pixel(storage: &MemoryStorageBackend, id: &str, x: u32, y: u32) -> [u8; 4] {
		let stored = storage
			.get_resource_data_by_name(ResourceId::new(id))
			.unwrap_or_else(|| panic!("Thumbnail '{id}' should be stored."));
		assert_eq!(stored.len(), THUMBNAIL_BYTES);
		let pixels = decode_thumbnail(&stored).expect("A baked thumbnail should decode.");
		if let Ok(directory) = std::env::var("THUMBNAIL_TEST_PNG_DIR") {
			let name = id.replace(['/', '#'], "_");
			image::RgbaImage::from_raw(THUMBNAIL_EXTENT, THUMBNAIL_EXTENT, pixels.clone())
				.unwrap()
				.save(std::path::Path::new(&directory).join(format!("{name}.png")))
				.unwrap();
		}
		let start = ((y * THUMBNAIL_EXTENT + x) * 4) as usize;
		pixels[start..start + 4].try_into().unwrap()
	}

	/// Asserts that `actual` is within two steps of `expected` in every channel, the error BC7 leaves on a flat area.
	fn assert_near(actual: [u8; 4], expected: [u8; 4]) {
		assert!(
			actual.iter().zip(expected).all(|(actual, expected)| actual.abs_diff(expected) <= 2),
			"The pixel should be {expected:?}, not {actual:?}."
		);
	}

	#[r#async::test]
	async fn a_models_image_material_and_mesh_bake_thumbnails() {
		if !crate::processing::thumbnail::gpu_available() {
			eprintln!("Skipping the thumbnail bake test: no GPU.");
			return;
		}
		let assets = TestStorageBackend::new();
		let (document, binary) = textured_cube_gltf();
		assets.add_file("cube.gltf", &document);
		assets.add_file("cube.bin", &binary);
		assets.add_file("texture.png", &solid_png([0, 200, 0, 255]));
		let mut manager = AssetManager::new(assets, MemoryStorageBackend::new());
		manager.set_program_generator("World", MinimalTestShaderGenerator);
		manager.add_asset_handler(GLTFAssetHandler::default());
		manager.add_asset_handler(ImageAssetHandler);
		manager.add_asset_handler(ThumbnailAssetHandler::default());
		manager.bake("cube.gltf").await.expect("The cube should bake.");

		let stored = manager.memory_storage().get_resources();
		let of_class = |class: &str| {
			stored
				.iter()
				.find(|asset| asset.class() == class)
				.map(|asset| asset.id().to_string())
				.unwrap_or_else(|| panic!("The cube's bake should store a `{class}`."))
		};
		let (mesh, variant) = (of_class("Mesh"), of_class("Variant"));
		let material = of_class("Material");
		for source in ["texture.png", mesh.as_str(), variant.as_str(), material.as_str()] {
			manager
				.bake(&thumbnail_id(source))
				.await
				.unwrap_or_else(|error| panic!("The thumbnail of '{source}' should bake: {error:?}"));
		}
		let storage = manager.memory_storage();

		// The image fills the square thumbnail.
		assert_near(pixel(storage, &thumbnail_id("texture.png"), 64, 64), [0, 200, 0, 255]);
		// The cube covers the center in gray and leaves the corner to the checkerboard.
		let [r, g, b, _] = pixel(storage, &thumbnail_id(&mesh), 64, 64);
		let (low, high) = ([r, g, b].into_iter().min().unwrap(), [r, g, b].into_iter().max().unwrap());
		assert!(high - low <= 2 && low > 40, "The cube should be a light gray, not {:?}.", [r, g, b]);
		assert_near(pixel(storage, &thumbnail_id(&mesh), 1, 1), [77, 77, 77, 255]);
		// The unedited variant and its parent both show the imported texture.
		assert_eq!(
			pixel(storage, &thumbnail_id(&material), 64, 64),
			pixel(storage, &thumbnail_id(&variant), 64, 64)
		);
		let [r, g, b, _] = pixel(storage, &thumbnail_id(&variant), 64, 64);
		assert!(
			g > 60 && r < g / 2 && b < g / 2,
			"The sphere should be green, not {:?}.",
			[r, g, b]
		);
	}
}
