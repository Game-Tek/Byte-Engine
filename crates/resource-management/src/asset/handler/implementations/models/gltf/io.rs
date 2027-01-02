use super::*;

/// Loads the glTF buffers, in document order, that `required` selects, or every buffer when it is `None`.
///
/// A GLB's BIN chunk stays borrowed from the source bytes, so baking a mesh or a clip does not copy embedded images.
/// Skipped buffers are empty.
pub(crate) async fn load_gltf_buffers<'a>(
	asset_storage_backend: &dyn asset::StorageBackend,
	source: ResourceId<'_>,
	gltf: &gltf::Gltf,
	mut binary_blob: Option<Cow<'a, [u8]>>,
	required: Option<&[bool]>,
	allocator: &dyn std::alloc::Allocator,
) -> Result<Vec<Cow<'a, [u8]>>, LoadErrors> {
	use utils::r#async::StreamExt as _;

	let requests = gltf.buffers().map(|buffer| {
		let skipped = required.is_some_and(|required| !required.get(buffer.index()).copied().unwrap_or(false));
		let binary_data = if !skipped && matches!(buffer.source(), gltf::buffer::Source::Bin) {
			binary_blob.take()
		} else {
			None
		};

		async move {
			if skipped {
				return Ok((buffer.index(), Cow::Borrowed(&[][..])));
			}

			let mut data = match buffer.source() {
				gltf::buffer::Source::Bin => binary_data.ok_or_else(|| {
					log::error!("glTF binary buffer is missing. The most likely cause is a GLB without its required BIN chunk.");
					LoadErrors::FailedToProcess
				})?,
				gltf::buffer::Source::Uri(uri) if uri.starts_with("data:") => Cow::Owned(decode_gltf_buffer_data_uri(uri)?),
				gltf::buffer::Source::Uri(uri) => {
					let buffer_url = resolve_gltf_uri(source, uri)?;
					let bytes = asset_storage_backend
						.resolve(ResourceId::new(&buffer_url), allocator)
						.await
						.map_err(|_| {
							log::error!(
								"glTF external buffer could not be loaded. The most likely cause is a missing file-local URI '{buffer_url}'."
							);
							LoadErrors::AssetCouldNotBeLoaded
						})?;
					// Copy once into storage already reserved for the alignment padding.
					let mut data = Vec::with_capacity(aligned_gltf_buffer_length(bytes.len())?);
					data.extend_from_slice(&bytes);
					Cow::Owned(data)
				}
			};

			let raw_length = data.len();
			if raw_length < buffer.length() {
				log::error!(
					"glTF buffer is shorter than declared. The most likely cause is truncated data for buffer {}: expected at least {} bytes but loaded {}.",
					buffer.index(),
					buffer.length(),
					raw_length
				);
				return Err(LoadErrors::FailedToProcess);
			}

			// Pad to the alignment glTF buffer-view access requires. Decoded and copied buffers already reserved the
			// padding, and a valid BIN chunk is already aligned, so it stays borrowed.
			let aligned_length = aligned_gltf_buffer_length(raw_length)?;
			if aligned_length != raw_length {
				let data = data.to_mut();
				data.reserve_exact(aligned_length - raw_length);
				data.resize(aligned_length, 0);
			}
			Ok((buffer.index(), data))
		}
	});

	// External files are independent; cap open reads while retaining document buffer order.
	let mut buffers = utils::r#async::stream::iter(requests)
		.buffer_unordered(8)
		.collect::<Vec<_>>()
		.await
		.into_iter()
		.collect::<Result<Vec<_>, _>>()?;

	buffers.sort_unstable_by_key(|(index, _)| *index);

	Ok(buffers.into_iter().map(|(_, data)| data).collect())
}

/// Decodes a glTF data URI into storage with enough capacity for final four-byte alignment.
pub(crate) fn decode_gltf_buffer_data_uri(uri: &str) -> Result<Vec<u8>, LoadErrors> {
	let data = uri.strip_prefix("data:").ok_or_else(|| {
		log::error!("glTF data buffer URI is invalid. The most likely cause is a missing data URI payload.");

		LoadErrors::FailedToProcess
	})?;

	let encoded = data.split_once(";base64,").map_or(data, |(_, encoded)| encoded);

	let decoded_capacity = encoded
		.len()
		.checked_add(3)
		.and_then(|length| length.checked_div(4))
		.and_then(|chunks| chunks.checked_mul(3))
		.ok_or_else(|| {
			log::error!("glTF data buffer is too large. The most likely cause is an overflowing data URI length.");

			LoadErrors::FailedToProcess
		})?;

	let mut decoded = vec![0; aligned_gltf_buffer_length(decoded_capacity)?];

	let written = base64::decode_config_slice(encoded, base64::STANDARD, &mut decoded).map_err(|error| {
		log::error!("glTF data buffer could not be decoded. The most likely cause is a malformed data URI: {error}.");

		LoadErrors::FailedToProcess
	})?;

	decoded.truncate(written);

	Ok(decoded)
}

/// Rounds a glTF payload length up to its required four-byte buffer alignment.
pub(crate) fn aligned_gltf_buffer_length(length: usize) -> Result<usize, LoadErrors> {
	length.checked_add(3).map(|length| length & !3).ok_or_else(|| {
		log::error!("glTF buffer is too large. The most likely cause is a payload length that overflows alignment.");

		LoadErrors::FailedToProcess
	})
}

/// Finds the image addressed by a glTF resource fragment.
/// Generated fragments use `images/<index>...` so unnamed GLB images remain addressable.
pub(crate) fn image_for_gltf_fragment<'a>(gltf: &'a gltf::Gltf, fragment: &str) -> Option<gltf::Image<'a>> {
	match generated_image_fragment_index(fragment) {
		// `images` yields images in index order.
		Some(index) => gltf.images().nth(index as usize),
		None => gltf.images().find(|image| image.name() == Some(fragment)),
	}
}

/// Reads the image index that leads a generated `images/<index>...` fragment.
pub(crate) fn generated_image_fragment_index(fragment: &str) -> Option<u32> {
	let suffix = fragment.strip_prefix("images/")?;
	let end = suffix
		.find(|character: char| !character.is_ascii_digit())
		.unwrap_or(suffix.len());

	// An empty run of digits fails to parse.
	suffix[..end].parse().ok()
}

/// Parses the bytes of the `.gltf` or `.glb` file `id`, and returns a GLB's binary chunk with it.
///
/// The error is the parser's own account of the problem, followed by the likely cause and what to do. Put the file's
/// name before it.
pub(crate) fn parse_gltf<'a>(
	id: ResourceId<'_>,
	data: &'a [u8],
) -> Result<(gltf::Gltf, Option<Cow<'a, [u8]>>), String> {
	if id.get_asset_type() != "glb" {
		return Ok((parse_gltf_json(data)?, None));
	}
	let glb = gltf::Glb::from_slice(data).map_err(|error| gltf_parse_problem(&error))?;
	let gltf = gltf::Gltf::from_slice(&glb.json).map_err(|error| gltf_json_problem(&error, &glb.json))?;
	Ok((gltf, glb.bin))
}

/// Parses the JSON of a `.gltf` file, which may be JSON5.
fn parse_gltf_json(source: &[u8]) -> Result<gltf::Gltf, String> {
	match gltf::Gltf::from_slice(source) {
		Ok(gltf) => return Ok(gltf),
		// Only text that isn't JSON may be JSON5. Any other error is about the content, and its position is in this text.
		Err(gltf::Error::Deserialize(error)) if error.is_syntax() || error.is_eof() => {}
		Err(error) => return Err(gltf_json_problem(&error, source)),
	}

	let text = std::str::from_utf8(source).map_err(|error| gltf_parse_problem(&error))?;
	// GLB JSON chunks may use NUL padding, which is outside JSON5 but permitted by the GLB container.
	let document: serde_json::Value =
		json5::from_str(text.trim_end_matches([' ', '\0'])).map_err(|error| gltf_parse_problem(&error))?;
	let normalized = serde_json::to_vec(&document).map_err(|error| gltf_parse_problem(&error))?;

	gltf::Gltf::from_slice(&normalized).map_err(|error| gltf_json_problem(&error, &normalized))
}

/// Writes a parser's `error` as the problem [`parse_gltf`] returns.
fn gltf_parse_problem(error: &dyn std::fmt::Display) -> String {
	format!(
		"The glTF parser reports: {error}. The most likely cause is a damaged file, or content the parser doesn't accept. Fix what the parser names, then export the model again."
	)
}

/// Writes `error`, which parsing `json` gave, as [`gltf_parse_problem`] does, with the text before the position it names.
///
/// Exporters write the whole document on one line, so a line and column alone don't lead anyone to the object at fault.
/// The text there usually holds its name.
fn gltf_json_problem(error: &gltf::Error, json: &[u8]) -> String {
	const EXCERPT_LENGTH: usize = 80;

	let gltf::Error::Deserialize(position) = error else {
		return gltf_parse_problem(error);
	};
	let Some(line) = position.line().checked_sub(1).and_then(|line| json.split(|byte| *byte == b'\n').nth(line)) else {
		return gltf_parse_problem(error);
	};
	let end = position.column().min(line.len());
	// The cut may split a character, which the lossy conversion replaces.
	let excerpt = String::from_utf8_lossy(&line[end.saturating_sub(EXCERPT_LENGTH)..end]);
	gltf_parse_problem(&format_args!("{error}, at the end of `{}`", excerpt.trim()))
}

/// Names `image` in a message the way its author knows it.
fn gltf_image_label(image: &gltf::Image<'_>) -> String {
	match image.name() {
		Some(name) => format!("'{name}' (image {})", image.index()),
		None => format!("{} (unnamed)", image.index()),
	}
}

pub(crate) fn resolve_gltf_uri(mesh_url: ResourceId<'_>, uri: &str) -> Result<String, LoadErrors> {
	if uri.contains("://") || uri.starts_with('/') {
		return Ok(uri.to_string());
	}

	let uri = urlencoding::decode(uri).map_err(|error| {
		log::error!("glTF file-local URI is invalid. The most likely cause is malformed percent encoding: {error}.");

		LoadErrors::FailedToProcess
	})?;

	Ok(mesh_url.resolve_relative(&uri))
}

/// Maps glTF decoder layouts to the source metadata consumed by the common image processor.
pub(crate) fn gltf_image_source_layout(format: gltf::image::Format) -> Result<(SourceChannels, SourceEncoding), LoadErrors> {
	match format {
		gltf::image::Format::R8 => Ok((SourceChannels::Luminance, SourceEncoding::U8)),
		gltf::image::Format::R8G8 => Ok((SourceChannels::LuminanceAlpha, SourceEncoding::U8)),
		gltf::image::Format::R8G8B8 => Ok((SourceChannels::RGB, SourceEncoding::U8)),
		gltf::image::Format::R8G8B8A8 => Ok((SourceChannels::RGBA, SourceEncoding::U8)),
		gltf::image::Format::R16 => Ok((SourceChannels::Luminance, SourceEncoding::U16NativeEndian)),
		gltf::image::Format::R16G16 => Ok((SourceChannels::LuminanceAlpha, SourceEncoding::U16NativeEndian)),
		gltf::image::Format::R16G16B16 => Ok((SourceChannels::RGB, SourceEncoding::U16NativeEndian)),
		gltf::image::Format::R16G16B16A16 => Ok((SourceChannels::RGBA, SourceEncoding::U16NativeEndian)),
		_ => Err(LoadErrors::UnsupportedType),
	}
}

/// Returns how the glTF's materials sample each image, by image index, merged across every material that references
/// it.
///
/// Image fragments bake with these semantics and generated materials remap their channel reads with them, so a
/// texture decodes the same way whether a material or a direct request bakes it, and is sampled where it was stored.
/// An image no material samples is `None`.
pub(crate) fn gltf_image_semantics(gltf: &gltf::Gltf) -> Vec<Option<Semantic>> {
	let mut semantics = vec![None; gltf.images().count()];
	for material in gltf.materials() {
		// A material that fails to convert is reported when it is generated, so here it simply samples nothing.
		if let Ok(material) = material_from_gltf(&material) {
			material.merge_image_semantics(&mut semantics);
		}
	}
	semantics
}

/// Reports that `image` of the glTF `source_id` can't be decoded, with the decoder's own account of why.
fn gltf_image_decode_error(
	context: &BakeContext<'_>,
	source_id: ResourceId<'_>,
	image: &gltf::Image<'_>,
	error: &dyn std::fmt::Display,
) -> LoadErrors {
	context.error(format_args!(
		"Image {} of glTF '{}' could not be decoded: {error}. The most likely cause is a damaged image, or one in a format the engine doesn't read. Save the image again as an 8-bit or 16-bit PNG, or as a JPEG, then export the model again.",
		gltf_image_label(image),
		source_id.as_ref()
	));
	LoadErrors::FailedToProcess
}

/// Loads one glTF image, reading only the bytes of the buffer view that holds it.
///
/// A texture baked on its own must not copy the whole binary chunk, which would repeat the copy for every texture
/// in the container.
pub(crate) async fn load_gltf_fragment_image(
	context: BakeContext<'_>,
	source_id: ResourceId<'_>,
	image: gltf::Image<'_>,
	binary_blob: Option<&[u8]>,
) -> Result<gltf::image::Data, LoadErrors> {
	let (view, mime_type) = match image.source() {
		gltf::image::Source::View { view, mime_type } => (view, mime_type),
		// File-local references resolve through the engine asset backend, so ad-hoc textures inside `.gltf` assets do
		// not need to be standalone engine resources.
		gltf::image::Source::Uri { uri, .. } if !uri.starts_with("data:") => {
			let image_url = resolve_gltf_uri(source_id, uri)?;
			let bytes = context
				.resolve(ResourceId::new(&image_url))
				.await
				.map_err(|error| {
					if !error.blames_source() {
						return error;
					}
					context.error(format_args!(
						"Image {} of glTF '{}' could not be loaded. The most likely cause is a missing file '{image_url}'. Put the file there, or export the model again with its images inside it.",
						gltf_image_label(&image),
						source_id.as_ref()
					));
					LoadErrors::AssetCouldNotBeLoaded
				})?;
			let pixels = image::load_from_memory(&bytes)
				.map_err(|error| gltf_image_decode_error(&context, source_id, &image, &error))?
				.into_rgba8();
			let (width, height) = pixels.dimensions();
			return Ok(gltf::image::Data {
				pixels: pixels.into_raw(),
				format: gltf::image::Format::R8G8B8A8,
				width,
				height,
			});
		}
		// Only data URIs reach this arm.
		source => {
			return gltf::image::Data::from_source(source, None, &[])
				.map_err(|error| gltf_image_decode_error(&context, source_id, &image, &error));
		}
	};

	let range = view.offset()..view.offset().checked_add(view.length()).ok_or(LoadErrors::FailedToProcess)?;

	let missing_view = || {
		context.error(format_args!(
			"Image {} of glTF '{}' is outside its buffer. The most likely cause is a truncated or malformed buffer. Export the model again.",
			gltf_image_label(&image),
			source_id.as_ref()
		));

		LoadErrors::FailedToProcess
	};

	let decode = |encoded: &[u8]| {
		decode_gltf_view_image(encoded, mime_type)
			.map_err(|error| gltf_image_decode_error(&context, source_id, &image, &error))
	};

	match view.buffer().source() {
		gltf::buffer::Source::Bin => {
			let blob = binary_blob.ok_or_else(|| {
				log::error!("glTF binary buffer is missing. The most likely cause is a GLB without its required BIN chunk.");

				LoadErrors::FailedToProcess
			})?;

			decode(blob.get(range).ok_or_else(missing_view)?)
		}
		gltf::buffer::Source::Uri(uri) if uri.starts_with("data:") => {
			let data = decode_gltf_buffer_data_uri(uri)?;

			decode(data.get(range).ok_or_else(missing_view)?)
		}
		gltf::buffer::Source::Uri(uri) => {
			let buffer_url = resolve_gltf_uri(source_id, uri)?;

			let bytes = context.resolve(ResourceId::new(&buffer_url)).await.map_err(|error| {
				if !error.blames_source() {
					return error;
				}
				log::error!(
					"glTF external buffer could not be loaded. The most likely cause is a missing file-local URI '{buffer_url}'."
				);

				LoadErrors::AssetCouldNotBeLoaded
			})?;

			decode(bytes.get(range).ok_or_else(missing_view)?)
		}
	}
}

/// Decodes an image stored in a glTF buffer view, keeping the channel layout the `gltf` importer would report.
///
/// The error says what is wrong with the image, without naming it.
fn decode_gltf_view_image(encoded: &[u8], mime_type: &str) -> Result<gltf::image::Data, String> {
	let format = match mime_type {
		"image/png" => image::ImageFormat::Png,
		"image/jpeg" => image::ImageFormat::Jpeg,
		_ => return Err(format!("its type is '{mime_type}', which is neither PNG nor JPEG")),
	};

	let decoded = image::load_from_memory_with_format(encoded, format).map_err(|error| error.to_string())?;

	let (width, height) = (decoded.width(), decoded.height());

	let format = match &decoded {
		image::DynamicImage::ImageLuma8(_) => gltf::image::Format::R8,
		image::DynamicImage::ImageLumaA8(_) => gltf::image::Format::R8G8,
		image::DynamicImage::ImageRgb8(_) => gltf::image::Format::R8G8B8,
		image::DynamicImage::ImageRgba8(_) => gltf::image::Format::R8G8B8A8,
		image::DynamicImage::ImageLuma16(_) => gltf::image::Format::R16,
		image::DynamicImage::ImageLumaA16(_) => gltf::image::Format::R16G16,
		image::DynamicImage::ImageRgb16(_) => gltf::image::Format::R16G16B16,
		image::DynamicImage::ImageRgba16(_) => gltf::image::Format::R16G16B16A16,
		_ => return Err(format!("its pixels are {:?}", decoded.color())),
	};

	Ok(gltf::image::Data {
		pixels: decoded.into_bytes(),
		format,
		width,
		height,
	})
}

pub(crate) fn generated_gltf_image_id(mesh_url: ResourceId<'_>, image_index: u32, image_name: Option<&str>) -> String {
	let readable_name = image_name
		.map(|name| format!("_{}", sanitize_material_name(name)))
		.unwrap_or_default();

	format!("{}#images/{image_index}{readable_name}", mesh_url.as_ref())
}
