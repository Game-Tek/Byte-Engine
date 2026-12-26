//! Flipbook asset baking: `.flipbook` image lists, spritesheet images, and video files all become a
//! [`crate::resources::image::flipbook::Flipbook`] with one layered image.

/// The `FlipbookAssetHandler` struct exists to bake `.flipbook` image lists into a flipbook's frame image.
pub struct FlipbookAssetHandler;

/// The `VideoFlipbookAssetHandler` struct exists to bake `.mov` and `.mp4` videos into a flipbook's frame image.
///
/// It decodes PNG tracks itself and other codecs with the platform's media framework; see [`VideoReader`].
pub struct VideoFlipbookAssetHandler;

/// The `FlipbookSource` struct is the authored form of a flipbook, naming its images by asset ID.
#[derive(serde::Deserialize)]
struct FlipbookSource {
	frames_per_second: u32,
	images: Vec<String>,
}

/// The `VideoSettings` struct holds the `flipbook` key of a video's sidecar: which frames to keep and how large.
#[derive(serde::Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct VideoSettings {
	#[serde(default)]
	start: u32,
	#[serde(default)]
	end: Option<u32>,
	#[serde(default)]
	frames_per_second: Option<u32>,
	#[serde(default = "default_max_extent")]
	max_extent: u32,
}

fn default_max_extent() -> u32 {
	512
}

/// The `SpritesheetSettings` struct holds the `spritesheet` key of an image's sidecar: the grid of cells an atlas image
/// lays its frames out in, so one authored image bakes as a flipbook.
#[derive(serde::Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct SpritesheetSettings {
	columns: u32,
	rows: u32,
	frames_per_second: u32,
	/// The frames kept, for a sheet whose last row isn't full. `None` keeps every cell.
	#[serde(default)]
	count: Option<u32>,
}

impl SpritesheetSettings {
	/// Returns the number of frames to keep. Settings from [`spritesheet_settings`] keep it within the grid.
	fn frames(&self) -> u32 {
		self.count.unwrap_or(self.columns * self.rows)
	}
}

/// The sidecar key that makes a PNG or JPEG image a spritesheet.
pub(super) const SPRITESHEET_KEY: &str = "spritesheet";

const FLIPBOOKS_DOCS_PATH: &str = "reference/assets#flipbooks";
const SPRITESHEETS_DOCS_PATH: &str = "reference/assets#spritesheets";
const VIDEO_FILES_DOCS_PATH: &str = "reference/assets#video-files";

impl AssetHandler for FlipbookAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type == "flipbook"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let source = context.resolve(id).await?;
		let source: FlipbookSource = std::str::from_utf8(&source)
			.ok()
			.and_then(|source| json5::from_str(source).ok())
			.ok_or_else(|| {
				context.error(format_args!(
					"Flipbook '{}' could not be parsed. The most likely cause is invalid JSON5 or a missing field. Write `frames_per_second` and `images` as {}.",
					id.as_ref(),
					utils::online_docs_url(FLIPBOOKS_DOCS_PATH)
				));
				LoadErrors::FailedToProcess
			})?;

		if source.frames_per_second == 0 || source.images.is_empty() {
			context.error(format_args!(
				"Flipbook '{}' cannot be played. The most likely cause is a zero `frames_per_second` or an empty `images` list. Set a positive rate and list at least one image.",
				id.as_ref()
			));
			return Err(LoadErrors::FailedToProcess);
		}

		// Deduplicate repeated frame IDs while preserving playback order, and resolve every unique source concurrently.
		let mut unique_ids: Vec<&str> = Vec::new();
		let mut frame_order = Vec::with_capacity(source.images.len());
		for image in &source.images {
			let index = match unique_ids.iter().position(|&existing| existing == image.as_str()) {
				Some(existing) => existing,
				None => {
					unique_ids.push(image.as_str());
					unique_ids.len() - 1
				}
			};
			frame_order.push(index);
		}
		let resolved = utils::r#async::try_join_all(
			unique_ids.iter().map(|&image| context.resolve(ResourceId::new(image))),
		)
		.await?;

		// Inspect headers first so size mismatches and corrupt files report the offending image cleanly before decoding.
		let mut extent = None;
		for (&image, bytes) in unique_ids.iter().zip(&resolved) {
			let frame_extent = image_extent(bytes).map_err(|error| {
				context.error(format_args!(
					"Flipbook '{}' image '{image}' could not be decoded: {error}. The most likely cause is a file that isn't a PNG or JPEG image. Re-export the frame as PNG.",
					id.as_ref()
				));
				LoadErrors::FailedToProcess
			})?;
			match extent {
				None => extent = Some(frame_extent),
				Some(expected) if frame_extent != expected => {
					context.error(format_args!(
						"Flipbook '{}' image '{image}' has a different size than its first image. The most likely cause is a frame exported at another resolution. Export every frame at {}×{} pixels.",
						id.as_ref(),
						expected.width(),
						expected.height()
					));
					return Err(LoadErrors::FailedToProcess);
				}
				Some(_) => {}
			}
		}
		let extent = extent.expect("Flipbook images list was checked non-empty above");

		let resolved_slices: Vec<&[u8]> = resolved.iter().map(AsRef::as_ref).collect();
		let image = context
			.image_processor()
			.process_flipbook_parallel_in(
				extent,
				extent,
				unique_ids.len(),
				&frame_order,
				context.allocator(),
				|index, dst, stride| {
					decode_image_rgba8_into(resolved_slices[index], extent, dst, stride)
						.map_err(|error| (unique_ids[index], error))
				},
			)
			.await
			.map_err(|error| match error {
				FlipbookBakeError::Decode((image, reason)) => {
					context.error(format_args!(
						"Flipbook '{}' image '{image}' could not be decoded: {reason}. The most likely cause is a file that isn't a PNG or JPEG image. Re-export the frame as PNG.",
						id.as_ref()
					));
					LoadErrors::FailedToProcess
				}
				FlipbookBakeError::Process(error) => error,
			})?;
		store_processed_flipbook(&context, id, source.frames_per_second, image).await
	}
}

impl AssetHandler for VideoFlipbookAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		matches!(r#type, "mov" | "mp4")
	}

	fn imports(&self) -> &'static [&'static str] {
		&["mov", "mp4"]
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let spec = context.load_sidecar(id).await?;
		let settings = video_settings(spec.as_ref()).map_err(|error| {
			context.error(format_args!(
				"Video '{}' has invalid flipbook settings: {error}. The most likely cause is a mistyped key or value in the `flipbook` object of its BEAD file. See {}.",
				id.as_ref(),
				utils::online_docs_url(VIDEO_FILES_DOCS_PATH)
			));
			LoadErrors::FailedToProcess
		})?;

		let source = context.resolve(id).await?;
		let report = |error: VideoError| {
			context.error(format_args!(
				"Video '{}' could not be baked. {error} See {}.",
				id.as_ref(),
				utils::online_docs_url(VIDEO_FILES_DOCS_PATH)
			));
			LoadErrors::FailedToProcess
		};
		let mut reader = VideoReader::open(&source, id.get_asset_type()).map_err(report)?;
		let info = reader.info();
		let source_fps = info.frames_per_second;
		let frames_per_second = settings
			.frames_per_second
			.unwrap_or_else(|| (source_fps.round() as u32).max(1));
		let output_extent = fit_extent(info.extent, settings.max_extent);

		let processed = if let Some(track) = reader.png_track() {
			// PNG tracks are random-access: select and deduplicate kept source frames up front, then decode and
			// GPU-process every unique frame in parallel across cores and the async GPU ring.
			let (unique_frames, frame_order) =
				plan_video_frames(track.frame_count(), settings.start, settings.end, source_fps, frames_per_second);
			if frame_order.is_empty() {
				context.error(format_args!(
					"Video '{}' kept no frames. The most likely cause is a `start` at or past the last frame, or an `end` at or before `start`. Set a range that includes at least one frame.",
					id.as_ref()
				));
				return Err(LoadErrors::FailedToProcess);
			}
			context
				.image_processor()
				.process_flipbook_parallel_in(
					info.extent,
					output_extent,
					unique_frames.len(),
					&frame_order,
					context.allocator(),
					|index, dst, stride| {
						track.decode_frame_into(unique_frames[index], dst, stride)?;
						Ok(FramePixels::Rgba8)
					},
				)
				.await
		} else {
			// Platform decoders yield frames in decoding order; skip discarded frames without locking pixels and
			// overlap decoding each kept frame with GPU processing of previous frames.
			let mut decoded_count = 0_u32;
			let mut output = 0_u32;
			let mut last_emitted: Option<u32> = None;
			context
				.image_processor()
				.process_flipbook_sequential_in(info.extent, output_extent, context.allocator(), |dst, stride| {
					let Some(wanted) = source_frame(output, settings.start, settings.end, source_fps, frames_per_second) else {
						return Ok(SequentialFlipbookFrame::End);
					};
					if last_emitted == Some(wanted) {
						output += 1;
						return Ok(SequentialFlipbookFrame::RepeatLast);
					}
					while decoded_count < wanted {
						if !reader.skip_frame()? {
							return Ok(SequentialFlipbookFrame::End);
						}
						decoded_count += 1;
					}
					let Some(pixels) = reader.read_frame_into(dst, stride)? else {
						return Ok(SequentialFlipbookFrame::End);
					};
					decoded_count += 1;
					last_emitted = Some(wanted);
					output += 1;
					Ok(SequentialFlipbookFrame::Decoded(pixels))
				})
				.await
		};

		let image = match processed {
			Ok(image) => image,
			Err(FlipbookBakeError::Decode(error)) => return Err(report(error)),
			Err(FlipbookBakeError::Process(error)) => {
				context.error(format_args!(
					"Video '{}' kept no frames. The most likely cause is a `start` at or past the last frame, or an `end` at or before `start`. Set a range that includes at least one frame.",
					id.as_ref()
				));
				return Err(error);
			}
		};
		store_processed_flipbook(&context, id, frames_per_second, image).await
	}
}

/// Reads the `flipbook` key of a video's sidecar, or the defaults when it has none.
fn video_settings(spec: Option<&BEADType>) -> Result<VideoSettings, String> {
	let settings = match spec.and_then(|spec| spec.get("flipbook")) {
		Some(value) => VideoSettings::deserialize(value).map_err(|error| error.to_string())?,
		None => VideoSettings::deserialize(serde_json::json!({})).map_err(|error| error.to_string())?,
	};
	if settings.frames_per_second == Some(0) {
		return Err("`frames_per_second` must be above 0".into());
	}
	if !(4..=4096).contains(&settings.max_extent) {
		return Err("`max_extent` must be from 4 to 4096".into());
	}
	Ok(settings)
}

/// Reads the `spritesheet` key of an image's sidecar, rejecting grids and frame counts that can't bake.
fn spritesheet_settings(value: &BEADType) -> Result<SpritesheetSettings, String> {
	let settings = SpritesheetSettings::deserialize(value).map_err(|error| error.to_string())?;
	if settings.columns == 0 || settings.rows == 0 {
		return Err("`columns` and `rows` must be at least 1".into());
	}
	if settings.frames_per_second == 0 {
		return Err("`frames_per_second` must be above 0".into());
	}
	let cells = settings
		.columns
		.checked_mul(settings.rows)
		.ok_or("`columns × rows` must fit in 32 bits")?;
	if !(1..=cells).contains(&settings.frames()) {
		return Err(format!("`count` must be from 1 to {cells}, the number of cells"));
	}
	Ok(settings)
}

/// Bakes the PNG or JPEG `source` as a flipbook whose frames are the cells of the grid that `value`, the `spritesheet`
/// key of its sidecar, declares.
///
/// The image handler calls this in place of its own bake, so the image's ID names the flipbook.
pub(super) async fn bake_spritesheet<'a>(
	context: &BakeContext<'a>,
	id: ResourceId<'_>,
	source: &[u8],
	value: &BEADType,
) -> Result<(), LoadErrors> {
	let settings = spritesheet_settings(value).map_err(|error| {
		context.error(format_args!(
			"Spritesheet '{}' has invalid settings: {error}. The most likely cause is a mistyped key or value in the `spritesheet` object of its BEAD file. See {}.",
			id.as_ref(),
			utils::online_docs_url(SPRITESHEETS_DOCS_PATH)
		));
		LoadErrors::FailedToProcess
	})?;

	let (atlas, atlas_extent, is_opaque) = decode_atlas_rgba8(source).map_err(|error| {
		context.error(format_args!(
			"Spritesheet '{}' could not be decoded: {error}. The most likely cause is malformed data or a file extension that doesn't match its contents. Re-export the sheet as PNG.",
			id.as_ref()
		));
		LoadErrors::FailedToProcess
	})?;

	let (width, height) = (atlas_extent.width(), atlas_extent.height());
	if width % settings.columns != 0 || height % settings.rows != 0 {
		context.error(format_args!(
			"Spritesheet '{}' is {width}×{height} pixels, which {} columns and {} rows don't divide evenly. The most likely cause is a `columns` or `rows` that doesn't match the sheet's layout. Set them to the number of cells across and down. See {}.",
			id.as_ref(),
			settings.columns,
			settings.rows,
			utils::online_docs_url(SPRITESHEETS_DOCS_PATH)
		));
		return Err(LoadErrors::FailedToProcess);
	}
	let cell_extent = Extent::rectangle(width / settings.columns, height / settings.rows);
	let frame_count = settings.frames() as usize;
	let frame_order: Vec<usize> = (0..frame_count).collect();
	let frame_pixels = if is_opaque { FramePixels::OpaqueRgba8 } else { FramePixels::Rgba8 };

	let image = context
		.image_processor()
		.process_flipbook_parallel_in(
			cell_extent,
			cell_extent,
			frame_count,
			&frame_order,
			context.allocator(),
			|frame, dst, stride| {
				copy_cell_into(
					&atlas,
					width,
					cell_extent,
					frame as u32 % settings.columns,
					frame as u32 / settings.columns,
					dst,
					stride,
				);
				Ok::<_, std::convert::Infallible>(frame_pixels)
			},
		)
		.await
		.map_err(|error| match error {
			FlipbookBakeError::Decode(never) => match never {},
			FlipbookBakeError::Process(error) => error,
		})?;
	store_processed_flipbook(context, id, settings.frames_per_second, image).await
}

/// Copies the RGBA8 cell at `column` and `row` of a grid of `cell_extent` cells from `atlas`, which is `atlas_width`
/// texels wide, directly into `dst` (row stride `dst_stride` bytes).
fn copy_cell_into(
	atlas: &[u8],
	atlas_width: u32,
	cell_extent: Extent,
	column: u32,
	row: u32,
	dst: &mut [u8],
	dst_stride: usize,
) {
	let cell_row_bytes = cell_extent.width() as usize * 4;
	let cell_height = cell_extent.height() as usize;
	let atlas_stride = atlas_width as usize * 4;
	let x_offset = column as usize * cell_row_bytes;
	let y_start = row as usize * cell_height;
	for y in 0..cell_height {
		let src_start = (y_start + y) * atlas_stride + x_offset;
		let dst_start = y * dst_stride;
		dst[dst_start..dst_start + cell_row_bytes].copy_from_slice(&atlas[src_start..src_start + cell_row_bytes]);
	}
}

/// Selects and deduplicates the source frame indices a random-access video track keeps for playback.
fn plan_video_frames(
	frame_count: usize,
	start: u32,
	end: Option<u32>,
	source_fps: f64,
	target_fps: u32,
) -> (Vec<usize>, Vec<usize>) {
	let mut unique = Vec::new();
	let mut order = Vec::new();
	for output in 0.. {
		let Some(wanted) = source_frame(output, start, end, source_fps, target_fps) else {
			break;
		};
		let wanted = wanted as usize;
		if wanted >= frame_count {
			break;
		}
		if unique.last() == Some(&wanted) {
			order.push(unique.len() - 1);
		} else {
			order.push(unique.len());
			unique.push(wanted);
		}
	}
	(unique, order)
}

/// Builds a fast RGBA8 JPEG decoder for `bytes`.
fn jpeg_rgba8_decoder(bytes: &[u8]) -> zune_jpeg::JpegDecoder<zune_jpeg::zune_core::bytestream::ZCursor<&[u8]>> {
	let options = zune_jpeg::zune_core::options::DecoderOptions::new_fast()
		.jpeg_set_out_colorspace(zune_jpeg::zune_core::colorspace::ColorSpace::RGBA);
	zune_jpeg::JpegDecoder::new_with_options(zune_jpeg::zune_core::bytestream::ZCursor::new(bytes), options)
}

/// Reads a PNG's extent and whether its output color type is guaranteed opaque without decoding scanlines.
fn png_header(bytes: &[u8]) -> Result<(Extent, bool), String> {
	let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
	decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
	let reader = decoder.read_info().map_err(|error| error.to_string())?;
	let extent = Extent::rectangle(reader.info().width, reader.info().height);
	let (color_type, _) = reader.output_color_type();
	let is_opaque = matches!(color_type, png::ColorType::Rgb | png::ColorType::Grayscale);
	Ok((extent, is_opaque))
}

/// Reads an image's dimensions from its header without decoding its pixels.
fn image_extent(bytes: &[u8]) -> Result<Extent, String> {
	if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
		return png_header(bytes).map(|(extent, _)| extent);
	}
	if bytes.starts_with(&[0xff, 0xd8]) {
		let mut decoder = jpeg_rgba8_decoder(bytes);
		decoder.decode_headers().map_err(|error| error.to_string())?;
		let (width, height) = decoder
			.dimensions()
			.ok_or_else(|| "JPEG header did not report dimensions".to_string())?;
		return Ok(Extent::rectangle(width as u32, height as u32));
	}
	let (width, height) = image::ImageReader::new(std::io::Cursor::new(bytes))
		.with_guessed_format()
		.map_err(|error| error.to_string())?
		.into_dimensions()
		.map_err(|error| error.to_string())?;
	Ok(Extent::rectangle(width, height))
}

/// Decodes a PNG, JPEG, or fallback image directly into `dst` (row stride `dst_stride`) as straight-alpha RGBA8.
fn decode_image_rgba8_into(bytes: &[u8], expected_extent: Extent, dst: &mut [u8], dst_stride: usize) -> Result<FramePixels, String> {
	if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
		decode_png_rgba8_into(bytes, Some(expected_extent), dst, dst_stride)?;
		return Ok(FramePixels::Rgba8);
	}
	let row_bytes = expected_extent.width() as usize * 4;
	let height = expected_extent.height() as usize;
	if bytes.starts_with(&[0xff, 0xd8]) {
		let mut decoder = jpeg_rgba8_decoder(bytes);
		decoder.decode_headers().map_err(|error| error.to_string())?;
		let (width, h) = decoder
			.dimensions()
			.ok_or_else(|| "JPEG header did not report dimensions".to_string())?;
		if Extent::rectangle(width as u32, h as u32) != expected_extent {
			return Err(format!("it's {width}×{h}"));
		}
		if dst_stride == row_bytes {
			decoder
				.decode_into(&mut dst[..height * row_bytes])
				.map_err(|error| error.to_string())?;
		} else {
			let pixels = decoder.decode().map_err(|error| error.to_string())?;
			for y in 0..height {
				dst[y * dst_stride..y * dst_stride + row_bytes]
					.copy_from_slice(&pixels[y * row_bytes..(y + 1) * row_bytes]);
			}
		}
		return Ok(FramePixels::OpaqueRgba8);
	}
	let decoded = image::load_from_memory(bytes)
		.map_err(|error| error.to_string())?
		.to_rgba8();
	if Extent::rectangle(decoded.width(), decoded.height()) != expected_extent {
		return Err(format!("it's {}×{}", decoded.width(), decoded.height()));
	}
	let raw = decoded.as_raw();
	for y in 0..height {
		dst[y * dst_stride..y * dst_stride + row_bytes].copy_from_slice(&raw[y * row_bytes..(y + 1) * row_bytes]);
	}
	Ok(FramePixels::Rgba8)
}

/// Decodes a spritesheet atlas into tightly packed RGBA8 pixels and reports whether every pixel is guaranteed opaque.
fn decode_atlas_rgba8(bytes: &[u8]) -> Result<(Vec<u8>, Extent, bool), String> {
	if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
		let (extent, is_opaque) = png_header(bytes)?;
		let row_bytes = extent.width() as usize * 4;
		let mut rgba = vec![0u8; row_bytes * extent.height() as usize];
		decode_png_rgba8_into(bytes, Some(extent), &mut rgba, row_bytes)?;
		return Ok((rgba, extent, is_opaque));
	}
	if bytes.starts_with(&[0xff, 0xd8]) {
		let mut decoder = jpeg_rgba8_decoder(bytes);
		let pixels = decoder.decode().map_err(|error| error.to_string())?;
		let (width, height) = decoder
			.dimensions()
			.ok_or_else(|| "JPEG header did not report dimensions".to_string())?;
		return Ok((pixels, Extent::rectangle(width as u32, height as u32), true));
	}
	let decoded = image::load_from_memory(bytes)
		.map_err(|error| error.to_string())?
		.to_rgba8();
	let extent = Extent::rectangle(decoded.width(), decoded.height());
	Ok((decoded.into_raw(), extent, false))
}

/// Stores a baked flipbook frame image `<id>#frames`, then the flipbook `id` that plays it.
async fn store_processed_flipbook<'a>(
	context: &BakeContext<'a>,
	id: ResourceId<'_>,
	frames_per_second: u32,
	image: ProcessedImage<&'a dyn std::alloc::Allocator>,
) -> Result<(), LoadErrors> {
	let image_id = format!("{}#frames", id.as_ref());
	let (asset, payload) = image.into_asset(ResourceId::new(&image_id));
	let image = context.store(asset, &payload).await?.into();

	let flipbook = FlipbookModel { frames_per_second, image };
	context.store(ProcessedAsset::new(id, flipbook), &[]).await.map(drop)
}

use serde::Deserialize as _;
use utils::Extent;

use super::super::{
	BEADType, ResourceId,
	handler::{AssetHandler, BakeContext, LoadErrors},
};
use crate::{
	ProcessedAsset,
	processing::processors::{
		flipbook::{fit_extent, source_frame},
		image::{FlipbookBakeError, FramePixels, ProcessedImage, SequentialFlipbookFrame},
		video::{VideoError, VideoReader, decode_png_rgba8_into},
	},
	resources::image::flipbook::FlipbookModel,
};

#[cfg(test)]
mod tests {
	use super::{
		Extent, FlipbookAssetHandler, SpritesheetSettings, VideoFlipbookAssetHandler, VideoSettings, copy_cell_into,
		spritesheet_settings, video_settings,
	};
	use crate::{
		asset::{self, handler::implementations::images::image::ImageAssetHandler, manager::AssetManager},
		r#async, resource,
		resource::resource_manager::ResourceManager,
		resources::image::flipbook::Flipbook,
		types::Formats,
	};

	/// Encodes a solid RGBA8 PNG of `width × height` to stand in for one animation frame.
	fn generated_png(width: u32, height: u32) -> Vec<u8> {
		crate::asset::handler::implementations::models::gltf::generated_rgba8_png(
			width,
			height,
			&[0x20, 0x80, 0xe0, 0xff].repeat((width * height) as usize),
		)
	}

	fn asset_manager(
		assets: asset::storage_backend::tests::TestStorageBackend,
		resources: resource::storage_backend::MemoryStorageBackend,
	) -> AssetManager {
		let mut asset_manager = AssetManager::new(assets, resources);
		asset_manager.add_asset_handler(FlipbookAssetHandler);
		asset_manager.add_asset_handler(VideoFlipbookAssetHandler);
		asset_manager.add_asset_handler(ImageAssetHandler);
		asset_manager
	}

	/// Bakes `id` and requests the flipbook it produced.
	async fn bake_flipbook(assets: asset::storage_backend::tests::TestStorageBackend, id: &str) -> Option<Flipbook> {
		let manager = asset_manager(assets, resource::storage_backend::MemoryStorageBackend::new());
		manager.bake(id).await.ok()?;
		let flipbook = ResourceManager::from_boxed(manager.into_storage().1)
			.request::<Flipbook>(id)
			.await
			.expect("baked flipbook should be requested");
		Some(flipbook.into_resource())
	}

	#[r#async::test]
	async fn an_image_list_bakes_into_one_layer_per_frame() {
		let assets = asset::storage_backend::tests::TestStorageBackend::new();
		assets.add_file("char/run0.png", &generated_png(8, 8));
		assets.add_file("char/run1.png", &generated_png(8, 8));
		assets.add_file("char/run2.png", &generated_png(8, 8));
		assets.add_file(
			"char/run.flipbook",
			br#"{frames_per_second: 12, images: ["char/run0.png", "char/run1.png", "char/run2.png"],}"#,
		);

		let flipbook = bake_flipbook(assets, "char/run.flipbook").await.expect("flipbook should bake");
		assert_eq!(flipbook.frames_per_second, 12);
		let image = flipbook.image.resource();
		assert_eq!(flipbook.image.id(), "char/run.flipbook#frames");
		assert_eq!(image.array_layers, 3);
		assert_eq!(image.extent, [8, 8, 0]);
		assert_eq!(image.format, Formats::BC7SRGB);
		assert_eq!(image.mip_count, 4);
	}

	#[r#async::test]
	async fn flipbooks_that_cannot_play_are_rejected() {
		for source in [
			&br#"{"frames_per_second": 0, "images": ["char/run0.png"]}"#[..],
			&br#"{"frames_per_second": 12, "images": []}"#[..],
			&br#"{"frames_per_second": 12, "images": ["char/run0.png", "char/big.png"]}"#[..],
		] {
			let assets = asset::storage_backend::tests::TestStorageBackend::new();
			assets.add_file("char/run0.png", &generated_png(8, 8));
			assets.add_file("char/big.png", &generated_png(16, 8));
			assets.add_file("char/run.flipbook", source);
			assert!(bake_flipbook(assets, "char/run.flipbook").await.is_none());
		}
	}

	#[r#async::test]
	async fn a_spritesheet_bakes_one_layer_per_kept_cell() {
		let assets = asset::storage_backend::tests::TestStorageBackend::new();
		// A 4 × 2 grid of 8 × 8 cells, of which the last row keeps 3.
		assets.add_file("fx/smoke.png", &generated_png(32, 16));
		assets.add_file("fx/smoke.png.bead", br#"{ spritesheet: { columns: 4, rows: 2, count: 7, frames_per_second: 24 } }"#);

		let flipbook = bake_flipbook(assets, "fx/smoke.png").await.expect("spritesheet should bake");
		assert_eq!(flipbook.frames_per_second, 24);
		assert_eq!(flipbook.image.id(), "fx/smoke.png#frames");
		let image = flipbook.image.resource();
		assert_eq!(image.array_layers, 7);
		assert_eq!(image.extent, [8, 8, 0]);
		assert_eq!(image.format, Formats::BC7SRGB);
	}

	#[r#async::test]
	async fn a_spritesheet_whose_grid_does_not_divide_the_image_is_rejected() {
		let assets = asset::storage_backend::tests::TestStorageBackend::new();
		assets.add_file("fx/smoke.png", &generated_png(30, 16));
		assets.add_file("fx/smoke.png.bead", br#"{ spritesheet: { columns: 4, rows: 2, frames_per_second: 24 } }"#);
		assert!(bake_flipbook(assets, "fx/smoke.png").await.is_none());
	}

	#[test]
	fn spritesheet_settings_default_and_reject_what_cannot_bake() {
		let parse = |source: &str| spritesheet_settings(&asset::parse_json(source).unwrap());
		let every_cell = SpritesheetSettings {
			columns: 8,
			rows: 4,
			frames_per_second: 12,
			count: None,
		};
		assert_eq!(every_cell.frames(), 32);
		assert_eq!(parse("{ columns: 8, rows: 4, frames_per_second: 12 }"), Ok(every_cell));
		assert_eq!(parse("{ columns: 8, rows: 4, frames_per_second: 12, count: 30 }").map(|settings| settings.frames()), Ok(30));
		for source in [
			"{ columns: 0, rows: 4, frames_per_second: 12 }",
			"{ columns: 8, rows: 4, frames_per_second: 0 }",
			"{ columns: 8, rows: 4, frames_per_second: 12, count: 0 }",
			"{ columns: 8, rows: 4, frames_per_second: 12, count: 33 }",
			"{ columns: 8, frames_per_second: 12 }",
			"{ columns: 8, rows: 4, frames_per_second: 12, stride: 2 }",
		] {
			assert!(parse(source).is_err(), "{source}");
		}
	}

	#[test]
	fn cells_are_copied_row_by_row_from_their_grid_position() {
		// A 4 × 2 atlas of 2 × 1 cells whose texels hold their own index in red.
		let atlas: Vec<u8> = (0..8u8).flat_map(|texel| [texel, 0, 0, 255]).collect();
		let mut cell = vec![0u8; 2 * 1 * 4];
		copy_cell_into(&atlas, 4, Extent::rectangle(2, 1), 1, 1, &mut cell, 2 * 4);
		assert_eq!(cell, [6, 0, 0, 255, 7, 0, 0, 255]);
		// A cell two rows tall takes the same columns from each row.
		let mut cell = vec![0u8; 2 * 2 * 4];
		copy_cell_into(&atlas, 4, Extent::rectangle(2, 2), 1, 0, &mut cell, 2 * 4);
		assert_eq!(cell, [2, 0, 0, 255, 3, 0, 0, 255, 6, 0, 0, 255, 7, 0, 0, 255]);
	}

	#[test]
	fn video_settings_default_and_reject_what_cannot_bake() {
		let defaults = VideoSettings {
			start: 0,
			end: None,
			frames_per_second: None,
			max_extent: 512,
		};
		assert_eq!(video_settings(None), Ok(defaults));
		let parse = |source: &str| video_settings(Some(&asset::parse_json(source).unwrap()));
		assert_eq!(
			parse("{ flipbook: { start: 2, end: 10, max_extent: 64 } }"),
			Ok(VideoSettings {
				start: 2,
				end: Some(10),
				frames_per_second: None,
				max_extent: 64,
			})
		);
		assert!(parse("{ flipbook: { frames_per_second: 0 } }").is_err());
		assert!(parse("{ flipbook: { max_extent: 8192 } }").is_err());
		assert!(parse("{ flipbook: { stride: 2 } }").is_err());
	}

	#[cfg(target_os = "macos")]
	#[r#async::test]
	async fn a_video_bakes_the_frames_its_settings_keep() {
		use crate::processing::processors::video::{TestCodec, write_test_video};

		let colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255], [0, 0, 0, 255]];
		let assets = asset::storage_backend::tests::TestStorageBackend::new();
		assets.add_file("fx/fire.mov", &write_test_video(TestCodec::ProRes4444, 64, 32, 24, &colors));
		// Frames 1 to 4 at half the rate keep source frames 1 and 3, fit to 16 pixels wide.
		assets.add_file("fx/fire.mov.bead", br#"{ flipbook: { start: 1, end: 5, frames_per_second: 12, max_extent: 16 } }"#);

		let flipbook = bake_flipbook(assets, "fx/fire.mov").await.expect("video should bake");
		assert_eq!(flipbook.frames_per_second, 12);
		assert_eq!(flipbook.image.resource().extent, [16, 8, 0]);
		assert_eq!(flipbook.image.resource().array_layers, 2);
	}

	#[cfg(target_os = "macos")]
	#[r#async::test]
	async fn a_video_range_that_keeps_no_frame_is_rejected() {
		use crate::processing::processors::video::{TestCodec, write_test_video};

		let assets = asset::storage_backend::tests::TestStorageBackend::new();
		assets.add_file("fx/fire.mov", &write_test_video(TestCodec::H264, 16, 16, 24, &[[255, 0, 0, 255]; 2]));
		assets.add_file("fx/fire.mov.bead", br#"{ flipbook: { start: 5 } }"#);
		assert!(bake_flipbook(assets, "fx/fire.mov").await.is_none());
	}
}
