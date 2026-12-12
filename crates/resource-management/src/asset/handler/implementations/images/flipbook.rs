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

		// Each image is read as a source, so editing one rebakes the flipbook.
		let mut frames = Vec::with_capacity(source.images.len());
		for image in &source.images {
			let bytes = context.resolve(ResourceId::new(image)).await?;
			let decoded = image::load_from_memory(&bytes).map_err(|error| {
				context.error(format_args!(
					"Flipbook '{}' image '{image}' could not be decoded: {error}. The most likely cause is a file that isn't a PNG or JPEG image. Re-export the frame as PNG.",
					id.as_ref()
				));
				LoadErrors::FailedToProcess
			})?;
			frames.push(decoded.to_rgba8());
		}

		let extent = Extent::rectangle(frames[0].width(), frames[0].height());
		if let Some((image, _)) = source
			.images
			.iter()
			.zip(&frames)
			.find(|(_, frame)| frame.width() != extent.width() || frame.height() != extent.height())
		{
			context.error(format_args!(
				"Flipbook '{}' image '{image}' has a different size than its first image. The most likely cause is a frame exported at another resolution. Export every frame at {}×{} pixels.",
				id.as_ref(),
				extent.width(),
				extent.height()
			));
			return Err(LoadErrors::FailedToProcess);
		}

		let allocator = context.allocator();
		let layers = frames.iter().map(|frame| Ok(prepare_frame(frame.as_raw(), extent, extent, allocator)));
		store_flipbook(&context, id, source.frames_per_second, layers).await
	}
}

impl AssetHandler for VideoFlipbookAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		matches!(r#type, "mov" | "mp4")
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

		// Frames decode in order, and each output frame shows a source frame at or after the previous one's, so the
		// reader advances to the next selected frame and the processor pulls one prepared frame at a time.
		let allocator = context.allocator();
		let mut decoded = Vec::new();
		// How many frames the reader has decoded; the last one is in `decoded`.
		let mut decoded_count = 0;
		let mut output = 0;
		let mut failure = None;
		let layers = std::iter::from_fn(|| {
			let wanted = source_frame(output, settings.start, settings.end, source_fps, frames_per_second)?;
			while decoded_count <= wanted {
				match reader.read_frame(&mut decoded) {
					Ok(true) => decoded_count += 1,
					// The range may run past the last frame; the flipbook ends with the last decoded one.
					Ok(false) => return None,
					Err(error) => {
						failure = Some(error);
						return None;
					}
				}
			}
			output += 1;
			Some(Ok(prepare_frame(&decoded, info.extent, output_extent, allocator)))
		});
		let stored = store_flipbook(&context, id, frames_per_second, layers).await;
		if let Some(error) = failure {
			return Err(report(error));
		}
		stored.inspect_err(|_| {
			context.error(format_args!(
				"Video '{}' kept no frames. The most likely cause is a `start` at or past the last frame, or an `end` at or before `start`. Set a range that includes at least one frame.",
				id.as_ref()
			));
		})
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

	let atlas = image::load_from_memory(source)
		.map_err(|error| {
			context.error(format_args!(
				"Spritesheet '{}' could not be decoded: {error}. The most likely cause is malformed data or a file extension that doesn't match its contents. Re-export the sheet as PNG.",
				id.as_ref()
			));
			LoadErrors::FailedToProcess
		})?
		.to_rgba8();

	let (width, height) = atlas.dimensions();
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

	// One cell buffer is reused for every frame; `prepare_frame` copies it into the frame's own storage.
	let allocator = context.allocator();
	let mut cell = Vec::with_capacity(cell_extent.width() as usize * cell_extent.height() as usize * 4);
	let layers = (0..settings.frames()).map(|frame| {
		copy_cell(atlas.as_raw(), width, cell_extent, frame % settings.columns, frame / settings.columns, &mut cell);
		Ok(prepare_frame(&cell, cell_extent, cell_extent, allocator))
	});
	store_flipbook(context, id, settings.frames_per_second, layers).await
}

/// Copies the RGBA8 cell at `column` and `row` of a grid of `cell_extent` cells from `atlas`, which is `atlas_width`
/// texels wide, into `cell`, replacing what it held.
fn copy_cell(atlas: &[u8], atlas_width: u32, cell_extent: Extent, column: u32, row: u32, cell: &mut Vec<u8>) {
	let (width, height) = (cell_extent.width() as usize * 4, cell_extent.height() as usize);
	cell.clear();
	for line in atlas.chunks_exact(atlas_width as usize * 4).skip(row as usize * height).take(height) {
		cell.extend_from_slice(&line[column as usize * width..][..width]);
	}
}

/// Stores the prepared `layers` as the flipbook's frame image `<id>#frames`, then the flipbook `id` that plays it.
async fn store_flipbook<'a>(
	context: &BakeContext<'a>,
	id: ResourceId<'_>,
	frames_per_second: u32,
	layers: impl Iterator<Item = Result<OwnedImageSource<&'a dyn std::alloc::Allocator>, LoadErrors>>,
) -> Result<(), LoadErrors> {
	let image = context
		.image_processor()
		// Every frame is color with alpha, stored as BC7SRGB with a full mip chain.
		.process_layers_in(
			Semantic::Albedo,
			Gamma::SRGB,
			ImageProcessorSettings {
				mips: true,
				compression: true,
				coverage: None,
				cpu_readable: false,
			},
			layers,
			context.allocator(),
		)
		.await?;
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
		OwnedImageSource,
		flipbook::{fit_extent, prepare_frame, source_frame},
		image::{ImageProcessorSettings, Semantic},
		video::{VideoError, VideoReader},
	},
	resources::image::flipbook::FlipbookModel,
	types::Gamma,
};

#[cfg(test)]
mod tests {
	use super::{
		Extent, FlipbookAssetHandler, SpritesheetSettings, VideoFlipbookAssetHandler, VideoSettings, copy_cell,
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
		let mut cell = Vec::new();
		copy_cell(&atlas, 4, Extent::rectangle(2, 1), 1, 1, &mut cell);
		assert_eq!(cell, [6, 0, 0, 255, 7, 0, 0, 255]);
		// A cell two rows tall takes the same columns from each row.
		copy_cell(&atlas, 4, Extent::rectangle(2, 2), 1, 0, &mut cell);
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
