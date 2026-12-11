//! Flipbook asset baking: `.flipbook` image lists and video files both become a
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

const FLIPBOOKS_DOCS_PATH: &str = "reference/assets#flipbooks";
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
	use super::{FlipbookAssetHandler, VideoFlipbookAssetHandler, VideoSettings, video_settings};
	use crate::{
		asset::{self, manager::AssetManager},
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
