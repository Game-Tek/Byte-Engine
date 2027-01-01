mod decode;
mod flipbook;
mod preview;
mod source;

pub(crate) use decode::{decode_rgba16f_in, png_declared_gamma};
pub(crate) use flipbook::{FlipbookBakeError, FramePixels, SequentialFlipbookFrame};
pub use preview::{Preview, preview_rgba8};
pub(crate) use source::canonicalize_rgba16f_in;
pub use source::{ImageSource, SourceChannels, SourceEncoding};
use source::{append_canonical_image_in, canonicalize_image_in, source_bytes_are};

/// Texture usage semantic driving gamma, format, and channel packing; inferred from materials or [`guess_semantic_from_name`].
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Semantic {
	Albedo,
	Normal,
	/// A map whose metallic value is read from one channel; stored with all of its channels.
	Metallic,
	/// A map whose roughness value is read from one channel; stored with all of its channels.
	Roughness,
	/// A map that holds one minus roughness. Materials that sample it invert the value to get roughness.
	Gloss,
	/// A specular reflectance color, as authored for specular-gloss workflows.
	Specular,
	/// The color of light that passes through a thin surface, such as a leaf.
	Translucency,
	/// The color of a fuzz layer on cloth and foliage.
	Sheen,
	/// glTF metallic-roughness (G/B); packed to RG via [`METALLIC_ROUGHNESS_PACKING`] and remapped by importers.
	MetallicRoughness,
	/// Ambient occlusion, roughness, and metalness in RGB order.
	Orm,
	/// Roughness, metalness, and ambient occlusion in RGB order.
	Rma,
	Emissive,
	Height,
	Opacity,
	Displacement,
	AO,
	/// Small-scale occlusion in creases, sampled like [`Semantic::AO`].
	Cavity,
	Other,
}

/// Selects two source channels to store as `RG8`/`RG16`; material generators remap reads via [`Self::stored_channel`].
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct ChannelPacking {
	/// Source channel index stored in each of the two output channels.
	pub source_channels: [usize; 2],
}

impl ChannelPacking {
	/// Returns the stored channel index that holds `source_channel`, or `None` when the packing drops it.
	pub fn stored_channel(self, source_channel: usize) -> Option<usize> {
		self.source_channels.iter().position(|&kept| kept == source_channel)
	}

	/// Moves kept channels to lanes 0..2 in place (`SAMPLE` bytes/channel); encoder drops the stale trailing lanes.
	fn pack_in_place<const SAMPLE: usize>(self, data: &mut [u8]) {
		let [first, second] = self.source_channels;
		for texel in data.as_chunks_mut::<SAMPLE>().0.as_chunks_mut::<4>().0 {
			// Both samples are read before either is written, so any channel pair moves correctly.
			[texel[0], texel[1]] = [texel[first], texel[second]];
		}
	}
}

/// glTF stores roughness in green and metallic in blue; packed maps keep them as red and green.
pub const METALLIC_ROUGHNESS_PACKING: ChannelPacking = ChannelPacking { source_channels: [1, 2] };

/// Returns the packing an image with `semantic` is stored with, or `None` when it keeps all of its channels.
pub fn channel_packing_for_semantic(semantic: Semantic) -> Option<ChannelPacking> {
	(semantic == Semantic::MetallicRoughness).then_some(METALLIC_ROUGHNESS_PACKING)
}

/// Per-image pipeline toggles so sampled textures get mips/compression while exact lookup tables skip both.
/// Start from [`Self::for_semantic`] or [`Self::LOOKUP`] and pass to [`ImageProcessor::process_in`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageProcessorSettings {
	/// Stores a full mip chain down to one texel after the base level. Without it, the image keeps only its base level.
	pub mips: bool,
	/// Block-compresses levels (BC5 normals, BC7 others); ignored for packed semantics (e.g. [`Semantic::MetallicRoughness`]) and half-float.
	pub compression: bool,
	/// Alpha cutoff (0..1) whose coverage lower mips preserve so thin cut-outs don't vanish at distance.
	/// Uses channel 0 for [`Semantic::Opacity`], alpha otherwise; compressed coverage chains filter on CPU.
	pub coverage: Option<f32>,
	/// Keeps texels CPU-readable for application reads such as UI art; see [`Image::cpu_readable`].
	pub cpu_readable: bool,
}

impl ImageProcessorSettings {
	/// Settings for tables read at exact coordinates: one uncompressed level, so every stored value is exact.
	pub const LOOKUP: Self = Self {
		mips: false,
		compression: false,
		coverage: None,
		cpu_readable: false,
	};

	/// Default settings for `semantic`: mips on, compression off for height/displacement/unknown (artifacts/exactness),
	/// and 0.5 coverage for opacity; see [`Self::compression`] and [`Self::coverage`].
	pub fn for_semantic(semantic: Semantic) -> Self {
		Self {
			mips: true,
			compression: !matches!(semantic, Semantic::Height | Semantic::Displacement | Semantic::Other),
			coverage: (semantic == Semantic::Opacity).then_some(DEFAULT_COVERAGE_CUTOFF),
			cpu_readable: false,
		}
	}
}

/// The alpha cutoff opacity maps keep their coverage at by default: the cutoff materials and glTF use by default.
const DEFAULT_COVERAGE_CUTOFF: f32 = 0.5;

/// Returns the coverage request an image with `semantic` and `settings` passes to its mip chain.
fn coverage_request(semantic: Semantic, settings: ImageProcessorSettings) -> Option<Coverage> {
	settings.coverage.map(|cutoff| Coverage {
		channel: if semantic == Semantic::Opacity { 0 } else { 3 },
		cutoff,
	})
}

/// Shared image baking pipeline (packing, mips, block compression, IBL) so all format handlers bake identically.
/// Register via [`crate::asset::manager::AssetManager::set_image_processor`]; reach via [`crate::asset::handler::BakeContext::image_processor`].
pub struct ImageProcessor {
	mips: MipGenerator,
	ibl: IBLGenerator,
}

impl ImageProcessor {
	/// Creates a processor using `mips` and `ibl`; register with [`crate::asset::manager::AssetManager::set_image_processor`].
	pub fn new(mips: MipGenerator, ibl: IBLGenerator) -> Self {
		Self { mips, ibl }
	}

	/// Eagerly initializes the GPU mip worker and its compute kernels so the first texture does not wait on setup.
	#[cfg(feature = "beld")]
	pub(crate) fn prewarm(&self) {
		self.mips.prewarm();
	}

	/// Bakes linear `RGBA16F` environment lighting and stores it at `url`; see [`IBLGenerator::generate_and_store`].
	pub async fn generate_and_store_ibl(
		&self,
		context: crate::BakeContext<'_>,
		url: ResourceId<'_>,
		extent: Extent,
		rgba16f: &[u8],
	) -> Result<(), LoadErrors> {
		self.ibl.generate_and_store(context, url, extent, rgba16f).await
	}

	/// Bakes borrowed pixels into a stored image (name with [`ProcessedImage::into_asset`]).
	/// Prefer [`Self::process_owned_in`] when owning the pixel buffer to avoid copying.
	pub async fn process_in<A: Allocator + Clone>(
		&self,
		semantic: Semantic,
		gamma: Gamma,
		settings: ImageProcessorSettings,
		source: ImageSource<'_>,
		allocator: A,
	) -> Result<ProcessedImage<A>, LoadErrors> {
		// The source exists already, but the copies the processor makes of it wait for the mip generator.
		let borrowed = || Ok((SourceLayout::of(source), SourceBytes::Borrowed(source.data)));
		self.process(semantic, gamma, settings, borrowed, allocator).await
	}

	/// Processes owned pixels, filtering mips in place (zero-copy) if already in stored format with [`Self::in_place_capacity`].
	/// Try [`Self::try_process_direct_rgba8`] first for RGBA8 so decoding waits for a free GPU upload buffer instead of holding pixels while waiting for [`MipGenerator`].
	pub async fn process_owned_in<A: Allocator + Clone>(
		&self,
		semantic: Semantic,
		gamma: Gamma,
		settings: ImageProcessorSettings,
		decode: impl FnOnce() -> Result<OwnedImageSource<A>, LoadErrors>,
		allocator: A,
	) -> Result<ProcessedImage<A>, LoadErrors> {
		let decoded = || {
			let source = decode()?;
			Ok((SourceLayout::of(source.as_source()), SourceBytes::Owned(source.data)))
		};
		self.process(semantic, gamma, settings, decoded, allocator).await
	}

	/// Processes same-sized layers sequentially (one decoded frame live at a time) and interleaves levels as [`layered_streams`].
	/// Fails if `layers` is empty or extents mismatch; finish with [`ProcessedImage::into_asset`].
	pub async fn process_layers_in<A: Allocator + Clone>(
		&self,
		semantic: Semantic,
		gamma: Gamma,
		settings: ImageProcessorSettings,
		layers: impl Iterator<Item = Result<OwnedImageSource<A>, LoadErrors>>,
		allocator: A,
	) -> Result<ProcessedImage<A>, LoadErrors> {
		let mut first: Option<(Image, Vec<StreamDescription>)> = None;
		// Keep encoded chains until layer count is known; each layer's mip-generator claim drops immediately so it never stalls.
		let mut chains: Vec<Vec<u8, A>> = Vec::new();
		for layer in layers {
			let layer = layer?;
			let processed = self
				.process_owned_in(semantic, gamma, settings, || Ok(layer), allocator.clone())
				.await?;
			match &first {
				Some((image, _)) if image.extent != processed.image.extent => return Err(LoadErrors::FailedToProcess),
				Some(_) => {}
				None => first = Some((processed.image.clone(), processed.streams.clone())),
			}
			chains.push(processed.data);
		}
		let (mut image, layer_streams) = first.ok_or(LoadErrors::FailedToProcess)?;
		let layer_count = chains.len();
		image.array_layers = u32::try_from(layer_count).map_err(|_| LoadErrors::FailedToProcess)?;

		let streams = layered_streams(&layer_streams, layer_count);
		let size = streams.last().map_or(0, |stream| stream.offset() + stream.size());
		let mut data = Vec::with_capacity_in(size, allocator);
		for level in &layer_streams {
			for chain in &chains {
				data.extend_from_slice(&chain[level.offset()..level.offset() + level.size()]);
			}
		}

		Ok(ProcessedImage { image, streams, data })
	}

	/// Decodes, prepares (premultiply + triangle resize), mip-filters, and BC7-compresses `unique_count` independent
	/// flipbook frames in parallel across CPU cores and the async GPU ring, then interleaves mip levels in `frame_order`.
	pub(crate) async fn process_flipbook_parallel_in<A, E>(
		&self,
		src_extent: Extent,
		output_extent: Extent,
		unique_count: usize,
		frame_order: &[usize],
		allocator: A,
		decode_into: impl Fn(usize, &mut [u8], usize) -> Result<FramePixels, E> + Sync,
	) -> Result<ProcessedImage<A>, FlipbookBakeError<E>>
	where
		A: Allocator + Clone,
		E: Send,
	{
		flipbook::process_parallel(
			&self.mips,
			src_extent,
			output_extent,
			unique_count,
			frame_order,
			allocator,
			decode_into,
		)
		.await
	}

	/// Pulls flipbook frames sequentially from `next_frame` (such as platform video decoders) while overlapping decode
	/// with the async GPU ring, deduplicating repeated output frames via [`SequentialFlipbookFrame::RepeatLast`].
	pub(crate) async fn process_flipbook_sequential_in<A, E>(
		&self,
		src_extent: Extent,
		output_extent: Extent,
		allocator: A,
		next_frame: impl FnMut(&mut [u8], usize) -> Result<SequentialFlipbookFrame, E>,
	) -> Result<ProcessedImage<A>, FlipbookBakeError<E>>
	where
		A: Allocator + Clone,
	{
		flipbook::process_sequential(&self.mips, src_extent, output_extent, allocator, next_frame).await
	}

	/// Total chain capacity to reserve so [`Self::process_owned_in`] filters in place without reallocating, or `None` if encoded/packed.
	pub fn in_place_capacity(
		semantic: Semantic,
		gamma: Gamma,
		settings: ImageProcessorSettings,
		extent: Extent,
		channels: SourceChannels,
		encoding: SourceEncoding,
	) -> Option<usize> {
		let layout = SourceLayout {
			extent,
			channels,
			encoding,
		};
		let output_format = layout.output_format(semantic, gamma, settings.compression)?;
		layout
			.stores_in_place(semantic, output_format)
			.then(|| stored_levels(output_format, extent, settings.mips).map(|(_, size)| size))
			.flatten()
	}

	/// Fast path: decodes RGBA8 directly into a GPU staging buffer for zero-copy mip generation, coverage, and BC5/BC7 encode.
	/// Returns `Ok(None)` if CPU mips are active, format is uncompressed/packed, or upload row pitch is padded.
	pub async fn try_process_direct_rgba8(
		&self,
		semantic: Semantic,
		gamma: Gamma,
		settings: ImageProcessorSettings,
		extent: Extent,
		decode_rgba8: impl FnOnce(&mut [u8]) -> Result<(), LoadErrors>,
	) -> Result<Option<ProcessedImage<std::alloc::Global>>, LoadErrors> {
		#[cfg(not(feature = "gpu-mips"))]
		{
			let _ = (semantic, gamma, settings, extent, decode_rgba8);
			Ok(None)
		}
		#[cfg(feature = "gpu-mips")]
		{
			let MipGenerator::Gpu(generator) = &self.mips else {
				return Ok(None);
			};
			if !settings.mips || channel_packing_for_semantic(semantic).is_some() {
				return Ok(None);
			}
			let layout = SourceLayout {
				extent,
				channels: SourceChannels::RGBA,
				encoding: SourceEncoding::U8,
			};
			let Some(output_format) = layout.output_format(semantic, gamma, settings.compression) else {
				return Ok(None);
			};
			if !crate::resources::image::mips::gpu::MaterialMipGenerator::supports_direct_block_encode(output_format) {
				return Ok(None);
			}
			let Some((streams, expected_size)) = stored_levels(output_format, extent, true) else {
				return Ok(None);
			};
			let Ok(mut lease) = generator.acquire_upload(extent.width(), extent.height()).await else {
				return Ok(None);
			};
			if !lease.is_compact() {
				return Ok(None);
			}
			decode_rgba8(lease.bytes_mut())?;
			let coverage = coverage_request(semantic, settings);
			let data = match generator.submit_upload(lease, output_format, gamma, coverage).await {
				Ok(bytes) if bytes.len() == expected_size => bytes,
				Ok(_) => return Ok(None),
				Err(_) => return Ok(None),
			};
			let image = Image {
				format: output_format,
				extent: extent.as_array(),
				array_layers: 1,
				gamma,
				mip_count: streams.len() as u32,
				cpu_readable: settings.cpu_readable,
				ibl: None,
				photometry: None,
			};
			Ok(Some(ProcessedImage { image, streams, data }))
		}
	}

	/// Filters uncompressed/unpacked images in place inside the stored buffer; encodes packed/BC images from a canonical copy.
	async fn process<'a, A: Allocator + Clone>(
		&self,
		semantic: Semantic,
		gamma: Gamma,
		settings: ImageProcessorSettings,
		source: impl FnOnce() -> Result<(SourceLayout, SourceBytes<'a, A>), LoadErrors>,
		allocator: A,
	) -> Result<ProcessedImage<A>, LoadErrors> {
		let (layout, bytes) = source()?;
		let extent = layout.extent;
		let output_format = layout
			.output_format(semantic, gamma, settings.compression)
			.ok_or(LoadErrors::FailedToProcess)?;
		let (streams, size) = stored_levels(output_format, extent, settings.mips).ok_or(LoadErrors::FailedToProcess)?;
		let mips = settings.mips.then_some(&self.mips);
		let coverage = coverage_request(semantic, settings);

		let data = if layout.stores_in_place(semantic, output_format) {
			let mut data = match bytes {
				// The owned source already is the stored base level, so it becomes the stored image.
				SourceBytes::Owned(data) if data.len() == layout.base_size().ok_or(LoadErrors::FailedToProcess)? => data,
				bytes => {
					let mut data = Vec::with_capacity_in(size, allocator.clone());
					append_canonical_image_in(layout.view(bytes.as_slice()), output_format, &mut data)
						.ok_or(LoadErrors::FailedToProcess)?;
					data
				}
			};
			// Only the lower levels are new bytes; they reuse the reserved capacity after the base level.
			data.resize(size, 0);
			if let Some(mips) = mips {
				mips.filter_mip_chain_in_place(output_format, gamma, extent.width(), extent.height(), &mut data, coverage)
					.await
					.map_err(|_| LoadErrors::FailedToProcess)?;
			}
			data
		} else {
			encode_levels_in(
				semantic,
				gamma,
				layout.view(bytes.as_slice()),
				output_format,
				size,
				allocator,
				mips,
				coverage,
			)
			.await?
		};

		let image = Image {
			format: output_format,
			extent: extent.as_array(),
			array_layers: 1,
			gamma,
			mip_count: streams.len() as u32,
			cpu_readable: settings.cpu_readable,
			ibl: None,
			photometry: None,
		};
		Ok(ProcessedImage { image, streams, data })
	}
}

impl Default for ImageProcessor {
	/// Creates an image processor that runs every step on the CPU, so bakes do not depend on a GPU.
	fn default() -> Self {
		Self::new(MipGenerator::Cpu, IBLGenerator::new())
	}
}

/// Processed image ready to store via [`Self::into_asset`] (after setting any extra [`Image`] metadata).
/// Store and drop before waiting on another image so held [`MipGenerator`] claims don't stall other bakes.
pub struct ProcessedImage<A: Allocator> {
	pub image: Image,
	/// One stream per stored level, base level first.
	pub streams: Vec<StreamDescription>,
	/// Contiguous stored levels; kept as `Vec` (not boxed slice) to avoid shrinking/copying in the bake arena.
	pub data: Vec<u8, A>,
}

impl<A: Allocator> ProcessedImage<A> {
	/// Wraps the processed image and payload for a [`crate::asset::handler::BakeContext`] store call.
	pub fn into_asset(self, id: ResourceId<'_>) -> (ProcessedAsset, ImagePayload<A>) {
		let payload = ImagePayload { data: self.data };
		(ProcessedAsset::new(id, self.image).with_streams(self.streams), payload)
	}
}

impl ProcessedImage<std::alloc::Global> {
	/// Wraps the processed image and its owned `Vec<u8>` payload for [`crate::asset::handler::BakeContext::store_owned_vec`].
	pub fn into_asset_vec(self, id: ResourceId<'_>) -> (ProcessedAsset, Vec<u8>) {
		(ProcessedAsset::new(id, self.image).with_streams(self.streams), self.data)
	}
}

/// Stored mip bytes to pass to [`crate::asset::handler::BakeContext`] store as `&payload`, then drop immediately.
pub struct ImagePayload<A: Allocator> {
	data: Vec<u8, A>,
}

impl<A: Allocator> std::ops::Deref for ImagePayload<A> {
	type Target = [u8];

	fn deref(&self) -> &[u8] {
		&self.data
	}
}

/// Owned decoded pixels handed to [`ImageProcessor::process_owned_in`] so the buffer can be reused in place.
pub struct OwnedImageSource<A: Allocator> {
	pub extent: Extent,
	pub channels: SourceChannels,
	pub encoding: SourceEncoding,
	pub data: Vec<u8, A>,
}

impl<A: Allocator> OwnedImageSource<A> {
	/// Lends the pixels as a borrowed source view.
	pub fn as_source(&self) -> ImageSource<'_> {
		ImageSource::new(self.extent, self.channels, self.encoding, &self.data)
	}
}

/// Pixel layout metadata separated from bytes so output planning runs before borrowing or taking ownership.
#[derive(Clone, Copy)]
struct SourceLayout {
	extent: Extent,
	channels: SourceChannels,
	encoding: SourceEncoding,
}

impl SourceLayout {
	fn of(source: ImageSource<'_>) -> Self {
		Self {
			extent: source.extent,
			channels: source.channels,
			encoding: source.encoding,
		}
	}

	fn view(self, data: &[u8]) -> ImageSource<'_> {
		ImageSource::new(self.extent, self.channels, self.encoding, data)
	}

	/// Returns the format an image with this layout is stored in, or `None` for layouts the processor can't store.
	fn output_format(self, semantic: Semantic, gamma: Gamma, compress: bool) -> Option<Formats> {
		let source_format = self.view(&[]).natural_format()?;
		Some(determine_image_format(source_format, semantic, gamma, compress))
	}

	/// Returns whether the stored base level holds exactly the source's bytes and is its own filtering surface.
	fn stores_in_place(self, semantic: Semantic, output_format: Formats) -> bool {
		channel_packing_for_semantic(semantic).is_none()
			&& stores_filtering_texels(output_format)
			&& source_bytes_are(self.view(&[]), output_format)
	}

	/// Returns the byte size of the source's pixels.
	fn base_size(self) -> Option<usize> {
		let pixels = (self.extent.width() as usize).checked_mul(self.extent.height() as usize)?;
		pixels
			.checked_mul(self.channels.count())?
			.checked_mul(self.encoding.bytes_per_sample())
	}
}

/// The `SourceBytes` enum holds source pixels either lent by the caller or handed over to become the stored image.
enum SourceBytes<'a, A: Allocator> {
	Borrowed(&'a [u8]),
	Owned(Vec<u8, A>),
}

impl<A: Allocator> SourceBytes<'_, A> {
	fn as_slice(&self) -> &[u8] {
		match self {
			Self::Borrowed(data) => data,
			Self::Owned(data) => data,
		}
	}
}

/// Interleaves per-layer streams so `mip[N]` holds level `N` of all `layer_count` layers contiguously for single-read upload.
pub fn layered_streams(layer_streams: &[StreamDescription], layer_count: usize) -> Vec<StreamDescription> {
	layer_streams
		.iter()
		.map(|level| StreamDescription::new(level.name(), level.size() * layer_count, level.offset() * layer_count))
		.collect()
}

/// Computes unpadded stream descriptions and total byte size for all stored mip levels (base only if `!mips`).
fn stored_levels(format: Formats, extent: Extent, mips: bool) -> Option<(Vec<StreamDescription>, usize)> {
	let levels = mip_extents(extent.width(), extent.height()).take(if mips { usize::MAX } else { 1 });
	let mut streams = Vec::new();
	let mut size = 0usize;
	for (index, (width, height)) in levels.enumerate() {
		let level_size = encoded_mip_level_size(format, Extent::rectangle(width, height))?;
		streams.push(StreamDescription::new(format!("mip[{index}]"), level_size, size));
		size = size.checked_add(level_size)?;
	}
	Some((streams, size))
}

/// Encodes a packed or BC image from a canonical copy (packing kept channels first so filtering matches unpacked texels).
async fn encode_levels_in<A: Allocator + Clone>(
	semantic: Semantic,
	gamma: Gamma,
	source: ImageSource<'_>,
	output_format: Formats,
	size: usize,
	allocator: A,
	mips: Option<&MipGenerator>,
	coverage: Option<Coverage>,
) -> Result<Vec<u8, A>, LoadErrors> {
	let extent = source.extent;
	// Filtering, block compression, and packing all read a canonical copy of the source.
	let filtering_format = filtering_format(output_format);
	let mut intermediate =
		canonicalize_image_in(source, filtering_format, allocator.clone()).ok_or(LoadErrors::FailedToProcess)?;
	if let Some(packing) = channel_packing_for_semantic(semantic) {
		let intermediate = intermediate.to_mut(allocator.clone());
		match filtering_format {
			Formats::RGBA8 => packing.pack_in_place::<1>(intermediate),
			Formats::RGBA16 => packing.pack_in_place::<2>(intermediate),
			_ => return Err(LoadErrors::FailedToProcess),
		}
	}
	let intermediate = intermediate.as_slice();

	let mut data = Vec::with_capacity_in(size, allocator.clone());
	data.resize(size, 0);
	if let Some(mips) = mips {
		mips.encode_mip_chain(
			output_format,
			gamma,
			extent.width(),
			extent.height(),
			intermediate,
			&mut data,
			coverage,
		)
		.await
		.map_err(|_| LoadErrors::FailedToProcess)?;
	} else {
		encode_level_in(output_format, extent, intermediate, &mut data, allocator);
	}
	Ok(data)
}

/// Infers [`Semantic`] from case-insensitive trailing alphanumeric tokens in the file stem (fallback [`Semantic::Other`]).
/// Pair with [`gamma_from_semantic`] and [`ImageProcessorSettings::for_semantic`].
pub fn guess_semantic_from_name(name: ResourceIdBase) -> Semantic {
	// The first suffix that matches wins.
	const SUFFIXES: &[(&[&str], Semantic)] = &[
		(&["base", "color"], Semantic::Albedo),
		(&["basecolor"], Semantic::Albedo),
		(&["albedo"], Semantic::Albedo),
		(&["diffuse"], Semantic::Albedo),
		(&["normal"], Semantic::Normal),
		(&["metallic"], Semantic::Metallic),
		(&["metalness"], Semantic::Metallic),
		(&["roughness"], Semantic::Roughness),
		(&["orm"], Semantic::Orm),
		(&["arm"], Semantic::Orm),
		(&["rma"], Semantic::Rma),
		(&["gloss"], Semantic::Gloss),
		(&["specular"], Semantic::Specular),
		(&["emissive"], Semantic::Emissive),
		(&["emission"], Semantic::Emissive),
		(&["height"], Semantic::Height),
		// A bump map is a height map authored for shading detail.
		(&["bump"], Semantic::Height),
		(&["displacement"], Semantic::Displacement),
		(&["opacity"], Semantic::Opacity),
		(&["ao"], Semantic::AO),
		(&["occlusion"], Semantic::AO),
		(&["ambientocclusion"], Semantic::AO),
		(&["cavity"], Semantic::Cavity),
		(&["translucency"], Semantic::Translucency),
		(&["fuzz"], Semantic::Sheen),
		(&["sheen"], Semantic::Sheen),
	];
	let name = name.as_ref();
	let stem = std::path::Path::new(name)
		.file_stem()
		.and_then(|stem| stem.to_str())
		.unwrap_or(name);
	let mut tokens = stem
		.split(|c: char| !c.is_alphanumeric())
		.filter(|token| !token.is_empty())
		.rev()
		.peekable();
	// A trailing size identifies a resolution of the same map, with the same color space and channel format.
	if tokens.peek().is_some_and(|token| resolution(token)) {
		tokens.next();
	}
	SUFFIXES
		.iter()
		.find(|(sequence, _)| {
			let mut suffix = tokens.clone();
			sequence
				.iter()
				.rev()
				.all(|expected| suffix.next().is_some_and(|token| token.eq_ignore_ascii_case(expected)))
		})
		.map_or(Semantic::Other, |&(_, semantic)| semantic)
}

/// A texture size token such as `4K` or `16k`.
pub(crate) fn resolution(token: &str) -> bool {
	token
		.strip_suffix(['K', 'k'])
		.is_some_and(|n| n.parse::<u32>().is_ok_and(|size| size > 0))
}

/// Returns the transfer function a texture with `semantic` is authored in: sRGB for colors, linear for data.
pub fn gamma_from_semantic(semantic: Semantic) -> Gamma {
	match semantic {
		Semantic::Albedo
		| Semantic::Emissive
		| Semantic::Specular
		| Semantic::Translucency
		| Semantic::Sheen
		| Semantic::Other => Gamma::SRGB,
		Semantic::Normal
		| Semantic::Metallic
		| Semantic::Roughness
		| Semantic::Gloss
		| Semantic::Orm
		| Semantic::Rma
		| Semantic::MetallicRoughness
		| Semantic::Height
		| Semantic::Opacity
		| Semantic::Displacement
		| Semantic::AO
		| Semantic::Cavity => Gamma::Linear,
	}
}

/// Picks stored format: preserves float/bit-depth, packs to RG, compresses normals to BC5 and others to BC7, else RGBA.
pub fn determine_image_format(source_format: Formats, semantic: Semantic, gamma: Gamma, compress: bool) -> Formats {
	let sixteen_bit = match source_format {
		Formats::RGB8 | Formats::RGBA8 => false,
		Formats::RGB16 | Formats::RGBA16 => true,
		Formats::R16F => return Formats::R16F,
		Formats::RGBA16F => return Formats::RGBA16F,
		_ => panic!("Unsupported format: {:#?}", source_format),
	};
	let packed = channel_packing_for_semantic(semantic).is_some();
	match semantic {
		_ if packed && sixteen_bit => Formats::RG16,
		_ if packed => Formats::RG8,
		Semantic::Normal if compress => Formats::BC5,
		_ if compress && gamma == Gamma::SRGB => Formats::BC7SRGB,
		_ if compress => Formats::BC7,
		_ if sixteen_bit => Formats::RGBA16,
		_ if gamma == Gamma::SRGB => Formats::RGBA8SRGB,
		_ => Formats::RGBA8,
	}
}

#[cfg(test)]
mod tests {
	use std::alloc::Global;

	use utils::Extent;

	use super::{
		ImageProcessor, ImageProcessorSettings, ImageSource, OwnedImageSource, Semantic, SourceChannels, SourceEncoding,
		determine_image_format, gamma_from_semantic, guess_semantic_from_name,
	};
	use crate::resources::image::mips::{bc7::tests::decode_image, mip_extents};
	use crate::{
		ResourceId,
		resources::image::Image,
		types::{Formats, Gamma},
	};

	fn image_source(extent: Extent, format: Formats, data: &[u8]) -> ImageSource<'_> {
		ImageSource::from_format(extent, format, data).expect("test format should be a supported image source")
	}

	/// Asserts inferred semantic and default 8-bit RGBA stored format for each file name.
	fn assert_names(cases: &[(&str, Semantic, Formats)]) {
		for &(id, expected_semantic, expected_format) in cases {
			let semantic = guess_semantic_from_name(ResourceId::new(id).get_base());
			let settings = ImageProcessorSettings::for_semantic(semantic);
			let format = determine_image_format(Formats::RGBA8, semantic, gamma_from_semantic(semantic), settings.compression);

			assert_eq!((semantic, format), (expected_semantic, expected_format), "asset: {id}");
		}
	}

	#[test]
	fn infers_texture_semantic_and_default_format_from_asset_name() {
		assert_names(&[
			("textures/brick_wall_Base_color.png", Semantic::Albedo, Formats::BC7SRGB),
			("textures/brick_wall_Diffuse.png", Semantic::Albedo, Formats::BC7SRGB),
			("textures/brick_wall_Albedo.png", Semantic::Albedo, Formats::BC7SRGB),
			("textures/brick_wall_Normal.png", Semantic::Normal, Formats::BC5),
			("textures/brick_wall_Normal_4K.png", Semantic::Normal, Formats::BC5),
			("textures/brick_wall_Metallic.png", Semantic::Metallic, Formats::BC7),
			("textures/brick_4K_Metalness.png", Semantic::Metallic, Formats::BC7),
			("textures/brick_1K_AmbientOcclusion.png", Semantic::AO, Formats::BC7),
			("textures/brick_ambient_occlusion.png", Semantic::AO, Formats::BC7),
			("textures/brick_Emission.png", Semantic::Emissive, Formats::BC7SRGB),
			("textures/brick_wall_Roughness.png", Semantic::Roughness, Formats::BC7),
			("textures/brick_ORM.png", Semantic::Orm, Formats::BC7),
			("textures/brick_ARM_4K.png", Semantic::Orm, Formats::BC7),
			("textures/brick_4K_RMA.png", Semantic::Rma, Formats::BC7),
			("textures/brick_wall_Emissive.png", Semantic::Emissive, Formats::BC7SRGB),
			("textures/brick_wall_Height.png", Semantic::Height, Formats::RGBA8),
			("textures/brick_wall_Sheen.png", Semantic::Sheen, Formats::BC7SRGB),
			("textures/brick_wall_Opacity.png", Semantic::Opacity, Formats::BC7),
			("textures/brick_wall_Displacement.png", Semantic::Displacement, Formats::RGBA8),
			("textures/brick_wall_AO.png", Semantic::AO, Formats::BC7),
			("textures/brick_wall_Color.png", Semantic::Other, Formats::RGBA8SRGB),
			("textures/diffuse_bomb_icon.png", Semantic::Other, Formats::RGBA8SRGB),
			("textures/icon_diffuse.png", Semantic::Albedo, Formats::BC7SRGB),
			("textures/DiffuseBombIcon.png", Semantic::Other, Formats::RGBA8SRGB),
			("textures/NormalityChecker.png", Semantic::Other, Formats::RGBA8SRGB),
			("textures/AOGenerator.png", Semantic::Other, Formats::RGBA8SRGB),
			// Megascans naming (`<id>_<res>_<Map>` and `<id>_<res>_Billboard_<Map>`).
			("quarry/xb5ebhf_4K_BaseColor.jpg", Semantic::Albedo, Formats::BC7SRGB),
			("quarry/uddmcgbia_4K_Basecolor.jpg", Semantic::Albedo, Formats::BC7SRGB),
			("quarry/vbuqbg3ew_4K_Albedo.jpg", Semantic::Albedo, Formats::BC7SRGB),
			("quarry/xb5ebhf_4K_Normal.jpg", Semantic::Normal, Formats::BC5),
			("quarry/xb5ebhf_4K_Roughness.jpg", Semantic::Roughness, Formats::BC7),
			("quarry/xb5ebhf_4K_Gloss.jpg", Semantic::Gloss, Formats::BC7),
			("quarry/xb5ebhf_4K_Specular.jpg", Semantic::Specular, Formats::BC7SRGB),
			("quarry/xb5ebhf_4K_AO.jpg", Semantic::AO, Formats::BC7),
			("quarry/xb5ebhf_4K_Cavity.jpg", Semantic::Cavity, Formats::BC7),
			("quarry/xb5ebhf_4K_Bump.jpg", Semantic::Height, Formats::RGBA8),
			("quarry/xb5ebhf_4K_Displacement.jpg", Semantic::Displacement, Formats::RGBA8),
			("quarry/udlladln_4K_Opacity.jpg", Semantic::Opacity, Formats::BC7),
			(
				"quarry/udlladln_4K_Translucency.jpg",
				Semantic::Translucency,
				Formats::BC7SRGB,
			),
			("quarry/udlladln_4K_Fuzz.jpg", Semantic::Sheen, Formats::BC7SRGB),
			(
				"quarry/udlladln_4K_Billboard_Basecolor.jpg",
				Semantic::Albedo,
				Formats::BC7SRGB,
			),
			("quarry/udlladln_4K_Billboard_Normal.jpg", Semantic::Normal, Formats::BC5),
			("quarry/udlladln_4K_Billboard_Opacity.jpg", Semantic::Opacity, Formats::BC7),
			(
				"quarry/udlladln_4K_Billboard_Translucency.jpg",
				Semantic::Translucency,
				Formats::BC7SRGB,
			),
		]);
	}

	/// Processes `source` with the usual settings for `semantic`. See [`process_with`].
	async fn process(semantic: Semantic, gamma: Gamma, source: ImageSource<'_>) -> (Image, Vec<usize>, Vec<u8>) {
		process_with(semantic, gamma, ImageProcessorSettings::for_semantic(semantic), source).await
	}

	/// Processes `source` on CPU and returns stored image, stream offsets, and payload.
	async fn process_with(
		semantic: Semantic,
		gamma: Gamma,
		settings: ImageProcessorSettings,
		source: ImageSource<'_>,
	) -> (Image, Vec<usize>, Vec<u8>) {
		let (asset, data) = ImageProcessor::default()
			.process_in(semantic, gamma, settings, source, Global)
			.await
			.expect("Image processing should succeed")
			.into_asset(ResourceId::new("textures/test.png"));
		assert_eq!(asset.id, "textures/test.png");
		assert_eq!(asset.class, "Image");
		let image: Image = crate::from_slice(&asset.resource).expect("Processed asset should deserialize as an image");
		let offsets = asset.streams.iter().flatten().map(|stream| stream.offset()).collect();
		(image, offsets, data.to_vec())
	}

	#[crate::r#async::test]
	async fn process_image_expands_rgb8_into_an_rgba8_mip_chain() {
		let source = image_source(Extent::rectangle(2, 1), Formats::RGB8, &[1, 2, 3, 4, 5, 6]);

		let (image, offsets, data) = process(Semantic::Other, Gamma::Linear, source).await;

		assert_eq!(image.format, Formats::RGBA8);
		assert_eq!(image.gamma, Gamma::Linear);
		assert_eq!(image.extent, [2, 1, 0]);
		assert_eq!(image.mip_count, 2);
		assert_eq!(offsets, [0, 8]);
		// The 1x1 level averages both texels, rounding to nearest.
		assert_eq!(&*data, &[1, 2, 3, 0xFF, 4, 5, 6, 0xFF, 3, 4, 5, 0xFF]);
	}

	/// Processes an owned RGBA8 source with [`ImageProcessor::in_place_capacity`] and reports whether the buffer was reused.
	async fn process_owned(
		semantic: Semantic,
		gamma: Gamma,
		settings: ImageProcessorSettings,
		extent: Extent,
		pixels: &[u8],
	) -> (Image, bool, Vec<u8>) {
		let (channels, encoding) = (SourceChannels::RGBA, SourceEncoding::U8);
		let capacity = ImageProcessor::in_place_capacity(semantic, gamma, settings, extent, channels, encoding).unwrap_or(0);
		let mut data = Vec::with_capacity(capacity.max(pixels.len()));
		data.extend_from_slice(pixels);
		let source_buffer = data.as_ptr();
		let source = OwnedImageSource {
			extent,
			channels,
			encoding,
			data,
		};
		let image = ImageProcessor::default()
			.process_owned_in(semantic, gamma, settings, || Ok(source), Global)
			.await
			.expect("Image processing should succeed");
		(image.image, image.data.as_ptr() == source_buffer, image.data)
	}

	#[crate::r#async::test]
	async fn owned_sources_in_the_stored_format_become_the_stored_chain() {
		let pixels = (0..4 * 4 * 4).map(|index| index as u8 * 3).collect::<Vec<_>>();
		let extent = Extent::rectangle(4, 4);
		let (borrowed, _, expected) =
			process(Semantic::Other, Gamma::SRGB, image_source(extent, Formats::RGBA8, &pixels)).await;

		let (image, kept_buffer, data) = process_owned(
			Semantic::Other,
			Gamma::SRGB,
			ImageProcessorSettings::for_semantic(Semantic::Other),
			extent,
			&pixels,
		)
		.await;

		assert!(kept_buffer, "the stored chain should be the source buffer");
		assert_eq!((image.format, image.mip_count), (borrowed.format, borrowed.mip_count));
		assert_eq!(data, expected, "storing in place must store what a borrowed source stores");
	}

	#[crate::r#async::test]
	async fn owned_sources_that_need_encoding_are_processed_like_borrowed_ones() {
		let pixels = [128_u8; 4 * 4 * 4];
		let extent = Extent::rectangle(4, 4);
		let settings = ImageProcessorSettings::for_semantic(Semantic::Albedo);
		let (_, _, expected) = process(Semantic::Albedo, Gamma::SRGB, image_source(extent, Formats::RGBA8, &pixels)).await;

		assert_eq!(
			ImageProcessor::in_place_capacity(
				Semantic::Albedo,
				Gamma::SRGB,
				settings,
				extent,
				SourceChannels::RGBA,
				SourceEncoding::U8
			),
			None,
			"a BC7 image can't be stored in its source buffer"
		);
		let (image, _, data) = process_owned(Semantic::Albedo, Gamma::SRGB, settings, extent, &pixels).await;

		assert_eq!((image.format, image.mip_count), (Formats::BC7SRGB, 3));
		assert_eq!(data, expected);
	}

	/// Generates a `size`x`size` opacity map of thinning 1-texel lines whose averaged mips drop below 0.5 at varying rates.
	fn thin_lines(size: u32) -> Vec<u8> {
		(0..size)
			.flat_map(|y| {
				(0..size).flat_map(move |x| {
					let period = 3 + y * 4 / size;
					let opacity = if (x + y) % period == 0 {
						128 + (x * 7 + y * 13) % 128
					} else {
						(x * 5 + y * 3) % 100
					} as u8;
					[opacity, opacity, opacity, 255]
				})
			})
			.collect()
	}

	/// Returns the share of an RGBA8 level's texels whose first channel reaches a cutoff of 0.5.
	fn coverage(level: &[u8]) -> f64 {
		let passing = level.as_chunks::<4>().0.iter().filter(|texel| texel[0] >= 128).count();
		passing as f64 / (level.len() / 4) as f64
	}

	/// Returns the coverage of each level of an RGBA8 chain of a `size` by `size` image, base level first.
	fn chain_coverage(size: u32, chain: &[u8]) -> Vec<f64> {
		let mut offset = 0;
		mip_extents(size, size)
			.map(|(width, height)| {
				let level = &chain[offset..offset + width as usize * height as usize * 4];
				offset += level.len();
				coverage(level)
			})
			.collect()
	}

	/// Asserts that every level of at least 64 texels has the base level's coverage, within `tolerance`.
	fn assert_keeps_coverage(size: u32, coverages: &[f64], tolerance: f64) {
		let levels = mip_extents(size, size).map(|(width, height)| width * height);
		for (level, (coverage, texels)) in coverages.iter().zip(levels).enumerate().skip(1) {
			if texels >= 64 {
				assert!(
					(coverage - coverages[0]).abs() <= tolerance,
					"level {level} covers {coverage:.3}, the base level {:.3}; all levels: {coverages:.3?}",
					coverages[0]
				);
			}
		}
	}

	#[crate::r#async::test]
	async fn opacity_maps_keep_their_coverage_in_every_level() {
		let size = 64;
		let pixels = thin_lines(size);
		let source = image_source(Extent::square(size), Formats::RGBA8, &pixels);
		let uncompressed = ImageProcessorSettings {
			compression: false,
			..ImageProcessorSettings::for_semantic(Semantic::Opacity)
		};
		let averaged = ImageProcessorSettings {
			coverage: None,
			..uncompressed
		};

		let (_, _, kept) = process_with(Semantic::Opacity, Gamma::Linear, uncompressed, source).await;
		let (_, _, plain) = process_with(Semantic::Opacity, Gamma::Linear, averaged, source).await;

		assert_keeps_coverage(size, &chain_coverage(size, &kept), 0.02);
		let plain_coverage = chain_coverage(size, &plain);
		assert!(
			plain_coverage[3] < plain_coverage[0] / 2.0,
			"plain averaging should lose the lines: {plain_coverage:.3?}"
		);
		// Only the opacity channel of the smaller levels changes.
		assert_eq!(kept[..pixels.len()], pixels[..]);
		let other_channels = |chain: &[u8]| {
			chain
				.as_chunks::<4>()
				.0
				.iter()
				.map(|texel| [texel[1], texel[2], texel[3]])
				.collect::<Vec<_>>()
		};
		assert_eq!(other_channels(&kept), other_channels(&plain));
	}

	#[crate::r#async::test]
	async fn compressed_opacity_maps_keep_their_coverage_in_every_level() {
		let size = 64;
		let pixels = thin_lines(size);
		let source = image_source(Extent::square(size), Formats::RGBA8, &pixels);

		let (image, offsets, data) = process(Semantic::Opacity, Gamma::Linear, source).await;

		assert_eq!(image.format, Formats::BC7);
		let decoded = mip_extents(size, size)
			.zip(&offsets)
			.flat_map(|((width, height), &offset)| {
				let blocks = (width.div_ceil(4) * height.div_ceil(4)) as usize;
				let level = data[offset..offset + blocks * 16].as_chunks::<16>().0;
				decode_image(width, height, level)
			})
			.collect::<Vec<_>>();
		assert_keeps_coverage(size, &chain_coverage(size, &decoded), 0.05);
	}

	#[crate::r#async::test]
	async fn lookup_settings_keep_one_uncompressed_level() {
		let source = image_source(Extent::rectangle(2, 1), Formats::RGB8, &[1, 2, 3, 4, 5, 6]);

		// An albedo would normally get a BC7 mip chain.
		let (image, offsets, data) =
			process_with(Semantic::Albedo, Gamma::Linear, ImageProcessorSettings::LOOKUP, source).await;

		assert_eq!((image.format, image.mip_count), (Formats::RGBA8, 1));
		assert_eq!(offsets, [0]);
		assert_eq!(&*data, &[1, 2, 3, 0xFF, 4, 5, 6, 0xFF]);
	}

	#[crate::r#async::test]
	async fn uncompressed_settings_keep_the_mip_chain_in_rgba() {
		let source = image_source(Extent::rectangle(4, 4), Formats::RGBA8, &[128; 4 * 4 * 4]);
		let settings = ImageProcessorSettings {
			compression: false,
			..ImageProcessorSettings::for_semantic(Semantic::Albedo)
		};

		let (image, _, data) = process_with(Semantic::Albedo, Gamma::SRGB, settings, source).await;

		assert_eq!((image.format, image.mip_count), (Formats::RGBA8SRGB, 3));
		assert_eq!(data.len(), (16 + 4 + 1) * 4);
	}

	#[crate::r#async::test]
	async fn half_float_images_filter_their_mip_chain_in_linear_values() {
		let texels = [[4.0_f32, 0.5, -0.25, 1.0], [16.0, 2.0, 8.0, 1.0]];
		let source = texels
			.as_flattened()
			.iter()
			.flat_map(|&value| exr::prelude::f16::from_f32(value).to_le_bytes())
			.collect::<Vec<_>>();

		let (image, _, data) = process(
			Semantic::Other,
			Gamma::Linear,
			image_source(Extent::rectangle(2, 1), Formats::RGBA16F, &source),
		)
		.await;
		let values = data
			.as_chunks::<2>()
			.0
			.iter()
			.map(|bytes| exr::prelude::f16::from_le_bytes(*bytes).to_f32())
			.collect::<Vec<_>>();

		assert_eq!((image.format, image.mip_count), (Formats::RGBA16F, 2));
		assert_eq!(&values[8..], &[10.0, 1.25, 3.875, 1.0]);
	}

	/// Processes `source` as a metallic-roughness map and as an unpacked metallic map, and returns both payloads.
	async fn packed_and_unpacked(extent: Extent, format: Formats, source: &[u8]) -> (Image, Vec<u8>, Vec<u8>) {
		let source = image_source(extent, format, source);
		let (packed, _, packed_data) = process(Semantic::MetallicRoughness, Gamma::Linear, source).await;
		// The reference keeps every channel exact, so compare against an uncompressed chain.
		let uncompressed = ImageProcessorSettings {
			compression: false,
			..ImageProcessorSettings::for_semantic(Semantic::Metallic)
		};
		let (_, _, unpacked_data) = process_with(Semantic::Metallic, Gamma::Linear, uncompressed, source).await;
		(packed, packed_data, unpacked_data)
	}

	#[crate::r#async::test]
	async fn packed_metallic_roughness_mip_chain_matches_the_unpacked_green_and_blue_channels() {
		// Per-channel filtering means pre-packing must match unpacked G/B texels at every mip level.
		let (width, height) = (8_u32, 4_u32);
		let source = (0..width * height)
			.flat_map(|index| [index as u8, (index * 7 % 251) as u8, (index * 13 % 241) as u8, 255])
			.collect::<Vec<_>>();

		let (image, packed, unpacked) = packed_and_unpacked(Extent::rectangle(width, height), Formats::RGBA8, &source).await;

		assert_eq!((image.format, image.gamma, image.mip_count), (Formats::RG8, Gamma::Linear, 4));
		assert_eq!(packed.len(), (32 + 8 + 2 + 1) * 2);
		let expected = unpacked
			.as_chunks::<4>()
			.0
			.iter()
			.flat_map(|texel| [texel[1], texel[2]])
			.collect::<Vec<_>>();
		assert_eq!(&*packed, &*expected);
	}

	#[crate::r#async::test]
	async fn process_image_packs_sixteen_bit_metallic_roughness_into_rg16() {
		let extent = Extent::rectangle(2, 1);
		// RGB16 little-endian texels: (1, 2, 3) and (4, 5, 6).
		let source = [1_u16, 2, 3, 4, 5, 6]
			.iter()
			.flat_map(|value| value.to_le_bytes())
			.collect::<Vec<_>>();

		let (image, data, _) = packed_and_unpacked(extent, Formats::RGB16, &source).await;

		assert_eq!(image.format, Formats::RG16);
		assert_eq!(&data[..8], &[2, 0, 3, 0, 5, 0, 6, 0]);
	}

	#[crate::r#async::test]
	async fn process_image_compresses_rgb16_albedo_to_bc7() {
		// Regression: RGB16 must convert to RGBA8 before BC7 compression (old RGBA16 intermediate used wrong stride).
		let extent = Extent::rectangle(4, 4);
		// RGB16: 3 channels × 2 bytes = 6 bytes per pixel
		let source = vec![128_u8; 4 * 4 * 6];

		let settings = ImageProcessorSettings {
			mips: false,
			..ImageProcessorSettings::for_semantic(Semantic::Albedo)
		};

		let (image, _, data) = process_with(
			Semantic::Albedo,
			Gamma::Linear,
			settings,
			image_source(extent, Formats::RGB16, &source),
		)
		.await;

		assert_eq!(image.format, Formats::BC7);
		assert_eq!(image.extent, [4, 4, 0]);
		assert_eq!(image.mip_count, 1);
		// 4×4 image → 1×1 block grid → 1 block × 16 bytes
		assert_eq!(data.len(), 16);
	}

	#[crate::r#async::test]
	async fn process_image_with_mipmaps_produces_correct_mip_count_for_bc5_normal_map() {
		// BC5 compresses RGBA8 intermediate in 4×4 blocks.
		let (width, height) = (8_u32, 8_u32);
		// RGBA8: 4 bytes/pixel
		let source = vec![128_u8; (width * height * 4) as usize];

		let (image, _, data) = process(
			Semantic::Normal,
			Gamma::Linear,
			image_source(Extent::rectangle(width, height), Formats::RGBA8, &source),
		)
		.await;

		// 8×8 → 4×4 → 2×2 → 1×1  =  4 levels
		let expected_levels = crate::resources::image::mips::mip_level_count(width, height).unwrap();

		assert_eq!(image.mip_count, expected_levels);
		assert_eq!(image.format, Formats::BC5);

		// 8x8 -> 4x4 -> 2x2 -> 1x1: 4 + 1 + 1 + 1 = 7 BC5 blocks (16 bytes each).
		let expected_bytes = (2 * 2 * 16) + (1 * 1 * 16) + (1 * 1 * 16) + (1 * 1 * 16);

		assert_eq!(data.len(), expected_bytes);
	}
}

use std::alloc::Allocator;

use utils::Extent;

use crate::{
	ProcessedAsset, ResourceId, StreamDescription,
	asset::handler::LoadErrors,
	processing::ibl::IBLGenerator,
	resource_id::ResourceIdBase,
	resources::{
		image::Image,
		image::mips::{
			Coverage, MipGenerator, encode_level_in, encoded_mip_level_size, filtering_format, mip_extents,
			stores_filtering_texels,
		},
	},
	types::{Formats, Gamma},
};
