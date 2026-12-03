#![cfg_attr(
	test,
	expect(
		clippy::disallowed_types,
		reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
	)
)]
/// The `GPUMipError` enum identifies why offline material mip generation could not use the GPU path.
#[derive(Debug)]
pub enum GPUMipError {
	/// The shared GPU worker could not set up the mip processor or serve the request.
	Worker(GpuWorkerError),
	/// The request is outside what the GPU path serves, such as a 16-bit format or a block format without its kernel; the
	/// CPU path serves it.
	UnsupportedRequest,
	UploadSizeMismatch {
		expected: usize,
		got: usize,
	},
	ReadbackSizeMismatch {
		expected: usize,
		got: usize,
	},
	GPUExecution,
}

impl fmt::Display for GPUMipError {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Worker(error) => error.describe("mip", formatter),
			Self::UnsupportedRequest => formatter.write_str("GPU mip request is unsupported. The most likely cause is a 16-bit filtering format, buffers that don't match the request's extent, or a BC5 or BC7 request after its encoder kernel failed to compile."),
			Self::UploadSizeMismatch { expected, got } => write!(formatter, "GPU mip base level has the wrong size: expected {expected}, got {got}. The most likely cause is base level bytes that don't match the request's extent. Pass width × height × 4 bytes of RGBA8 texels."),
			Self::ReadbackSizeMismatch { expected, got } => write!(formatter, "GPU mip readback has the wrong size: expected {expected}, got {got}. The most likely cause is incomplete texture readback."),
			Self::GPUExecution => formatter.write_str("GPU mip generation failed. The most likely cause is a graphics backend validation or command-execution error."),
		}
	}
}

impl Error for GPUMipError {}

impl From<GpuWorkerError> for GPUMipError {
	fn from(error: GpuWorkerError) -> Self {
		Self::Worker(error)
	}
}

/// The `MaterialMipGenerator` struct moves texture mip filtering and BC5 and BC7 compression onto the GPU.
///
/// Install it on the image processor as [`crate::resources::image::mips::MipGenerator::Gpu`]. Requests it can't serve report
/// [`GPUMipError::UnsupportedRequest`], and the generator's caller falls back to the CPU path for those and for failed
/// GPU work.
pub struct MaterialMipGenerator {
	worker: GpuWorker<GPUMipProcessor>,
}

impl MaterialMipGenerator {
	/// Creates the dedicated offline GPU worker used by the image processor.
	pub fn try_with_default_gpu() -> Result<Self, GPUMipError> {
		Ok(Self {
			worker: GpuWorker::spawn("GPU Material Mip Worker", GPUMipProcessor::try_new)?,
		})
	}

	/// Waits for a place at the worker, which an image holds from before its pixels exist until its chain is encoded.
	///
	/// Pass the claim to [`Self::encode_mip_chain`] or [`Self::filter_mip_chain_in_place`].
	pub(super) async fn claim(&self) -> GpuClaim {
		self.worker.claim().await
	}

	/// Filters `base_level` on the GPU and writes the chain, encoded as `output_format`, into `output`.
	///
	/// The contract is that of [`crate::resources::image::mips::MipGenerator::encode_mip_chain`]. The GPU filters RGBA8
	/// levels, so 16-bit filtering formats and mismatched buffer sizes return [`GPUMipError::UnsupportedRequest`] at
	/// once. BC5 and BC7 chains come back encoded; other formats come back as filtered levels that are encoded here. The
	/// call suspends while the worker serves the request instead of blocking the runtime thread.
	pub(super) async fn encode_mip_chain(
		&self,
		claim: &GpuClaim,
		output_format: Formats,
		gamma: Gamma,
		width: u32,
		height: u32,
		base_level: &[u8],
		output: &mut [u8],
	) -> Result<(), GPUMipError> {
		let extent = Extent::rectangle(width, height);
		let sizes_match = base_level.len() == width as usize * height as usize * 4
			&& Some(output.len()) == encoded_mip_chain_size(output_format, extent);
		if filtering_format(output_format) != Formats::RGBA8 || !sizes_match {
			return Err(GPUMipError::UnsupportedRequest);
		}
		let gpu_encodes = BlockEncoding::of(output_format).is_some();
		// Without GPU compression a lone texel has no lower levels, so there is nothing to submit.
		if !gpu_encodes && width <= 1 && height <= 1 {
			encode_levels(output_format, width, height, 4, base_level, &[], output);
			return Ok(());
		}

		// The worker owns its bytes while the request is in flight, so the base level is copied in and the result is
		// copied out. Both copies run on the calling pool thread, which has many siblings, rather than on the single
		// worker thread.
		let bytes = self
			.worker
			.submit(claim, (width, height, gamma, output_format), base_level.to_vec())
			.await
			.map_err(|_| GpuWorkerError::Unavailable)??;
		if gpu_encodes {
			output.copy_from_slice(&bytes);
		} else {
			// The base level never left the caller, so it's encoded from the caller's copy; the rest from the readback.
			encode_levels(output_format, width, height, 4, base_level, &bytes, output);
		}
		Ok(())
	}

	/// Filters the base level at the start of `chain` on the GPU and writes the levels below it into the rest of
	/// `chain`.
	///
	/// The contract is that of [`crate::resources::image::mips::MipGenerator::filter_mip_chain_in_place`]. The GPU filters
	/// RGBA8 levels, so other formats return [`GPUMipError::UnsupportedRequest`] at once. The base level is copied to
	/// the worker, because it owns its bytes while the request is in flight, and the filtered levels are copied back
	/// into place.
	pub(super) async fn filter_mip_chain_in_place(
		&self,
		claim: &GpuClaim,
		format: Formats,
		gamma: Gamma,
		width: u32,
		height: u32,
		chain: &mut [u8],
	) -> Result<(), GPUMipError> {
		let base_size = width as usize * height as usize * 4;
		let sizes_match = Some(chain.len()) == encoded_mip_chain_size(format, Extent::rectangle(width, height));
		if filtering_format(format) != Formats::RGBA8 || !stores_filtering_texels(format) || !sizes_match {
			return Err(GPUMipError::UnsupportedRequest);
		}
		// A lone texel has no lower levels, so there is nothing to submit.
		if width <= 1 && height <= 1 {
			return Ok(());
		}

		let (base_level, lower_levels) = chain.split_at_mut(base_size);
		let bytes = self
			.worker
			.submit(claim, (width, height, gamma, format), base_level.to_vec())
			.await
			.map_err(|_| GpuWorkerError::Unavailable)??;
		if bytes.len() != lower_levels.len() {
			return Err(GPUMipError::UnsupportedRequest);
		}
		lower_levels.copy_from_slice(&bytes);
		Ok(())
	}
}

/// The `BlockEncoding` enum names the block formats the GPU encodes itself, instead of reading filtered levels back for
/// the CPU to encode.
///
/// [`GPUMipProcessor`] keeps one encoder kernel per encoding, and each pyramid binds its levels once per encoding, so
/// both arrays are indexed by `encoding as usize`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlockEncoding {
	BC7,
	BC5,
}

impl BlockEncoding {
	/// How many encodings there are, which sizes the per-encoding arrays.
	const COUNT: usize = 2;

	/// Returns the encoding the GPU stores chains of `format` with, or `None` when the CPU encodes them.
	fn of(format: Formats) -> Option<Self> {
		match format {
			Formats::BC7 | Formats::BC7SRGB => Some(Self::BC7),
			// The CPU path stores the same unsigned blocks for both, so the GPU does too.
			Formats::BC5 | Formats::BC5SNORM => Some(Self::BC5),
			_ => None,
		}
	}

	/// Returns the encoder kernel's name in tools and its BESL source.
	fn kernel(self) -> (&'static str, &'static str) {
		match self {
			Self::BC7 => ("GPU material BC7 encoding", BC7_ENCODER),
			Self::BC5 => ("GPU material BC5 encoding", BC5_ENCODER),
		}
	}
}

/// The `GPUMipProcessor` struct owns the thread-confined compute context used for offline filtering and compression.
pub struct GPUMipProcessor {
	gpu: OwnedContext,
	mip_kernel: ComputeKernel,
	/// Each encoding's encoder pipeline, compiled on the first request of that encoding. `Some(None)` records a failed
	/// compilation, after which that encoding's requests are unsupported and take the CPU path.
	block_kernels: [Option<Option<ComputeKernel>>; BlockEncoding::COUNT],
	queue: ghi::QueueHandle,
	sampler: ghi::SamplerHandle,
	/// Pyramids, each idle or bound to one request of the batch being recorded. An extent gains another pyramid only
	/// while all of its existing ones are busy, so it holds at most [`GpuProcessor::MAX_BATCH`] of them. The GHI can't
	/// destroy images or buffers yet, so pyramids are never freed.
	scratch: Vec<GPUMipScratch>,
}

/// The `Output` enum records where a recorded request's result lands, so it can be collected once the workload
/// finished.
enum Output {
	/// The block buffer holds the encoded chain.
	Blocks(ghi::BufferHandle<[[u32; 4]]>),
	/// The readbacks hold the filtered levels, one per level below the base.
	Levels(Vec<ghi::TextureCopyHandle>),
}

impl GPUMipProcessor {
	fn try_new() -> Result<Self, GPUMipError> {
		let (mut gpu, queue) = create_compute_context()?;
		let mip_kernel = create_compute_kernel(
			&mut gpu.context,
			"GPU material mip generation",
			ghi::resources::shader::ShaderSource::PlatformNative {
				glsl: GPU_MIP_GLSL,
				msl: GPU_MIP_MSL,
				msl_entry_point: "generate_mip",
				hlsl: GPU_MIP_HLSL,
				hlsl_entry_point: "generate_mip",
			},
			std::mem::size_of::<PushConstants>(),
		)?;
		let sampler = gpu.context.build_sampler(
			ghi::resources::sampler::Builder::new()
				.filtering_mode(ghi::FilteringModes::Linear)
				.reduction_mode(ghi::SamplingReductionModes::WeightedAverage)
				.max_lod(0.0),
		);
		Ok(Self {
			gpu,
			mip_kernel,
			block_kernels: [None, None],
			queue,
			sampler,
			scratch: Vec::new(),
		})
	}

	/// Returns the encoder kernel of `encoding`, compiling it on first use, or `None` when it can't be compiled.
	fn block_kernel(&mut self, encoding: BlockEncoding) -> Option<ComputeKernel> {
		let context = &mut self.gpu.context;
		self.block_kernels[encoding as usize]
			.get_or_insert_with(|| {
				let resources = [
					ghi::ShaderResourceDescriptor::single(
						SOURCE_SLOT,
						ghi::ResourceKind::CombinedImageSampler,
						ghi::AccessPolicies::READ,
					),
					ghi::ShaderResourceDescriptor::single(
						OUTPUT_SLOT,
						ghi::ResourceKind::StorageBuffer,
						ghi::AccessPolicies::WRITE,
					)
					.buffer_stride(BLOCK_BYTES as u32),
				];
				let (label, source) = encoding.kernel();
				create_besl_compute_kernel(
					context,
					label,
					source,
					Extent::square(BLOCK_WORKGROUP_SIZE),
					resources,
					std::mem::size_of::<BlockPushConstants>(),
				)
				.map_err(GPUMipError::from)
				.inspect_err(|error| {
					log::warn!(
						"GPU {encoding:?} encoder is unavailable; {encoding:?} textures filter on the GPU and compress on the CPU. {error}"
					)
				})
				.ok()
			})
			.clone()
	}

	/// Returns an idle pyramid for the extent, creating one when every existing one is busy.
	fn acquire_scratch(&mut self, width: u32, height: u32) -> usize {
		let idle = self
			.scratch
			.iter()
			.position(|scratch| !scratch.busy && scratch.width == width && scratch.height == height);
		idle.unwrap_or_else(|| {
			self.scratch.push(create_scratch(
				&mut self.gpu.context,
				&self.mip_kernel.layout,
				self.sampler,
				width,
				height,
			));
			self.scratch.len() - 1
		})
	}

	/// Validates one request, takes an idle pyramid of its extent, and writes its base level into the pyramid's upload
	/// buffer. Returns the pyramid, with the encoding and its kernel when the GPU encodes the chain.
	fn prepare(
		&mut self,
		&(width, height, _, format): &(u32, u32, Gamma, Formats),
		base: &[u8],
	) -> Result<(usize, Option<(BlockEncoding, ComputeKernel)>), GPUMipError> {
		let block_kernel = match BlockEncoding::of(format) {
			Some(encoding) => match self.block_kernel(encoding) {
				Some(kernel) => Some((encoding, kernel)),
				// The kernel's failure was logged once when it was compiled; the caller takes the CPU path quietly.
				None => return Err(GPUMipError::UnsupportedRequest),
			},
			None => None,
		};
		let layout = upload_layout(width, height);
		if base.len() != layout.compact_size {
			return Err(GPUMipError::UploadSizeMismatch {
				expected: layout.compact_size,
				got: base.len(),
			});
		}
		let scratch_index = self.acquire_scratch(width, height);

		let context = &mut self.gpu.context;
		let scratch = &mut self.scratch[scratch_index];
		if let Some((encoding, kernel)) = &block_kernel {
			// Every encoding writes 16-byte blocks, so the pyramid's encodings share one block buffer, while each binds
			// the levels with its own kernel's layout.
			let (width, height) = (scratch.width, scratch.height);
			let blocks = scratch.blocks.get_or_insert_with(|| BlockScratch {
				buffer: create_block_buffer(context, width, height),
				levels: [None, None],
			});
			if blocks.levels[*encoding as usize].is_none() {
				let buffer = blocks.buffer;
				let levels = bind_block_levels(context, &kernel.layout, self.sampler, scratch, buffer);
				if let Some(blocks) = &mut scratch.blocks {
					blocks.levels[*encoding as usize] = Some(levels);
				}
			}
		}
		// SAFETY: The pyramid is idle, so no submitted work reads its upload buffer, and the mapping ends here.
		let upload = unsafe { context.map_unsynchronized(scratch.upload) }.into_bytes();
		layout.write_rows(upload, base, layout.compact_bytes_per_row);
		scratch.busy = true;
		Ok((scratch_index, block_kernel))
	}
}

/// Records one request on its pyramid: the base level's upload, the filter dispatches, and then either the block
/// encoder's dispatches into the block buffer or one readback per filtered level.
fn record_request(
	recording: &mut ghi::implementation::CommandBufferRecording<'_>,
	mip_kernel: &ComputeKernel,
	block_kernel: Option<&(BlockEncoding, ComputeKernel)>,
	scratch: &GPUMipScratch,
	gamma: Gamma,
) -> Result<Output, GPUMipError> {
	let layout = upload_layout(scratch.width, scratch.height);
	recording.copy_buffer_to_images(&[layout.copy(scratch.upload.into(), 0, scratch.base_image.into(), 0)]);
	// The shader filters in linear light when this push constant is non-zero.
	let srgb = u32::from(gamma == Gamma::SRGB);
	for level in &scratch.levels {
		let command = recording.bind_compute_pipeline(mip_kernel.pipeline);
		command.bind_descriptor_sets(&[level.descriptor_set]);
		command.write_push_constant(
			0,
			PushConstants {
				source_width: level.source_width,
				source_height: level.source_height,
				destination_width: level.width,
				destination_height: level.height,
				srgb,
			},
		);
		command.dispatch(ghi::DispatchExtent::new(
			Extent::rectangle(level.width, level.height),
			Extent::rectangle(8, 8),
		));
	}
	if let Some(((encoding, kernel), blocks)) = block_kernel.zip(scratch.blocks.as_ref()) {
		let levels = blocks.levels[*encoding as usize].as_deref().expect(
			"A GPU pyramid's levels are unbound for the request's block encoding. The most likely cause is a request recorded without being prepared.",
		);
		for level in levels {
			let command = recording.bind_compute_pipeline(kernel.pipeline);
			command.bind_descriptor_sets(&[level.descriptor_set]);
			command.write_push_constant(0, level.push_constants);
			command.dispatch(ghi::DispatchExtent::new(
				Extent::rectangle(level.push_constants.blocks_x, level.push_constants.blocks_y),
				Extent::square(BLOCK_WORKGROUP_SIZE),
			));
		}
		return Ok(Output::Blocks(blocks.buffer));
	}
	scratch
		.levels
		.iter()
		.map(|level| recording.transfer_texture(level.image.into()))
		.collect::<Result<Vec<_>, _>>()
		.map(Output::Levels)
		.map_err(|_| GPUMipError::GPUExecution)
}

/// Copies the result of a finished request out of its pyramid.
fn collect_output(
	context: &mut ghi::implementation::Context,
	scratch: &GPUMipScratch,
	output: Output,
) -> Result<Vec<u8>, GPUMipError> {
	match output {
		// The buffer holds every level's blocks back to back, which is the stored chain layout.
		Output::Blocks(buffer) => {
			// SAFETY: The workload that wrote the buffer finished, and the next one that writes it is recorded only
			// after this copy.
			Ok(unsafe { context.map_unsynchronized(buffer) }.into_bytes().to_vec())
		}
		Output::Levels(readbacks) => {
			let mut levels = Vec::with_capacity(packed_lower_levels_size(scratch.width, scratch.height, 4));
			for (level, handle) in scratch.levels.iter().zip(readbacks) {
				let size = level.width as usize * level.height as usize * 4;
				let readback = context.get_image_data(handle).map_err(|_| GPUMipError::GPUExecution)?;
				let source = readback.bytes.get(..size).ok_or(GPUMipError::ReadbackSizeMismatch {
					expected: size,
					got: readback.bytes.len(),
				})?;
				levels.extend_from_slice(source);
			}
			Ok(levels)
		}
	}
}

impl GpuProcessor for GPUMipProcessor {
	/// The base level's width and height, its gamma, and the stored format of the chain.
	type Request = (u32, u32, Gamma, Formats);
	/// The encoded chain for BC5 and BC7, or the filtered levels below the base level back to back.
	type Result = Result<Vec<u8>, GPUMipError>;

	/// Enough to fill the GPU with small textures in one workload, while bounding how many pyramids one extent can
	/// accumulate.
	const MAX_BATCH: usize = 4;

	/// Prepares every request on its own pyramid, records them all in one workload, and copies each result out once
	/// the workload finished.
	fn process(&mut self, batch: &[(Self::Request, Vec<u8>)]) -> BatchResults<Self::Result> {
		let prepared = batch
			.iter()
			.map(|(request, base)| self.prepare(request, base))
			.collect::<SmallVec<[_; 4]>>();

		let Self {
			gpu,
			mip_kernel,
			queue,
			scratch,
			..
		} = self;
		// Requests that failed to prepare record nothing and keep their error.
		let recorded = gpu.context.record(*queue, Some("Generate material mips"), |recording| {
			prepared
				.into_iter()
				.zip(batch)
				.map(|(prepared, &((_, _, gamma, _), _))| {
					let (scratch_index, block_kernel) = prepared?;
					let scratch = &scratch[scratch_index];
					Ok((
						scratch_index,
						record_request(recording, mip_kernel, block_kernel.as_ref(), scratch, gamma),
					))
				})
				.collect::<SmallVec<[Result<_, GPUMipError>; 4]>>()
		});
		// Only debug builds validate GPU execution.
		let failed = cfg!(debug_assertions) && gpu.context.has_errors();

		recorded
			.into_iter()
			.map(|recorded| {
				let (scratch_index, output) = recorded?;
				let scratch = &mut scratch[scratch_index];
				scratch.busy = false;
				let output = output?;
				if failed {
					return Err(GPUMipError::GPUExecution);
				}
				collect_output(&mut gpu.context, scratch, output)
			})
			.collect()
	}
}

/// The `GPUMipScratch` struct retains one dimension-specific GPU pyramid across material bakes.
struct GPUMipScratch {
	width: u32,
	height: u32,
	base_image: ghi::ImageHandle,
	/// The base level's rows, padded to the copy pitch, which each request copies into `base_image`.
	upload: ghi::BufferHandle<[u8]>,
	levels: Vec<GPUMipScratchLevel>,
	/// The block encoders' output and bindings, created on the first BC5 or BC7 request for this extent.
	blocks: Option<BlockScratch>,
	/// Whether a request of the batch being recorded uses this pyramid.
	busy: bool,
}

#[derive(Clone, Copy)]
struct GPUMipScratchLevel {
	image: ghi::ImageHandle,
	descriptor_set: ghi::DescriptorSetHandle,
	source_width: u32,
	source_height: u32,
	width: u32,
	height: u32,
}

/// The `BlockScratch` struct holds the buffer every level of a pyramid writes its encoded blocks to, whichever block
/// format the request stores.
struct BlockScratch {
	buffer: ghi::BufferHandle<[[u32; 4]]>,
	/// Each encoding's bindings of the pyramid's levels, base level first, created on the first request of that encoding
	/// for this extent.
	levels: [Option<Vec<BlockScratchLevel>>; BlockEncoding::COUNT],
}

/// The `BlockScratchLevel` struct binds one level of the pyramid as the source of a block encoder dispatch.
#[derive(Clone, Copy)]
struct BlockScratchLevel {
	descriptor_set: ghi::DescriptorSetHandle,
	push_constants: BlockPushConstants,
}

/// Returns how an RGBA8 base level of `width` by `height` sits in its upload buffer.
fn upload_layout(width: u32, height: u32) -> ghi::ImageCopyLayout {
	ghi::ImageCopyLayout::new(ghi::Formats::RGBA8UNORM, Extent::rectangle(width, height), 1).expect(
		"A GPU pyramid's base level does not fit in memory. The most likely cause is an invalid texture extent. Pass a smaller texture.",
	)
}

/// Allocates and binds one reusable GPU pyramid for a base extent.
fn create_scratch(
	context: &mut ghi::implementation::Context,
	layout: &ghi::DescriptorSetLayout,
	sampler: ghi::SamplerHandle,
	width: u32,
	height: u32,
) -> GPUMipScratch {
	let base_image = context.build_image(
		ghi::resources::image::Builder::new(ghi::Formats::RGBA8UNORM, ghi::Uses::Image | ghi::Uses::TransferDestination)
			.name("Material mip base")
			.extent(Extent::rectangle(width, height)),
	);
	let upload = context.build_buffer::<[u8]>(
		ghi::resources::buffer::Builder::new(ghi::Uses::TransferSource)
			.name("Material mip base upload")
			.host_access(ghi::HostAccess::Write)
			.length(upload_layout(width, height).padded_size),
	);
	// Each level filters the one before it.
	let mut source = base_image;
	let levels = mip_extents(width, height)
		.zip(mip_extents(width, height).skip(1))
		.map(|((source_width, source_height), (width, height))| {
			let image = context.build_image(
				ghi::resources::image::Builder::new(
					ghi::Formats::RGBA8UNORM,
					ghi::Uses::Image | ghi::Uses::Storage | ghi::Uses::TransferSource,
				)
				.name("Material mip level")
				.extent(Extent::rectangle(width, height)),
			);
			let descriptor_set = context.create_descriptor_set(Some("Material mip level"), layout);
			context.write(&[
				ghi::DescriptorWrite::combined_image_sampler(descriptor_set, SOURCE_SLOT, source, sampler, ghi::Layouts::Read),
				ghi::DescriptorWrite::image(descriptor_set, OUTPUT_SLOT, image, ghi::Layouts::General),
			]);
			source = image;
			GPUMipScratchLevel {
				image,
				descriptor_set,
				source_width,
				source_height,
				width,
				height,
			}
		})
		.collect();
	GPUMipScratch {
		width,
		height,
		base_image,
		upload,
		levels,
		blocks: None,
		busy: false,
	}
}

/// Allocates the buffer a `width` by `height` pyramid's block encoders write its chain to.
fn create_block_buffer(context: &mut ghi::implementation::Context, width: u32, height: u32) -> ghi::BufferHandle<[[u32; 4]]> {
	// BC5 and BC7 chains are the same size, since both store 16 bytes per 4x4 block.
	let chain_size = encoded_mip_chain_size(Formats::BC7, Extent::rectangle(width, height))
		.expect("A GPU pyramid's extent should fit a block-compressed chain");
	context.build_buffer::<[[u32; 4]]>(
		ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
			.name("Material blocks")
			.host_access(ghi::HostAccess::Read)
			.length(chain_size / BLOCK_BYTES),
	)
}

/// Binds every level of a pyramid, base level first, as the source of a block encoder whose kernel reads sets of
/// `layout`, writing to `buffer`.
fn bind_block_levels(
	context: &mut ghi::implementation::Context,
	layout: &ghi::DescriptorSetLayout,
	sampler: ghi::SamplerHandle,
	scratch: &GPUMipScratch,
	buffer: ghi::BufferHandle<[[u32; 4]]>,
) -> Vec<BlockScratchLevel> {
	// Each level's blocks follow the previous level's, which is the stored chain layout.
	let images = std::iter::once(scratch.base_image).chain(scratch.levels.iter().map(|level| level.image));
	let mut first_block = 0;
	images
		.zip(mip_extents(scratch.width, scratch.height))
		.map(|(image, (width, height))| {
			let descriptor_set = context.create_descriptor_set(Some("Material block level"), layout);
			context.write(&[
				ghi::DescriptorWrite::combined_image_sampler(descriptor_set, SOURCE_SLOT, image, sampler, ghi::Layouts::Read),
				ghi::DescriptorWrite::buffer(descriptor_set, OUTPUT_SLOT, buffer.into()),
			]);
			let (blocks_x, blocks_y) = (width.div_ceil(4), height.div_ceil(4));
			let push_constants = BlockPushConstants {
				width,
				height,
				blocks_x,
				blocks_y,
				first_block,
			};
			first_block += blocks_x * blocks_y;
			BlockScratchLevel {
				descriptor_set,
				push_constants,
			}
		})
		.collect()
}

/// Bytes in one BC5 or BC7 block.
const BLOCK_BYTES: usize = 16;

/// The workgroup size every block encoder is compiled and dispatched with, in blocks.
const BLOCK_WORKGROUP_SIZE: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PushConstants {
	source_width: u32,
	source_height: u32,
	destination_width: u32,
	destination_height: u32,
	srgb: u32,
}

/// The `BlockPushConstants` struct mirrors the push constant every block encoder declares, [`BC5_ENCODER`] and
/// [`BC7_ENCODER`] alike, field for field in declaration order.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlockPushConstants {
	width: u32,
	height: u32,
	blocks_x: u32,
	blocks_y: u32,
	first_block: u32,
}

const GPU_MIP_GLSL: &str = r#"#version 460
#pragma shader_stage(compute)
#extension GL_EXT_descriptor_heap : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x=8, local_size_y=8, local_size_z=1) in;
// The pipeline index of the shader's set 0, which the backend specializes.
layout(constant_id = 1984) const uint SET0 = 0u;
// The source is the set's first descriptor and the destination its second. The kernel only fetches texels, so it
// reads the source texture without its sampler.
layout(descriptor_heap, descriptor_stride = 64) uniform texture2D source_images[];
layout(descriptor_heap, descriptor_stride = 64, rgba8) uniform writeonly image2D destination_images[];
// Each set's resource and sampler heap base indices come before the push constants.
layout(push_constant) uniform PushConstants { uvec2 sets[15]; layout(offset = 128) uint source_width; uint source_height; uint destination_width; uint destination_height; uint srgb; } pc;
vec3 srgb_to_linear(vec3 color) {
	vec3 low = color / 12.92;
	vec3 high = pow((color + 0.055) / 1.055, vec3(2.4));
	return mix(high, low, lessThanEqual(color, vec3(0.04045)));
}
vec3 linear_to_srgb(vec3 color) {
	vec3 low = color * 12.92;
	vec3 high = 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055;
	return mix(high, low, lessThanEqual(color, vec3(0.0031308)));
}
void generate_mip() {
	uvec2 p=gl_GlobalInvocationID.xy; if(any(greaterThanEqual(p,uvec2(pc.destination_width,pc.destination_height)))) return;
	uvec2 maximum=uvec2(pc.source_width-1u,pc.source_height-1u); uvec2 origin=p*2u; uint base=pc.sets[SET0].x;
	vec4 a=texelFetch(source_images[base],ivec2(min(origin,maximum)),0); vec4 b=texelFetch(source_images[base],ivec2(min(origin+uvec2(1u,0u),maximum)),0);
	vec4 c=texelFetch(source_images[base],ivec2(min(origin+uvec2(0u,1u),maximum)),0); vec4 d=texelFetch(source_images[base],ivec2(min(origin+uvec2(1u,1u),maximum)),0);
	vec4 result=(a+b+c+d)*0.25;
	if(pc.srgb!=0u) result.rgb=linear_to_srgb((srgb_to_linear(a.rgb)+srgb_to_linear(b.rgb)+srgb_to_linear(c.rgb)+srgb_to_linear(d.rgb))*0.25);
	imageStore(destination_images[base+1u],ivec2(p),result);
}
void main() { generate_mip(); }"#;

const GPU_MIP_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
// #pragma shader_stage(compute)
// besl-threadgroup-size:8,8,1
struct Resources { texture2d<float,access::sample> source_image [[id(0)]]; sampler source_sampler [[id(1)]]; texture2d<float,access::write> destination_image [[id(2)]]; };
struct PushConstants { uint source_width; uint source_height; uint destination_width; uint destination_height; uint srgb; };
float3 srgb_to_linear(float3 color) { return select(pow((color+0.055f)/1.055f,float3(2.4f)),color/12.92f,color<=0.04045f); }
float3 linear_to_srgb(float3 color) { return select(1.055f*pow(color,float3(1.0f/2.4f))-0.055f,color*12.92f,color<=0.0031308f); }
kernel void generate_mip(uint3 invocation_id [[thread_position_in_grid]], constant PushConstants& pc [[buffer(15)]], constant Resources& resources [[buffer(16)]]) {
	uint2 p=invocation_id.xy; if(p.x>=pc.destination_width||p.y>=pc.destination_height) return;
	uint2 maximum=uint2(pc.source_width-1u,pc.source_height-1u); uint2 origin=p*2u;
	float4 a=resources.source_image.read(min(origin,maximum)); float4 b=resources.source_image.read(min(origin+uint2(1u,0u),maximum));
	float4 c=resources.source_image.read(min(origin+uint2(0u,1u),maximum)); float4 d=resources.source_image.read(min(origin+uint2(1u,1u),maximum));
	float4 result=(a+b+c+d)*0.25f;
	if(pc.srgb!=0u) result.rgb=linear_to_srgb((srgb_to_linear(a.rgb)+srgb_to_linear(b.rgb)+srgb_to_linear(c.rgb)+srgb_to_linear(d.rgb))*0.25f);
	resources.destination_image.write(result,p);
}"#;

const GPU_MIP_HLSL: &str = r#"// Set 0 keeps its resource base index in the first component.
cbuffer _BeslSets : register(b1,space0) { uint4 _besl_sets[1]; };
// The source is the set's first descriptor and the destination its second. The kernel only loads texels, so it reads
// the source texture without its sampler.
static Texture2D<float4> source_image = ResourceDescriptorHeap[_besl_sets[0].x];
static RWTexture2D<float4> destination_image = ResourceDescriptorHeap[_besl_sets[0].x+1u];
struct PushConstants { uint source_width; uint source_height; uint destination_width; uint destination_height; uint srgb; };
ConstantBuffer<PushConstants> pc : register(b0,space0);
float3 srgb_to_linear(float3 color) { float3 low=color/12.92; float3 high=pow((color+0.055)/1.055,2.4); return lerp(high,low,step(color,0.04045)); }
float3 linear_to_srgb(float3 color) { float3 low=color*12.92; float3 high=1.055*pow(color,1.0/2.4)-0.055; return lerp(high,low,step(color,0.0031308)); }
[numthreads(8,8,1)] void generate_mip(uint3 invocation_id : SV_DispatchThreadID) {
	uint2 p=invocation_id.xy; if(p.x>=pc.destination_width||p.y>=pc.destination_height) return;
	uint2 maximum=uint2(pc.source_width-1u,pc.source_height-1u); uint2 origin=p*2u;
	float4 a=source_image.Load(int3(min(origin,maximum),0)); float4 b=source_image.Load(int3(min(origin+uint2(1u,0u),maximum),0));
	float4 c=source_image.Load(int3(min(origin+uint2(0u,1u),maximum),0)); float4 d=source_image.Load(int3(min(origin+uint2(1u,1u),maximum),0));
	float4 result=(a+b+c+d)*0.25;
	if(pc.srgb!=0u) result.rgb=linear_to_srgb((srgb_to_linear(a.rgb)+srgb_to_linear(b.rgb)+srgb_to_linear(c.rgb)+srgb_to_linear(d.rgb))*0.25);
	destination_image[p]=result;
}"#;

use std::{error::Error, fmt};

use ghi::{
	submission::command_buffer::{
		BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommandBufferRecording as _, CommonCommandBufferMode as _,
	},
	context::{Context as _, ContextCreate as _},
	device::Device as _,
	submission::queue::Queue as _,
};
use smallvec::SmallVec;
use utils::Extent;

use super::{
	bc5::BC5_ENCODER, bc7::BC7_ENCODER, encode_levels, encoded_mip_chain_size, filtering_format, mip_extents,
	packed_lower_levels_size, stores_filtering_texels,
};
use crate::{
	processing::gpu_worker::{
		BatchResults, ComputeKernel, GpuClaim, GpuProcessor, GpuWorker, GpuWorkerError, OUTPUT_SLOT, OwnedContext, SOURCE_SLOT,
		create_besl_compute_kernel, create_compute_context, create_compute_kernel,
	},
	types::{Formats, Gamma},
};

#[cfg(test)]
mod tests {
	use utils::Extent;

	use super::MaterialMipGenerator;
	use crate::{
		resources::image::mips::{
			bc7::tests::{decode_image, psnr, test_image},
			encode_levels, encoded_mip_chain_size,
		},
		types::{Formats, Gamma},
	};

	/// Encodes a chain of `format` on the GPU.
	async fn encode_on_gpu(generator: &MaterialMipGenerator, format: Formats, width: u32, height: u32, base: &[u8]) -> Vec<u8> {
		let mut chain =
			vec![0; encoded_mip_chain_size(format, Extent::rectangle(width, height)).expect("BC chains have a size")];
		let claim = generator.claim().await;
		generator
			.encode_mip_chain(&claim, format, Gamma::Linear, width, height, base, &mut chain)
			.await
			.expect("the GPU should encode the chain");
		chain
	}

	#[crate::r#async::test]
	async fn bc5_chains_encode_as_the_cpu_encodes_the_gpu_filtered_levels() {
		let Ok(generator) = MaterialMipGenerator::try_with_default_gpu() else {
			eprintln!("No GPU for offline mip generation; the GPU BC5 encoder is covered by its BESL VM tests only.");
			return;
		};
		// Odd sides give every level partial edge blocks.
		let (width, height) = (37, 21);
		let base = test_image(width, height, true);
		let extent = Extent::rectangle(width, height);

		// The GPU filters the levels; the CPU encodes the same filtered levels as the reference.
		let mut filtered = vec![0; encoded_mip_chain_size(Formats::RGBA8, extent).expect("RGBA8 chains have a size")];
		filtered[..base.len()].copy_from_slice(&base);
		let claim = generator.claim().await;
		generator
			.filter_mip_chain_in_place(&claim, Formats::RGBA8, Gamma::Linear, width, height, &mut filtered)
			.await
			.expect("the GPU should filter the chain");
		drop(claim);
		let mut cpu = vec![0; encoded_mip_chain_size(Formats::BC5, extent).expect("BC5 chains have a size")];
		encode_levels(Formats::BC5, width, height, 4, &base, &filtered[base.len()..], &mut cpu);

		assert_eq!(encode_on_gpu(&generator, Formats::BC5, width, height, &base).await, cpu);

		// A BC7 chain of the same extent shares the pyramid's block buffer and binds its levels with its own kernel,
		// and BC5 chains encoded after it keep theirs.
		let bc7 = encode_on_gpu(&generator, Formats::BC7, width, height, &base).await;
		let base_blocks = (width.div_ceil(4) * height.div_ceil(4)) as usize;
		let decoded = decode_image(width, height, &bc7.as_chunks::<16>().0[..base_blocks]);
		let mut cpu_bc7 = vec![0; bc7.len()];
		encode_levels(Formats::BC7, width, height, 4, &base, &filtered[base.len()..], &mut cpu_bc7);
		let cpu_decoded = decode_image(width, height, &cpu_bc7.as_chunks::<16>().0[..base_blocks]);
		let (gpu_psnr, cpu_psnr) = (psnr(&base, &decoded, 4), psnr(&base, &cpu_decoded, 4));
		assert!(
			gpu_psnr > cpu_psnr - 0.25,
			"the BC7 chain should encode its own base level: {gpu_psnr:.2} dB on the GPU, {cpu_psnr:.2} dB on the CPU"
		);
		assert_eq!(encode_on_gpu(&generator, Formats::BC5, width, height, &base).await, cpu);
	}
}
