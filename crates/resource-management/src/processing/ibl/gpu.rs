#![cfg_attr(
	test,
	expect(
		clippy::disallowed_types,
		reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
	)
)]
const GPU_ATLAS_MAX_DIMENSION: u32 = 8192;

/// The BESL kernel that bakes one cubemap of an environment map per dispatch; see [`bake_dispatches`].
const ENVIRONMENT_KERNEL: &str = include_str!("environment.besl");

/// The width of the workgroup the kernel is compiled with and dispatched in, a row of output texels.
const KERNEL_WORKGROUP_SIZE: u32 = 64;

/// The `GPUIBLBakeError` enum identifies why environment-map generation could not use the GPU path.
#[derive(Debug)]
pub enum GPUIBLBakeError {
	InvalidInput(IBLBakeError),
	Worker(GpuWorkerError),
	AtlasTooLarge { width: u32, height: u32 },
	AtlasLayoutOverflow,
	OutputReadbackSizeMismatch { expected: usize, got: usize },
	GPUExecution,
}

impl fmt::Display for GPUIBLBakeError {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::InvalidInput(error) => error.fmt(formatter),
			Self::Worker(error) => error.describe("environment-map", formatter),
			Self::AtlasTooLarge { width, height } => write!(
				formatter,
				"GPU environment-map atlas is too large ({width}x{height}). The most likely cause is a source image that exceeds the portable 8192-pixel atlas limit."
			),
			Self::AtlasLayoutOverflow => formatter.write_str(
				"GPU environment-map atlas layout overflowed. The most likely cause is an environment image with unsupported dimensions.",
			),
			Self::OutputReadbackSizeMismatch { expected, got } => write!(
				formatter,
				"GPU environment-map readback has the wrong size: expected at least {expected}, got {got}. The most likely cause is incomplete GHI texture readback."
			),
			Self::GPUExecution => formatter.write_str(
				"GPU environment-map generation failed. The most likely cause is a graphics backend validation or command-execution error.",
			),
		}
	}
}

impl Error for GPUIBLBakeError {}

impl From<IBLBakeError> for GPUIBLBakeError {
	fn from(error: IBLBakeError) -> Self {
		Self::InvalidInput(error)
	}
}

impl From<GpuWorkerError> for GPUIBLBakeError {
	fn from(error: GpuWorkerError) -> Self {
		Self::Worker(error)
	}
}

/// The `GPUIBLProcessor` struct provides thread-confined environment-map generation with CPU-compatible output.
///
/// It serves the worker one bake at a time: `GpuProcessor::process` runs the whole bake and completes inline.
/// Environment maps are rare next to material textures, so they don't pipeline yet.
///
/// Create and use this processor on one thread. To use it from an asset handler, construct it inside the factory passed to
/// [`crate::processing::ibl::IBLGenerator::with_gpu_processor_factory`].
pub struct GPUIBLProcessor {
	gpu: OwnedContext,
	kernel: ComputeKernel,
	queue: ghi::QueueHandle,
	source_sampler: ghi::SamplerHandle,
	scratch: Vec<GPUIBLScratch>,
	// Retain the largest lower level and downsample it in place instead of allocating a source pyramid for every bake.
	source_mip: Vec<Radiance>,
	// Retain the row solid angles of the level being downsampled for the same reason.
	source_row_solid_angles: Vec<f32>,
}

impl GPUIBLProcessor {
	/// Creates a self-contained compute device and context for offline asset baking.
	///
	/// Call this constructor inside [`crate::processing::ibl::IBLGenerator::with_gpu_processor_factory`] when an asset handler owns the
	/// generation path.
	pub fn try_new() -> Result<Self, GPUIBLBakeError> {
		let (OwnedContext { context, owner }, queue) = create_context(ghi::WorkloadTypes::COMPUTE | ghi::WorkloadTypes::TRANSFER)?;
		Self::from_context(context, queue, owner)
	}

	/// Uses a caller-created auxiliary context for environment-map generation.
	///
	/// `owner` keeps the device, instance, or other native state alive until after the context is dropped. Create all three
	/// values on the current thread, then continue using the processor on this thread or return it from a worker-local factory.
	/// The shared compute pipeline is created here, before the handler begins processing concurrent assets.
	pub fn from_context<Owner: 'static>(
		context: ghi::implementation::Context,
		queue: ghi::QueueHandle,
		owner: Owner,
	) -> Result<Self, GPUIBLBakeError> {
		// Keep native owners alive after the context on every early-return and unwinding path.
		let mut gpu = OwnedContext {
			context,
			owner: Box::new(owner),
		};
		let resources = [
			ghi::ShaderResourceDescriptor::single(
				SOURCE_SLOT,
				ghi::ResourceKind::CombinedImageSampler,
				ghi::AccessPolicies::READ,
			),
			ghi::ShaderResourceDescriptor::single(OUTPUT_SLOT, ghi::ResourceKind::StorageImage, ghi::AccessPolicies::WRITE),
		];
		let kernel = create_besl_compute_kernel(
			&mut gpu.context,
			"GPU environment-map generation",
			ENVIRONMENT_KERNEL,
			Extent::line(KERNEL_WORKGROUP_SIZE),
			resources,
			std::mem::size_of::<GPUIBLPushConstants>(),
		)?;
		let source_sampler = gpu.context.build_sampler(ghi::resources::sampler::Builder::new().max_lod(0.0));

		Ok(Self {
			gpu,
			kernel,
			queue,
			source_sampler,
			scratch: Vec::with_capacity(2),
			source_mip: Vec::new(),
			source_row_solid_angles: Vec::new(),
		})
	}

	/// Generates cubemap IBL streams and repacks them into the CPU processor's stable resource layout.
	pub fn bake_image_ibl(&mut self, source_extent: Extent, source_rgba16f: &[u8]) -> Result<BakedImageIBL, GPUIBLBakeError> {
		let layout = CubemapIBLLayout::new(source_extent, source_rgba16f)?;
		let (source_width, source_height) = layout.source_dimensions();
		let (source_atlas_extent, source_level_count) = source_atlas_layout(source_width, source_height)?;
		let output_atlas_extent = output_atlas_extent(layout)?;
		validate_atlas_extent(source_atlas_extent)?;
		validate_atlas_extent(output_atlas_extent)?;

		let key = GPUIBLScratchKey {
			source_atlas_extent,
			output_atlas_extent,
		};
		let scratch = if let Some(scratch) = self.scratch.iter().find(|scratch| scratch.key == key).copied() {
			scratch
		} else {
			let scratch = self.create_scratch(key);
			self.scratch.push(scratch);
			scratch
		};

		let atlas_layout = upload_layout(source_atlas_extent)?;
		// SAFETY: Every bake waits for its submission, so no submitted work reads the upload buffer.
		let mapping = unsafe { self.gpu.context.map_unsynchronized(scratch.upload) };
		// SAFETY: The upload buffer remains mapped and unaliased for the slice's lifetime before the GPU copy is recorded.
		let upload = unsafe { mapping.into_bytes() };
		// The atlas is written compact at the start of the upload, then its rows move out to the copy pitch.
		write_source_atlas(
			source_width,
			source_height,
			source_rgba16f,
			&mut upload[..atlas_layout.compact_size],
			&mut self.source_mip,
			&mut self.source_row_solid_angles,
		)?;
		atlas_layout.pack_rows(&mut upload[..atlas_layout.padded_size]);
		let upload = atlas_layout.copy(scratch.upload.into(), 0, scratch.source_atlas.into(), 0);
		let pipeline = self.kernel.pipeline;
		// The workload returns once the GPU finished the bake, so its readback is ready.
		let copy_handle = self
			.gpu
			.context
			.record(self.queue, Some("Generate environment maps"), |recording| {
				record_bake(recording, pipeline, layout, source_level_count, scratch, upload)
			})?;
		#[cfg(debug_assertions)]
		if self.gpu.context.has_errors() {
			return Err(GPUIBLBakeError::GPUExecution);
		}

		let expected_readback_size = atlas_byte_size(output_atlas_extent)?;
		let readback = self
			.gpu
			.context
			.get_image_data(copy_handle)
			.map_err(|_| GPUIBLBakeError::GPUExecution)?;
		if readback.bytes.len() < expected_readback_size {
			return Err(GPUIBLBakeError::OutputReadbackSizeMismatch {
				expected: expected_readback_size,
				got: readback.bytes.len(),
			});
		}

		let mut data = layout.allocate_data(source_rgba16f, Global)?;
		copy_output_atlas(layout, &readback.bytes, output_atlas_extent.width(), &mut data);
		Ok(layout.finish(data))
	}

	/// Allocates one reusable source/output atlas pair for a dimension combination.
	fn create_scratch(&mut self, key: GPUIBLScratchKey) -> GPUIBLScratch {
		let source_atlas = self.gpu.context.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Image | ghi::Uses::TransferDestination)
				.name("Environment source mip atlas")
				.extent(key.source_atlas_extent),
		);
		let upload_size = upload_layout(key.source_atlas_extent)
			.expect("A validated environment atlas should fit in memory. The most likely cause is an invalid atlas extent.")
			.padded_size;
		let upload = self.gpu.context.build_buffer::<[u8]>(
			ghi::resources::buffer::Builder::new(ghi::Uses::TransferSource)
				.name("Environment source mip atlas upload")
				.host_access(ghi::HostAccess::Write)
				.length(upload_size),
		);
		let output_atlas = self.gpu.context.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Storage | ghi::Uses::TransferSource)
				.name("Environment cubemap output atlas")
				.extent(key.output_atlas_extent),
		);
		let descriptor_set = self
			.gpu
			.context
			.create_descriptor_set(Some("Environment-map atlases"), &self.kernel.layout);
		self.gpu.context.write(&[
			ghi::DescriptorWrite::combined_image_sampler(
				descriptor_set,
				SOURCE_SLOT,
				source_atlas,
				self.source_sampler,
				ghi::Layouts::Read,
			),
			ghi::DescriptorWrite::image(descriptor_set, OUTPUT_SLOT, output_atlas, ghi::Layouts::General),
		]);
		GPUIBLScratch {
			key,
			source_atlas,
			upload,
			output_atlas,
			descriptor_set,
		}
	}
}

/// Records the source atlas upload, every roughness level, and the diffuse map before one compact atlas readback.
fn record_bake(
	recording: &mut ghi::implementation::CommandBufferRecording<'_>,
	pipeline: ghi::PipelineHandle,
	layout: CubemapIBLLayout,
	source_level_count: u32,
	scratch: GPUIBLScratch,
	upload: ghi::BufferImageCopyDescriptor,
) -> Result<ghi::TextureCopyHandle, GPUIBLBakeError> {
	recording.copy_buffer_to_images(&[upload]);
	let command = recording.bind_compute_pipeline(pipeline);
	command.bind_descriptor_sets(&[scratch.descriptor_set]);
	for push_constants in bake_dispatches(layout, source_level_count) {
		command.write_push_constant(0, push_constants);
		command.dispatch(ghi::DispatchExtent::new(
			Extent::new(
				push_constants.output_face_size * push_constants.output_face_size * CUBE_FACE_COUNT as u32,
				1,
				1,
			),
			Extent::line(KERNEL_WORKGROUP_SIZE),
		));
	}

	recording
		.transfer_texture(scratch.output_atlas.into())
		.map_err(|_| GPUIBLBakeError::GPUExecution)
}

/// Returns the push constants of each dispatch of one bake, in output atlas order: every specular level, then the
/// diffuse map. Each dispatch runs one invocation per output texel.
fn bake_dispatches(layout: CubemapIBLLayout, source_level_count: u32) -> impl Iterator<Item = GPUIBLPushConstants> {
	let (source_width, source_height) = layout.source_dimensions();
	let source_level_y_offsets = source_level_y_offsets(source_height);
	let source_row_angle_step = std::f32::consts::PI / source_height as f32;
	let source_solid_angle_scale =
		(std::f32::consts::TAU / source_width as f32) * 2.0 * (std::f32::consts::PI / (2.0 * source_height as f32)).sin();
	// Specular levels use mode 1, except the unfiltered level 0, and the diffuse map uses mode 2.
	let specular = layout
		.specular_face_sizes()
		.into_iter()
		.enumerate()
		.map(|(level, face_size)| {
			let roughness = level as f32 / (IBL_PREFILTERED_SPECULAR_MIP_COUNT - 1) as f32;
			(face_size, (level != 0) as u32, roughness)
		});
	let mut output_y_offset = 0;
	specular
		.chain([(DIFFUSE_CUBE_FACE_SIZE, 2, 1.0)])
		.map(move |(face_size, mode, roughness)| {
			let push_constants = GPUIBLPushConstants {
				source_width,
				source_height,
				source_level_count,
				output_face_size: face_size,
				output_y_offset,
				mode,
				roughness,
				source_row_angle_step,
				source_solid_angle_scale,
				_padding: [0; 3],
				source_level_y_offsets,
			};
			output_y_offset += face_size * CUBE_FACE_COUNT as u32;
			push_constants
		})
}

impl GpuProcessor for GPUIBLProcessor {
	type Request = Extent;
	type Result = Result<BakedImageIBL, GPUIBLBakeError>;

	fn process(&mut self, source_extent: Extent, source_rgba16f: Vec<u8>) -> Self::Result {
		self.bake_image_ibl(source_extent, &source_rgba16f)
	}
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GPUIBLPushConstants {
	source_width: u32,
	source_height: u32,
	source_level_count: u32,
	output_face_size: u32,
	output_y_offset: u32,
	mode: u32,
	roughness: f32,
	source_row_angle_step: f32,
	source_solid_angle_scale: f32,
	_padding: [u32; 3],
	source_level_y_offsets: [[u32; 4]; 4],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GPUIBLScratchKey {
	source_atlas_extent: Extent,
	output_atlas_extent: Extent,
}

#[derive(Clone, Copy)]
struct GPUIBLScratch {
	key: GPUIBLScratchKey,
	source_atlas: ghi::ImageHandle,
	/// The source atlas's rows, padded to the copy pitch, which each bake writes and copies into `source_atlas`.
	upload: ghi::BufferHandle<[u8]>,
	output_atlas: ghi::ImageHandle,
	descriptor_set: ghi::DescriptorSetHandle,
}

/// Computes every packed source-level row offset once so shaders avoid scanning the MIP chain for each sample.
fn source_level_y_offsets(source_height: u32) -> [[u32; 4]; 4] {
	let mut offsets = [[0; 4]; 4];
	let mut offset = 0;
	let mut height = source_height;
	for level in 0..16 {
		offsets[level / 4][level % 4] = offset;
		offset += height;
		height = (height / 2).max(1);
	}
	offsets
}

/// Computes the vertical source-mip atlas without allocating level descriptors.
fn source_atlas_layout(width: u32, height: u32) -> Result<(Extent, u32), GPUIBLBakeError> {
	// Levels stack vertically in the full-width atlas.
	let (atlas_height, level_count) = mip_extents(width, height)
		.try_fold((0_u32, 0_u32), |(atlas_height, level_count), (_, level_height)| {
			Some((atlas_height.checked_add(level_height)?, level_count + 1))
		})
		.ok_or(GPUIBLBakeError::AtlasLayoutOverflow)?;
	Ok((Extent::rectangle(width, atlas_height), level_count))
}

/// Streams sanitized source pixels and filtered lower levels directly into GHI texture staging.
fn write_source_atlas(
	source_width: u32,
	source_height: u32,
	source_rgba16f: &[u8],
	atlas: &mut [u8],
	source_mip: &mut Vec<Radiance>,
	row_solid_angles: &mut Vec<f32>,
) -> Result<(), GPUIBLBakeError> {
	let source_pixels = source_rgba16f.as_chunks::<BYTES_PER_RGBA16F_PIXEL>().0;
	// The root level spans the full atlas width. Finite halves survive decoding and re-encoding unchanged, so copying
	// their bits, zeroing non-finite ones, and setting alpha to one stages exactly the sanitized source.
	for (source, destination) in source_pixels.iter().zip(
		atlas[..source_rgba16f.len()]
			.as_chunks_mut::<BYTES_PER_RGBA16F_PIXEL>()
			.0
			.iter_mut(),
	) {
		*destination = *source;
		for channel in destination[..6].as_chunks_mut::<2>().0 {
			// All exponent bits set mark an infinity or NaN.
			if u16::from_le_bytes(*channel) & 0x7C00 == 0x7C00 {
				*channel = [0, 0];
			}
		}
		destination[6..8].copy_from_slice(&f16::ONE.to_le_bytes());
	}

	if source_width == 1 && source_height == 1 {
		return Ok(());
	}

	fill_row_solid_angles(source_width, source_height, row_solid_angles)?;
	let (mut mip_width, mut mip_height) =
		downsample_source_mip(source_width, source_height, row_solid_angles, source_mip, |index| {
			decode_source_pixel(&source_pixels[index])
		})?;
	let mut level_y_offset = source_height;
	write_source_level(atlas, source_width, level_y_offset, mip_width, mip_height, source_mip);
	level_y_offset += mip_height;

	while mip_width > 1 || mip_height > 1 {
		fill_row_solid_angles(mip_width, mip_height, row_solid_angles)?;
		(mip_width, mip_height) = downsample_source_mip_in_place(mip_width, mip_height, row_solid_angles, source_mip)?;
		write_source_level(atlas, source_width, level_y_offset, mip_width, mip_height, source_mip);
		level_y_offset += mip_height;
	}

	debug_assert_eq!(
		level_y_offset,
		atlas.len() as u32 / source_width / BYTES_PER_RGBA16F_PIXEL as u32
	);
	Ok(())
}

/// Reuses one level's allocation for its child after each source region has been consumed.
fn downsample_source_mip_in_place(
	source_width: u32,
	source_height: u32,
	source_row_solid_angles: &[f32],
	pixels: &mut Vec<Radiance>,
) -> Result<(u32, u32), GPUIBLBakeError> {
	let destination_width = (source_width / 2).max(1);
	let destination_height = (source_height / 2).max(1);
	let pixel_count = (destination_width as usize)
		.checked_mul(destination_height as usize)
		.ok_or(IBLBakeError::DimensionsTooLarge)?;
	debug_assert_eq!(pixels.len(), source_width as usize * source_height as usize);

	for y in 0..destination_height {
		for x in 0..destination_width {
			let destination_index = y as usize * destination_width as usize + x as usize;
			// Each filtered region starts at or after its destination index. Write only after reading the complete region so
			// this compacting pass cannot replace a texel needed by a later destination.
			let radiance = downsample_source_pixel(
				source_width,
				source_height,
				source_row_solid_angles,
				[x, y],
				[destination_width, destination_height],
				|source_index| pixels[source_index],
			);
			pixels[destination_index] = radiance;
		}
	}
	pixels.truncate(pixel_count);

	Ok((destination_width, destination_height))
}

/// Writes one compact mip into its rows of the full-width source atlas.
fn write_source_level(
	atlas: &mut [u8],
	atlas_width: u32,
	level_y_offset: u32,
	level_width: u32,
	level_height: u32,
	pixels: &[Radiance],
) {
	debug_assert_eq!(pixels.len(), level_width as usize * level_height as usize);
	for (y, row) in pixels.chunks_exact(level_width as usize).enumerate() {
		let start = (level_y_offset as usize + y) * atlas_width as usize * BYTES_PER_RGBA16F_PIXEL;
		write_sanitized_source(row, &mut atlas[start..][..row.len() * BYTES_PER_RGBA16F_PIXEL]);
	}
}

/// Computes the fixed vertical regions used by all specular levels followed by diffuse irradiance.
fn output_atlas_extent(layout: CubemapIBLLayout) -> Result<Extent, GPUIBLBakeError> {
	let face_sizes = layout.specular_face_sizes();
	let height = face_sizes
		.into_iter()
		.chain([DIFFUSE_CUBE_FACE_SIZE])
		.try_fold(0_u32, |height, face_size| {
			height.checked_add(face_size.checked_mul(CUBE_FACE_COUNT as u32)?)
		})
		.ok_or(GPUIBLBakeError::AtlasLayoutOverflow)?;
	Ok(Extent::rectangle(face_sizes[0].max(DIFFUSE_CUBE_FACE_SIZE), height))
}

fn validate_atlas_extent(extent: Extent) -> Result<(), GPUIBLBakeError> {
	if extent.width() > GPU_ATLAS_MAX_DIMENSION || extent.height() > GPU_ATLAS_MAX_DIMENSION {
		return Err(GPUIBLBakeError::AtlasTooLarge {
			width: extent.width(),
			height: extent.height(),
		});
	}
	Ok(())
}

/// Returns how an RGBA16F atlas sits in a buffer that a copy reads.
fn upload_layout(extent: Extent) -> Result<ghi::ImageCopyLayout, GPUIBLBakeError> {
	ghi::ImageCopyLayout::new(ghi::Formats::RGBA16F, extent, 1).ok_or(GPUIBLBakeError::AtlasLayoutOverflow)
}

/// Returns the bytes of an RGBA16F atlas without row padding, as readbacks return it.
fn atlas_byte_size(extent: Extent) -> Result<usize, GPUIBLBakeError> {
	Ok(upload_layout(extent)?.compact_size)
}

/// Removes unused atlas columns while retaining mip-major, face-major stream order.
fn copy_output_atlas(layout: CubemapIBLLayout, atlas: &[u8], atlas_width: u32, destination: &mut [u8]) {
	let specular = (layout.specular_face_sizes().into_iter().enumerate())
		.map(|(level, face_size)| (face_size, layout.specular_range(level)));
	let mut atlas_row = 0;
	for (face_size, range) in specular.chain([(DIFFUSE_CUBE_FACE_SIZE, layout.diffuse_range())]) {
		let compact_row_size = face_size as usize * BYTES_PER_RGBA16F_PIXEL;
		// Each region's rows start at the atlas's left edge, one atlas row apart.
		for row in destination[range].chunks_exact_mut(compact_row_size) {
			let source_start = atlas_row * atlas_width as usize * BYTES_PER_RGBA16F_PIXEL;
			row.copy_from_slice(&atlas[source_start..source_start + compact_row_size]);
			atlas_row += 1;
		}
	}
}

/// `GPUIBLPushConstants` must keep the size of the push constant block `environment.besl` declares, which is a
/// shared ABI rather than an internal detail.
///
/// This is a compile-time check so a layout change fails the build at the definition rather than later
/// in a shader that silently reads the wrong bytes.
const _: () = assert!(std::mem::size_of::<GPUIBLPushConstants>() == 112);

#[cfg(test)]
mod tests {
	#[test]
	fn gpu_processor_factory_runs_on_the_context_owning_worker() {
		let caller = std::thread::current().id();
		let ran_on_worker = Arc::new(AtomicBool::new(false));
		let worker_result = ran_on_worker.clone();

		let result = crate::processing::ibl::IBLGenerator::with_gpu_processor_factory(move || {
			worker_result.store(std::thread::current().id() != caller, Ordering::SeqCst);
			Err(GPUIBLBakeError::Worker(GpuWorkerError::Unavailable))
		});

		assert!(matches!(result, Err(GPUIBLBakeError::Worker(GpuWorkerError::Unavailable))));
		assert!(ran_on_worker.load(Ordering::SeqCst));
	}

	#[test]
	fn source_mips_stream_into_staging_without_changing_filter_results() {
		let (width, height) = (5, 3);
		let mut source = Vec::with_capacity(width * height * BYTES_PER_RGBA16F_PIXEL);
		for pixel_index in 0..width * height {
			for channel in 0..3 {
				source.extend_from_slice(&f16::from_f32((pixel_index * 3 + channel) as f32).to_le_bytes());
			}
			source.extend_from_slice(&f16::from_f32(0.25).to_le_bytes());
		}
		let pixels = decode_source_radiance(&source, &Global).unwrap();
		let mips = build_source_mips(width as u32, height as u32, pixels, &Global).unwrap();
		let (extent, level_count) = source_atlas_layout(width as u32, height as u32).unwrap();
		let mut atlas = vec![0; atlas_byte_size(extent).unwrap()];
		let mut source_mip = Vec::new();
		write_source_atlas(
			width as u32,
			height as u32,
			&source,
			&mut atlas,
			&mut source_mip,
			&mut Vec::new(),
		)
		.unwrap();

		let mut expected = vec![0; atlas.len()];
		let mut level_y_offset = 0;
		for mip in &mips {
			write_source_level(
				&mut expected,
				extent.width(),
				level_y_offset,
				mip.width,
				mip.height,
				&mip.pixels,
			);
			level_y_offset += mip.height;
		}

		assert_eq!(level_count as usize, mips.len());
		assert_eq!(atlas, expected);
		assert_eq!(f16::from_le_bytes([atlas[6], atlas[7]]).to_f32(), 1.0);
	}

	/// Runs the environment kernel in the BESL VM over a spread of texels of every cubemap a bake writes, and checks
	/// each against the CPU baker, which computes the same integrals.
	#[test]
	fn environment_kernel_bakes_what_the_cpu_baker_bakes() {
		use besl::vm::{DescriptorBindings, ExecutableProgram, ExecutionConfig, Lane, ResourceSlot, Texture, Value};

		// A gradient with a checker of bright squares, so every filter averages different radiance.
		let (width, height) = (32_u32, 16_u32);
		let mut source = Vec::new();
		for y in 0..height {
			for x in 0..width {
				let bright = if (x / 4 + y / 4) % 2 == 0 { 4.0 } else { 0.5 };
				for value in [
					0.2 + x as f32 / width as f32,
					0.1 + 2.0 * y as f32 / height as f32,
					bright,
					1.0,
				] {
					source.extend_from_slice(&f16::from_f32(value).to_le_bytes());
				}
			}
		}
		let extent = Extent::rectangle(width, height);
		let expected = bake_image_ibl_in(extent, &source, &Global).unwrap();
		let layout = CubemapIBLLayout::new(extent, &source).unwrap();

		let (atlas_extent, level_count) = source_atlas_layout(width, height).unwrap();
		let mut atlas = vec![0; atlas_byte_size(atlas_extent).unwrap()];
		write_source_atlas(width, height, &source, &mut atlas, &mut Vec::new(), &mut Vec::new()).unwrap();
		let mut source_atlas = Texture::new(atlas_extent.width(), atlas_extent.height()).unwrap();
		for (index, pixel) in atlas.as_chunks::<BYTES_PER_RGBA16F_PIXEL>().0.iter().enumerate() {
			let channel = |channel: usize| f16::from_le_bytes([pixel[channel * 2], pixel[channel * 2 + 1]]).to_f32();
			let coordinate = [index as u32 % atlas_extent.width(), index as u32 / atlas_extent.width()];
			source_atlas
				.write(coordinate, [channel(0), channel(1), channel(2), channel(3)])
				.unwrap();
		}
		let output_extent = output_atlas_extent(layout).unwrap();
		let mut output_atlas = Texture::new(output_extent.width(), output_extent.height()).unwrap();

		// The kernel lowers to every platform's shading language.
		use crate::shader::besl::backends::{glsl, hlsl, msl};
		let builtins = besl::Builtins::new();
		let link = || besl::compile_to_besl(ENVIRONMENT_KERNEL, besl::Program::new(&builtins)).unwrap();
		let settings = crate::shader::ShaderGenerationSettings::compute(Extent::line(super::KERNEL_WORKGROUP_SIZE));
		let mut program = link();
		crate::shader::besl::backends::validate_stage(settings.stage, "environment", &program).unwrap();
		let main = program.get_main().unwrap();
		glsl::Generator::new(&mut program).generate(&settings, &main).unwrap();
		let mut program = link();
		let main = program.get_main().unwrap();
		hlsl::Generator::new(&mut program).generate(&settings, &main).unwrap();
		msl::Generator::new(&mut link()).generate_program(&settings).unwrap();

		let program = link();
		let executable = ExecutableProgram::compile(&program).unwrap();
		let mut push_constant = executable.push_constant_buffer();
		let ranges = (0..IBL_PREFILTERED_SPECULAR_MIP_COUNT as usize)
			.map(|level| layout.specular_range(level))
			.chain([layout.diffuse_range()]);
		for (dispatch, range) in bake_dispatches(layout, level_count).zip(ranges) {
			for (name, value) in [
				("source_width", Value::U32(dispatch.source_width)),
				("source_height", Value::U32(dispatch.source_height)),
				("source_level_count", Value::U32(dispatch.source_level_count)),
				("output_face_size", Value::U32(dispatch.output_face_size)),
				("output_y_offset", Value::U32(dispatch.output_y_offset)),
				("mode", Value::U32(dispatch.mode)),
				("roughness", Value::F32(dispatch.roughness)),
				("source_row_angle_step", Value::F32(dispatch.source_row_angle_step)),
				("source_solid_angle_scale", Value::F32(dispatch.source_solid_angle_scale)),
			] {
				push_constant.write(name, value).unwrap();
			}
			for (index, offsets) in dispatch.source_level_y_offsets.into_iter().enumerate() {
				push_constant
					.write(format!("source_level_y_offsets{index}").as_str(), Value::Vec4U(offsets))
					.unwrap();
			}

			let face_size = dispatch.output_face_size;
			let texel_count = face_size * face_size * CUBE_FACE_COUNT as u32;
			for output_index in (0..texel_count).step_by((texel_count / 9).max(1) as usize) {
				let mut descriptors = executable.bindings();
				descriptors.bind_texture(ResourceSlot::new(0), &mut source_atlas);
				descriptors.bind_image(ResourceSlot::new(1), &mut output_atlas);
				descriptors.bind_push_constant(&mut push_constant);
				let config = ExecutionConfig {
					instruction_limit: 100_000_000,
					..ExecutionConfig::default()
				};
				let lane = Lane {
					thread_id: [output_index, 0],
					..Lane::default()
				};
				executable.run_lane(&mut descriptors, &config, lane).unwrap();

				// Faces stack vertically in both the output atlas and the CPU stream.
				let coordinate = [output_index % face_size, dispatch.output_y_offset + output_index / face_size];
				let baked = output_atlas.fetch(coordinate).unwrap();
				let offset = range.start + output_index as usize * BYTES_PER_RGBA16F_PIXEL;
				for channel in 0..3 {
					let bytes = &expected.data[offset + channel * 2..][..2];
					let reference = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
					assert!(
						(baked[channel] - reference).abs() <= 0.02 * reference.abs() + 0.002,
						"Mode {} texel {output_index} channel {channel}: the kernel baked {}, the CPU {reference}",
						dispatch.mode,
						baked[channel]
					);
				}
			}
		}
	}

	use std::{
		alloc::Global,
		sync::{
			Arc,
			atomic::{AtomicBool, Ordering},
		},
	};

	use exr::prelude::f16;

	use super::{
		BYTES_PER_RGBA16F_PIXEL, CUBE_FACE_COUNT, CubemapIBLLayout, ENVIRONMENT_KERNEL, Extent, GPUIBLBakeError,
		GpuWorkerError, IBL_PREFILTERED_SPECULAR_MIP_COUNT, atlas_byte_size, bake_dispatches, output_atlas_extent,
		source_atlas_layout, write_source_atlas, write_source_level,
	};
	use crate::processing::ibl::cpu::{bake_image_ibl_in, build_source_mips, decode_source_radiance};
}

use std::{alloc::Global, error::Error, fmt};

use exr::prelude::f16;
use ghi::{
	submission::command_buffer::{
		BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommandBufferRecording as _, CommonCommandBufferMode as _,
		ComputeRecording as _, TransferRecording as _,
	},
	context::{Context as _, ContextCreate as _},
	device::Device as _,
	submission::queue::Queue as _,
};
use utils::Extent;

use super::cpu::{
	BYTES_PER_RGBA16F_PIXEL, BakedImageIBL, CUBE_FACE_COUNT, CubemapIBLLayout, DIFFUSE_CUBE_FACE_SIZE, IBLBakeError, Radiance,
	decode_source_pixel, downsample_source_mip, downsample_source_pixel, fill_row_solid_angles, write_sanitized_source,
};
use crate::{
	processing::gpu_worker::{
		ComputeKernel, GpuProcessor, GpuWorkerError, OUTPUT_SLOT, OwnedContext, SOURCE_SLOT,
		create_besl_compute_kernel, create_context,
	},
	resources::{image::IBL_PREFILTERED_SPECULAR_MIP_COUNT, image::mips::mip_extents},
};
