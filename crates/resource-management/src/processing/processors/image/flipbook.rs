//! Parallel and pipelined GPU/CPU orchestration for baking flipbook frame sequences into layered BC7SRGB images.

use std::{
	alloc::Allocator,
	sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

use utils::Extent;

use super::{ProcessedImage, layered_streams, stored_levels};
use crate::{
	StreamDescription,
	asset::handler::LoadErrors,
	processing::processors::flipbook::prepare_frame_from,
	resources::image::{
		Image,
		mips::{MipGenerator, encode_mip_chain_cpu},
	},
	types::{Formats, Gamma},
};

/// Pixel layout of a decoded flipbook frame written into a staging buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FramePixels {
	/// Straight-alpha sRGB RGBA8; needs linear-light premultiplication.
	Rgba8,
	/// Already-opaque sRGB RGBA8 (such as JPEG or RGB PNG); skips premultiplication when unscaled.
	OpaqueRgba8,
	/// Straight-alpha sRGB BGRA8 (macOS AVFoundation).
	#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
	Bgra8,
	/// Opaque sRGB BGRX8 (Windows Media Foundation); ignore alpha byte and treat as 255.
	#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
	Bgrx8,
}

impl FramePixels {
	fn swizzle_bgra(self) -> bool {
		matches!(self, Self::Bgra8 | Self::Bgrx8)
	}

	fn force_opaque(self) -> bool {
		matches!(self, Self::Bgrx8)
	}

	fn skips_prepare(self, src_extent: Extent, output_extent: Extent) -> bool {
		self == Self::OpaqueRgba8 && src_extent == output_extent
	}

	#[cfg(feature = "gpu-mips")]
	fn into_gpu_prepare(self, src_extent: Extent, output_extent: Extent) -> Option<crate::resources::image::mips::gpu::FramePrepare> {
		if self.skips_prepare(src_extent, output_extent) {
			None
		} else {
			Some(crate::resources::image::mips::gpu::FramePrepare {
				src_width: src_extent.width(),
				src_height: src_extent.height(),
				swizzle_bgra: self.swizzle_bgra(),
				force_opaque: self.force_opaque(),
			})
		}
	}
}

/// The next output step produced by a sequential flipbook frame source.
pub(crate) enum SequentialFlipbookFrame {
	/// A new unique frame was written into the staging buffer.
	Decoded(FramePixels),
	/// Repeat the most recently decoded frame without re-uploading or re-encoding it.
	RepeatLast,
	/// No more output frames remain.
	End,
}

/// Distinguishes caller-owned frame decode errors from image processor failures in flipbook baking.
pub(crate) enum FlipbookBakeError<E> {
	Decode(E),
	Process(LoadErrors),
}

/// Decodes, prepares, mip-filters, and BC7-compresses `unique_count` independent frames in parallel across CPU cores
/// and the async GPU ring, then interleaves mip levels in `frame_order`.
pub(super) async fn process_parallel<A, E>(
	mips: &MipGenerator,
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
	if unique_count == 0 || frame_order.is_empty() {
		return Err(FlipbookBakeError::Process(LoadErrors::FailedToProcess));
	}
	let (layer_streams, chain_size) =
		stored_levels(Formats::BC7SRGB, output_extent, true).ok_or(FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;

	#[cfg(not(feature = "gpu-mips"))]
	let _ = mips;
	#[cfg(feature = "gpu-mips")]
	if let MipGenerator::Gpu(generator) = mips {
		match process_parallel_gpu(generator, src_extent, output_extent, unique_count, chain_size, &decode_into).await {
			Ok(chains) => {
				return assemble_layers(output_extent, layer_streams, &chains, frame_order, allocator)
					.map_err(FlipbookBakeError::Process);
			}
			Err(FlipbookBakeError::Decode(error)) => return Err(FlipbookBakeError::Decode(error)),
			Err(FlipbookBakeError::Process(_)) => {}
		}
	}

	let chains = process_parallel_cpu(src_extent, output_extent, unique_count, chain_size, &decode_into)?;
	assemble_layers(output_extent, layer_streams, &chains, frame_order, allocator).map_err(FlipbookBakeError::Process)
}

/// Pulls frames sequentially while overlapping decode with the async GPU ring, deduplicating repeated frames.
pub(super) async fn process_sequential<A, E>(
	mips: &MipGenerator,
	src_extent: Extent,
	output_extent: Extent,
	allocator: A,
	mut next_frame: impl FnMut(&mut [u8], usize) -> Result<SequentialFlipbookFrame, E>,
) -> Result<ProcessedImage<A>, FlipbookBakeError<E>>
where
	A: Allocator + Clone,
{
	let (layer_streams, chain_size) =
		stored_levels(Formats::BC7SRGB, output_extent, true).ok_or(FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;

	#[cfg(not(feature = "gpu-mips"))]
	let _ = mips;
	#[cfg(feature = "gpu-mips")]
	if let MipGenerator::Gpu(generator) = mips
		&& let Ok(first_lease) = generator.acquire_upload(src_extent.width(), src_extent.height()).await
	{
		let (chains, frame_order) = process_sequential_gpu(
			generator,
			first_lease,
			src_extent,
			output_extent,
			chain_size,
			&mut next_frame,
		)
		.await?;
		return assemble_layers(output_extent, layer_streams, &chains, &frame_order, allocator)
			.map_err(FlipbookBakeError::Process);
	}

	let (chains, frame_order) = process_sequential_cpu(src_extent, output_extent, chain_size, &mut next_frame)?;
	assemble_layers(output_extent, layer_streams, &chains, &frame_order, allocator).map_err(FlipbookBakeError::Process)
}

/// Runs `work` for every index in `0..count` across available CPU cores using dynamic work stealing, stopping early on
/// the first error and returning results ordered by index.
fn run_parallel_frames<T, S, E>(
	count: usize,
	init_worker: impl Fn() -> S + Sync,
	work: impl Fn(usize, &mut S) -> Result<T, FlipbookBakeError<E>> + Sync,
) -> Result<Vec<T>, FlipbookBakeError<E>>
where
	T: Send,
	E: Send,
{
	let workers = std::thread::available_parallelism()
		.map_or(1, std::num::NonZeroUsize::get)
		.min(count);
	let next_index = AtomicUsize::new(0);
	let abort = AtomicBool::new(false);

	let worker_results = std::thread::scope(|scope| {
		let handles: Vec<_> = (0..workers)
			.map(|_| {
				scope.spawn(|| {
					let mut state = init_worker();
					let mut produced = Vec::new();
					while !abort.load(Ordering::Relaxed) {
						let index = next_index.fetch_add(1, Ordering::Relaxed);
						if index >= count {
							break;
						}
						match work(index, &mut state) {
							Ok(item) => produced.push((index, item)),
							Err(error) => {
								abort.store(true, Ordering::Relaxed);
								return Err(error);
							}
						}
					}
					Ok(produced)
				})
			})
			.collect();
		handles
			.into_iter()
			.map(|handle| handle.join().expect("Flipbook worker thread panicked"))
			.collect::<Vec<_>>()
	});

	let mut ordered: Vec<Option<T>> = (0..count).map(|_| None).collect();
	let mut first_error = None;
	for result in worker_results {
		match result {
			Ok(produced) => {
				for (index, item) in produced {
					ordered[index] = Some(item);
				}
			}
			Err(error) => {
				// Preserve caller decode errors ahead of secondary processor errors.
				if matches!(error, FlipbookBakeError::Decode(_)) || first_error.is_none() {
					first_error = Some(error);
				}
			}
		}
	}
	if let Some(error) = first_error {
		return Err(error);
	}
	ordered
		.into_iter()
		.map(|item| item.ok_or(FlipbookBakeError::Process(LoadErrors::FailedToProcess)))
		.collect()
}

/// Awaits every submitted GPU mip-chain reply and validates its encoded byte size.
#[cfg(feature = "gpu-mips")]
async fn collect_gpu_chains<E>(
	receivers: Vec<utils::r#async::oneshot::Receiver<Result<Vec<u8>, crate::resources::image::mips::gpu::GPUMipError>>>,
	expected_chain_size: usize,
) -> Result<Vec<Vec<u8>>, FlipbookBakeError<E>> {
	let mut chains = Vec::with_capacity(receivers.len());
	for receiver in receivers {
		let bytes = receiver
			.await
			.map_err(|_| FlipbookBakeError::Process(LoadErrors::FailedToProcess))?
			.map_err(|_| FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
		if bytes.len() != expected_chain_size {
			return Err(FlipbookBakeError::Process(LoadErrors::FailedToProcess));
		}
		chains.push(bytes);
	}
	Ok(chains)
}

#[cfg(feature = "gpu-mips")]
async fn process_parallel_gpu<E: Send>(
	generator: &crate::resources::image::mips::gpu::MaterialMipGenerator,
	src_extent: Extent,
	output_extent: Extent,
	unique_count: usize,
	expected_chain_size: usize,
	decode_into: &(impl Fn(usize, &mut [u8], usize) -> Result<FramePixels, E> + Sync),
) -> Result<Vec<Vec<u8>>, FlipbookBakeError<E>> {
	let receivers = run_parallel_frames(
		unique_count,
		|| (),
		|index, ()| {
			let mut lease = generator
				.acquire_upload_blocking(src_extent.width(), src_extent.height())
				.map_err(|_| FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
			let stride = lease.row_pitch();
			let pixels = decode_into(index, lease.bytes_mut(), stride).map_err(FlipbookBakeError::Decode)?;
			generator
				.submit_prepared_nonblocking(
					lease,
					pixels.into_gpu_prepare(src_extent, output_extent),
					output_extent.width(),
					output_extent.height(),
					Formats::BC7SRGB,
					Gamma::SRGB,
					None,
				)
				.map_err(|_| FlipbookBakeError::Process(LoadErrors::FailedToProcess))
		},
	);
	generator.flush();
	collect_gpu_chains(receivers?, expected_chain_size).await
}

fn process_parallel_cpu<E: Send>(
	src_extent: Extent,
	output_extent: Extent,
	unique_count: usize,
	expected_chain_size: usize,
	decode_into: &(impl Fn(usize, &mut [u8], usize) -> Result<FramePixels, E> + Sync),
) -> Result<Vec<Vec<u8>>, FlipbookBakeError<E>> {
	let row_bytes = (src_extent.width() as usize)
		.checked_mul(4)
		.ok_or(FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
	let frame_bytes = row_bytes
		.checked_mul(src_extent.height() as usize)
		.ok_or(FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
	run_parallel_frames(
		unique_count,
		Vec::new,
		|index, scratch| {
			if scratch.len() < frame_bytes {
				scratch
					.try_reserve_exact(frame_bytes - scratch.len())
					.map_err(|_| FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
				scratch.resize(frame_bytes, 0);
			}
			let pixels = decode_into(index, &mut scratch[..frame_bytes], row_bytes).map_err(FlipbookBakeError::Decode)?;
			encode_frame_cpu(&scratch[..frame_bytes], row_bytes, src_extent, output_extent, pixels, expected_chain_size)
				.map_err(FlipbookBakeError::Process)
		},
	)
}

#[cfg(feature = "gpu-mips")]
async fn process_sequential_gpu<E>(
	generator: &crate::resources::image::mips::gpu::MaterialMipGenerator,
	first_lease: crate::resources::image::mips::gpu::UploadLease,
	src_extent: Extent,
	output_extent: Extent,
	expected_chain_size: usize,
	next_frame: &mut impl FnMut(&mut [u8], usize) -> Result<SequentialFlipbookFrame, E>,
) -> Result<(Vec<Vec<u8>>, Vec<usize>), FlipbookBakeError<E>> {
	let mut next_lease = Some(first_lease);
	let mut receivers = Vec::new();
	let mut frame_order = Vec::new();

	loop {
		let mut lease = match next_lease.take() {
			Some(lease) => lease,
			None => generator
				.acquire_upload(src_extent.width(), src_extent.height())
				.await
				.map_err(|_| FlipbookBakeError::Process(LoadErrors::FailedToProcess))?,
		};
		let stride = lease.row_pitch();
		match next_frame(lease.bytes_mut(), stride) {
			Ok(SequentialFlipbookFrame::End) => break,
			Ok(SequentialFlipbookFrame::RepeatLast) => {
				let last = receivers
					.len()
					.checked_sub(1)
					.ok_or(FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
				frame_order.push(last);
				next_lease = Some(lease);
			}
			Ok(SequentialFlipbookFrame::Decoded(pixels)) => {
				let receiver = generator
					.submit_prepared_nonblocking(
						lease,
						pixels.into_gpu_prepare(src_extent, output_extent),
						output_extent.width(),
						output_extent.height(),
						Formats::BC7SRGB,
						Gamma::SRGB,
						None,
					)
					.map_err(|_| FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
				frame_order.push(receivers.len());
				receivers.push(receiver);
			}
			Err(error) => return Err(FlipbookBakeError::Decode(error)),
		}
	}

	generator.flush();
	if frame_order.is_empty() {
		return Err(FlipbookBakeError::Process(LoadErrors::FailedToProcess));
	}
	Ok((collect_gpu_chains(receivers, expected_chain_size).await?, frame_order))
}

fn process_sequential_cpu<E>(
	src_extent: Extent,
	output_extent: Extent,
	expected_chain_size: usize,
	next_frame: &mut impl FnMut(&mut [u8], usize) -> Result<SequentialFlipbookFrame, E>,
) -> Result<(Vec<Vec<u8>>, Vec<usize>), FlipbookBakeError<E>> {
	let row_bytes = (src_extent.width() as usize)
		.checked_mul(4)
		.ok_or(FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
	let frame_bytes = row_bytes
		.checked_mul(src_extent.height() as usize)
		.ok_or(FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
	let mut scratch = Vec::new();
	scratch
		.try_reserve_exact(frame_bytes)
		.map_err(|_| FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
	scratch.resize(frame_bytes, 0);
	let mut chains = Vec::new();
	let mut frame_order = Vec::new();

	loop {
		match next_frame(&mut scratch, row_bytes) {
			Ok(SequentialFlipbookFrame::End) => break,
			Ok(SequentialFlipbookFrame::RepeatLast) => {
				let last = chains
					.len()
					.checked_sub(1)
					.ok_or(FlipbookBakeError::Process(LoadErrors::FailedToProcess))?;
				frame_order.push(last);
			}
			Ok(SequentialFlipbookFrame::Decoded(pixels)) => {
				let chain = encode_frame_cpu(&scratch, row_bytes, src_extent, output_extent, pixels, expected_chain_size)
					.map_err(FlipbookBakeError::Process)?;
				frame_order.push(chains.len());
				chains.push(chain);
			}
			Err(error) => return Err(FlipbookBakeError::Decode(error)),
		}
	}

	if frame_order.is_empty() {
		return Err(FlipbookBakeError::Process(LoadErrors::FailedToProcess));
	}
	Ok((chains, frame_order))
}

/// Prepares and encodes one flipbook frame's BC7SRGB mip chain on the CPU.
fn encode_frame_cpu(
	src: &[u8],
	src_stride: usize,
	src_extent: Extent,
	output_extent: Extent,
	pixels: FramePixels,
	expected_chain_size: usize,
) -> Result<Vec<u8>, LoadErrors> {
	let mut chain = vec![0u8; expected_chain_size];
	let prepared;
	let base = if pixels.skips_prepare(src_extent, output_extent) && src_stride == output_extent.width() as usize * 4 {
		src
	} else {
		prepared = prepare_frame_from(
			src,
			src_stride,
			src_extent,
			output_extent,
			pixels.swizzle_bgra(),
			pixels.force_opaque(),
			std::alloc::Global,
		);
		&prepared.data
	};
	encode_mip_chain_cpu(
		Formats::BC7SRGB,
		Gamma::SRGB,
		output_extent.width(),
		output_extent.height(),
		base,
		&mut chain,
		None,
	)
	.map_err(|_| LoadErrors::FailedToProcess)?;
	Ok(chain)
}

/// Interleaves per-unique-frame BC7SRGB chains into one layered flipbook image in `frame_order`.
fn assemble_layers<A: Allocator>(
	extent: Extent,
	layer_streams: Vec<StreamDescription>,
	unique_chains: &[Vec<u8>],
	frame_order: &[usize],
	allocator: A,
) -> Result<ProcessedImage<A>, LoadErrors> {
	let layer_count = frame_order.len();
	let array_layers = u32::try_from(layer_count).map_err(|_| LoadErrors::FailedToProcess)?;
	let streams = layered_streams(&layer_streams, layer_count);
	let size = streams.last().map_or(0, |stream| stream.offset() + stream.size());
	let mut data = Vec::with_capacity_in(size, allocator);
	for level in &layer_streams {
		let range = level.offset()..level.offset() + level.size();
		for &unique_index in frame_order {
			data.extend_from_slice(&unique_chains[unique_index][range.clone()]);
		}
	}
	let image = Image {
		format: Formats::BC7SRGB,
		extent: extent.as_array(),
		array_layers,
		gamma: Gamma::SRGB,
		mip_count: layer_streams.len() as u32,
		cpu_readable: false,
		ibl: None,
		photometry: None,
	};
	Ok(ProcessedImage { image, streams, data })
}
