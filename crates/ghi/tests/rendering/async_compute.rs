//! Exercises multi-queue [`ghi::Context::execute_frame`] handoffs, hazard detection, and automatic cross-frame ordering.

use super::common::buffer_contents;
use super::*;

/// Verifies explicit `Graphics -> Compute -> Graphics` handoffs via [`BatchToken`] alongside independent concurrent
/// batches on both queues.
pub(super) fn execute_frame_orders_graphics_to_compute_to_graphics_handoff(
	context: &mut impl ghi::context::Context,
	graphics_queue: QueueHandle,
	compute_queue: QueueHandle,
) {
	let seed_a = context.build_buffer_with::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource)
			.name("Seed A")
			.host_access(HostAccess::Write)
			.copies(Copies::One),
		|buffer| *buffer = [11, 22, 33, 44],
	);
	let seed_b = context.build_buffer_with::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource)
			.name("Seed B")
			.host_access(HostAccess::Write)
			.copies(Copies::One),
		|buffer| *buffer = [55, 66, 77, 88],
	);
	let mid_a = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource | Uses::TransferDestination)
			.name("Mid A")
			.copies(Copies::One),
	);
	let mid_a2 = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource | Uses::TransferDestination)
			.name("Mid A2")
			.copies(Copies::One),
	);
	let mid_b = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource | Uses::TransferDestination)
			.name("Mid B")
			.copies(Copies::One),
	);
	let out_a = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination)
			.name("Out A")
			.host_access(HostAccess::Read)
			.copies(Copies::One),
	);
	let out_b = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination)
			.name("Out B")
			.host_access(HostAccess::Read)
			.copies(Copies::One),
	);

	let sync = context.create_synchronizer(Some("Async Handoff"), true);
	let bytes = size_of::<[u32; 4]>();

	context.execute_frame(FrameRequest::new(0, sync), graphics_queue, |plan| {
		// Concurrent independent roots on Graphics and Compute must both succeed without false hazards.
		let g0 = plan.graphics(graphics_queue, Some("G0 Copy A"), &[], &[], |c| {
			c.copy_buffers(&[BufferCopyDescriptor::new(seed_a.into(), 0, mid_a.into(), 0, bytes)]);
		});
		let c0 = plan.compute(compute_queue, Some("C0 Copy B"), &[], |c| {
			c.copy_buffers(&[BufferCopyDescriptor::new(seed_b.into(), 0, mid_b.into(), 0, bytes)]);
		});
		// Compute consumes Graphics output, then Graphics consumes both Compute outputs.
		let c1 = plan.compute(compute_queue, Some("C1 Relay A"), &[g0], |c| {
			c.copy_buffers(&[BufferCopyDescriptor::new(mid_a.into(), 0, mid_a2.into(), 0, bytes)]);
		});
		plan.graphics(graphics_queue, Some("G1 Readback"), &[c0, c1], &[], |c| {
			c.copy_buffers(&[
				BufferCopyDescriptor::new(mid_a2.into(), 0, out_a.into(), 0, bytes),
				BufferCopyDescriptor::new(mid_b.into(), 0, out_b.into(), 0, bytes),
			]);
		});
		[]
	});

	context.wait_for_synchronizer(sync);
	assert!(!context.has_errors());
	assert_eq!(*buffer_contents(context, out_a), [11, 22, 33, 44]);
	assert_eq!(*buffer_contents(context, out_b), [55, 66, 77, 88]);
	context.wait();
}

/// Verifies that writing and reading the same resource on two concurrent queues without a [`BatchToken`] wait edge
/// panics loudly instead of silently racing on the GPU.
pub(super) fn execute_frame_rejects_unordered_cross_queue_write_hazard(
	context: &mut impl ghi::context::Context,
	graphics_queue: QueueHandle,
	compute_queue: QueueHandle,
) {
	let shared = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource | Uses::TransferDestination)
			.name("Shared Hazard Buffer")
			.copies(Copies::One),
	);
	let sink = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination)
			.name("Sink Buffer")
			.copies(Copies::One),
	);
	let sync = context.create_synchronizer(Some("Hazard Check"), true);

	context.execute_frame(FrameRequest::new(0, sync), graphics_queue, |plan| {
		plan.graphics(graphics_queue, Some("G Write Shared"), &[], &[], |c| {
			c.clear_buffers(&[shared.into()]);
		});
		// Missing `BatchToken` wait on the graphics writer above must fail hazard validation.
		plan.compute(compute_queue, Some("C Read Shared"), &[], |c| {
			c.copy_buffers(&[BufferCopyDescriptor::new(shared.into(), 0, sink.into(), 0, size_of::<[u32; 4]>())]);
		});
		[]
	});
}

/// Verifies that a resource written by Graphics in frame `N` and read by Compute in frame `N + 1` with no caller-supplied
/// cross-frame sync token is ordered automatically by GHI.
pub(super) fn execute_frame_orders_cross_frame_resource_handoff_automatically(
	context: &mut impl ghi::context::Context,
	graphics_queue: QueueHandle,
	compute_queue: QueueHandle,
) {
	let seeds = [
		context.build_buffer_with::<[u32; 4]>(
			ghi::resources::buffer::Builder::new(Uses::TransferSource)
				.name("Cross-Frame Seed 0")
				.host_access(HostAccess::Write)
				.copies(Copies::One),
			|buffer| *buffer = [100, 101, 102, 103],
		),
		context.build_buffer_with::<[u32; 4]>(
			ghi::resources::buffer::Builder::new(Uses::TransferSource)
				.name("Cross-Frame Seed 1")
				.host_access(HostAccess::Write)
				.copies(Copies::One),
			|buffer| *buffer = [200, 201, 202, 203],
		),
		context.build_buffer_with::<[u32; 4]>(
			ghi::resources::buffer::Builder::new(Uses::TransferSource)
				.name("Cross-Frame Seed 2")
				.host_access(HostAccess::Write)
				.copies(Copies::One),
			|buffer| *buffer = [300, 301, 302, 303],
		),
	];
	let shared = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource | Uses::TransferDestination)
			.name("Cross-Frame Shared")
			.copies(Copies::One),
	);
	let readbacks = std::array::from_fn::<_, 3, _>(|index| {
		context.build_buffer::<[u32; 4]>(
			ghi::resources::buffer::Builder::new(Uses::TransferDestination)
				.name(&format!("Cross-Frame Out {index}"))
				.host_access(HostAccess::Read)
				.copies(Copies::One),
		)
	});

	let sync = context.create_synchronizer(Some("Cross-Frame Sync"), true);
	let bytes = size_of::<[u32; 4]>();

	// Frame 0: Graphics writes seed 0 into `shared`.
	// Frame 1: Compute reads `shared` into readback 0 (waits: &[]), then Graphics overwrites `shared` with seed 1.
	// Frame 2: Compute reads `shared` into readback 1 (waits: &[]), then Graphics overwrites `shared` with seed 2.
	// Frame 3: Compute reads `shared` into readback 2 (waits: &[]).
	for frame_index in 0..4u64 {
		context.execute_frame(FrameRequest::new(frame_index, sync), graphics_queue, |plan| {
			let compute_read = if frame_index > 0 {
				let out = readbacks[(frame_index - 1) as usize];
				Some(plan.compute(compute_queue, Some("C Read Prior Frame"), &[], |c| {
					c.copy_buffers(&[BufferCopyDescriptor::new(shared.into(), 0, out.into(), 0, bytes)]);
				}))
			} else {
				None
			};
			if (frame_index as usize) < seeds.len() {
				let seed = seeds[frame_index as usize];
				plan.graphics(
					graphics_queue,
					Some("G Write Next Frame"),
					compute_read.as_slice(),
					&[],
					|c| {
						c.copy_buffers(&[BufferCopyDescriptor::new(seed.into(), 0, shared.into(), 0, bytes)]);
					},
				);
			}
			[]
		});
	}

	context.wait_for_synchronizer(sync);
	assert!(!context.has_errors());
	assert_eq!(*buffer_contents(context, readbacks[0]), [100, 101, 102, 103]);
	assert_eq!(*buffer_contents(context, readbacks[1]), [200, 201, 202, 203]);
	assert_eq!(*buffer_contents(context, readbacks[2]), [300, 301, 302, 303]);
	context.wait();
}

/// Verifies that concurrent batches may write many separate ranges of one buffer.
///
/// Compute and a second Graphics batch write disjoint ranges at once, and the last Graphics batch waits for Compute.
/// Compute must not wait for the Graphics ranges: they only signal with the last Graphics batch, so the frame would
/// deadlock until the GPU times out.
pub(super) fn execute_frame_overlaps_batches_that_write_separate_ranges_of_one_buffer(
	context: &mut impl ghi::context::Context,
	graphics_queue: QueueHandle,
	compute_queue: QueueHandle,
) {
	const WORD: usize = size_of::<u32>();
	// Far more ranges than a backend is likely to track one by one.
	const RANGES: usize = 64;
	let seed = context.build_buffer_with::<[u32; RANGES]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource)
			.name("Range Seed")
			.host_access(HostAccess::Write)
			.copies(Copies::One),
		|buffer| *buffer = std::array::from_fn(|index| index as u32 + 1),
	);
	let shared = context.build_buffer::<[u32; RANGES]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource | Uses::TransferDestination)
			.name("Range Shared")
			.copies(Copies::One),
	);
	let out = context.build_buffer::<[u32; RANGES]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination)
			.name("Range Out")
			.host_access(HostAccess::Read)
			.copies(Copies::One),
	);
	// Copies the seed words `range` names one at a time, so each is a range of its own.
	let words = |range: std::ops::Range<usize>| {
		range
			.map(|word| BufferCopyDescriptor::new(seed.into(), word * WORD, shared.into(), word * WORD, WORD))
			.collect::<Vec<_>>()
	};
	let sync = context.create_synchronizer(Some("Range Sync"), true);
	let start = std::time::Instant::now();

	for frame_index in 0..3u64 {
		context.execute_frame(FrameRequest::new(frame_index, sync), graphics_queue, |plan| {
			let first = plan.graphics(graphics_queue, Some("G0 First Range"), &[], &[], |c| c.copy_buffers(&words(0..1)));
			plan.graphics(graphics_queue, Some("G1 Many Ranges"), &[], &[], |c| {
				c.copy_buffers(&words(2..RANGES));
			});
			let compute = plan.compute(compute_queue, Some("C0 Own Range"), &[first], |c| c.copy_buffers(&words(1..2)));
			plan.graphics(graphics_queue, Some("G2 Readback"), &[compute], &[], |c| {
				c.copy_buffers(&[BufferCopyDescriptor::new(shared.into(), 0, out.into(), 0, RANGES * WORD)]);
			});
			[]
		});
	}

	context.wait_for_synchronizer(sync);
	// Metal may give up on a deadlocked wait after about five seconds without an error, so only the time shows it. The
	// copies themselves take milliseconds.
	let elapsed = start.elapsed();
	assert!(
		elapsed < std::time::Duration::from_secs(3),
		"Three small frames took {elapsed:?}. The most likely cause is two queues waiting for each other until the GPU timed out."
	);
	assert!(!context.has_errors());
	assert_eq!(*buffer_contents(context, out), std::array::from_fn(|index| index as u32 + 1));
	context.wait();
}

/// The final graphics pass can read the submitted scene even when it was produced on the compute queue.
/// Skipping composition must also retire the scene before its frame slot is reused.
#[cfg(target_os = "macos")]
pub(super) fn compose_after_scene_submission(context: &mut BackendContext, graphics: QueueHandle, compute: QueueHandle) {
	let seed = context.build_buffer_with::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource)
			.host_access(HostAccess::Write)
			.copies(Copies::One),
		|buffer| *buffer = [3, 5, 7, 11],
	);
	let scene = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource | Uses::TransferDestination).copies(Copies::One),
	);
	let output = context.build_buffer::<[u32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination)
			.host_access(HostAccess::Read)
			.copies(Copies::One),
	);
	let sync = context.create_synchronizer(Some("Scene and composition"), true);
	let bytes = size_of::<[u32; 4]>();
	for index in 0..4 {
		context.execute_frame(FrameRequest::new(index, sync), graphics, |plan| {
			plan.compute(compute, Some("Scene"), &[], |c| {
				c.copy_buffers(&[BufferCopyDescriptor::new(seed.into(), 0, scene.into(), 0, bytes)]);
			});
			plan.submit_scene();
			if index == 3 {
				plan.graphics(graphics, Some("Compose"), &[], &[], |c| {
					c.copy_buffers(&[BufferCopyDescriptor::new(scene.into(), 0, output.into(), 0, bytes)]);
				});
			}
			[]
		});
	}
	context.wait_for_synchronizer(sync);
	assert_eq!(*buffer_contents(context, output), [3, 5, 7, 11]);
	assert!(!context.has_errors());
	context.wait();
}
