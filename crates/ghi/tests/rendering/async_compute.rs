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
