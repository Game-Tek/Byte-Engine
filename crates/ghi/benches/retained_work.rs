//! Measures repeated public GHI workflows on the same native backend as the rendering tests.
//! See `benches/README.md` for timing boundaries and comparison guidance.

use divan::Bencher;
use ghi::{
	context::{Context as _, ContextCreate as _},
	implementation::{Context, Device, Instance},
	submission::queue::{FrameRequest, Queue as _, QueueExecution as _},
	*,
};

#[path = "retained_work/raster.rs"]
mod raster;
#[path = "retained_work/shared_sets.rs"]
mod shared_sets;

// Count transient Rust allocations along with time; native driver allocations are outside this allocator.
// ALLOW: A global allocator must be a `static`: Rust installs it by its fixed address, so no owner can hold it.
#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
	divan::main();
}

/// Creates the native raster setup used by the GPU tests, with validation opt-in for smoke runs.
/// Bind this tuple in order so the context drops before the device and instance.
fn setup() -> (Instance, Device, Context, QueueHandle) {
	let features = ghi::device::Features::new().validation(std::env::var_os("GHI_BENCH_VALIDATION").is_some());
	let mut instance = Instance::new(features).expect(
		"Failed to create the benchmark instance. The most likely cause is that the native GPU backend is unavailable.",
	);
	let mut queue = None;
	let device = instance
		.create_device(
			features,
			&mut [(QueueSelection::new(ghi::types::WorkloadTypes::RASTER), &mut queue)],
		)
		.expect("Failed to create the benchmark device. The most likely cause is unavailable raster queue support.");
	let mut context = ghi::device::Device::create_context(&device)
		.expect("Failed to create the benchmark context. The most likely cause is unavailable backend command support.");
	context.set_frames_in_flight(2);
	(instance, device, context, queue.unwrap())
}

/// Compiles `source` for the active backend and creates a `stage` shader that binds `sets`.
fn shader(
	context: &mut Context,
	source: ghi::resources::shader::ShaderSource,
	stage: ShaderTypes,
	sets: impl IntoIterator<Item = ghi::ShaderDescriptorSet>,
) -> ShaderHandle {
	let compiled = ghi::resources::shader::compile("benchmark shader", source)
		.expect("Failed to compile a benchmark shader. The most likely cause is invalid native shader source.");
	context
		.create_shader(None, compiled.as_source(), stage, sets)
		.expect("Failed to create a benchmark shader. The most likely cause is unsupported shader code or resources.")
}

/// Warms both frame slots, then measures completed iterations with all fixture setup excluded.
fn measure(bencher: Bencher, mut iteration: impl FnMut()) {
	for _ in 0..32 {
		iteration();
	}
	bencher.bench_local(iteration);
}
