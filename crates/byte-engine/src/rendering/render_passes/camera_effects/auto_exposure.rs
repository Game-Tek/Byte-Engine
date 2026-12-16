//! Auto exposure: a GPU meter that adapts the exposure of each sink whose camera asks for it, with
//! [`crate::rendering::Camera::with_auto_exposure`], to the light the camera sees.
//!
//! Two compute dispatches meter the scene-linear `main`: `auto_exposure/histogram.besl` counts samples into an EV100
//! histogram, and `auto_exposure/adapt.besl` turns it into an adapted exposure that stays on the GPU between frames.
//! Each frame copies that state into a readback buffer, and once the frame completes, the pass hands the exposure
//! back to the renderer through [`PassHints::metered_exposure`], which sets it on the sink's next frames. Every pass that
//! writes or reads scene light keeps reading the sink's exposure scale as before. The rules are specified under
//! [Auto exposure](/docs/reference/rendering#auto-exposure); the design is described in
//! [Auto exposure](/docs/develop/rendering/auto-exposure). Install it with
//! `crate::application::graphics::GraphicsApplication::setup_auto_exposure_render_pass`.

use ghi::context::ContextCreate as _;
use ghi::submission::command_buffer::CommonCommandBufferMode as _;
use ghi::submission::frame::Frame as _;
use utils::Extent;

use crate::{
	core::Entity,
	rendering::{
		AutoExposure, Sink,
		render_pass::{PassHints, RenderFeature, RenderPass, RenderPassBuilder, RenderPassReturn, simple_compute},
	},
};

/// The number of histogram bins, as `auto_exposure/layouts/meter.besl` spells `AUTO_EXPOSURE_BINS`.
const HISTOGRAM_BINS: u32 = 64;

/// The `AutoExposureShaderData` struct mirrors `AutoExposureParameters` in `auto_exposure/layouts/meter.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct AutoExposureShaderData {
	inverse_exposure: f32,
	bin_scale: f32,
	bin_offset: f32,
	first_bin_ev: f32,
	bin_width: f32,
	low_fraction: f32,
	high_fraction: f32,
	min_ev: f32,
	max_ev: f32,
	rate_up: f32,
	rate_down: f32,
	compensation_scale: f32,
	reset: u32,
	generation: u32,
}

/// The `MeterState` struct mirrors `AutoExposureState` in `auto_exposure/layouts/meter.besl`: what the meter keeps on
/// the GPU between frames, and what the CPU reads back.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct MeterState {
	ev: f32,
	exposure_scale: f32,
	valid: u32,
	generation: u32,
}

/// One frame of the meter: what changes from frame to frame besides the settings.
#[derive(Clone, Copy, Debug)]
struct MeterFrame {
	/// The exposure scale this frame writes scene light with.
	exposure_scale: f32,
	/// The time since the previous frame, in seconds.
	interval: f32,
	/// Whether the adapted EV100 snaps to the target instead of moving toward it.
	reset: bool,
	generation: u32,
}

/// Builds the meter's constants, folding everything that is the same for every sample or bin into them.
fn auto_exposure_shader_data(settings: &AutoExposure, meter: MeterFrame) -> AutoExposureShaderData {
	let range = settings.histogram_max_ev100 - settings.histogram_min_ev100;
	let bins = HISTOGRAM_BINS as f32;
	let bin_width = range / bins;
	// A sample's bin is (EV100 - min) / width, and EV100 = log2(L) + log2(100 / 12.5) = log2(L) + 3.
	let bin_scale = 1.0 / bin_width;
	let bin_offset = (3.0 - settings.histogram_min_ev100) * bin_scale;
	// Each rate is how much of the way to the target one frame of `interval` seconds covers.
	let rate = |speed: f32| 1.0 - (-meter.interval.max(0.0) * speed).exp();
	AutoExposureShaderData {
		inverse_exposure: 1.0 / meter.exposure_scale,
		bin_scale,
		bin_offset,
		first_bin_ev: settings.histogram_min_ev100 + 0.5 * bin_width,
		bin_width,
		low_fraction: settings.low_percent / 100.0,
		high_fraction: settings.high_percent / 100.0,
		min_ev: settings.min_ev100,
		max_ev: settings.max_ev100,
		rate_up: rate(settings.speed_up),
		rate_down: rate(settings.speed_down),
		compensation_scale: settings.compensation.exp2() / 1.2,
		reset: u32::from(meter.reset),
		generation: meter.generation,
	}
}

/// The `AutoExposureMeter` struct registers the meter that adapts the exposure of every camera with an
/// [`AutoExposure`], so a scene's cameras opt in one by one while the application installs the meter once.
///
/// Register it with `crate::rendering::Renderer::add_render_pass`, or with
/// `crate::application::graphics::GraphicsApplication::setup_auto_exposure_render_pass`, after every pass that
/// writes scene light and before color correction and tone mapping. Each camera's own [`AutoExposure`] holds the
/// settings its sinks meter with.
pub struct AutoExposureMeter;

impl RenderFeature for AutoExposureMeter {
	type Pass = AutoExposurePass;

	fn name(&self) -> &'static str {
		"auto-exposure"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> AutoExposurePass {
		AutoExposurePass::new(builder)
	}
}

/// The `AutoExposurePass` struct meters one sink's scene light and adapts the sink's exposure to it, so a camera that
/// walks from a dark room into sunlight keeps the picture readable.
///
/// It meters only while the sink's camera has an [`AutoExposure`], reads `main`, and leaves it unchanged. The adapted
/// exposure reaches the sink through [`PassHints::metered_exposure`] a few frames after the GPU computes it. Toggle it
/// at runtime with `render.pass.auto-exposure`; while bypassed, every camera keeps its own exposure.
pub struct AutoExposurePass {
	parameters: ghi::BufferHandle<AutoExposureShaderData>,
	state: ghi::BufferHandle<MeterState>,
	/// The copy of `state` each frame takes, one per frame in flight, which the CPU reads once the frame completed.
	readback: ghi::BufferHandle<MeterState>,
	histogram_pass: simple_compute::Pass,
	adapt_pass: simple_compute::Pass,
	counters: [ghi::CounterHandle; 2],
	/// The exposure scale the last completed frame of this run metered, or `None` before the first one.
	metered: Option<f32>,
	/// Whether the next frame starts a new run, whose adapted exposure snaps to its target.
	restart: bool,
	/// The run the meter is in. Readbacks of earlier runs are stale.
	generation: u32,
}

impl Entity for AutoExposurePass {}

impl AutoExposurePass {
	/// Creates the meter of the sink whose graph `builder` builds, reading its `main`.
	pub fn new(builder: &mut RenderPassBuilder) -> Self {
		let scene = builder.read_from("main");
		let parameters = builder.create_parameters("Auto Exposure Parameters");
		let histogram_pipeline = builder.compute_pipeline(
			"Auto Exposure Histogram",
			"byte_engine/rendering/auto_exposure/histogram.pipeline",
		);
		let adapt_pipeline =
			builder.compute_pipeline("Auto Exposure Adapt", "byte_engine/rendering/auto_exposure/adapt.pipeline");
		let counters = ["auto-exposure-histogram", "auto-exposure-adapt"].map(|name| builder.create_gpu_counter(name));

		let context = builder.context();
		// The histogram and the state live only on the GPU and start zeroed: an empty histogram and no adapted value.
		let histogram: ghi::BufferHandle<[u32; HISTOGRAM_BINS as usize]> =
			context.build_buffer(ghi::resources::buffer::Builder::new(ghi::Uses::Storage).name("Auto Exposure Histogram"));
		let state = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage | ghi::Uses::TransferSource).name("Auto Exposure State"),
		);
		let readback = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::TransferDestination)
				.name("Auto Exposure Readback")
				.host_access(ghi::HostAccess::Read)
				.copies(ghi::Copies::PerFrame),
		);
		let sampler = context.build_sampler(ghi::resources::sampler::Builder::new());

		let histogram_pass = histogram_pipeline.bind(
			"Auto Exposure Histogram Descriptor Set",
			&[
				simple_compute::Resource::combined_image_sampler("scene", scene, sampler, ghi::Layouts::Read),
				simple_compute::Resource::buffer("parameters", parameters),
				simple_compute::Resource::buffer("histogram", histogram),
			],
		);
		let adapt_pass = adapt_pipeline.bind(
			"Auto Exposure Adapt Descriptor Set",
			&[
				simple_compute::Resource::buffer("parameters", parameters),
				simple_compute::Resource::buffer("histogram", histogram),
				simple_compute::Resource::buffer("state", state),
			],
		);

		Self {
			parameters,
			state,
			readback,
			histogram_pass,
			adapt_pass,
			counters,
			metered: None,
			restart: true,
			generation: 0,
		}
	}

	/// Ends the meter's run: it reports nothing, and the next frame it meters starts a new run that snaps to its target.
	fn stop(&mut self) {
		self.metered = None;
		if !self.restart {
			self.restart = true;
			self.generation = self.generation.wrapping_add(1);
		}
	}

	/// Takes the exposure scale a completed frame of this run metered, when the frame `frame` waited for had one.
	fn adopt_readback(&mut self, frame: &ghi::implementation::Frame) {
		let Some(state) = frame.read(self.readback) else {
			return;
		};
		// A readback copy keeps what it last received, so a copy from before a restart is stale.
		if state.valid == 1
			&& state.generation == self.generation
			&& state.exposure_scale.is_finite()
			&& state.exposure_scale > 0.0
		{
			self.metered = Some(state.exposure_scale);
		}
	}
}

impl RenderPass<AutoExposureMeter> for AutoExposurePass {
	fn prepare<'a>(
		&mut self,
		_feature: &mut AutoExposureMeter,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		// A camera that keeps its own exposure isn't metered, and one that starts adapting again starts afresh.
		let Some(settings) = sink.auto_exposure() else {
			self.stop();
			return None;
		};
		self.adopt_readback(frame);
		let histogram_pass = self.histogram_pass.ready(frame)?;
		let adapt_pass = self.adapt_pass.ready(frame)?;

		*frame.map(self.parameters) = auto_exposure_shader_data(
			&settings,
			MeterFrame {
				exposure_scale: sink.exposure_scale(),
				interval: sink.frame_interval().as_seconds_f32(),
				reset: self.restart || !sink.history_continues(),
				generation: self.generation,
			},
		);
		self.restart = false;

		// One lane for every second pixel on each axis.
		let extent = sink.extent();
		let samples = Extent::new(extent.width().div_ceil(2), extent.height().div_ceil(2), 1);
		let copy = ghi::BufferCopyDescriptor::new(self.state.into(), 0, self.readback.into(), 0, size_of::<MeterState>());
		let [histogram_counter, adapt_counter] = self.counters;

		Some(crate::rendering::render_pass::allocate_render_command(
			frame_allocator,
			move |command_buffer| {
				command_buffer.region(
					|label| label.write_str("Auto Exposure"),
					|command_buffer| {
						command_buffer.counter(histogram_counter, |command_buffer| {
							histogram_pass.record(command_buffer, samples)
						});
						command_buffer.counter(adapt_counter, |command_buffer| {
							adapt_pass.record(command_buffer, Extent::new(1, 1, 1))
						});
						ghi::submission::command_buffer::CommandBufferRecording::copy_buffers(command_buffer, &[copy]);
					},
				);
			},
		))
	}

	fn bypass<'a>(
		&mut self,
		_feature: &mut AutoExposureMeter,
		_frame: &mut ghi::implementation::Frame,
		_sink: &Sink,
		_frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		// The camera's exposure applies while bypassed, and the next enabled frame starts metering afresh.
		self.stop();
		None
	}

	fn hints(&self, _feature: &AutoExposureMeter) -> PassHints {
		PassHints {
			metered_exposure: self.metered,
			..PassHints::default()
		}
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::{Buffer, Texture, Value};

	use super::*;
	use crate::rendering::shaders::shader_vm_test::{compile_source, config};

	/// The histogram shader's workgroup side, as `histogram.besl.bead` declares it.
	const GROUP: u32 = 8;

	/// Writes `data` into the VM buffer `parameters`, member by member.
	fn write_parameters(parameters: &mut Buffer, data: &AutoExposureShaderData) {
		for (name, value) in [
			("inverse_exposure", Value::F32(data.inverse_exposure)),
			("bin_scale", Value::F32(data.bin_scale)),
			("bin_offset", Value::F32(data.bin_offset)),
			("first_bin_ev", Value::F32(data.first_bin_ev)),
			("bin_width", Value::F32(data.bin_width)),
			("low_fraction", Value::F32(data.low_fraction)),
			("high_fraction", Value::F32(data.high_fraction)),
			("min_ev", Value::F32(data.min_ev)),
			("max_ev", Value::F32(data.max_ev)),
			("rate_up", Value::F32(data.rate_up)),
			("rate_down", Value::F32(data.rate_down)),
			("compensation_scale", Value::F32(data.compensation_scale)),
			("reset", Value::U32(data.reset)),
			("generation", Value::U32(data.generation)),
		] {
			parameters.write(name, value).expect(
				"Failed to write auto exposure parameters. The most likely cause is a changed production buffer layout.",
			);
		}
	}

	/// The `Meter` struct runs the production histogram and adapt shaders through the BESL VM, keeping the state
	/// between frames as the GPU does.
	struct Meter {
		histogram: besl::vm::ExecutableProgram,
		adapt: besl::vm::ExecutableProgram,
		histogram_bins: Buffer,
		state: Buffer,
	}

	impl Meter {
		fn new() -> Self {
			let histogram = compile_source(&crate::rendering::shaders::shader_vm_test::asset_source(
				"auto_exposure/histogram.besl",
			));
			let adapt = compile_source(&crate::rendering::shaders::shader_vm_test::asset_source(
				"auto_exposure/adapt.besl",
			));
			let histogram_bins = histogram.buffer("histogram");
			let state = adapt.buffer("state");
			Self {
				histogram,
				adapt,
				histogram_bins,
				state,
			}
		}

		/// Meters `scene`, a `side` by `side` picture written with `meter.exposure_scale`, and returns the state the
		/// frame leaves.
		fn frame(&mut self, side: u32, scene: &[[f32; 4]], settings: &AutoExposure, meter: MeterFrame) -> MeterState {
			let data = auto_exposure_shader_data(settings, meter);

			let mut parameters = self.histogram.buffer("parameters");
			write_parameters(&mut parameters, &data);
			let mut texture = Texture::from_texels(side, side, scene);
			let samples = side.div_ceil(2);
			for group_y in 0..samples.div_ceil(GROUP) {
				for group_x in 0..samples.div_ceil(GROUP) {
					let lanes: Vec<besl::vm::Lane> = (0..GROUP * GROUP)
						.map(|lane| besl::vm::Lane {
							thread_idx: lane,
							thread_id: [group_x * GROUP + lane % GROUP, group_y * GROUP + lane / GROUP],
							..besl::vm::Lane::default()
						})
						.collect();
					let mut descriptors = self.histogram.bindings();
					descriptors.bind_texture("scene", &mut texture);
					descriptors.bind_buffer("parameters", &mut parameters);
					descriptors.bind_buffer("histogram", &mut self.histogram_bins);
					self.histogram.run_workgroup(&mut descriptors, &config(), &lanes).expect(
						"Failed to run an auto exposure histogram workgroup. The most likely cause is invalid workgroup synchronization.",
					);
				}
			}

			let mut parameters = self.adapt.buffer("parameters");
			write_parameters(&mut parameters, &data);
			let mut descriptors = self.adapt.bindings();
			descriptors.bind_buffer("parameters", &mut parameters);
			descriptors.bind_buffer("histogram", &mut self.histogram_bins);
			descriptors.bind_buffer("state", &mut self.state);
			self.adapt
				.run_workgroup(&mut descriptors, &config(), &[besl::vm::Lane::default()])
				.expect(
					"Failed to run the auto exposure adapt shader. The most likely cause is missing VM support for its syntax.",
				);

			let read = |name| self.state.read(name).expect("auto exposure state");
			MeterState {
				ev: read("ev").try_into().expect("ev"),
				exposure_scale: read("exposure_scale").try_into().expect("exposure_scale"),
				valid: read("valid").try_into().expect("valid"),
				generation: read("generation").try_into().expect("generation"),
			}
		}
	}

	const SIDE: u32 = 32;

	/// A frame that snaps to its target.
	fn reset(exposure_scale: f32) -> MeterFrame {
		MeterFrame {
			exposure_scale,
			interval: 1.0 / 60.0,
			reset: true,
			generation: 0,
		}
	}

	/// A uniform picture of `luminance` cd/m², written with `exposure_scale`.
	fn uniform(luminance: f32, exposure_scale: f32) -> Vec<[f32; 4]> {
		let value = luminance * exposure_scale;
		vec![[value, value, value, 1.0]; (SIDE * SIDE) as usize]
	}

	/// The EV100 that luminance `luminance` meters as.
	fn ev100(luminance: f32) -> f32 {
		(luminance * 100.0 / 12.5).log2()
	}

	/// Verifies that a uniform picture meters as its own luminance, within one bin, whatever exposure it was written
	/// with, and that the exposure scale is that of a camera at the metered EV100.
	#[test]
	fn uniform_scene_meters_its_luminance_at_any_exposure() {
		let settings = AutoExposure::default();
		let bin_width = (settings.histogram_max_ev100 - settings.histogram_min_ev100) / HISTOGRAM_BINS as f32;
		for luminance in [0.05f32, 4.0, 5_000.0] {
			for exposure_scale in [1.0f32, 2f32.powi(-12), 8.0] {
				let state = Meter::new().frame(SIDE, &uniform(luminance, exposure_scale), &settings, reset(exposure_scale));
				assert!(
					(state.ev - ev100(luminance)).abs() <= bin_width,
					"A uniform {luminance} cd/m² written at exposure {exposure_scale} metered EV100 {}, not {}. The most likely cause is a meter that doesn't divide out the frame's exposure.",
					state.ev,
					ev100(luminance)
				);
				let expected = 1.0 / (1.2 * state.ev.exp2());
				assert!((state.exposure_scale / expected - 1.0).abs() < 1e-4);
				assert_eq!(state.valid, 1);
			}
		}
	}

	/// Verifies that bright samples above the high percentile don't move the target.
	#[test]
	fn percentile_clip_ignores_a_small_bright_light() {
		let settings = AutoExposure::default();
		let plain = Meter::new().frame(SIDE, &uniform(10.0, 1.0), &settings, reset(1.0)).ev;
		// A light 15 stops brighter covering the top 2 rows, about 6 % of the samples.
		let mut scene = uniform(10.0, 1.0);
		for texel in &mut scene[..(2 * SIDE) as usize] {
			*texel = [327_680.0, 327_680.0, 327_680.0, 1.0];
		}
		let lit = Meter::new().frame(SIDE, &scene, &settings, reset(1.0)).ev;
		assert!(
			(lit - plain).abs() < 1e-4,
			"A small bright light moved the target from EV100 {plain} to {lit}. The most likely cause is a percentile clip that counts the brightest samples."
		);
	}

	/// Verifies that one frame moves the adapted EV100 by the exponential step of the speed that applies: up toward a
	/// brighter target, down toward a darker one.
	#[test]
	fn adaptation_steps_toward_the_target_at_its_speed() {
		let settings = AutoExposure::default();
		let interval = 0.1f32;
		for (start, end, speed) in [(1.0f32, 100.0f32, settings.speed_up), (100.0, 1.0, settings.speed_down)] {
			let mut meter = Meter::new();
			let first = meter.frame(SIDE, &uniform(start, 1.0), &settings, reset(1.0)).ev;
			let target = meter.frame(SIDE, &uniform(end, 1.0), &settings, reset(1.0)).ev;
			let mut meter = Meter::new();
			meter.frame(SIDE, &uniform(start, 1.0), &settings, reset(1.0));
			let stepped = meter
				.frame(
					SIDE,
					&uniform(end, 1.0),
					&settings,
					MeterFrame {
						interval,
						reset: false,
						..reset(1.0)
					},
				)
				.ev;
			let expected = first + (target - first) * (1.0 - (-interval * speed).exp());
			assert!(
				(stepped - expected).abs() < 1e-3,
				"Adapting from EV100 {first} toward {target} over {interval} s reached {stepped}, not {expected}. The most likely cause is the wrong speed or rate."
			);
		}
	}

	/// Verifies that a scene outside the EV100 limits meters as the nearest limit.
	#[test]
	fn target_is_held_to_the_ev100_limits() {
		let settings = AutoExposure {
			min_ev100: 2.0,
			max_ev100: 6.0,
			..Default::default()
		};
		let dark = Meter::new().frame(SIDE, &uniform(0.01, 1.0), &settings, reset(1.0)).ev;
		let bright = Meter::new().frame(SIDE, &uniform(10_000.0, 1.0), &settings, reset(1.0)).ev;
		assert_eq!((dark, bright), (2.0, 6.0));
	}

	/// Verifies that the adapt shader empties the histogram for the next frame.
	#[test]
	fn adapting_clears_the_histogram() {
		let mut meter = Meter::new();
		meter.frame(SIDE, &uniform(10.0, 1.0), &AutoExposure::default(), reset(1.0));
		for bin in 0..HISTOGRAM_BINS as usize {
			let count: u32 = meter
				.histogram_bins
				.read(besl::vm::Place::from("bins").at(bin))
				.expect("bin")
				.try_into()
				.expect("u32");
			assert_eq!(count, 0, "Bin {bin} kept {count} samples after adapting.");
		}
	}
}
