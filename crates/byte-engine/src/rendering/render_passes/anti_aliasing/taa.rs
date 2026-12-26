//! Temporal antialiasing and upscaling via [`TemporalTechnique::Engine`] or a vendor upscaler (e.g. MetalFX).
//! Requests sink [jitter](crate::rendering::Sink::with_jitter) so the visibility pipeline writes `Velocity` and `Reactive` targets.

use ghi::{
	context::{Context as _, ContextCreate as _},
	submission::command_buffer::CommandBufferRecording as _,
	submission::frame::Frame as _,
};
use utils::Extent;

use crate::{
	configuration::{ConfigurationPort, Read, Setting},
	rendering::{
		Configured, DebugViews, ShownDebugViews, Sink, View,
		debug::debug_views::DEBUG_VIEW_TARGETS_BINDING,
		render_pass::{
			PassHints, RenderFeature, RenderPass, RenderPassBuilder, RenderPassReturn, allocate_render_command, simple_tile,
		},
	},
};

/// Temporal resolve backend (`render.taa.technique`); both upscale by [`TaaPassSettings::scale`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TemporalTechnique {
	/// The engine's own resolve shader, which runs on every device.
	#[default]
	Engine,
	/// MetalFX's temporal scaler, on Metal devices that support it.
	MetalFx,
}

impl TemporalTechnique {
	/// The parameter words, in variant order.
	const NAMES: &'static [&'static str] = &["engine", "metalfx"];
}

/// History blending, clamping, technique, and render-scale settings (`render.taa.*`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaaPassSettings {
	/// Minimum history weight for moving/changed pixels (lower reduces trails, increases aliasing).
	pub feedback_min: f32,
	/// Maximum history weight for stationary pixels (higher is smoother, slower to react).
	pub feedback_max: f32,
	/// 3×3 neighborhood variance clip radius in standard deviations (lower rejects ghosting sooner, flickers more).
	pub variance_gamma: f32,
	/// How the pass blends frames. A technique the device lacks resolves with [`TemporalTechnique::Engine`].
	pub technique: TemporalTechnique,
	/// Per-axis render scale in `(0, 1]`, clamped to `[0.5, 1]` for `Engine` or device bounds for vendor upscalers.
	pub scale: f32,
}

impl Default for TaaPassSettings {
	/// Returns INSIDE's feedback range and Salvi's variance gamma.
	fn default() -> Self {
		Self {
			feedback_min: 0.88,
			feedback_max: 0.97,
			variance_gamma: 1.0,
			technique: TemporalTechnique::Engine,
			scale: 1.0,
		}
	}
}

impl TaaPassSettings {
	/// The runtime settings, named inside the feature's configuration port.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		Setting::number(
			"feedback-min",
			0.0,
			|s| Read::Number(f64::from(s.feedback_min)),
			|s, r| {
				let feedback_min = r.number() as f32;
				if feedback_min > s.feedback_max {
					return Err(format!(
						"The feedback minimum {feedback_min} is above the maximum {}. The most likely cause is a minimum set before lowering the maximum. Set `render.taa.feedback-max` first, or pick a minimum of at most {}.",
						s.feedback_max, s.feedback_max
					));
				}
				Ok(Self { feedback_min, ..s })
			},
		),
		Setting::number(
			"feedback-max",
			0.0,
			|s| Read::Number(f64::from(s.feedback_max)),
			|s, r| {
				let feedback_max = r.number() as f32;
				if feedback_max > 1.0 || feedback_max < s.feedback_min {
					return Err(format!(
						"The feedback maximum {feedback_max} is outside {} through 1. The most likely cause is a maximum below the current minimum or above 1. Pick a maximum from {} through 1.",
						s.feedback_min, s.feedback_min
					));
				}
				Ok(Self { feedback_max, ..s })
			},
		),
		Setting::number(
			"variance-gamma",
			0.0,
			|s| Read::Number(f64::from(s.variance_gamma)),
			|s, r| {
				let variance_gamma = r.number() as f32;
				if variance_gamma <= 0.0 {
					return Err(
						"The variance gamma 0 clips every history to the neighborhood's mean. The most likely cause is a typo. Pick a gamma above 0, such as 1."
							.to_string(),
					);
				}
				Ok(Self { variance_gamma, ..s })
			},
		),
		Setting::choice(
			"technique",
			TemporalTechnique::NAMES,
			|s| Read::Choice(s.technique as usize),
			|s, r| {
				let technique = match r.choice() {
					0 => TemporalTechnique::Engine,
					_ => TemporalTechnique::MetalFx,
				};
				Ok(Self { technique, ..s })
			},
		),
		Setting::number(
			"scale",
			0.0,
			|s| Read::Number(f64::from(s.scale)),
			|s, r| {
				let scale = r.number() as f32;
				if scale <= 0.0 || scale > 1.0 {
					return Err(format!(
						"The render scale {scale} is outside the range above 0 through 1. The most likely cause is a scale written as an upscale factor, such as 1.5 for 1.5x. Pass its inverse, such as 0.67."
					));
				}
				Ok(Self { scale, ..s })
			},
		),
	];
}

/// Feature sharing [`TaaPassSettings`] across every sink's [`TaaPass`] via `render.taa.`.
pub struct Taa {
	configured: Configured<TaaPassSettings>,
	dirty: bool,
}

impl Taa {
	/// Creates the feature that starts at `settings` and applies the runtime updates queued on `configuration`.
	pub fn new(settings: TaaPassSettings, configuration: ConfigurationPort) -> Self {
		Self {
			configured: Configured::new(configuration, TaaPassSettings::SETTINGS, settings),
			dirty: false,
		}
	}

	/// Returns the settings every pass resolves with this frame.
	pub fn settings(&self) -> TaaPassSettings {
		self.configured.settings()
	}
}

impl RenderFeature for Taa {
	type Pass = TaaPass;

	fn name(&self) -> &'static str {
		"taa"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> TaaPass {
		TaaPass::new(builder, self.configured.settings().technique)
	}

	fn update(&mut self) {
		self.dirty |= self.configured.drain();
	}

	fn take_scene_dirty(&mut self) -> crate::rendering::render_pass::SceneDirty {
		if std::mem::take(&mut self.dirty) {
			crate::rendering::render_pass::SceneDirty::Full
		} else {
			crate::rendering::render_pass::SceneDirty::None
		}
	}
}

/// The `TaaShaderData` struct mirrors the `TaaParameters` layout of `taa/resolve.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct TaaShaderData {
	/// Row 3 of `prev_vp * inv(curr_vp)` for depth reprojection; see [`previous_depth_row`].
	pub(crate) previous_depth_row: [f32; 4],
	/// This frame's and the previous frame's [depth unprojection](View::depth_unprojection).
	pub(crate) depth_unproject: [f32; 2],
	pub(crate) previous_depth_unproject: [f32; 2],
	pub(crate) feedback_min: f32,
	pub(crate) feedback_max: f32,
	pub(crate) variance_gamma: f32,
	pub(crate) exposure_ratio: f32,
	pub(crate) render_extent: [f32; 2],
	pub(crate) jitter: [f32; 2],
	pub(crate) sample_falloff: f32,
	pub(crate) reset: u32,
	pub(crate) debug_view_first_slot: u32,
	/// The shader's `bool` members, one bit per view of [`TAA_DEBUG_VIEWS`].
	pub(crate) debug_views: u8,
	_padding: [u8; 3],
}

/// The debug views the pass declares, in the order `taa/resolve.besl` numbers them from `0`.
const TAA_DEBUG_VIEWS: [&str; 4] = ["velocity", "disocclusion", "reactive", "taa-frames"];

/// Engine render-scale bounds; below 0.5 output pixels receive samples too rarely to hold detail.
const ENGINE_SCALES: (f32, f32) = (0.5, 1.0);

/// Upscaling sample-weight falloff (Karis Gaussian fit to Blackman-Harris).
const SAMPLE_FALLOFF: f32 = 2.29;

/// The format of the history, which keeps the blend's precision across frames and the frame count in alpha.
const HISTORY_FORMAT: ghi::Formats = ghi::Formats::RGBA16F;

/// Per-sink TAA pass resolving jittered frames into antialiased output via engine shader or vendor upscaler.
pub struct TaaPass {
	parameters: ghi::BufferHandle<TaaShaderData>,
	resolve_pass: simple_tile::Pass,
	debug_views: DebugViews,
	/// Vendor upscaler targets (writes a storage stand-in via `PassHints::writes_main_stand_in`), or `None` if unsupported.
	upscaler_images: Option<UpscalerImages>,
	/// The vendor upscaler built for the current render and output extents.
	upscaler: Option<BuiltUpscaler>,
	/// Last resolved frame's state, or `None` when history is invalid.
	previous: Option<PreviousFrame>,
}

/// Prior frame metadata for detecting history invalidation across resizes, cuts, or technique switches.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PreviousFrame {
	render_extent: Extent,
	output_extent: Extent,
	exposure_scale: f32,
	/// The exposure scale of the frame the upscaler's history started on, which its pre-exposure is relative to.
	history_exposure: f32,
	technique: TemporalTechnique,
	/// The view without jitter, which the history's depth reprojects through.
	view: View,
}

/// Sink target handles and formats required by a vendor temporal upscaler.
#[derive(Clone, Copy, Debug)]
struct UpscalerImages {
	color: ghi::BaseImageHandle,
	color_format: ghi::Formats,
	depth: ghi::BaseImageHandle,
	motion: ghi::BaseImageHandle,
	/// The format of `Velocity`, which the upscaler reads its motion from.
	motion_format: ghi::Formats,
	reactive: ghi::BaseImageHandle,
	output: ghi::BaseImageHandle,
	output_format: ghi::Formats,
	/// The input-to-output scales the device's upscaler takes.
	scales: (f32, f32),
}

/// The `BuiltUpscaler` struct pairs a vendor upscaler with the extents it was built for, since it can't change them.
#[derive(Clone, Copy, Debug)]
struct BuiltUpscaler {
	handle: ghi::upscaler::TemporalUpscalerHandle,
	render_extent: Extent,
	output_extent: Extent,
}

impl TaaPass {
	/// Creates a TAA pass remapping `main` (warns if `requested` is unsupported; panics without `Velocity`).
	pub fn new(render_pass_builder: &mut RenderPassBuilder, requested: TemporalTechnique) -> Self {
		let source = render_pass_builder.read_from("main");
		let velocity = render_pass_builder.read_from("Velocity");
		let reactive = render_pass_builder.read_from("Reactive");
		let depth = render_pass_builder.read_from("Depth");
		let main_format = render_pass_builder.format_of("main");
		// The output follows the window's extent, which every technique writes: each one upscales the scene to it.
		let output = render_pass_builder.create_output_main_render_target(
			ghi::resources::image::Builder::new(main_format, ghi::Uses::Image).name("TAA Output"),
		);
		// Vendor upscalers require Storage (which disables Apple GPU compression), so write a stand-in instead of `output`.
		let scales = render_pass_builder.context().temporal_upscaler_scale_range();
		let upscaler_images = scales.and_then(|scales| {
			let upscaled = render_pass_builder.create_main_stand_in("TAA Upscaled", ghi::Uses::Storage)?;
			Some(UpscalerImages {
				color: source.into(),
				color_format: main_format,
				depth: depth.into(),
				motion: velocity.into(),
				motion_format: render_pass_builder.format_of("Velocity"),
				reactive: reactive.into(),
				output: upscaled,
				output_format: output.format(),
				scales: (*scales.start(), *scales.end()),
			})
		});
		let output_uses = simple_tile::output_uses(&*render_pass_builder.context());
		let history = render_pass_builder.create_history_target(
			ghi::resources::image::Builder::new(HISTORY_FORMAT, ghi::Uses::Image | output_uses).name("TAA History"),
			1,
		);

		let pipeline = render_pass_builder.tile_pipeline(
			"TAA Resolve",
			"byte_engine/rendering/taa/resolve.pipeline",
			&[output.format(), HISTORY_FORMAT],
		);
		let debug_views = render_pass_builder.debug_views(&TAA_DEBUG_VIEWS);
		let parameters = render_pass_builder.create_parameters("TAA Parameters");
		let context = render_pass_builder.context();
		// Linear for Catmull-Rom history taps; nearest for exact texel fetches on all other inputs.
		let linear = context.build_sampler(ghi::resources::sampler::Builder::new());
		let nearest = context.build_sampler(
			ghi::resources::sampler::Builder::new()
				.filtering_mode(ghi::FilteringModes::Closest)
				.mip_map_mode(ghi::FilteringModes::Closest),
		);
		let read = ghi::Layouts::Read;
		let resolve_pass = pipeline.bind(
			"TAA Descriptor Set",
			&[
				simple_tile::Resource::combined_image_sampler("scene_texture", source, nearest, read),
				simple_tile::Resource::combined_image_sampler("velocity", velocity, nearest, read),
				simple_tile::Resource::combined_image_sampler("depth", depth, nearest, read),
				simple_tile::Resource::previous_frame("previous_depth", depth, nearest),
				simple_tile::Resource::combined_image_sampler("reactive", reactive, nearest, read),
				simple_tile::Resource::previous_frame("history", history, linear),
				simple_tile::Resource::buffer("parameters", parameters),
				simple_tile::Resource::image_array(DEBUG_VIEW_TARGETS_BINDING, debug_views.targets()),
			],
			&[
				simple_tile::Output::new("result", output),
				simple_tile::Output::new("history_output", ghi::BaseImageHandle::from(history)),
			],
		);

		// The fallback is decided by the device, so the pass reports it where it learns what the device offers.
		if resolved_technique(requested, upscaler_images.is_some()) != requested {
			log_unsupported_technique();
		}

		Self {
			parameters,
			resolve_pass,
			debug_views,
			upscaler_images,
			upscaler: None,
			previous: None,
		}
	}

	/// Effective technique under `settings`, falling back to `Engine` if the device lacks an upscaler.
	fn technique(&self, settings: &TaaPassSettings) -> TemporalTechnique {
		resolved_technique(settings.technique, self.upscaler_images.is_some())
	}

	/// Returns the upscaler for current extents, rebuilding on resize or disabling on device error.
	fn upscaler(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		images: UpscalerImages,
	) -> Option<BuiltUpscaler> {
		let (render_extent, output_extent) = (sink.render_extent(), sink.output_extent());
		if let Some(upscaler) = self
			.upscaler
			.filter(|upscaler| (upscaler.render_extent, upscaler.output_extent) == (render_extent, output_extent))
		{
			return Some(upscaler);
		}
		let builder = ghi::upscaler::Builder::new(
			render_extent,
			output_extent,
			[images.color_format, ghi::Formats::Depth32, images.motion_format],
			images.output_format,
		)
		.name("TAA MetalFX")
		.reactive_format(ghi::Formats::R8UNORM)
		.depth_reversed(true);
		match frame.build_temporal_upscaler(builder) {
			Ok(handle) => {
				self.upscaler = Some(BuiltUpscaler {
					handle,
					render_extent,
					output_extent,
				});
				self.upscaler
			}
			Err(error) => {
				// Without an upscaler the pass can't resolve at all, so it stops offering one.
				log::error!("{error}");
				self.upscaler_images = None;
				None
			}
		}
	}
}

/// Logs that the device can't run the requested `metalfx` technique, so the pass resolves with the engine's own.
fn log_unsupported_technique() {
	log::warn!(
		"Temporal antialiasing can't use the `metalfx` technique on this device and resolves with `engine` instead. The most likely cause is a GPU or backend without MetalFX's Metal 4 temporal scaler. Set `render.taa.technique` to `engine`. See {}",
		crate::online_docs_url("reference/rendering#temporal-antialiasing")
	);
}

/// Returns the technique the pass resolves with: `requested`, unless it needs a vendor upscaler the device lacks.
fn resolved_technique(requested: TemporalTechnique, has_upscaler: bool) -> TemporalTechnique {
	match requested {
		TemporalTechnique::MetalFx if !has_upscaler => TemporalTechnique::Engine,
		technique => technique,
	}
}

/// Clamps `requested` render scale to `ENGINE_SCALES` or `upscaler_scales`.
fn technique_render_scale(technique: TemporalTechnique, requested: f32, upscaler_scales: (f32, f32)) -> f32 {
	let (min, max) = match technique {
		TemporalTechnique::Engine => ENGINE_SCALES,
		TemporalTechnique::MetalFx => upscaler_scales,
	};
	requested.clamp(min, max)
}

/// Returns `previous` if the sink's history continues with the same technique and extents.
fn continued_history(previous: Option<PreviousFrame>, sink: &Sink, technique: TemporalTechnique) -> Option<PreviousFrame> {
	previous.filter(|previous| {
		sink.history_continues()
			&& (previous.technique, previous.render_extent, previous.output_extent)
				== (technique, sink.render_extent(), sink.output_extent())
	})
}

/// Builds vendor upscaler inputs and returns the history's baseline exposure scale.
fn upscaler_inputs(images: UpscalerImages, sink: &Sink, previous: Option<PreviousFrame>) -> (ghi::upscaler::Inputs, f32) {
	let history = continued_history(previous, sink, TemporalTechnique::MetalFx);
	// Keep MetalFX pre-exposure relative to history start (~1.0) so sunlit exposure (~2^-15) doesn't overflow f16 history.
	let history_exposure = history.map_or(sink.exposure_scale(), |previous| previous.history_exposure);
	let inputs = ghi::upscaler::Inputs {
		color: images.color,
		depth: images.depth,
		motion: images.motion,
		reactive: Some(images.reactive),
		output: images.output,
		content_extent: sink.render_extent(),
		// MetalFX takes the offset as the sink holds it, in pixels with y down; see the design note.
		jitter: sink.jitter(),
		// `Velocity` holds where the pixel moved to; MetalFX wants where it came from.
		motion_scale: [-1.0, -1.0],
		pre_exposure: sink.exposure_scale() / history_exposure,
		reset: history.is_none(),
	};
	(inputs, history_exposure)
}

impl RenderPass<Taa> for TaaPass {
	fn prepare<'a>(
		&mut self,
		feature: &mut Taa,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let settings = feature.settings();
		let technique = self.technique(&settings);
		let previous = self.previous.take();
		let mut current = PreviousFrame {
			render_extent: sink.render_extent(),
			output_extent: sink.output_extent(),
			exposure_scale: sink.exposure_scale(),
			history_exposure: sink.exposure_scale(),
			technique,
			view: sink.view(),
		};
		let command = match (technique, self.upscaler_images) {
			(TemporalTechnique::MetalFx, Some(images)) => {
				let upscaler = self.upscaler(frame, sink, images)?;
				let (inputs, history_exposure) = upscaler_inputs(images, sink, previous);
				current.history_exposure = history_exposure;
				allocate_render_command(
					frame_allocator,
					move |recording: &mut ghi::implementation::CommandBufferRecording| {
						recording.upscale(upscaler.handle, &inputs)
					},
				)
			}
			_ => {
				let command = self.resolve_pass.prepare(frame, sink, frame_allocator)?;
				// The engine's history is usable only after a frame the engine itself resolved.
				let history = continued_history(previous, sink, TemporalTechnique::Engine);
				*frame.map(self.parameters) = taa_shader_data(
					&settings,
					sink,
					history,
					self.debug_views.shown(sink, 0..TAA_DEBUG_VIEWS.len()),
				);
				command
			}
		};
		self.previous = Some(current);
		Some(command)
	}

	fn bypass<'a>(
		&mut self,
		_feature: &mut Taa,
		_frame: &mut ghi::implementation::Frame,
		_sink: &Sink,
		_frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		// Bypassed frames write no history, so reset next frame; the renderer forwards `main`.
		self.previous = None;
		None
	}

	fn hints(&self, feature: &Taa) -> PassHints {
		let settings = feature.settings();
		let scales = self.upscaler_images.map_or(ENGINE_SCALES, |images| images.scales);
		PassHints {
			jitters_view: true,
			render_scale: technique_render_scale(self.technique(&settings), settings.scale, scales),
			// Only the upscaler writes the stand-in, and `previous` is the frame this pass just prepared.
			writes_main_stand_in: self
				.previous
				.is_some_and(|previous| previous.technique == TemporalTechnique::MetalFx),
			..PassHints::default()
		}
	}
}

/// Builds per-sink TAA resolve constants (`history` is `None` when reset).
fn taa_shader_data(
	settings: &TaaPassSettings,
	sink: &Sink,
	history: Option<PreviousFrame>,
	shown: ShownDebugViews,
) -> TaaShaderData {
	let render_extent = sink.render_extent();
	// Shared tile assumes render extent <= output extent (guaranteed by `ENGINE_SCALES`).
	debug_assert!(
		render_extent.width() <= sink.output_extent().width() && render_extent.height() <= sink.output_extent().height(),
		"TAA render extent {render_extent:?} exceeds the output extent {:?}. The most likely cause is a render scale above 1. Hold `render.taa.scale` to at most 1.",
		sink.output_extent()
	);
	let history_exposure = history.map(|history| history.exposure_scale);
	// Without a history the reprojection is never read, so the current view stands in for the previous one.
	let previous_view = history.map_or(sink.view(), |history| history.view);
	let (numerator, offset) = sink.view().depth_unprojection();
	let (previous_numerator, previous_offset) = previous_view.depth_unprojection();
	TaaShaderData {
		previous_depth_row: previous_depth_row(sink.jittered_view(), previous_view),
		depth_unproject: [numerator, offset],
		previous_depth_unproject: [previous_numerator, previous_offset],
		feedback_min: settings.feedback_min,
		feedback_max: settings.feedback_max,
		variance_gamma: settings.variance_gamma,
		exposure_ratio: history_exposure.map_or(1.0, |exposure| sink.exposure_scale() / exposure),
		render_extent: [render_extent.width() as f32, render_extent.height() as f32],
		jitter: sink.jitter(),
		// At render scale 1 each output pixel is its own sample, whatever the jitter.
		sample_falloff: if render_extent == sink.output_extent() {
			0.0
		} else {
			SAMPLE_FALLOFF
		},
		reset: history_exposure.is_none() as u32,
		debug_view_first_slot: shown.first_slot,
		debug_views: shown.views,
		_padding: [0; 3],
	}
}

/// Row 3 of `previous.vp * inv(current.vp)` to reproject linear depth into `previous` (invariant to previous jitter).
fn previous_depth_row(current: View, previous: View) -> [f32; 4] {
	let matrix = previous.view_projection() * math::inverse(current.view_projection());
	// Matrices index row by row.
	[matrix[12], matrix[13], matrix[14], matrix[15]]
}

#[cfg(test)]
mod tests {
	use besl::vm::{Texture, Value};
	use math::{Degrees, Point, UnitVector};

	use super::*;
	use crate::rendering::shaders::shader_vm_test::{PIXEL_TILE, compile_source, empty_image, rgba, tile_config, tile_lanes};

	const RESOLVE_BESL: &str = include_str!("../../../../assets/rendering/taa/resolve.besl");
	const SIDE: u32 = 8;
	const PIXEL: [u32; 2] = [4, 4];
	/// The linear depth of the wall every fixture pixel shows, facing the camera.
	const SURFACE_Z: f32 = 2.0;

	/// The shader declares one `bool` member per debug view, consecutive and in the order the Rust list declares them.
	#[test]
	fn debug_views_are_declared_in_order() {
		let members = ["velocity", "disocclusion", "reactive", "frames"]
			.iter()
			.map(|view| format!("\tdebug_view_{view}: bool,\n"))
			.collect::<String>();
		assert!(RESOLVE_BESL.contains(&members), "{members}");
		assert_eq!(TAA_DEBUG_VIEWS.len(), 4);
	}

	/// Test fixture for one resolve over a square wall at [`SURFACE_Z`] with uniform motion, depth, reactive, and history.
	struct Fixture {
		/// Render extent side (history and result use [`SIDE`]).
		render_side: u32,
		/// The frame's jitter, in render pixels.
		jitter: [f32; 2],
		current: Vec<[f32; 4]>,
		/// The motion in pixels.
		velocity: [f32; 2],
		/// A render pixel that shows a surface 1 m away instead of the wall, and its motion.
		nearer: Option<([u32; 2], [f32; 2])>,
		reactive: f32,
		/// The previous frame's linear depth at every pixel.
		previous_z: f32,
		/// How far along its view axis the camera moved since the previous frame.
		camera_step: f32,
		/// The history's color and frame count.
		history: ([f32; 3], u32),
		reset: bool,
	}

	impl Fixture {
		/// Still surface of `color` over `history` accumulated for `frames` frames.
		fn still(color: [f32; 3], history: [f32; 3], frames: u32) -> Self {
			Self {
				render_side: SIDE,
				jitter: [0.0; 2],
				current: vec![[color[0], color[1], color[2], 1.0]; (SIDE * SIDE) as usize],
				velocity: [0.0; 2],
				nearer: None,
				reactive: 0.0,
				previous_z: SURFACE_Z,
				camera_step: 0.0,
				history: (history, frames),
				reset: false,
			}
		}

		/// Renders the current frame at half the output's side, under `jitter`.
		fn at_half_scale(mut self, jitter: [f32; 2]) -> Self {
			self.render_side = SIDE / 2;
			self.jitter = jitter;
			self.current.truncate((self.render_side * self.render_side) as usize);
			self
		}

		/// Fills `current` with a `dark`/`light` checkerboard (`light` at [`PIXEL`]).
		fn checkered(mut self, dark: [f32; 3], light: [f32; 3]) -> Self {
			let side = self.render_side;
			for (index, texel) in self.current.iter_mut().enumerate() {
				let (x, y) = (index as u32 % side, index as u32 / side);
				let color = if (x + y) % 2 == 0 { light } else { dark };
				*texel = [color[0], color[1], color[2], 1.0];
			}
			self
		}

		/// Runs the resolve at [`PIXEL`] and returns the result and the history it writes.
		fn run(&self) -> ([f32; 4], [f32; 4]) {
			let program = compile_source(RESOLVE_BESL);
			// The camera looks down +z; the previous frame's stood `camera_step` behind this one's.
			let camera = |z: f32| {
				View::new_perspective(
					Degrees::new(60.0),
					1.0,
					0.1,
					100.0,
					Point::new(0.0, 0.0, z),
					UnitVector::z_axis(),
				)
			};
			let view = camera(0.0);
			let side = self.render_side;
			let sink = Sink::new(view, Extent::rectangle(SIDE, SIDE), 0)
				.with_render_scale(side as f32 / SIDE as f32)
				.with_jitter(self.jitter)
				.with_exposure_scale(1.0)
				.at_output();
			let previous_view = camera(-self.camera_step);
			let history = (!self.reset).then_some(PreviousFrame {
				render_extent: sink.render_extent(),
				output_extent: sink.output_extent(),
				exposure_scale: 1.0,
				history_exposure: 1.0,
				technique: TemporalTechnique::Engine,
				view: previous_view,
			});
			let data = taa_shader_data(&TaaPassSettings::default(), &sink, history, ShownDebugViews::default());
			// Reversed device depth of linear depth `z` under a view's depth unprojection.
			let device = |[numerator, offset]: [f32; 2], z: f32| numerator / z - offset;
			let mut parameters = program.buffer("parameters");
			for (name, value) in [
				("previous_depth_row", Value::Vec4F(data.previous_depth_row)),
				("depth_unproject", Value::Vec2F(data.depth_unproject)),
				("previous_depth_unproject", Value::Vec2F(data.previous_depth_unproject)),
				("feedback_min", Value::F32(data.feedback_min)),
				("feedback_max", Value::F32(data.feedback_max)),
				("variance_gamma", Value::F32(data.variance_gamma)),
				("exposure_ratio", Value::F32(data.exposure_ratio)),
				("render_width", Value::F32(data.render_extent[0])),
				("render_height", Value::F32(data.render_extent[1])),
				("jitter_x", Value::F32(data.jitter[0])),
				("jitter_y", Value::F32(data.jitter[1])),
				("sample_falloff", Value::F32(data.sample_falloff)),
				("reset", Value::U32(data.reset)),
			] {
				parameters.write(name, value).expect("TAA parameters");
			}
			let sized = |side: u32, texel: [f32; 4]| Texture::from_texels(side, side, &vec![texel; (side * side) as usize]);
			let uniform = |texel: [f32; 4]| sized(side, texel);
			let mut scene = Texture::from_texels(side, side, &self.current);
			let [vx, vy] = self.velocity;
			let mut velocity_texels = vec![[vx, vy, 0.0, 0.0]; (side * side) as usize];
			let mut depth_texels = vec![[device(data.depth_unproject, SURFACE_Z), 0.0, 0.0, 0.0]; (side * side) as usize];
			if let Some(([x, y], [mx, my])) = self.nearer {
				let index = (y * side + x) as usize;
				velocity_texels[index] = [mx, my, 0.0, 0.0];
				depth_texels[index][0] = device(data.depth_unproject, 1.0);
			}
			let mut velocity = Texture::from_texels(side, side, &velocity_texels);
			let mut depth = Texture::from_texels(side, side, &depth_texels);
			let mut previous_depth = uniform([device(data.previous_depth_unproject, self.previous_z), 0.0, 0.0, 0.0]);
			let mut reactive = uniform([self.reactive, 0.0, 0.0, 0.0]);
			let ([hr, hg, hb], frames) = self.history;
			let mut history = sized(SIDE, [hr, hg, hb, frames as f32 / 255.0]);
			let mut result = empty_image(SIDE, SIDE);
			let mut history_output = empty_image(SIDE, SIDE);
			let mut descriptors = program.bindings();
			descriptors.bind_texture("scene_texture", &mut scene);
			descriptors.bind_texture("velocity", &mut velocity);
			descriptors.bind_texture("depth", &mut depth);
			descriptors.bind_texture("previous_depth", &mut previous_depth);
			descriptors.bind_texture("reactive", &mut reactive);
			descriptors.bind_texture("history", &mut history);
			descriptors.bind_buffer("parameters", &mut parameters);
			descriptors.bind_output_image(0, &mut result);
			descriptors.bind_output_image(1, &mut history_output);
			program
				.run_workgroup(
					&mut descriptors,
					&tile_config([0, 0], PIXEL_TILE, [SIDE, SIDE]),
					&tile_lanes([0, 0], 16),
				)
				.expect("TAA resolve tile");
			(rgba(&result, PIXEL), rgba(&history_output, PIXEL))
		}
	}

	const DARK: [f32; 3] = [0.2, 0.2, 0.2];
	const LIGHT: [f32; 3] = [0.6, 0.6, 0.6];
	/// A history between the checkerboard's two colors, inside its neighborhood's box.
	const BETWEEN: [f32; 3] = [0.4, 0.4, 0.4];

	fn assert_gray(actual: [f32; 4], expected: f32) {
		for channel in &actual[..3] {
			assert!((channel - expected).abs() < 0.002, "expected {expected}, found {actual:?}");
		}
	}

	/// Verifies valid history pulls toward it by age `n / (n + 1)` and increments frame count.
	#[test]
	fn a_matching_history_pulls_the_pixel_toward_it_by_its_age() {
		let (old, history) = Fixture::still(LIGHT, BETWEEN, 100).checkered(DARK, LIGHT).run();
		assert!(old[0] < LIGHT[0] - 0.05 && old[0] > BETWEEN[0], "{old:?}");
		assert!((history[3] * 255.0 - 101.0).abs() < 0.01, "{history:?}");
		let young = Fixture::still(LIGHT, BETWEEN, 1).checkered(DARK, LIGHT).run().0;
		assert!(young[0] > old[0] + 0.01, "young {young:?}, old {old:?}");
	}

	/// Verifies reset, off-screen, disoccluded, and reactive pixels reject history while approaching surfaces keep it.
	#[test]
	fn rejected_history_leaves_the_current_color() {
		let nearer = Fixture {
			previous_z: 3.0,
			..Fixture::still(LIGHT, BETWEEN, 100)
		};
		let (_, history) = nearer.checkered(DARK, LIGHT).run();
		assert!(history[3] > 0.0, "{history:?}");
		let fixture = || Fixture::still(LIGHT, BETWEEN, 100).checkered(DARK, LIGHT);
		let reset = Fixture {
			reset: true,
			..fixture()
		};
		let off_screen = Fixture {
			velocity: [6.0, 0.0],
			..fixture()
		};
		// Something 1 m away stood in front of the surface, 2 m away, in the previous frame.
		let disoccluded = Fixture {
			previous_z: 1.0,
			..fixture()
		};
		let reactive = Fixture {
			reactive: 1.0,
			..fixture()
		};
		for (name, case) in [("reset", reset), ("off screen", off_screen), ("disoccluded", disoccluded)] {
			let (result, history) = case.run();
			assert_gray(result, LIGHT[0]);
			assert_eq!(history[3], 0.0, "{name}");
		}
		assert_gray(reactive.run().0, LIGHT[0]);
	}

	/// Verifies depth reprojection keeps history on a static wall during camera motion unless occluded.
	#[test]
	fn a_still_wall_keeps_its_history_while_the_camera_moves() {
		let backing_away = Fixture {
			camera_step: -0.5,
			previous_z: SURFACE_Z - 0.5,
			..Fixture::still(LIGHT, BETWEEN, 100).checkered(DARK, LIGHT)
		};
		assert!(backing_away.run().1[3] > 0.0);
		let occluded = Fixture {
			camera_step: -0.5,
			previous_z: SURFACE_Z - 0.6,
			..Fixture::still(LIGHT, BETWEEN, 100).checkered(DARK, LIGHT)
		};
		assert_eq!(occluded.run().1[3], 0.0);
	}

	/// Verifies dilated nearest-depth velocity drives edge pixels even over a static background.
	#[test]
	fn the_nearest_neighbor_moves_the_pixel() {
		let fixture = Fixture {
			nearer: Some(([PIXEL[0] + 1, PIXEL[1]], [6.0, 0.0])),
			..Fixture::still(LIGHT, BETWEEN, 100).checkered(DARK, LIGHT)
		};
		assert_eq!(fixture.run().1[3], 0.0);
	}

	/// Verifies stationary jittered checkerboard settles within `feedback_max` ripple instead of `feedback_min` flicker.
	#[test]
	fn a_still_pixel_averages_its_jitter_instead_of_flickering() {
		let mut history = (BETWEEN, 100);
		let mut results = Vec::new();
		for frame in 0..64 {
			let (dark, light) = if frame % 2 == 0 { (DARK, LIGHT) } else { (LIGHT, DARK) };
			let (result, written) = Fixture::still(light, history.0, history.1).checkered(dark, light).run();
			history = ([written[0], written[1], written[2]], (written[3] * 255.0).round() as u32);
			results.push(result[0]);
		}
		let settled = &results[48..];
		let ripple = settled.iter().copied().fold(f32::MIN, f32::max) - settled.iter().copied().fold(f32::MAX, f32::min);
		let feedback = TaaPassSettings::default().feedback_max;
		let bound = (1.0 - feedback) * (LIGHT[0] - DARK[0]) / (1.0 + feedback);
		// The blend runs on colors divided by 1 + luma, which bends the swing a little.
		assert!(ripple < bound * 1.5, "ripple {ripple}, bound {bound}");
	}

	/// Verifies moving pixels respond faster to color changes than still ones to prevent trails.
	#[test]
	fn a_moving_pixel_follows_a_changed_color_sooner() {
		let still = Fixture::still(LIGHT, BETWEEN, 100).checkered(DARK, LIGHT);
		let moving = Fixture {
			velocity: [2.0, 0.0],
			..Fixture::still(LIGHT, BETWEEN, 100).checkered(DARK, LIGHT)
		};
		let (still, moving) = (still.run().0, moving.run().0);
		assert!(moving[0] > still[0] + 0.005, "still {still:?}, moving {moving:?}");
	}

	/// Verifies out-of-neighborhood history is clipped before blending to avoid bright trails.
	#[test]
	fn a_stale_history_is_clipped_to_the_neighborhood() {
		let (result, _) = Fixture::still(LIGHT, [20.0, 20.0, 20.0], 100).checkered(DARK, LIGHT).run();
		assert!(result[0] <= LIGHT[0] + 0.002, "{result:?}");
		// Around a flat color the box closes on it, and the history can't change the pixel at all.
		let (flat, _) = Fixture::still(LIGHT, [20.0, 20.0, 20.0], 100).run();
		assert_gray(flat, LIGHT[0]);
	}

	/// Verifies upscaling weights samples by distance to output pixel center.
	#[test]
	fn a_nearer_sample_weighs_more_while_upscaling() {
		let (flat, _) = Fixture::still(LIGHT, LIGHT, 100).at_half_scale([0.25, 0.25]).run();
		assert_gray(flat, LIGHT[0]);
		let fixture = |jitter| {
			Fixture::still(LIGHT, BETWEEN, 100)
				.at_half_scale(jitter)
				.checkered(DARK, LIGHT)
		};
		let (near, _) = fixture([0.25, 0.25]).run();
		let (far, _) = fixture([-0.25, -0.25]).run();
		// On its center, the sample weighs as it does at full scale.
		let (full, _) = Fixture::still(LIGHT, BETWEEN, 100).checkered(DARK, LIGHT).run();
		assert!((near[0] - full[0]).abs() < 0.002, "near {near:?}, full {full:?}");
		// A pixel away on each axis it weighs exp(−2.29 × 2), about 1 %, so the pixel keeps its history.
		assert!(
			far[0] < near[0] && (far[0] - BETWEEN[0]).abs() < 0.002,
			"far {far:?}, near {near:?}"
		);
	}

	/// Verifies upscaling with no history filters surrounding samples by proximity.
	#[test]
	fn a_pixel_between_samples_filters_them_while_upscaling() {
		let fixture = |jitter| {
			let mut fixture = Fixture::still(LIGHT, LIGHT, 0).at_half_scale(jitter).checkered(DARK, LIGHT);
			fixture.reset = true;
			fixture
		};
		let (under, _) = fixture([0.25, 0.25]).run();
		let (between, _) = fixture([-0.25, -0.25]).run();
		assert!((under[0] - LIGHT[0]).abs() < 0.002, "under {under:?}");
		let margin = (LIGHT[0] - DARK[0]) * 0.25;
		assert!(
			between[0] > DARK[0] + margin && between[0] < LIGHT[0] - margin,
			"between {between:?}"
		);
	}

	/// Verifies missing upscaler falls back to `Engine` and clamps render scale per technique.
	#[test]
	fn a_missing_upscaler_falls_back_to_the_engine() {
		assert_eq!(technique_render_scale(TemporalTechnique::MetalFx, 0.67, (0.33, 1.0)), 0.67);
		assert_eq!(technique_render_scale(TemporalTechnique::MetalFx, 0.1, (0.33, 1.0)), 0.33);
		assert_eq!(
			resolved_technique(TemporalTechnique::MetalFx, false),
			TemporalTechnique::Engine
		);
		assert_eq!(
			resolved_technique(TemporalTechnique::MetalFx, true),
			TemporalTechnique::MetalFx
		);
		assert_eq!(resolved_technique(TemporalTechnique::Engine, true), TemporalTechnique::Engine);
		assert_eq!(technique_render_scale(TemporalTechnique::Engine, 0.67, (0.33, 1.0)), 0.67);
		assert_eq!(technique_render_scale(TemporalTechnique::Engine, 0.33, (0.33, 1.0)), 0.5);
	}

	/// Verifies MetalFX motion negation, jitter, relative pre-exposure, and reset conditions.
	#[test]
	fn upscaler_inputs_follow_the_metalfx_conventions() {
		let image = crate::rendering::renderer::tests::image_handle;
		let images = UpscalerImages {
			color: image(1),
			color_format: ghi::Formats::RGBu11u11u10,
			depth: image(2),
			motion: image(3),
			motion_format: ghi::Formats::RG16F,
			reactive: image(4),
			output: image(5),
			output_format: ghi::Formats::RGBu11u11u10,
			scales: (0.33, 1.0),
		};
		let sink = Sink::new(View::identity(), Extent::rectangle(1920, 1080), 0)
			.with_render_scale(0.5)
			.with_exposure_scale(2.0)
			.with_jitter([0.25, -0.125])
			.at_output();
		let ran = |technique, render_extent| PreviousFrame {
			render_extent,
			output_extent: Extent::rectangle(1920, 1080),
			exposure_scale: 0.5,
			history_exposure: 0.5,
			technique,
			view: View::identity(),
		};

		let (inputs, history_exposure) = upscaler_inputs(
			images,
			&sink,
			Some(ran(TemporalTechnique::MetalFx, Extent::rectangle(960, 540))),
		);
		assert_eq!(inputs.motion_scale, [-1.0, -1.0]);
		assert_eq!(inputs.jitter, [0.25, -0.125]);
		// The exposure doubled twice since the history started.
		assert_eq!((inputs.pre_exposure, history_exposure), (4.0, 0.5));
		assert_eq!(inputs.content_extent, Extent::rectangle(960, 540));
		assert!(!inputs.reset);
		let (reset, history_exposure) = upscaler_inputs(images, &sink, None);
		assert!(reset.reset);
		assert_eq!((reset.pre_exposure, history_exposure), (1.0, 2.0));
		assert!(
			upscaler_inputs(
				images,
				&sink,
				Some(ran(TemporalTechnique::Engine, Extent::rectangle(960, 540)))
			)
			.0
			.reset
		);
		assert!(
			upscaler_inputs(
				images,
				&sink,
				Some(ran(TemporalTechnique::MetalFx, Extent::rectangle(1280, 720)))
			)
			.0
			.reset
		);
		// A cut resets the history it would otherwise reproject.
		assert!(
			upscaler_inputs(
				images,
				&sink.with_history(false),
				Some(ran(TemporalTechnique::MetalFx, Extent::rectangle(960, 540)))
			)
			.0
			.reset
		);
	}
}
