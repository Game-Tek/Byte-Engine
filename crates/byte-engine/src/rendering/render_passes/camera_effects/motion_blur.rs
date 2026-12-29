//! Motion blur: smears the HDR scene along each pixel's motion, as a shutter open for part of the frame would.
//!
//! The pass reads the `Velocity` target the visibility pipeline writes, so camera turns, camera moves, moving objects,
//! and skinned surfaces all blur. It follows the reconstruction filter of McGuire et al., "A Reconstruction Filter for
//! Plausible Motion Blur" (I3D 2012): a tile max and a neighbor max find the longest blur that can reach each pixel,
//! and a gather that weighs taps by the opaque `Depth` samples along it. See [`MotionBlurPass`] and the motion blur design note.

use ghi::{
	context::ContextCreate as _, submission::command_buffer::CommonCommandBufferMode as _, submission::frame::Frame as _,
};
use utils::Extent;

use crate::{
	accessibility::MotionPreference,
	configuration::{ConfigurationPort, Setting},
	core::Entity,
	rendering::{
		Configured, DebugViews, ShownDebugViews, Sink, field_setting,
		debug::debug_views::DEBUG_VIEW_TARGETS_BINDING,
		render_pass::{PassHints, RenderFeature, RenderPass, RenderPassBuilder, RenderPassReturn, simple_compute, simple_tile},
		targets::sink::{MotionBlurReach, shutter_fraction},
	},
	simulation::time::MediaTime,
};

/// The most taps one pixel gathers; the blur shader loops to this many.
const MAX_TAPS: u32 = 32;
/// The side of the square tiles the tile max and neighbor max work in, in pixels, which bounds the longest blur: a
/// blur no longer than a tile reaches at most the next tile. The tile max covers a tile with a 16x16 workgroup.
const TILE_WIDTH: u32 = 32;
/// The lanes along each side of the tile max's workgroup, each of which reads 2x2 pixels.
const TILE_MAX_WORKGROUP_WIDTH: u32 = 16;
/// The most tiles a sink holds, which sizes the tile buffers: about 16.7 million pixels.
const MAX_TILES: u32 = 16_384;

/// The `MotionBlurPassSettings` struct defines how long the shutter stays open and how far the blur may reach.
///
/// Pass it to `crate::application::graphics::GraphicsApplication::setup_motion_blur_render_pass` or [`MotionBlur::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionBlurPassSettings {
	/// How long the shutter stays open each frame. The blur covers that fraction of the camera's motion since the
	/// previous frame, so at a steady frame rate it is the shutter angle: `1/120` s is a 180° shutter at 60 Hz. A
	/// shutter longer than the frame covers the whole motion.
	pub shutter: MediaTime,
	/// The longest blur, in pixels from a pixel to either end of its blur, at most 32. A fast motion smears no further,
	/// which bounds how far each pixel's taps reach.
	pub max_blur_radius: f32,
	/// The most taps averaged along the blur, from `1` to `32`; a blur gathers one tap per pixel of its length up to
	/// this. More taps smooth longer blurs; fewer are cheaper. The `render.motion-blur.taps` parameter changes it at
	/// runtime.
	pub taps: u32,
}

impl Default for MotionBlurPassSettings {
	fn default() -> Self {
		Self {
			shutter: MediaTime::from_micros(8_333),
			max_blur_radius: 32.0,
			taps: 8,
		}
	}
}

impl MotionBlurPassSettings {
	/// The runtime settings, named inside the feature's configuration port.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[field_setting!("taps", u32 1, MAX_TAPS, 1, taps)];
}

/// The `MotionBlur` struct holds the settings every sink's [`MotionBlurPass`] draws with, so a runtime parameter
/// changes the blur of every window at once.
///
/// Create it with [`Self::new`] from a [`ConfigurationPort`] registered for the prefix the application gives motion
/// blur, and register it with `crate::rendering::Renderer::add_render_pass`, or with
/// `crate::application::graphics::GraphicsApplication::setup_motion_blur_render_pass`. The UI keeps one unregistered for the blur of its
/// moving elements.
pub struct MotionBlur {
	configured: Configured<MotionBlurPassSettings>,
	dirty: bool,
}

impl MotionBlur {
	/// Creates the feature that starts at `settings` and applies the runtime updates queued on `configuration`.
	pub fn new(settings: MotionBlurPassSettings, configuration: ConfigurationPort) -> Self {
		Self {
			configured: Configured::new(configuration, MotionBlurPassSettings::SETTINGS, settings),
			dirty: false,
		}
	}

	/// Applies the runtime updates queued on the configuration port.
	pub fn drain(&mut self) {
		self.dirty |= self.configured.drain();
	}

	/// Returns the settings every pass draws with this frame under the player's `motion` preference. Under reduced
	/// motion the shutter is closed, which every pass draws as no blur, while the stored settings stay for when motion
	/// is full again.
	pub fn settings(&self, motion: MotionPreference) -> MotionBlurPassSettings {
		let settings = self.configured.settings();
		match motion {
			MotionPreference::Full => settings,
			MotionPreference::Reduced => MotionBlurPassSettings {
				shutter: MediaTime::ZERO,
				..settings
			},
		}
	}
}

impl RenderFeature for MotionBlur {
	type Pass = MotionBlurPass;

	fn name(&self) -> &'static str {
		"motion-blur"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> MotionBlurPass {
		MotionBlurPass::new(builder)
	}

	fn update(&mut self) {
		self.drain();
	}

	fn take_scene_dirty(&mut self) -> crate::rendering::render_pass::SceneDirty {
		if std::mem::take(&mut self.dirty) {
			crate::rendering::render_pass::SceneDirty::Full
		} else {
			crate::rendering::render_pass::SceneDirty::None
		}
	}
}

/// The `MotionBlurShaderData` struct mirrors the `MotionBlurParameters` layout of `motion_blur/layouts/parameters.besl`.
///
/// Everything the same for every pixel is computed here so the shaders do not repeat it.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MotionBlurShaderData {
	/// The shutter's fraction of the frame; see [`shutter_fraction`].
	shutter_fraction: f32,
	/// The longest blur, in pixels from a pixel to either end, at most [`TILE_WIDTH`].
	max_radius: f32,
	/// How many tiles make one row and one column of the tile buffers.
	tiles: [u32; 2],
	/// The output extent, which `main` and the tiles cover.
	extent: [u32; 2],
	/// The render extent over the output extent on each axis, which `Velocity` and `Depth` have; see
	/// [`Sink::render_extent`].
	render_scale: [f32; 2],
	/// Turns `Depth`'s reversed device depth into linear view depth; see [`crate::rendering::View::depth_unprojection`].
	depth_unproject: [f32; 2],
	/// Shifts the gather's interleaved gradient noise each frame.
	noise_offset: f32,
	/// The most taps one pixel gathers.
	taps: u32,
	/// The pool slot the first shown debug view writes; see [`ShownDebugViews`].
	debug_view_first_slot: u32,
	/// The shader's `bool` members, one bit per view of [`MOTION_BLUR_DEBUG_VIEWS`].
	debug_views: u8,
	_padding: [u8; 3],
}

/// The debug views the pass declares, in the order `motion_blur/layouts/parameters.besl` numbers them from `0`.
const MOTION_BLUR_DEBUG_VIEWS: [&str; 3] = ["velocity", "blur-length", "neighbor-max"];

/// The `MotionBlurPass` struct creates a reusable motion blur stage for the HDR scene.
///
/// Install it after the passes that write scene light and the fog, and before lens flare, bloom, and tone mapping,
/// so light glows over the blurred image. It reads the `Velocity` target, so it needs the visibility pipeline, which
/// writes that target while this pass is enabled. Toggle it at runtime with the `render.pass.motion-blur` parameter
/// and change its taps with `render.motion-blur.taps`.
pub struct MotionBlurPass {
	parameters: ghi::BufferHandle<MotionBlurShaderData>,
	tile_max_pass: simple_compute::Pass,
	neighbor_max_pass: simple_compute::Pass,
	gather_pass: simple_tile::Pass,
	/// The GPU counters around the tile max, the neighbor max, and the gather.
	counters: [ghi::CounterHandle; 3],
	/// Which debug views to write this frame.
	debug_views: DebugViews,
	/// Counts the frames drawn, which cycles the sample jitter so it does not sit still on a still image.
	frame: u32,
	/// Previous frame's camera view, so static frames with zero transform/deformation motion bypass the pass zero-copy.
	previous_view: Option<crate::rendering::View>,
}

impl Entity for MotionBlurPass {}

impl MotionBlurPass {
	/// Creates a motion blur pass for one sink, which draws with the settings of its [`MotionBlur`] feature, and remaps
	/// `main` for downstream passes.
	///
	/// Panics when the sink has no `Velocity` target, because its scene pipeline isn't the visibility pipeline.
	pub fn new(render_pass_builder: &mut RenderPassBuilder) -> Self {
		let source = render_pass_builder.read_from("main");
		let velocity: ghi::BaseImageHandle = render_pass_builder
			.try_read_from("Velocity")
			.expect(
			"Motion blur has no `Velocity` target to read. The most likely cause is a sink whose scene pipeline isn't the visibility pipeline, which writes it. Install the visibility pipeline before motion blur, or leave motion blur out.",
			)
			.into();
		let depth = render_pass_builder.read_from("Depth");
		let main_format = render_pass_builder.format_of("main");
		// The blur's tile output, which the builder gives the uses that needs.
		let output = render_pass_builder
			.create_main_render_target(ghi::resources::image::Builder::new(main_format, ghi::Uses::Image).name("Motion Blur"));

		let [tile_max, neighbor_max] = [
			("Motion Blur Tile Max", "byte_engine/rendering/motion_blur/tile-max.pipeline"),
			(
				"Motion Blur Neighbor Max",
				"byte_engine/rendering/motion_blur/neighbor-max.pipeline",
			),
		]
		.map(|(label, id)| render_pass_builder.compute_pipeline(label, id));
		let gather = render_pass_builder.tile_pipeline(
			"Motion Blur",
			"byte_engine/rendering/motion_blur/gather.pipeline",
			&[output.format()],
		);
		let debug_views = render_pass_builder.debug_views(&MOTION_BLUR_DEBUG_VIEWS);
		let counters = ["motion-blur-tile-max", "motion-blur-neighbor-max", "motion-blur-gather"]
			.map(|name| render_pass_builder.create_gpu_counter(name));
		let parameters = render_pass_builder.create_parameters("Motion Blur Parameters");
		let context = render_pass_builder.context();
		let tile_buffer = |context: &mut ghi::implementation::Context, name| {
			context.build_buffer::<[[f32; 2]]>(
				ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
					.name(name)
					.length(MAX_TILES as usize),
			)
		};
		let tile_max_buffer = tile_buffer(context, "Motion Blur Tile Max");
		let neighbor_max_buffer = tile_buffer(context, "Motion Blur Neighbor Max");
		// Every stage fetches exact texels.
		let sampler = context.build_sampler(
			ghi::resources::sampler::Builder::new()
				.filtering_mode(ghi::FilteringModes::Closest)
				.mip_map_mode(ghi::FilteringModes::Closest),
		);
		let read = ghi::Layouts::Read;

		let tile_max_pass = tile_max.bind(
			"Motion Blur Tile Max Descriptor Set",
			&[
				simple_compute::Resource::combined_image_sampler("velocity_texture", velocity, sampler, read),
				simple_compute::Resource::buffer("parameters", parameters),
				simple_compute::Resource::buffer("tile_max", tile_max_buffer),
			],
		);
		let neighbor_max_pass = neighbor_max.bind(
			"Motion Blur Neighbor Max Descriptor Set",
			&[
				simple_compute::Resource::buffer("parameters", parameters),
				simple_compute::Resource::buffer("tile_max", tile_max_buffer),
				simple_compute::Resource::buffer("neighbor_max", neighbor_max_buffer),
			],
		);
		let gather_pass = gather.bind(
			"Motion Blur Descriptor Set",
			&[
				simple_tile::Resource::combined_image_sampler("scene_texture", source, sampler, read),
				simple_tile::Resource::combined_image_sampler("velocity_texture", velocity, sampler, read),
				simple_tile::Resource::combined_image_sampler("depth_texture", depth, sampler, read),
				simple_tile::Resource::buffer("parameters", parameters),
				simple_tile::Resource::buffer("neighbor_max", neighbor_max_buffer),
				simple_tile::Resource::image_array(DEBUG_VIEW_TARGETS_BINDING, debug_views.targets()),
			],
			&[simple_tile::Output::new("result", output)],
		);

		Self {
			parameters,
			tile_max_pass,
			neighbor_max_pass,
			gather_pass,
			counters,
			debug_views,
			frame: 0,
			previous_view: None,
		}
	}
}

impl RenderPass<MotionBlur> for MotionBlurPass {
	/// Tells the sink how far this pass smears motion, so variable rate shading can coarsen what it blurs. The sink
	/// closes the shutter under reduced motion, as [`MotionBlur::settings`] does.
	fn hints(&self, feature: &MotionBlur) -> PassHints {
		let settings = feature.settings(MotionPreference::Full);
		PassHints {
			motion_blur: Some(MotionBlurReach {
				shutter: settings.shutter,
				max_radius: settings.max_blur_radius.clamp(0.0, TILE_WIDTH as f32),
			}),
			..PassHints::default()
		}
	}

	fn prepare<'a>(
		&mut self,
		feature: &mut MotionBlur,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let settings = feature.settings(sink.motion());
		self.frame = self.frame.wrapping_add(1);
		let fraction = shutter_fraction(settings.shutter, sink.frame_interval());
		let shown = self.debug_views.shown(sink, 0..MOTION_BLUR_DEBUG_VIEWS.len());
		let static_frame = !sink.has_scene_motion() && self.previous_view == Some(sink.view());
		self.previous_view = Some(sink.view());
		// A closed shutter or a static frame blurs nothing, so `main` passes through zero-copy unless a debug view runs.
		if (fraction <= 0.0 || static_frame) && shown.views == 0 {
			return None;
		}
		let extent = sink.extent();
		let tiles = [extent.width().div_ceil(TILE_WIDTH), extent.height().div_ceil(TILE_WIDTH)];
		if tiles[0] * tiles[1] > MAX_TILES {
			log::error!(
				"Motion blur was skipped. The most likely cause is a window of {} by {} pixels, more than the {MAX_TILES} tiles of {TILE_WIDTH} pixels the pass holds. Make the window smaller or raise `MAX_TILES`.",
				extent.width(),
				extent.height()
			);
			return None;
		}
		let (Some(tile_max), Some(neighbor_max), Some(gather)) = (
			self.tile_max_pass.ready(frame),
			self.neighbor_max_pass.ready(frame),
			self.gather_pass.ready(frame),
		) else {
			return None;
		};
		*frame.map(self.parameters) = motion_blur_shader_data(
			&settings,
			fraction,
			tiles,
			(extent, sink.render_extent()),
			sink.view().depth_unprojection(),
			self.frame,
			shown,
		);
		let [tile_max_counter, neighbor_max_counter, gather_counter] = self.counters;
		// One 16x16 workgroup per tile, and one lane per tile for the neighbor max.
		let tile_max_extent = Extent::rectangle(tiles[0] * TILE_MAX_WORKGROUP_WIDTH, tiles[1] * TILE_MAX_WORKGROUP_WIDTH);
		let tile_extent = Extent::rectangle(tiles[0], tiles[1]);
		Some(crate::rendering::render_pass::allocate_render_command(
			frame_allocator,
			move |command_buffer| {
				command_buffer.region(
					|label| label.write_str("Motion Blur"),
					|command_buffer| {
						command_buffer.counter(tile_max_counter, |command_buffer| {
							tile_max.record(command_buffer, tile_max_extent)
						});
						command_buffer.counter(neighbor_max_counter, |command_buffer| {
							neighbor_max.record(command_buffer, tile_extent)
						});
						command_buffer.counter(gather_counter, |command_buffer| gather.record(command_buffer, extent));
					},
				);
			},
		))
	}
}

/// Builds one sink's blur constants for a frame whose shutter covers `fraction` of the motion over `tiles` tiles of the
/// output extent, whose `Velocity` and `Depth` have the render extent, and whose view unprojects depth through
/// `depth_unprojection`, writing the `shown` debug views.
fn motion_blur_shader_data(
	settings: &MotionBlurPassSettings,
	fraction: f32,
	tiles: [u32; 2],
	(output_extent, render_extent): (Extent, Extent),
	(numerator, offset): (f32, f32),
	frame: u32,
	shown: ShownDebugViews,
) -> MotionBlurShaderData {
	MotionBlurShaderData {
		shutter_fraction: fraction,
		max_radius: settings.max_blur_radius.clamp(0.0, TILE_WIDTH as f32),
		tiles,
		extent: [output_extent.width(), output_extent.height()],
		render_scale: [
			render_extent.width() as f32 / output_extent.width() as f32,
			render_extent.height() as f32 / output_extent.height() as f32,
		],
		depth_unproject: [numerator, offset],
		// The noise shifts by this much per frame and repeats after 64 frames.
		noise_offset: 5.588_238 * (frame % 64) as f32,
		taps: settings.taps.clamp(1, MAX_TAPS),
		debug_view_first_slot: shown.first_slot,
		debug_views: shown.views,
		_padding: [0; 3],
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::{ExecutableProgram, Lane, Texture, Value};

	use super::*;
	use crate::configuration::{ConfigurationValue, apply_setting};
	use crate::rendering::shaders::shader_vm_test::{
		PIXEL_TILE, assert_rgba_close, asset_source, compile, config, empty_image, rgba, run_at, run_pixel,
	};

	/// The shader declares one `bool` member per debug view, consecutive and in the order the Rust list declares them.
	#[test]
	fn debug_views_are_declared_in_order() {
		let members = MOTION_BLUR_DEBUG_VIEWS
			.iter()
			.map(|view| format!("\tdebug_view_{}: bool,\n", view.replace('-', "_")))
			.collect::<String>();

		assert!(
			asset_source("motion_blur/layouts/parameters.besl").contains(&members),
			"{members}"
		);
	}

	/// The `taps` parameter takes whole numbers from 1 to the shader's limit of 32, and the feature applies queued
	/// values and reports them.
	#[test]
	fn controls_apply_queued_taps_and_report_them() {
		let settings = MotionBlurPassSettings::default();
		let text = |value: &str| ConfigurationValue::Text(value.to_string());
		let (updated, effective) = apply_setting(settings, MotionBlurPassSettings::SETTINGS, "", "taps", &text("4")).unwrap();
		assert_eq!((updated.taps, effective), (4, ConfigurationValue::Integer(4)));
		for value in [ConfigurationValue::Integer(0), ConfigurationValue::Float(2.5), text("many")] {
			assert!(
				apply_setting(settings, MotionBlurPassSettings::SETTINGS, "", "taps", &value).is_err(),
				"{value:?}"
			);
		}
		use crate::configuration::{Configuration, ConfigurationUpdateState};

		let configuration = Configuration::new();
		let port = configuration.register("render.motion-blur.");
		let mut feature = MotionBlur::new(MotionBlurPassSettings::default(), port);
		let set = configuration.update("render.motion-blur.taps", ConfigurationValue::Integer(12));
		let rejected = configuration.update("render.motion-blur.taps", ConfigurationValue::Integer(33));

		feature.drain();
		assert_eq!(feature.settings(MotionPreference::Full).taps, 12);
		assert!(
			matches!(configuration.event(set).unwrap().state(), ConfigurationUpdateState::Set { value } if *value == ConfigurationValue::Integer(12))
		);
		assert!(matches!(
			configuration.event(rejected).unwrap().state(),
			ConfigurationUpdateState::NotSet { .. }
		));
	}

	#[test]
	fn reduced_motion_closes_the_shutter_and_full_motion_restores_it() {
		use crate::configuration::Configuration;

		let configuration = Configuration::new();
		let settings = MotionBlurPassSettings::default();
		let feature = MotionBlur::new(settings, configuration.register("render.motion-blur."));

		assert_eq!(feature.settings(MotionPreference::Reduced).shutter, MediaTime::ZERO);
		assert_eq!(feature.settings(MotionPreference::Full), settings);
	}

	#[test]
	fn shutter_fraction_follows_the_frame_interval() {
		let frame = MediaTime::from_micros(16_667);
		assert_eq!(shutter_fraction(MediaTime::from_micros(8_333), MediaTime::ZERO), 0.0);
		assert_eq!(shutter_fraction(MediaTime::ZERO, frame), 0.0);
		assert_eq!(shutter_fraction(MediaTime::from_micros(100_000), frame), 1.0);
		assert!((shutter_fraction(MediaTime::from_micros(8_333), frame) - 0.5).abs() < 1e-3);
	}

	/// The fixture image: two tiles wide and one tall.
	const WIDTH: u32 = 64;
	const HEIGHT: u32 = 8;
	const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
	const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

	/// One column of the fixture: its color, its motion in pixels, and its linear depth.
	#[derive(Clone, Copy)]
	struct Column {
		color: [f32; 4],
		motion: [f32; 2],
		depth: f32,
	}

	/// The fixture view's depth unprojection, for a near plane 0.1 m and a far plane 100 m away.
	fn depth_unprojection() -> (f32, f32) {
		crate::rendering::View::new_perspective(
			math::Degrees::new(60.0),
			1.0,
			0.1,
			100.0,
			math::Point::origin(),
			math::UnitVector::z_axis(),
		)
		.depth_unprojection()
	}

	/// Writes the shared constants of a frame whose shutter covers `fraction` of the motion into `parameters`, for an
	/// output of [`WIDTH`] by [`HEIGHT`] over `Velocity` and `Depth` of `render_extent`.
	fn write_parameters(parameters: &mut besl::vm::Buffer, fraction: f32, render_extent: Extent) {
		let tiles = [WIDTH.div_ceil(TILE_WIDTH), HEIGHT.div_ceil(TILE_WIDTH)];
		let data = motion_blur_shader_data(
			&MotionBlurPassSettings::default(),
			fraction,
			tiles,
			(Extent::rectangle(WIDTH, HEIGHT), render_extent),
			depth_unprojection(),
			1,
			ShownDebugViews::default(),
		);
		for (name, value) in [
			("shutter_fraction", Value::F32(data.shutter_fraction)),
			("max_radius", Value::F32(data.max_radius)),
			("tiles", Value::Vec2U(data.tiles)),
			("extent", Value::Vec2U(data.extent)),
			("render_scale", Value::Vec2F(data.render_scale)),
			("depth_unproject", Value::Vec2F(data.depth_unproject)),
			("noise_offset", Value::F32(data.noise_offset)),
			("taps", Value::U32(data.taps)),
		] {
			parameters.write(name, value).expect(
				"Failed to initialize motion blur parameters. The most likely cause is a changed production buffer layout.",
			);
		}
	}

	/// Links a checked-in motion blur shader.
	fn program(asset: &str) -> ExecutableProgram {
		compile(&simple_compute::compile_test_program(
			&besl::Builtins::new(),
			&asset_source(asset),
		))
	}

	/// Runs the tile max over `velocity`, a `Velocity` image of `render_extent`, for an output of [`WIDTH`] by
	/// [`HEIGHT`], and returns each tile's longest blur.
	fn tile_max(velocity: &mut besl::vm::Texture, fraction: f32, render_extent: Extent) -> Vec<[f32; 2]> {
		let program = program("motion_blur/tile-max.besl");
		let mut parameters = program.buffer("parameters");
		write_parameters(&mut parameters, fraction, render_extent);
		let mut tile_max = program.buffer("tile_max");
		let tiles = [WIDTH.div_ceil(TILE_WIDTH), HEIGHT.div_ceil(TILE_WIDTH)];
		for tile_y in 0..tiles[1] {
			for tile_x in 0..tiles[0] {
				let width = TILE_MAX_WORKGROUP_WIDTH;
				let lanes: Vec<_> = (0..width * width)
					.map(|lane| Lane {
						thread_idx: lane,
						thread_id: [tile_x * width + lane % width, tile_y * width + lane / width],
						..Lane::default()
					})
					.collect();
				let mut descriptors = program.bindings();
				descriptors.bind_texture("velocity_texture", velocity);
				descriptors.bind_buffer("parameters", &mut parameters);
				descriptors.bind_buffer("tile_max", &mut tile_max);
				program
					.run_workgroup(&mut descriptors, &config(), &lanes)
					.expect("The tile max workgroup runs in the VM.");
			}
		}
		(0..(tiles[0] * tiles[1]) as usize)
			.map(|index| tile_max.read_as::<[f32; 2]>(index).expect("A tile max value"))
			.collect()
	}

	/// Blurs every pixel of an image whose every row is `columns`, through the three production stages, for a frame
	/// whose shutter covers `fraction` of the motion.
	fn blur(columns: &[Column], fraction: f32) -> Vec<[f32; 4]> {
		blur_with_cap(columns, fraction, MotionBlurPassSettings::default().taps)
	}

	fn blur_with_cap(columns: &[Column], fraction: f32, taps: u32) -> Vec<[f32; 4]> {
		assert_eq!(columns.len(), WIDTH as usize);
		let row = |texel: &dyn Fn(&Column) -> [f32; 4]| -> Vec<[f32; 4]> {
			(0..HEIGHT).flat_map(|_| columns.iter().map(texel)).collect()
		};
		let mut scene = Texture::from_texels(WIDTH, HEIGHT, &row(&|column| column.color));
		let mut velocity = Texture::from_texels(WIDTH, HEIGHT, &row(&|column| [column.motion[0], column.motion[1], 0.0, 0.0]));
		let (numerator, offset) = depth_unprojection();
		let mut depth = Texture::from_texels(
			WIDTH,
			HEIGHT,
			&row(&|column| [numerator / column.depth - offset, 0.0, 0.0, 0.0]),
		);
		let full = Extent::rectangle(WIDTH, HEIGHT);
		let tiles = tile_max(&mut velocity, fraction, full);

		let neighbor_program = program("motion_blur/neighbor-max.besl");
		let mut parameters = neighbor_program.buffer("parameters");
		write_parameters(&mut parameters, fraction, full);
		let mut tile_max = neighbor_program.buffer("tile_max");
		for (index, value) in tiles.iter().enumerate() {
			tile_max.write(index, Value::Vec2F(*value)).expect("A tile max value");
		}
		let mut neighbor_max = neighbor_program.buffer("neighbor_max");
		for tile in 0..tiles.len() as u32 {
			let mut descriptors = neighbor_program.bindings();
			descriptors.bind_buffer("parameters", &mut parameters);
			descriptors.bind_buffer("tile_max", &mut tile_max);
			descriptors.bind_buffer("neighbor_max", &mut neighbor_max);
			run_at(
				&neighbor_program,
				&mut descriptors,
				[tile % WIDTH.div_ceil(TILE_WIDTH), tile / WIDTH.div_ceil(TILE_WIDTH)],
			);
		}

		let gather = program("motion_blur/gather.besl");
		let mut gather_parameters = gather.buffer("parameters");
		write_parameters(&mut gather_parameters, fraction, full);
		gather_parameters.write("taps", Value::U32(taps)).expect("The gather tap limit");
		let mut gather_neighbors = gather.buffer("neighbor_max");
		for index in 0..tiles.len() {
			let value = neighbor_max.read(index).expect("A neighbor max value");
			gather_neighbors.write(index, value).expect("A neighbor max value");
		}
		let mut result = empty_image(WIDTH, HEIGHT);
		let mut debug_targets = empty_image(WIDTH, HEIGHT);
		for y in 0..HEIGHT {
			for x in 0..WIDTH {
				let mut descriptors = gather.bindings();
				descriptors.bind_texture("scene_texture", &mut scene);
				descriptors.bind_texture("velocity_texture", &mut velocity);
				descriptors.bind_texture("depth_texture", &mut depth);
				descriptors.bind_buffer("parameters", &mut gather_parameters);
				descriptors.bind_buffer("neighbor_max", &mut gather_neighbors);
				descriptors.bind_image("debug_view_targets", &mut debug_targets);
				descriptors.bind_output_image(0, &mut result);
				run_pixel(&gather, &mut descriptors, [x, y], PIXEL_TILE, [WIDTH, HEIGHT]);
			}
		}
		(0..WIDTH).map(|x| rgba(&result, [x, HEIGHT / 2])).collect()
	}

	/// The left half red and the right half blue, every column `depth` meters away and moving by `motion`.
	fn halves(motion: [f32; 2]) -> Vec<Column> {
		(0..WIDTH)
			.map(|x| Column {
				color: if x < WIDTH / 2 { RED } else { BLUE },
				motion,
				depth: 5.0,
			})
			.collect()
	}

	/// A still image, or a moving one under a closed shutter, passes through.
	#[test]
	fn a_still_image_or_a_closed_shutter_passes_through() {
		for (motion, fraction) in [([0.0, 0.0], 1.0), ([16.0, 0.0], 0.0)] {
			let blurred = blur(&halves(motion), fraction);
			for (x, color) in blurred.iter().enumerate() {
				assert_rgba_close(*color, halves([0.0, 0.0])[x].color, 1e-6);
			}
		}
	}

	#[test]
	fn short_streaks_stop_at_pixel_density_and_long_streaks_use_the_extra_taps() {
		let short = halves([4.0, 0.0]);
		assert_eq!(blur_with_cap(&short, 1.0, 8), blur_with_cap(&short, 1.0, 4));
		let long = halves([16.0, 0.0]);
		assert_ne!(blur_with_cap(&long, 1.0, 8), blur_with_cap(&long, 1.0, 4));
	}

	/// A camera pan moves every pixel alike, which the old matrix-only blur left sharp.
	#[test]
	fn a_pan_mixes_the_halves_across_their_edge() {
		let blurred = blur(&halves([16.0, 0.0]), 1.0);
		for x in [30, 31, 32, 33] {
			let [red, _, blue, alpha] = blurred[x];
			assert!(
				red > 0.05 && blue > 0.05 && (red + blue - 1.0).abs() < 1e-4 && alpha == 1.0,
				"{x}: {red} {blue}"
			);
		}
		// Farther from the edge than the blur reaches, only one color mixes.
		assert_rgba_close(blurred[8], RED, 1e-4);
		assert_rgba_close(blurred[56], BLUE, 1e-4);
	}

	/// A red object in front, moving right, over a still blue background, and the reverse.
	fn object_over_background(object_motion: [f32; 2], background_motion: [f32; 2]) -> Vec<Column> {
		(0..WIDTH)
			.map(|x| match x < WIDTH / 2 {
				true => Column {
					color: RED,
					motion: object_motion,
					depth: 2.0,
				},
				false => Column {
					color: BLUE,
					motion: background_motion,
					depth: 10.0,
				},
			})
			.collect()
	}

	/// A moving object blurs past its own silhouette over the still background behind it, and a still object stays
	/// sharp in front of a background that moves behind it.
	#[test]
	fn objects_blur_by_their_own_motion_over_their_background() {
		let blurred = blur(&object_over_background([16.0, 0.0], [0.0, 0.0]), 1.0);
		let [red, _, blue, _] = blurred[33];
		assert!(red > 0.05 && blue > 0.05, "{red} {blue}");
		// Past the object's reach the background stays sharp.
		assert_rgba_close(blurred[50], BLUE, 1e-4);

		let blurred = blur(&object_over_background([0.0, 0.0], [16.0, 0.0]), 1.0);
		for x in [28, 30, 31] {
			assert_rgba_close(blurred[x], RED, 1e-3);
		}
	}

	/// A tile's blur is half its fastest pixel's motion over the shutter, held to the longest blur.
	#[test]
	fn tile_max_keeps_the_longest_blur_held_to_the_radius() {
		let mut columns = halves([0.0, 0.0]);
		columns[5].motion = [6.0, -2.0];
		columns[40].motion = [500.0, 0.0];
		let row: Vec<_> = (0..HEIGHT)
			.flat_map(|_| columns.iter().map(|column| [column.motion[0], column.motion[1], 1.0, 1.0]))
			.collect();
		let mut velocity = Texture::from_texels(WIDTH, HEIGHT, &row);
		let tiles = tile_max(&mut velocity, 0.5, Extent::rectangle(WIDTH, HEIGHT));
		let close = |actual: [f32; 2], expected: [f32; 2]| {
			(actual[0] - expected[0]).abs() < 1e-4 && (actual[1] - expected[1]).abs() < 1e-4
		};
		assert!(close(tiles[0], [1.5, -0.5]), "{:?}", tiles[0]);
		assert!(close(tiles[1], [32.0, 0.0]), "{:?}", tiles[1]);
	}

	/// After an upscaling pass, `Velocity` has the render extent and its motion is in render pixels, while the tiles
	/// cover the output. At render scale 0.5, a render pixel moving 6 render pixels is 12 output pixels of motion,
	/// and it blurs the tile of the output pixels over it, not the tile its render coordinates would name.
	#[test]
	fn tile_max_reads_a_render_extent_velocity_in_output_pixels() {
		let render = Extent::rectangle(WIDTH / 2, HEIGHT / 2);
		let mut texels = vec![[0.0, 0.0, 1.0, 1.0]; (render.width() * render.height()) as usize];
		// Render column 20 lies under output columns 40 and 41, in the second tile.
		for row in 0..render.height() {
			texels[(row * render.width() + 20) as usize] = [6.0, 0.0, 1.0, 1.0];
		}
		let mut velocity = Texture::from_texels(render.width(), render.height(), &texels);
		let tiles = tile_max(&mut velocity, 0.5, render);
		assert_eq!(tiles[0], [0.0, 0.0]);
		// 12 output pixels over a shutter of half the frame, halved to reach either end: 3 pixels.
		assert!((tiles[1][0] - 3.0).abs() < 1e-4 && tiles[1][1].abs() < 1e-4, "{:?}", tiles[1]);
	}
}
