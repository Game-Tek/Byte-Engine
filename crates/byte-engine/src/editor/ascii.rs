//! The picture behind the editor's main screen: the game's running frame drawn as ASCII text on the GPU, which clears
//! away to reveal the frame as the main screen closes. See "Main screen" in the
//! [editor's design](/docs/develop/editor#main-screen).
//!
//! [`Ascii`] owns the packed Slug outlines of the ramp's nine visible characters and registers [`AsciiPass`], which
//! averages `main` into per-cell colors (`frame_colors.besl`), picks each cell's character and palette color
//! (`ascii_cells.besl`), and blends the dark sheet and glyph outlines directly onto `main` (`ascii_draw.besl`) with
//! zero CPU readback and zero UI text elements. [`Picture`] tracks the grid and transition progress on [`super::Shell`].

use ghi::{
	context::ContextCreate as _,
	submission::{
		command_buffer::{
			BoundPassPipelineLayoutMode as _, BoundScreenPipelineMode as _, CommandBufferRecording as _,
			CommonCommandBufferMode as _, RasterizationRenderPassMode as _,
		},
		frame::Frame as _,
	},
};
use utils::{Extent, RGBA};

use crate::core::handle::Handle;
use crate::editor::kit::theme::{ACCENT, VALUE_FONT, hex};
use crate::rendering::render_pass::{
	RenderFeature, RenderPass, RenderPassBuilder, RenderPassReturn, allocate_render_command, simple_compute,
};
use crate::rendering::scene::adoption::PublishedSets;
use crate::rendering::{PipelineManagerClient, PipelineRef, RenderFeatureId, Renderer, Sink, SinkScope};
use crate::ui::Size;
use crate::ui::font::TextSystem;
use crate::ui::render_pass::{BAND_OVERLAP, SlugCurves};

/// The most characters the picture is wide and tall. A larger window gets larger characters, so its work is bounded.
const MAX_COLUMNS: u32 = 320;
const MAX_ROWS: u32 = 192;
const MAX_CELLS: usize = (MAX_COLUMNS * MAX_ROWS) as usize;
/// The smallest font size the picture is drawn at, in layout units.
const MIN_FONT_SIZE: f32 = 6.0;

/// How long the whole window takes to turn into text, or back, in seconds.
const CHANGE: f32 = 0.9;

/// The nine visible characters from the emptiest to the densest (index 0 is space).
const VISIBLE_RAMP: &[u8; 9] = b".:-=+xo#@";
/// Alpha of the dark sheet behind the text (`#090A0C`), matching the original main screen backdrop.
const SHEET_ALPHA: f32 = 0.97;

/// Curve and band buffer capacities for packing the nine visible ramp glyphs (32 KiB total, L1-cache resident).
const ASCII_CURVE_CAPACITY: usize = 1024;
const ASCII_BAND_CAPACITY: usize = 4096;
/// Sentinel stored in [`GlyphEntry::location`] when a font outline is unavailable.
const MISSING_GLYPH: u32 = u32::MAX;

/// Fallback character metrics used when no font is available (matches `ui::font` fallback factors).
const FALLBACK_WIDTH_EM: f32 = 0.6;
const FALLBACK_LINE_HEIGHT_EM: f32 = 1.2;
const FALLBACK_ASCENT_EM: f32 = 0.8;

/// The colors the text is drawn in: greys by brightness, then a pale and a vivid color of each of six hues from red on,
/// and last the logo's green.
const COLORS: [RGBA; 16] = [
	hex(0x5C6068, 1.0),
	hex(0x9A9EA8, 1.0),
	hex(0xF2F4F8, 1.0),
	hex(0xA88482, 1.0),
	hex(0xFF7A70, 1.0),
	hex(0xA89F82, 1.0),
	hex(0xFFC45C, 1.0),
	hex(0x86A586, 1.0),
	hex(0x8BE07A, 1.0),
	hex(0x82A5A5, 1.0),
	hex(0x63E0DC, 1.0),
	hex(0x7E92B0, 1.0),
	hex(0x7FA8FF, 1.0),
	hex(0x9C86A8, 1.0),
	hex(0xD98CFF, 1.0),
	ACCENT,
];

/// The logo, BΞ, whose every dot is [`LOGO_DOT`] characters wide and tall, which is about square. Built from characters,
/// it's bold in any font.
const LOGO: [&[u8]; 10] = [
	b"#######...########",
	b"########..########",
	b"###..###..........",
	b"###..###..........",
	b"#######....######.",
	b"#######....######.",
	b"###..###..........",
	b"###..###..........",
	b"########..########",
	b"#######...########",
];
const LOGO_DOT: [u32; 2] = [4, 2];
const LOGO_COLUMNS: u32 = LOGO[0].len() as u32 * LOGO_DOT[0];
const LOGO_ROWS: u32 = LOGO.len() as u32 * LOGO_DOT[1];

/// Packs [`LOGO`] into ten 18-bit row masks grouped into three `vec4u` words for [`AsciiParameters`].
const fn logo_masks() -> [[u32; 4]; 3] {
	let mut rows = [0u32; 12];
	let mut y = 0;
	while y < LOGO.len() {
		let line = LOGO[y];
		let mut bits = 0u32;
		let mut x = 0;
		while x < line.len() {
			if line[x] == b'#' {
				bits |= 1u32 << x;
			}
			x += 1;
		}
		rows[y] = bits;
		y += 1;
	}
	[
		[rows[0], rows[1], rows[2], rows[3]],
		[rows[4], rows[5], rows[6], rows[7]],
		[rows[8], rows[9], rows[10], rows[11]],
	]
}

const LOGO_MASKS: [[u32; 4]; 3] = logo_masks();

/// The `Block` struct is the part of the grid the picture leaves dark, in the window's middle: the logo at its top, and
/// the main screen's actions at its foot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Block {
	left: u32,
	top: u32,
	/// The rows it takes, or 0 in a window too small for it.
	rows: u32,
}

impl Block {
	/// The block keeps one dot free on either side of the logo.
	const COLUMNS: u32 = LOGO_COLUMNS + 2 * LOGO_DOT[0];
	/// The logo with one dot free over it and two under it.
	const HEAD: u32 = LOGO_ROWS + 3 * LOGO_DOT[1];
}

/// The `Grid` struct places the picture's characters in the window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Grid {
	columns: u32,
	rows: u32,
	/// A character's width and height as parts of the window's.
	cell: [f32; 2],
	font_size: f32,
	block: Block,
	/// How far the middle of the main screen's actions is under the window's, in layout units.
	pub(crate) actions: f32,
}

impl Grid {
	/// Covers a window of `viewport` with characters that take `em`, a width and a height in multiples of the font size,
	/// and leaves room under the logo for actions that are `actions` layout units high.
	pub(crate) fn cover(viewport: Size, em: Size, actions: f32) -> Self {
		let font_size = MIN_FONT_SIZE
			.max(viewport.x() / (MAX_COLUMNS as f32 * em.x()))
			.max(viewport.y() / (MAX_ROWS as f32 * em.y()));
		let [width, height] = [em.x() * font_size, em.y() * font_size];
		let cell = [width / viewport.x(), height / viewport.y()];
		// The actions take whole rows, and one of the logo's dots stays free under them.
		let foot = (actions / height).ceil() as u32;
		let (across, down) = (1.0 / cell[0], 1.0 / cell[1]);
		let rows = Block::HEAD + foot + LOGO_DOT[1];
		// Without a block, the actions take the window's middle.
		let (mut block, mut middle) = (Block::default(), down * 0.5);
		if across >= Block::COLUMNS as f32 && down >= rows as f32 {
			block = Block {
				left: ((across - Block::COLUMNS as f32) * 0.5).round() as u32,
				top: ((down - rows as f32) * 0.5).round() as u32,
				rows,
			};
			middle = (block.top + Block::HEAD) as f32 + foot as f32 * 0.5;
		}
		Self {
			columns: (across.ceil() as u32).min(MAX_COLUMNS),
			rows: (down.ceil() as u32).min(MAX_ROWS),
			cell,
			font_size,
			block,
			actions: (middle - down * 0.5) * height,
		}
	}

	#[cfg(test)]
	fn len(&self) -> usize {
		(self.columns * self.rows) as usize
	}
}

/// The `Picture` struct tracks the main screen background's layout and enter/exit animation state on [`super::Shell`].
///
/// The editor advances it each frame with [`Self::advance`], hands its state to [`Ascii::ask`], and the menu reads
/// [`Grid::actions`] from [`Self::grid`] to stay centered under the logo.
#[derive(Default)]
pub(crate) struct Picture {
	pub(crate) grid: Grid,
	/// How much of the window is text, from 0 to 1.
	pub(crate) shown: f32,
	/// How long text has been showing, in seconds.
	pub(crate) time: f32,
}

/// The `Moment` struct is what one [`Picture::advance`] step consumes.
pub(crate) struct Moment {
	/// The seconds since the previous tick.
	pub(crate) dt: f32,
	/// Whether the main screen is open.
	pub(crate) open: bool,
	/// Whether the GPU pipelines are compiled and ready to draw.
	pub(crate) ready: bool,
	pub(crate) grid: Grid,
}

impl Picture {
	/// Advances the transition and clock by `moment`, resetting when fully cleared.
	pub(crate) fn advance(&mut self, moment: &Moment) {
		if !moment.open && self.shown == 0.0 {
			return;
		}
		// Wait until the GPU pipelines are ready before fading in, and clamp long frames.
		let step = moment.dt.min(0.1) / CHANGE;
		let delta = if !moment.open {
			-step
		} else if moment.ready {
			step
		} else {
			0.0
		};
		self.shown = (self.shown + delta).clamp(0.0, 1.0);
		self.grid = moment.grid;
		self.time = if self.shown == 0.0 { 0.0 } else { self.time + moment.dt };
	}
}

/// The `Request` struct carries one frame's main-screen ASCII state from the editor to [`AsciiPass`].
#[derive(Clone, Copy)]
pub(crate) struct Request {
	pub(crate) camera: Handle,
	pub(crate) viewport: Size,
	pub(crate) grid: Grid,
	pub(crate) shown: f32,
	pub(crate) time: f32,
	pub(crate) pointer: [f32; 2],
	pub(crate) moves: bool,
}

/// Constant parameters shared by `frame_colors.besl`, `ascii_cells.besl`, and `ascii_draw.besl`; mirrors
/// `AsciiParameters` in `ascii_layout.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AsciiParameters {
	cell_pointer: [f32; 4],
	grid: [u32; 4],
	flags: [u32; 4],
	timing_font: [f32; 4],
	metrics: [f32; 4],
	logo0: [u32; 4],
	logo1: [u32; 4],
	logo2: [u32; 4],
}

/// Device-only averaged frame colors per cell; mirrors `CellColors` in `ascii_layout.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CellColors {
	colors: [u32; MAX_CELLS],
}

/// Device-only packed `(glyph_index | color_index << 8)` per cell; mirrors `PackedCells` in `ascii_layout.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PackedCells {
	cells: [u32; MAX_CELLS],
}

/// Em-space bounding box and band-buffer location of one packed ramp glyph; mirrors `GlyphEntry` in `ascii_layout.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GlyphEntry {
	bounds: [f32; 4],
	location: u32,
	pad: [u32; 3],
}

/// Packed Slug outlines for [`VISIBLE_RAMP`] and the 16 palette colors; mirrors `AsciiGlyphs` in `ascii_layout.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AsciiGlyphs {
	entries: [GlyphEntry; VISIBLE_RAMP.len()],
	colors: [[f32; 4]; COLORS.len()],
	curves: [[f32; 4]; ASCII_CURVE_CAPACITY],
	bands: [u32; ASCII_BAND_CAPACITY],
}

const _: () = assert!(size_of::<AsciiParameters>() == 128);
const _: () = assert!(size_of::<GlyphEntry>() == 32);
const _: () = assert!(size_of::<AsciiGlyphs>() == 33_312);

/// The `PackedFont` struct holds the packed GPU glyph outlines and em metrics of the active value font.
struct PackedFont {
	glyphs: Box<AsciiGlyphs>,
	count: u32,
	em: Size,
	ascent_em: f32,
}

impl PackedFont {
	/// Packs the nine visible ASCII characters from `VALUE_FONT` (or the default system font) into GPU Slug buffers.
	fn pack(fonts: crate::ui::Fonts<'_>) -> Self {
		let mut system = TextSystem::with_fonts(fonts);
		let face = system.face(Some(VALUE_FONT));
		let mut glyphs: Box<AsciiGlyphs> = bytemuck::zeroed_box();
		for (dst, color) in glyphs.colors.iter_mut().zip(COLORS) {
			*dst = color.into();
		}
		for entry in &mut glyphs.entries {
			entry.location = MISSING_GLYPH;
		}

		let (em, ascent_em) = match (
			system.outline(face, '#').map(|(_, o)| o.advance),
			system.line_metrics(face, 1.0),
		) {
			(Some(advance), Some(line)) => (Size::new(advance, line.line_height), line.ascent.max(FALLBACK_ASCENT_EM)),
			_ => (Size::new(FALLBACK_WIDTH_EM, FALLBACK_LINE_HEIGHT_EM), FALLBACK_ASCENT_EM),
		};

		let mut slug = SlugCurves::<()>::new(ASCII_CURVE_CAPACITY, ASCII_BAND_CAPACITY);
		let mut count = 0u32;
		for (index, &byte) in VISIBLE_RAMP.iter().enumerate() {
			if let Some((_, outline)) = system.outline(face, byte as char)
				&& let Some(packed) = slug.pack(&outline.curves, outline.bounds, BAND_OVERLAP)
			{
				glyphs.entries[index] = GlyphEntry {
					bounds: packed.bounds,
					location: packed.location,
					pad: [0; 3],
				};
				count += 1;
			}
		}
		glyphs.curves[..slug.curves().len()].copy_from_slice(slug.curves());
		glyphs.bands[..slug.bands().len()].copy_from_slice(slug.bands());

		Self {
			glyphs,
			count,
			em,
			ascent_em,
		}
	}
}

/// The `Ascii` struct is the render feature that draws the editor main screen's animated ASCII picture on the GPU.
/// Register it with [`register`], update fonts with [`Self::set_fonts`], and request frames with [`Self::ask`].
pub(crate) struct Ascii {
	asked: Option<Request>,
	ready: bool,
	font: PackedFont,
	glyph_revision: u64,
}

impl Ascii {
	fn new() -> Self {
		Self {
			asked: None,
			ready: false,
			font: PackedFont::pack(&[]),
			glyph_revision: 1,
		}
	}

	/// Re-packs the nine ASCII ramp glyphs when the editor's fonts finish loading.
	pub(crate) fn set_fonts(&mut self, fonts: crate::ui::Fonts<'_>) {
		self.font = PackedFont::pack(fonts);
		self.glyph_revision = self.glyph_revision.wrapping_add(1);
	}

	/// Character advance and line height in multiples of the font size for the currently packed value font.
	pub(crate) fn em(&self) -> Size {
		self.font.em
	}

	/// Whether all three GPU pipelines are compiled and ready to draw.
	pub(crate) fn ready(&self) -> bool {
		self.ready
	}

	/// Draws `asked` on the next frame, or stops drawing with `None`.
	pub(crate) fn ask(&mut self, asked: Option<Request>) {
		self.asked = asked;
	}
}

/// Registers the feature on `renderer`, after the gizmo and before the editor's UI overlay.
pub(crate) fn register(renderer: &mut Renderer) -> RenderFeatureId<Ascii> {
	renderer.add_render_pass(Ascii::new(), SinkScope::Windows)
}

impl RenderFeature for Ascii {
	type Pass = AsciiPass;

	fn name(&self) -> &'static str {
		"editor-ascii"
	}

	fn draws_over(&self) -> bool {
		true
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> AsciiPass {
		AsciiPass::new(builder)
	}

	/// The ASCII picture follows the live game frame, so it needs every frame while visible.
	fn needs_frame(&mut self) -> bool {
		self.asked.is_some()
	}
}

/// Target-bound resources created together when the sink supplies a `main` attachment to overlay.
struct OverlayTarget {
	main: ghi::ImageOrSwapchain,
	colors_pass: simple_compute::Pass,
	draw_pipeline: PipelineRef,
}

/// The `AsciiPass` struct runs the three GPU stages for one window sink: averaging `main` into per-cell colors,
/// selecting each cell's glyph and palette color, and blending the dark sheet and Slug glyphs onto `main`.
pub(crate) struct AsciiPass {
	target: Option<OverlayTarget>,
	cells_pass: simple_compute::Pass,
	pipeline_manager: PipelineManagerClient,
	draw_sets: PublishedSets,
	draw_resources: [simple_compute::Resource; 3],
	parameters: ghi::BufferHandle<AsciiParameters>,
	glyphs: ghi::BufferHandle<AsciiGlyphs>,
	uploaded_revision: [u64; ghi::MAX_FRAMES_IN_FLIGHT],
}

impl AsciiPass {
	const COLORS_PIPELINE: &'static str = "byte_engine/editor/frame_colors.pipeline";
	const CELLS_PIPELINE: &'static str = "byte_engine/editor/ascii_cells.pipeline";
	const DRAW_PIPELINE: &'static str = "byte_engine/editor/ascii_draw.pipeline";

	const OVER_FORMATS: [ghi::Formats; 5] = [
		ghi::Formats::RGBA16F,
		ghi::Formats::BGRAu8,
		ghi::Formats::RGBA8UNORM,
		ghi::Formats::BGRAsRGB,
		ghi::Formats::RGBA8sRGB,
	];

	fn new(builder: &mut RenderPassBuilder) -> Self {
		let over = builder.draw_over_main(&Self::OVER_FORMATS);
		let parameters = builder.create_parameters("Editor ASCII Parameters");
		let colors_pipeline = builder.compute_pipeline("Editor Frame Colors", Self::COLORS_PIPELINE);
		let cells_pipeline = builder.compute_pipeline("Editor ASCII Cells", Self::CELLS_PIPELINE);
		let pipeline_manager = builder.pipeline_manager().clone();

		let context = builder.context();
		let cell_colors: ghi::BufferHandle<CellColors> =
			context.build_buffer(ghi::resources::buffer::Builder::new(ghi::Uses::Storage).name("Editor ASCII Cell Colors"));
		let packed_cells: ghi::BufferHandle<PackedCells> =
			context.build_buffer(ghi::resources::buffer::Builder::new(ghi::Uses::Storage).name("Editor ASCII Packed Cells"));
		let glyphs: ghi::BufferHandle<AsciiGlyphs> = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Editor ASCII Glyphs")
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame),
		);

		let target = over.map(|target| {
			let main: ghi::ImageOrSwapchain = target.into();
			let draw_pipeline = pipeline_manager.request_pipeline_for_target(Self::DRAW_PIPELINE, target.format());
			let colors_pass = colors_pipeline.bind(
				"Editor Frame Colors Descriptor Set",
				&[
					simple_compute::Resource::image("source", main),
					simple_compute::Resource::buffer("parameters", parameters),
					simple_compute::Resource::buffer("cell_colors", cell_colors),
				],
			);
			OverlayTarget {
				main,
				colors_pass,
				draw_pipeline,
			}
		});
		let cells_pass = cells_pipeline.bind(
			"Editor ASCII Cells Descriptor Set",
			&[
				simple_compute::Resource::buffer("parameters", parameters),
				simple_compute::Resource::buffer("cell_colors", cell_colors),
				simple_compute::Resource::buffer("packed_cells", packed_cells),
			],
		);
		let draw_resources = [
			simple_compute::Resource::buffer("parameters", parameters),
			simple_compute::Resource::buffer("packed_cells", packed_cells),
			simple_compute::Resource::buffer("glyphs", glyphs),
		];

		Self {
			target,
			cells_pass,
			pipeline_manager,
			draw_sets: PublishedSets::default(),
			draw_resources,
			parameters,
			glyphs,
			uploaded_revision: [0; ghi::MAX_FRAMES_IN_FLIGHT],
		}
	}
}

/// Builds the 128-byte uniform payload shared by the three ASCII shaders for one frame.
fn build_parameters(request: &Request, extent: Extent, font: &PackedFont) -> AsciiParameters {
	let sx = extent.width() as f32 / request.viewport.x().max(1.0);
	let sy = extent.height() as f32 / request.viewport.y().max(1.0);
	let font_px = (request.grid.font_size * sx.min(sy)).max(1.0);
	AsciiParameters {
		cell_pointer: [
			request.grid.cell[0],
			request.grid.cell[1],
			request.pointer[0],
			request.pointer[1],
		],
		grid: [
			request.grid.columns,
			request.grid.rows,
			request.grid.block.left,
			request.grid.block.top,
		],
		flags: [request.grid.block.rows, u32::from(request.moves), font.count, 0],
		timing_font: [request.shown, request.time, font_px, font.ascent_em * font_px],
		metrics: [font.em.x() * font_px, font.em.y() * font_px, SHEET_ALPHA, 0.0],
		logo0: LOGO_MASKS[0],
		logo1: LOGO_MASKS[1],
		logo2: LOGO_MASKS[2],
	}
}

impl RenderPass<Ascii> for AsciiPass {
	fn prepare<'a>(
		&mut self,
		feature: &mut Ascii,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let request = feature.asked?;
		if sink.camera() != Some(request.camera) {
			return None;
		}
		let target = self.target.as_mut()?;
		let colors_pass = target.colors_pass.ready(frame)?;
		let cells_pass = self.cells_pass.ready(frame)?;
		let draw_sets = self.draw_sets.get(
			frame,
			&self.pipeline_manager,
			target.draw_pipeline,
			"Editor ASCII Draw Descriptor Set",
			&self.draw_resources,
		)?;
		let draw_pipeline = self.pipeline_manager.pipeline(target.draw_pipeline)?;
		let main = target.main;
		feature.ready = true;
		if request.shown <= 0.0 {
			return None;
		}

		// Upload packed Slug glyph outlines only when the font changed for this frame-in-flight copy.
		let sequence = frame.key().sequence_index() as usize;
		if self.uploaded_revision[sequence] != feature.glyph_revision {
			bytemuck::bytes_of_mut(frame.map(self.glyphs)).copy_from_slice(bytemuck::bytes_of(&*feature.font.glyphs));
			self.uploaded_revision[sequence] = feature.glyph_revision;
		}

		let extent = sink.extent();
		*frame.map(self.parameters) = build_parameters(&request, extent, &feature.font);
		let grid_extent = Extent::new(request.grid.columns, request.grid.rows, 1);

		Some(allocate_render_command(frame_allocator, move |command_buffer| {
			command_buffer.region(
				|label| label.write_str("Editor ASCII"),
				|command_buffer| {
					colors_pass.record(command_buffer, grid_extent);
					cells_pass.record(command_buffer, grid_extent);
					let attachments = [ghi::AttachmentInformation::color(
						main,
						ghi::Layouts::RenderTarget,
						ghi::LoadOp::Load,
						ghi::StoreOp::Store,
					)];
					let mut pass = command_buffer.render_pass(extent, &attachments);
					let draw_sets = pass.use_set_slice(&draw_sets.handles());
					let render_pass = pass.begin();
					let draw = render_pass.bind_screen_pipeline(draw_pipeline);
					draw.bind_descriptor_sets(&draw_sets);
					draw.draw_screen();
					render_pass.end_render_pass();
				},
			);
		}))
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::{Buffer, ExecutableProgram, Lane, Texture, Value};

	use super::*;
	use crate::rendering::shaders::shader_vm_test::{compile_source, config, run_at, write_pod};

	/// A window the logo doesn't fit, so only the picture is written.
	fn small() -> Grid {
		Grid::cover(Size::new(240, 160), Size::new(0.6, 1.3), 92.0)
	}

	fn rgba_to_u32([r, g, b, a]: [u8; 4]) -> u32 {
		u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | (u32::from(a) << 24)
	}

	fn test_font() -> PackedFont {
		PackedFont {
			glyphs: bytemuck::zeroed_box(),
			count: 9,
			em: Size::new(0.6, 1.3),
			ascent_em: 0.8,
		}
	}

	fn test_request(viewport: Size, grid: Grid, shown: f32, time: f32, moves: bool) -> Request {
		Request {
			camera: Handle::new(),
			viewport,
			grid,
			shown,
			time,
			pointer: [-10.0; 2],
			moves,
		}
	}

	/// Reusable VM harness for running `ascii_cells.besl` over one or more cells.
	struct CellsVm {
		program: ExecutableProgram,
		parameters: Buffer,
		cell_colors: Buffer,
		packed_cells: Buffer,
		columns: u32,
	}

	impl CellsVm {
		fn new(viewport: Size, grid: Grid, color: [u8; 4], shown: f32, time: f32, moves: bool) -> Self {
			let program = compile_source(include_str!("../../assets/editor/ascii_cells.besl"));
			let mut parameters = program.buffer("parameters");
			let extent = Extent::rectangle(viewport.x() as u32, viewport.y() as u32);
			write_pod(
				&mut parameters,
				&build_parameters(&test_request(viewport, grid, shown, time, moves), extent, &test_font()),
			);
			let mut colors_data: Box<CellColors> = bytemuck::zeroed_box();
			colors_data.colors[..grid.len()].fill(rgba_to_u32(color));
			let mut cell_colors = program.buffer("cell_colors");
			write_pod(&mut cell_colors, &*colors_data);
			let packed_cells = program.buffer("packed_cells");
			Self {
				program,
				parameters,
				cell_colors,
				packed_cells,
				columns: grid.columns,
			}
		}

		fn cell(&mut self, col: u32, row: u32) -> u32 {
			let mut descriptors = self.program.bindings();
			descriptors.bind_buffer("parameters", &mut self.parameters);
			descriptors.bind_buffer("cell_colors", &mut self.cell_colors);
			descriptors.bind_buffer("packed_cells", &mut self.packed_cells);
			run_at(&self.program, &mut descriptors, [col, row]);
			let words: &[u32] = bytemuck::cast_slice(self.packed_cells.bytes());
			words[(row * self.columns + col) as usize]
		}
	}

	#[test]
	fn a_cell_writes_one_character_in_the_color_nearest_its_own() {
		let grid = small();
		let viewport = Size::new(240, 160);
		let mut black = CellsVm::new(viewport, grid, [0, 0, 0, 255], 1.0, 0.0, false);
		let mut grey = CellsVm::new(viewport, grid, [200, 200, 200, 255], 1.0, 0.0, false);
		let mut red = CellsVm::new(viewport, grid, [255, 30, 30, 255], 1.0, 0.0, false);

		let first_grey = grey.cell(0, 0);
		let first_red = red.cell(0, 0);
		for row in 0..grid.rows {
			for col in 0..grid.columns {
				assert_eq!(black.cell(col, row) & 255, 0, "black is empty");
				assert_eq!(grey.cell(col, row), first_grey, "a flat grey frame is uniform");
				assert_eq!(red.cell(col, row), first_red, "a flat red frame is uniform");
			}
		}
		assert_eq!((first_red >> 8) as usize, 4, "vivid red picks COLORS[4]");
		assert!(
			(first_grey & 255) > 0 && (first_grey & 255) < (first_red & 255),
			"strong colors are denser"
		);
	}

	#[test]
	fn the_block_in_the_middle_holds_the_logo_over_the_actions() {
		const ACTIONS: f32 = 92.0;
		let expected_logo = LOGO.concat().iter().filter(|&&dot| dot == b'#').count() * 8;
		for [width, height] in [[600, 400], [800, 450], [1600, 900], [2560, 1440], [500, 1200]] {
			let viewport = Size::new(width, height);
			let grid = Grid::cover(viewport, Size::new(0.6, 1.3), ACTIONS);
			let row_height = grid.cell[1] * viewport.y();
			let mut vm = CellsVm::new(viewport, grid, [255, 30, 30, 255], 1.0, 0.0, false);

			let (mut last_logo_row, mut logo_cells, mut blank_in_block) = (None, 0usize, 0usize);
			for row in grid.block.top..grid.block.top + grid.block.rows {
				for col in grid.block.left..grid.block.left + Block::COLUMNS {
					let packed = vm.cell(col, row);
					if packed == 0 {
						blank_in_block += 1;
					} else {
						assert_eq!(packed, 8 | (15 << 8), "logo cells write '#' in LOGO_COLOR");
						logo_cells += 1;
						last_logo_row = Some(row as f32);
					}
				}
			}
			assert_eq!(logo_cells, expected_logo, "all logo dots written in {viewport:?}");
			assert_eq!(
				blank_in_block,
				(Block::COLUMNS * grid.block.rows) as usize - expected_logo,
				"rest of the block stays dark in {viewport:?}"
			);

			let foot = (last_logo_row.expect("the logo fits") + 1.0) * row_height;
			let middle = viewport.y() * 0.5 + grid.actions;
			assert!(
				middle - ACTIONS * 0.5 > foot,
				"the actions start under the logo in {viewport:?}"
			);
			let end = (grid.block.top + grid.block.rows) as f32 * row_height;
			assert!(middle + ACTIONS * 0.5 < end, "the actions end in the block in {viewport:?}");
			assert!(
				(grid.block.top as f32 * row_height - (viewport.y() - end)).abs() <= row_height * 1.01,
				"centered in {viewport:?}"
			);
		}
		assert_eq!(small().block.rows, 0, "small window omits the logo block");
	}

	#[test]
	fn a_grid_covers_any_window_within_its_limits() {
		for [width, height] in [[320, 200], [800, 450], [2560, 1440], [600, 4000]] {
			let grid = Grid::cover(Size::new(width, height), Size::new(0.6, 1.3), 92.0);
			assert!(grid.columns <= MAX_COLUMNS && grid.rows <= MAX_ROWS);
			assert!(
				grid.columns as f32 * grid.cell[0] > 0.999 && grid.rows as f32 * grid.cell[1] > 0.999,
				"{grid:?}"
			);
		}
	}

	#[test]
	fn the_text_waits_for_a_frame_and_rests_once_it_cleared() {
		let grid = small();
		let mut picture = Picture::default();
		let step = |picture: &mut Picture, open, ready| {
			picture.advance(&Moment {
				dt: 0.1,
				open,
				ready,
				grid,
			});
		};
		step(&mut picture, true, false);
		assert_eq!(picture.shown, 0.0, "nothing shows before pipelines are ready");
		(0..20).for_each(|_| step(&mut picture, true, true));
		assert_eq!(picture.shown, 1.0);
		(0..20).for_each(|_| step(&mut picture, false, true));
		assert_eq!((picture.shown, picture.time), (0.0, 0.0));
		step(&mut picture, false, true);
		assert_eq!((picture.shown, picture.time), (0.0, 0.0), "a closed main screen stays idle");
	}

	#[test]
	fn the_shader_averages_the_frame_over_each_cell() {
		let program = compile_source(include_str!("../../assets/editor/frame_colors.besl"));
		let mut parameters = program.buffer("parameters");
		let grid = Grid {
			columns: 2,
			rows: 1,
			cell: [0.5, 1.0],
			font_size: 10.0,
			block: Block::default(),
			actions: 0.0,
		};
		write_pod(
			&mut parameters,
			&build_parameters(
				&test_request(Size::new(16, 8), grid, 1.0, 0.0, false),
				Extent::rectangle(16, 8),
				&test_font(),
			),
		);
		let texels: Vec<[f32; 4]> = (0..16 * 8)
			.map(|texel| {
				if texel % 16 < 8 {
					[1.0, 0.0, 0.0, 1.0]
				} else {
					[0.0, 0.0, 1.0, 1.0]
				}
			})
			.collect();
		let mut source = Texture::from_texels(16, 8, &texels);
		let mut cell_colors = program.buffer("cell_colors");
		for column in 0..2 {
			let mut descriptors = program.bindings();
			descriptors.bind_texture("source", &mut source);
			descriptors.bind_buffer("parameters", &mut parameters);
			descriptors.bind_buffer("cell_colors", &mut cell_colors);
			run_at(&program, &mut descriptors, [column, 0]);
		}
		assert_eq!(cell_colors.bytes()[0..8], [255, 0, 0, 255, 0, 0, 255, 255]);
	}

	#[test]
	fn draw_shader_blends_sheet_and_packed_slug_glyphs() {
		let font = PackedFont::pack(&[]);
		let program = compile_source(include_str!("../../assets/editor/ascii_draw.besl"));
		let viewport = Size::new(240, 160);
		let extent = Extent::rectangle(240, 160);
		let grid = Grid::cover(viewport, font.em, 92.0);
		let params = build_parameters(&test_request(viewport, grid, 1.0, 0.0, false), extent, &font);
		let mut parameters = program.buffer("parameters");
		write_pod(&mut parameters, &params);

		let mut packed_data: Box<PackedCells> = bytemuck::zeroed_box();
		// Put '#' (index 8) in LOGO_COLOR (15) at cell (1, 1); leave (0, 0) empty.
		packed_data.cells[(grid.columns + 1) as usize] = 8 | (15 << 8);
		let mut packed_cells = program.buffer("packed_cells");
		write_pod(&mut packed_cells, &*packed_data);

		let mut glyphs = program.buffer("glyphs");
		write_pod(&mut glyphs, &*font.glyphs);

		let eval_pixel = |px: u32, py: u32, p: &mut Buffer, c: &mut Buffer, g: &mut Buffer| {
			let mut descriptors = program.bindings();
			descriptors.bind_buffer("parameters", p);
			descriptors.bind_buffer("packed_cells", c);
			descriptors.bind_buffer("glyphs", g);
			let lane = Lane {
				thread_id: [px, py],
				..Lane::default()
			};
			program
				.run_lane(&mut descriptors, &config(), lane)
				.expect("ascii_draw shader executes cleanly");
			let Value::Vec4F(color) = descriptors.output(0).expect("color_attachment output") else {
				panic!("expected Vec4F color_attachment output");
			};
			color
		};

		let empty = eval_pixel(1, 1, &mut parameters, &mut packed_cells, &mut glyphs);
		assert!((empty[3] - SHEET_ALPHA).abs() < 1e-4, "sheet alpha: {empty:?}");
		assert!((empty[0] - (9.0 / 255.0) * SHEET_ALPHA).abs() < 1e-4);

		if font.count > 0 {
			let (x0, x1) = (params.metrics[0].floor() as u32, (params.metrics[0] * 2.0).ceil() as u32);
			let (y0, y1) = (params.metrics[1].floor() as u32, (params.metrics[1] * 2.0).ceil() as u32);
			let mut max_green = 0.0f32;
			for py in y0..y1 {
				for px in x0..x1 {
					max_green = max_green.max(eval_pixel(px, py, &mut parameters, &mut packed_cells, &mut glyphs)[1]);
				}
			}
			assert!(
				max_green > 0.3,
				"expected '#' in cell (1, 1) to paint Byte Engine green, got max_green={max_green}"
			);
		}

		write_pod(
			&mut parameters,
			&build_parameters(&test_request(viewport, grid, 0.5, 0.0, false), extent, &font),
		);
		let faded = eval_pixel(1, 1, &mut parameters, &mut packed_cells, &mut glyphs);
		assert!((faded[3] - SHEET_ALPHA * 0.5).abs() < 1e-4, "faded sheet alpha: {faded:?}");
	}

	#[test]
	fn reduced_motion_keeps_cells_steady_while_full_motion_clears_from_center() {
		let grid = small();
		let viewport = Size::new(240, 160);
		let center = [grid.columns / 2, grid.rows / 2];
		let mut steady = CellsVm::new(viewport, grid, [255, 30, 30, 255], 0.1, 0.5, false);
		let mut clearing = CellsVm::new(viewport, grid, [255, 30, 30, 255], 0.1, 0.5, true);
		assert_ne!(
			steady.cell(center[0], center[1]),
			0,
			"reduced motion keeps characters while fading"
		);
		assert_eq!(
			clearing.cell(center[0], center[1]),
			0,
			"full motion clears center cells early"
		);
	}
}
