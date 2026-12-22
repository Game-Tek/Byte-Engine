//! The picture behind the editor's main screen: the game's running frame as text, which clears away to show the frame
//! itself as the main screen closes. See "Main screen" in the [editor's design](/docs/develop/editor#main-screen).
//!
//! [`FrameColors`] reads the frame's color back once per character, and [`Picture`] writes the characters, which the
//! shell shows as ordinary text elements, one per color; see `crate::editor::shell::home`.

use ghi::{
	context::ContextCreate as _,
	submission::{command_buffer::CommandBufferRecording as _, frame::Frame as _},
};
use utils::{Extent, RGBA};

use crate::core::handle::Handle;
use crate::editor::kit::theme::{ACCENT, hex};
use crate::rendering::render_pass::{
	RenderFeature, RenderPass, RenderPassBuilder, RenderPassReturn, allocate_render_command, simple_compute,
};
use crate::rendering::{RenderFeatureId, Renderer, Sink, SinkScope};
use crate::ui::Size;

/// The most characters the picture is wide and tall. A larger window gets larger characters, so its text costs no more.
const MAX_COLUMNS: u32 = 320;
const MAX_ROWS: u32 = 192;
const MAX_CELLS: usize = (MAX_COLUMNS * MAX_ROWS) as usize;
/// The smallest font size the picture is written at, in layout units.
const MIN_FONT_SIZE: f32 = 6.0;

/// A font size to measure a character at, large enough that no minimum applies.
pub(crate) const EM: f32 = 100.0;

/// How long the whole window takes to turn into text, or back, in seconds.
const CHANGE: f32 = 0.9;
/// How long one writing of the characters shows, in seconds.
const STEP: f32 = 1.0 / 30.0;
/// How much of [`CHANGE`] one character takes to come or go.
const CELL_CHANGE: f32 = 0.35;
/// How far around the pointer the characters scramble, in rows.
const SCRAMBLE_REACH: f32 = 14.0;

/// The characters from the emptiest to the densest.
const RAMP: &[u8; 10] = b" .:-=+xo#@";

/// The colors the text is written in, each by one text element: greys by brightness, then a pale and a vivid color of
/// each of six hues from red on, and last the logo's green.
pub(crate) const COLORS: [RGBA; 16] = [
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
const LOGO_COLOR: usize = COLORS.len() - 1;

/// The logo, BΞ, whose every dot is [`LOGO_DOT`] characters wide and tall, which is about square. Built from characters, it's bold in any font.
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

	fn contains(&self, column: u32, row: u32) -> bool {
		(self.left..self.left + Self::COLUMNS).contains(&column) && (self.top..self.top + self.rows).contains(&row)
	}
}

/// The `Grid` struct places the picture's characters in the window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Grid {
	pub(crate) columns: u32,
	pub(crate) rows: u32,
	/// A character's width and height as parts of the window's.
	cell: [f32; 2],
	pub(crate) font_size: f32,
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

	fn len(&self) -> usize {
		(self.columns * self.rows) as usize
	}
}

/// The `Picture` struct is the text the main screen shows. The editor moves it on each frame with [`Self::advance`], and
/// the shell draws [`Self::texts`] whenever [`Self::revision`] changes.
#[derive(Default)]
pub(crate) struct Picture {
	pub(crate) grid: Grid,
	/// What each of [`COLORS`] writes: every row of the grid, with spaces where another color writes.
	pub(crate) texts: [String; COLORS.len()],
	/// Changes with every writing of [`Self::texts`].
	pub(crate) revision: u64,
	/// How much of the window is text, from 0 to 1.
	pub(crate) shown: f32,
	/// How long text has been showing, and when it was last written, in seconds.
	time: f32,
	written: f32,
}

/// The `Moment` struct is what one [`Picture::advance`] goes by.
pub(crate) struct Moment<'a> {
	/// The seconds since the last one.
	pub(crate) dt: f32,
	/// Whether the main screen is open.
	pub(crate) open: bool,
	/// Whether characters may move, which reduced motion turns off.
	pub(crate) moves: bool,
	pub(crate) grid: Grid,
	/// The pointer as parts of the window's width and height, from its top-left corner.
	pub(crate) pointer: [f32; 2],
	/// The frame's color in each cell, row by row, or nothing before the first frame was read.
	pub(crate) colors: &'a [[u8; 4]],
}

impl Picture {
	/// Moves the text on by `moment`, and writes it anew when it's due.
	pub(crate) fn advance(&mut self, moment: &Moment<'_>) {
		if !moment.open && self.shown == 0.0 {
			return;
		}
		// The text arrives with the first frame that was read, and a long frame moves it no further than a short one.
		let arriving = moment.open && moment.colors.len() == moment.grid.len();
		let step = moment.dt.min(0.1) / CHANGE;
		let was = self.shown;
		self.shown = (was
			+ if arriving {
				step
			} else if moment.open {
				0.0
			} else {
				-step
			})
		.clamp(0.0, 1.0);
		self.time += moment.dt;
		let ends = self.shown != was && (self.shown == 0.0 || self.shown == 1.0);
		if ends || self.time - self.written >= STEP || self.grid != moment.grid {
			self.written = self.time;
			self.write(moment);
		}
		if self.shown == 0.0 {
			(self.time, self.written) = (0.0, 0.0);
		}
	}

	/// Writes every cell's character into the text of its color.
	fn write(&mut self, moment: &Moment<'_>) {
		self.grid = moment.grid;
		self.revision = self.revision.wrapping_add(1);
		self.texts.iter_mut().for_each(String::clear);
		if moment.colors.len() != self.grid.len() {
			return;
		}
		for row in 0..self.grid.rows {
			// How far each color has written into the row. Spaces fill up to its next character, and none follow the last.
			let mut ends = [0; COLORS.len()];
			for column in 0..self.grid.columns {
				let Some((color, character)) = self.character(moment, column, row) else {
					continue;
				};
				let text = &mut self.texts[color];
				text.extend(std::iter::repeat_n(' ', (column - ends[color]) as usize));
				text.push(character as char);
				ends[color] = column + 1;
			}
			self.texts.iter_mut().for_each(|text| text.push('\n'));
		}
	}

	/// Returns the color and character of one cell, or `None` where it's empty.
	fn character(&self, moment: &Moment<'_>, column: u32, row: u32) -> Option<(usize, u8)> {
		let Grid {
			columns, cell, block, ..
		} = self.grid;
		let id = row * MAX_COLUMNS + column;
		let place = [(column as f32 + 0.5) * cell[0], (row as f32 + 0.5) * cell[1]];
		if moment.moves {
			// The cells clear one after another, from the window's middle out, each a little off its turn so the front
			// frays. A cell on its turn flickers out.
			let away = (place[0] - 0.5).hypot(place[1] - 0.5) * std::f32::consts::SQRT_2;
			let turn = (away * 0.85 + draw(id) * 0.15).min(1.0);
			let gone = ((1.0 - self.shown) * (1.0 + CELL_CHANGE) - turn) / CELL_CHANGE;
			if gone > 0.0 && draw(id + (self.time * 30.0) as u32 * 7919) < gone {
				return None;
			}
		}

		if block.contains(column, row) {
			let line = LOGO.get(((row - block.top).checked_sub(LOGO_DOT[1])? / LOGO_DOT[1]) as usize)?;
			let dot = *line.get(((column - block.left).checked_sub(LOGO_DOT[0])? / LOGO_DOT[0]) as usize)?;
			// Now and then one of the logo's characters twinkles.
			let twinkles = moment.moves && draw(id + (self.time * 4.0) as u32 * 104_729) < 0.06;
			return (dot == b'#').then_some((LOGO_COLOR, if twinkles { b'@' } else { b'#' }));
		}

		let color = unpack(moment.colors[(row * columns + column) as usize]);
		let mut level = density(color, surroundings(moment.colors, self.grid, column, row));
		if moment.moves {
			// Two slow waves lift and lower the text, so characters drift through a flat sky.
			let (x, y, time) = (column as f32, row as f32, self.time);
			level += 0.07 * (x * 0.105 + y * 0.065 + time * 0.9).sin() + 0.05 * (x * 0.045 - y * 0.155 - time * 0.6).sin();
			// Distances in rows, so the pointer's reach is round.
			let across = (place[0] - moment.pointer[0]) / cell[0] * 0.5;
			let near = 1.0 - across.hypot((place[1] - moment.pointer[1]) / cell[1]) / SCRAMBLE_REACH;
			let scramble = id + (time * 14.0) as u32 * 7919;
			if draw(scramble) < near * 0.7 {
				level = draw(scramble + 104_729);
			}
		}
		let character = RAMP[((level * RAMP.len() as f32).max(0.0) as usize).min(RAMP.len() - 1)];
		(character != b' ').then(|| (nearest(color, level), character))
	}
}

/// Returns a draw from 0 to 1 for `value` (the PCG output permutation, from "Hash Functions for GPU Rendering", Jarzynski
/// and Olano, 2020).
fn draw(value: u32) -> f32 {
	let state = value.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
	let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
	(((word >> 22) ^ word) & 0xFFFF) as f32 / 65535.0
}

fn unpack(color: [u8; 4]) -> [f32; 3] {
	[color[0], color[1], color[2]].map(|channel| f32::from(channel) / 255.0)
}

/// Returns the mean color on two rings around a cell, up to eight rows away.
fn surroundings(colors: &[[u8; 4]], grid: Grid, column: u32, row: u32) -> [f32; 3] {
	const RING: [[i32; 2]; 8] = [[8, 0], [12, 6], [0, 4], [-12, 6], [-8, 0], [-12, -6], [0, -4], [12, -6]];
	let mut sum = [0.0; 3];
	for [x, y] in RING {
		let x = column.saturating_add_signed(x).min(grid.columns - 1);
		let y = row.saturating_add_signed(y).min(grid.rows - 1);
		let color = unpack(colors[(y * grid.columns + x) as usize]);
		sum = std::array::from_fn(|channel| sum[channel] + color[channel] / RING.len() as f32);
	}
	sum
}

/// Returns the difference between a color's largest and smallest channel.
fn colorfulness([red, green, blue]: [f32; 3]) -> f32 {
	red.max(green).max(blue) - red.min(green).min(blue)
}

/// Returns how dense a character a cell gets, from 0 to about 1. A flat sky or floor stays sparse however bright it is,
/// and shapes, edges, and strong colors fill in.
fn density(color: [f32; 3], around: [f32; 3]) -> f32 {
	let luma = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
	let contrast = (0..3)
		.map(|channel| (color[channel] - around[channel]).powi(2))
		.sum::<f32>()
		.sqrt();
	let colorful = colorfulness(color);
	0.24 * luma + 2.4 * contrast + 0.9 * colorful * colorful + 0.3 * colorful
}

/// Returns which of [`COLORS`] stands for `color`, for a character as dense as `level`.
fn nearest(color: [f32; 3], level: f32) -> usize {
	let [red, green, blue] = color;
	let most = red.max(green).max(blue);
	let chroma = colorfulness(color);
	let saturation = chroma / most.max(1e-3);
	if saturation < 0.08 {
		return ((level * 4.0).max(0.0) as usize).min(2);
	}
	// The hue in sixths of the circle, from red.
	let hue = if most == red {
		((green - blue) / chroma).rem_euclid(6.0)
	} else if most == green {
		(blue - red) / chroma + 2.0
	} else {
		(red - green) / chroma + 4.0
	};
	3 + (hue.round() as usize % 6) * 2 + usize::from(saturation > 0.3)
}

/// The shader's parameters; see `CellParameters` in `frame_colors.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Parameters {
	cell: [f32; 2],
	columns: u32,
	rows: u32,
}

/// What the shader writes and the CPU reads back; see `CellColors` in `frame_colors.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Cells {
	columns: u32,
	rows: u32,
	colors: [[u8; 4]; MAX_CELLS],
}

/// The `FrameColors` struct is the render feature that reads the color of the game's frame under each character of the
/// main screen. Register it with [`register`], [`ask`](Self::ask) each frame, and read [`Self::colors`].
#[derive(Default)]
pub(crate) struct FrameColors {
	/// The camera and grid to read, while the main screen shows.
	asked: Option<(Handle, Grid)>,
	/// The columns and rows of `colors`.
	size: [u32; 2],
	colors: Vec<[u8; 4]>,
}

/// Registers the feature on `renderer`, after the game's passes and before the editor draws.
pub(crate) fn register(renderer: &mut Renderer) -> RenderFeatureId<FrameColors> {
	renderer.add_render_pass(FrameColors::default(), SinkScope::Windows)
}

impl FrameColors {
	/// Reads `asked`, a camera and the grid over its window, from the next frame on, or stops with `None`.
	pub(crate) fn ask(&mut self, asked: Option<(Handle, Grid)>) {
		self.asked = asked;
		if self.asked.is_none() {
			self.colors.clear();
		}
	}

	/// The newest colors read, row by row, or nothing until some were read for `grid`.
	pub(crate) fn colors(&self, grid: Grid) -> &[[u8; 4]] {
		if self.size == [grid.columns, grid.rows] {
			&self.colors
		} else {
			&[]
		}
	}
}

impl RenderFeature for FrameColors {
	type Pass = FrameColorsPass;

	fn name(&self) -> &'static str {
		"editor-frame-colors"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> FrameColorsPass {
		FrameColorsPass::new(builder)
	}

	/// The text follows the running game, so it needs every frame while it shows.
	fn needs_frame(&mut self) -> bool {
		self.asked.is_some()
	}
}

/// The `FrameColorsPass` struct averages one window's frame over each character. It reads `main` and leaves it as it is.
pub(crate) struct FrameColorsPass {
	pass: simple_compute::Pass,
	parameters: ghi::BufferHandle<Parameters>,
	cells: ghi::BufferHandle<Cells>,
	/// The copy of `cells` each frame takes, which the CPU reads once the frame completed.
	readback: ghi::BufferHandle<Cells>,
}

impl FrameColorsPass {
	const PIPELINE: &'static str = "byte_engine/editor/frame_colors.pipeline";

	fn new(builder: &mut RenderPassBuilder) -> Self {
		let source = builder.read_from("main");
		let parameters = builder.create_parameters("Editor Frame Colors Parameters");
		let pipeline = builder.compute_pipeline("Editor Frame Colors", Self::PIPELINE);
		let context = builder.context();
		let cells = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage | ghi::Uses::TransferSource).name("Editor Frame Colors"),
		);
		let readback = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::TransferDestination)
				.name("Editor Frame Colors Readback")
				.host_access(ghi::HostAccess::Read)
				.copies(ghi::Copies::PerFrame),
		);
		let sampler = context.build_sampler(ghi::resources::sampler::Builder::new());
		let pass = pipeline.bind(
			"Editor Frame Colors Descriptor Set",
			&[
				simple_compute::Resource::combined_image_sampler("source", source, sampler, ghi::Layouts::Read),
				simple_compute::Resource::buffer("parameters", parameters),
				simple_compute::Resource::buffer("cells", cells),
			],
		);
		Self {
			pass,
			parameters,
			cells,
			readback,
		}
	}
}

impl RenderPass<FrameColors> for FrameColorsPass {
	fn prepare<'a>(
		&mut self,
		feature: &mut FrameColors,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let (camera, grid) = feature.asked?;
		if sink.camera() != Some(camera) {
			return None;
		}
		// The copy names the grid it was made for, since the window may have changed size since.
		if let Some(cells) = frame.read(self.readback)
			&& [cells.columns, cells.rows] == [grid.columns, grid.rows]
		{
			feature.size = [cells.columns, cells.rows];
			feature.colors.clear();
			feature.colors.extend_from_slice(&cells.colors[..grid.len()]);
		}
		let pass = self.pass.ready(frame)?;
		*frame.map(self.parameters) = Parameters {
			cell: grid.cell,
			columns: grid.columns,
			rows: grid.rows,
		};
		let copy = ghi::BufferCopyDescriptor::new(self.cells.into(), 0, self.readback.into(), 0, size_of::<Cells>());
		Some(allocate_render_command(frame_allocator, move |command_buffer| {
			pass.record(command_buffer, Extent::new(grid.columns, grid.rows, 1));
			command_buffer.copy_buffers(&[copy]);
		}))
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::Texture;

	use super::*;
	use crate::rendering::shaders::shader_vm_test::{compile_source, run_at, write_pod};

	/// A window the logo doesn't fit, so only the picture is written.
	fn small() -> Grid {
		Grid::cover(Size::new(240, 160), Size::new(0.6, 1.3), 92.0)
	}

	/// The picture of a flat frame of `color`, all text, with nothing moving.
	fn written(grid: Grid, color: [u8; 4]) -> Picture {
		let mut picture = Picture::default();
		let colors = vec![color; grid.len()];
		for _ in 0..20 {
			picture.advance(&moment(grid, &colors, true));
		}
		picture
	}

	fn moment(grid: Grid, colors: &[[u8; 4]], open: bool) -> Moment<'_> {
		Moment {
			dt: 0.1,
			open,
			moves: false,
			grid,
			pointer: [-10.0; 2],
			colors,
		}
	}

	/// The colors that write any character, and those characters without spaces.
	fn marks(picture: &Picture) -> Vec<(usize, String)> {
		let marks = picture.texts.iter().map(|text| text.split_whitespace().collect::<String>());
		marks.enumerate().filter(|(_, text)| !text.is_empty()).collect()
	}

	#[test]
	fn a_cell_writes_one_character_in_the_color_nearest_its_own() {
		assert!(marks(&written(small(), [0, 0, 0, 255])).is_empty(), "black is empty");

		let grey = marks(&written(small(), [200, 200, 200, 255]));
		let red = marks(&written(small(), [255, 30, 30, 255]));
		assert_eq!((grey.len(), red.len()), (1, 1), "a flat frame takes one color");
		assert_eq!(COLORS[red[0].0], COLORS[4]);
		let dense = |text: &str| RAMP.iter().position(|mark| text.as_bytes()[0] == *mark);
		assert!(dense(&grey[0].1) < dense(&red[0].1), "strong colors are denser");
		assert_eq!(red[0].1.len(), small().len(), "every cell is written once");
	}

	#[test]
	fn colors_line_up_on_the_same_rows_and_columns() {
		let grid = small();
		let mut colors = vec![[0, 0, 0, 255]; grid.len()];
		let cell = grid.columns * 3 + 7;
		colors[cell as usize] = [255, 30, 30, 255];
		let mut picture = Picture::default();
		(0..20).for_each(|_| picture.advance(&moment(grid, &colors, true)));
		let line = picture.texts[4].lines().nth(3).expect("the fourth row");
		assert_eq!(line.len(), 8, "seven spaces and the character: {line:?}");
	}

	#[test]
	fn the_block_in_the_middle_holds_the_logo_over_the_actions() {
		const ACTIONS: f32 = 92.0;
		for [width, height] in [[600, 400], [800, 450], [1600, 900], [2560, 1440], [500, 1200]] {
			let viewport = Size::new(width, height);
			let grid = Grid::cover(viewport, Size::new(0.6, 1.3), ACTIONS);
			// A red frame writes every cell outside the block.
			let picture = written(grid, [255, 30, 30, 255]);
			let rows = |color: usize, mark| {
				let lines = (0..).zip(picture.texts[color].lines());
				lines.filter(move |(_, line)| line.contains(mark)).map(|(row, _)| row as f32)
			};
			let row = grid.cell[1] * viewport.y();
			let foot = (rows(LOGO_COLOR, '#').last().expect("the logo fits") + 1.0) * row;
			let middle = viewport.y() * 0.5 + grid.actions;
			assert!(
				middle - ACTIONS * 0.5 > foot,
				"the actions start under the logo in {viewport:?}"
			);

			let cells = grid.len()
				- picture
					.texts
					.iter()
					.flat_map(|text| text.split_whitespace())
					.map(str::len)
					.sum::<usize>();
			let blank =
				(Block::COLUMNS * grid.block.rows) as usize - LOGO.concat().iter().filter(|dot| **dot == b'#').count() * 8;
			assert_eq!(cells, blank, "the picture fills everything but the block in {viewport:?}");
			let end = (grid.block.top + grid.block.rows) as f32 * row;
			assert!(middle + ACTIONS * 0.5 < end, "the actions end in the block in {viewport:?}");
			assert!(
				(grid.block.top as f32 * row - (viewport.y() - end)).abs() <= row * 1.01,
				"centered in {viewport:?}"
			);
		}
		assert!(!written(small(), [0, 0, 0, 255]).texts[LOGO_COLOR].contains('#'));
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
		let colors = vec![[255; 4]; grid.len()];
		let mut picture = Picture::default();
		picture.advance(&moment(grid, &[], true));
		assert_eq!(picture.shown, 0.0, "nothing shows before a frame was read");
		(0..20).for_each(|_| picture.advance(&moment(grid, &colors, true)));
		assert_eq!(picture.shown, 1.0);
		(0..20).for_each(|_| picture.advance(&moment(grid, &colors, false)));
		assert_eq!(picture.shown, 0.0);
		let revision = picture.revision;
		picture.advance(&moment(grid, &colors, false));
		assert_eq!(picture.revision, revision, "a closed main screen writes nothing");
	}

	#[test]
	fn the_shader_averages_the_frame_over_each_cell() {
		let program = compile_source(include_str!("../../assets/editor/frame_colors.besl"));
		let mut parameters = program.buffer("parameters");
		write_pod(
			&mut parameters,
			&Parameters {
				cell: [0.5, 1.0],
				columns: 2,
				rows: 1,
			},
		);
		// The left half is red and the right half blue.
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
		let mut cells = program.buffer("cells");
		for column in 0..2 {
			let mut descriptors = program.bindings();
			descriptors.bind_texture("source", &mut source);
			descriptors.bind_buffer("parameters", &mut parameters);
			descriptors.bind_buffer("cells", &mut cells);
			run_at(&program, &mut descriptors, [column, 0]);
		}
		// The colors follow the grid's columns and rows.
		assert_eq!(cells.bytes()[8..16], [255, 0, 0, 255, 0, 0, 255, 255]);
	}
}
