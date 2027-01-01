//! The digits of a number that changes, rolling as the wheels of a tally counter do; see [`Counter`].

use super::surfaces::text_style;
use super::theme::{TextRole, solid};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Animation, AnimationHandle, Properties, Sizing, Smoothing, Text, Transform, flow};
use crate::utils::RGBA;

/// How many characters a counter shows, which is more than fit a field. A longer number doesn't roll.
const CELLS: usize = 14;
/// The seconds the wheels take to close half of the way to a new number.
const HALF_LIFE: f32 = 0.035;

/// The `Reading` struct is a number as a counter's wheels show it, such as `-12.5 m`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Reading<'a> {
	/// The number in units of its last decimal, which the last wheel counts: `-125` for `-12.5`.
	count: i64,
	decimals: usize,
	/// What follows the number.
	unit: &'a str,
}

impl<'a> Reading<'a> {
	/// Reads a shown value, or returns `None` for one that wheels can't show, such as `∞` or `1e-7`.
	pub(super) fn parse(text: &'a str) -> Option<Self> {
		let (negative, text) = text.strip_prefix('-').map_or((false, text), |rest| (true, rest));
		let end = text.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(text.len());
		let (number, unit) = text.split_at(end);
		let (whole, decimals) = number.split_once('.').unwrap_or((number, ""));
		// A digit after the number is an exponent's or a second number's.
		if whole.is_empty() || decimals.contains('.') || unit.contains(|c: char| c.is_ascii_digit()) {
			return None;
		}
		// The sign and the point take a cell each.
		if whole.len() + decimals.len() + unit.chars().count() + 2 > CELLS {
			return None;
		}
		let count = (whole.bytes().chain(decimals.bytes())).fold(0, |count, digit| count * 10 + i64::from(digit - b'0'));
		Some(Self {
			count: if negative { -count } else { count },
			decimals: decimals.len(),
			unit,
		})
	}

	/// The same number shown with `decimals` decimals, at least the ones it has.
	fn with_decimals(self, decimals: usize) -> Self {
		Self {
			count: self.count.saturating_mul(10i64.pow((decimals - self.decimals) as u32)),
			decimals,
			..self
		}
	}

	/// What the cells show while the wheels stand `lag` counts away from the number, from the last cell to the first.
	///
	/// The last wheel turns all the time, and any other only while every wheel after it turns from 9 to 0.
	fn cells(self, lag: f32) -> impl Iterator<Item = Cell> {
		let Self { count, decimals, unit } = self;
		let at = count as f64 + f64::from(lag);
		let passed = at.abs().floor();
		let (passed, turn) = (passed as u64, (at.abs() - passed) as f32);
		// The digits of the number the wheels turn to, so a new first digit rolls in.
		let reached = passed + u64::from(turn > 0.0);
		let digits = (reached.checked_ilog10().map_or(1, |log| log as usize + 1)).max(decimals + 1);
		let digit = move |place: usize| {
			let size = 10u64.pow(place as u32);
			let (count, below) = (passed / size, passed % size);
			let digit = |count: u64| (b'0' + (count % 10) as u8) as char;
			Cell {
				// A place the number doesn't reach yet is blank, except the zero before the point.
				now: if count == 0 && place > decimals {
					None
				} else {
					Some(digit(count))
				},
				next: (turn > 0.0 && below == size - 1).then(|| digit(count + 1)),
				turn,
			}
		};
		unit.chars()
			.rev()
			.map(Cell::still)
			.chain((0..decimals).map(digit))
			.chain((decimals > 0).then_some(Cell::still('.')))
			.chain((decimals..digits).map(digit))
			.chain((at < 0.0).then_some(Cell::still('-')))
	}
}

/// The `Cell` struct is what one cell of a counter shows: a character, and the one that rolls in from below it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Cell {
	now: Option<char>,
	next: Option<char>,
	/// How much of the way to `next` the cell turned, from 0 up to 1.
	turn: f32,
}

impl Cell {
	/// A cell that doesn't turn, such as the point's.
	fn still(character: char) -> Self {
		Self {
			now: Some(character),
			..Self::default()
		}
	}

	/// How far the cell's character rolled out: nowhere while nothing rolls in.
	fn rolled_out(self) -> f32 {
		if self.next.is_some() { self.turn } else { 0.0 }
	}
}

/// The `Counter` struct is a number that rolls to each new value like a tally counter, for a [`Field`](super::Field) to
/// show in its value's place while a drag changes it.
///
/// The engine moves only how far the wheels lag behind the number. The owner waits on [`Self::turned`] for each frame
/// of that, and draws it with [`Self::draw`].
pub(super) struct Counter<C: 'static> {
	row: EvaluationContext<C>,
	/// The two texts of each cell, from the last cell to the first, so the last digit stays in place as digits come.
	cells: Vec<[EvaluationContext<C>; 2]>,
	/// How many counts of the last wheel the wheels stand from the number.
	lag: AnimationHandle<C, f32, Smoothing>,
	/// The most decimals it was told to show, so the digits don't shift sideways as a drag passes round numbers.
	decimals: usize,
	height: f32,
	color: RGBA,
}

impl<C: 'static> Counter<C> {
	/// Declares a counter `height` tall under `parent`, whose digits draw in `role`.
	pub(super) async fn declare(parent: &mut EvaluationContext<C>, height: f32, role: TextRole) -> Self {
		let mut row = parent
			.element("counter")
			.container(|c| c.width(Sizing::fit()).height(height.into()).flow(flow::row))
			.await;
		let mut cells = Vec::with_capacity(CELLS);
		for index in (0..CELLS).rev() {
			let mut cell = row
				.element(("cell", index))
				.container(|c| {
					c.width(Sizing::fit())
						.height(height.into())
						// Its window, which the characters roll through.
						.clip(true)
						.flow(flow::center)
				})
				.await;
			// A screen reader would read each digit as a label of its own.
			let now = cell.element("now").text("", |t| text_style(role)(t).decorative(true)).await;
			let next = cell.element("next").text("", |t| text_style(role)(t).decorative(true)).await;
			cells.push([now, next]);
		}
		cells.reverse();
		let lag = row
			.animation(Animation::new(0.0, Smoothing::default().half_life(HALF_LIFE)), |_, _| {})
			.await;
		Self {
			row,
			cells,
			lag,
			decimals: 0,
			height,
			color: role.look().1,
		}
	}

	/// Heads the wheels from `shown`, the number they were headed to, to `next`, from wherever they stand.
	pub(super) async fn roll(&mut self, shown: Reading<'_>, next: Reading<'_>, color: RGBA) {
		self.color = color;
		let before = self.decimals.max(shown.decimals);
		self.decimals = before.max(next.decimals);
		let moved = shown.with_decimals(self.decimals).count - next.with_decimals(self.decimals).count;
		// The lag is in counts of the last wheel, which a new decimal makes finer.
		let finer = 10f32.powi((self.decimals - before) as i32);
		self.lag
			.update(move |lag| {
				lag.snap(lag.current() * finer + moved as f32);
				lag.set_target(0.0);
			})
			.await;
	}

	/// Resolves after the next frame that turns the wheels, and never while they stand at the number.
	pub(super) async fn turned(&self) {
		self.lag.moved().await;
	}

	/// Whether the wheels stand at the number.
	pub(super) async fn is_still(&self) -> bool {
		self.lag.current().await == 0.0
	}

	/// Draws the wheels where they stand now on their way to `reading`, the number they're headed to.
	pub(super) async fn draw(&mut self, reading: Reading<'_>) {
		let lag = self.lag.current().await;
		let (height, color) = (self.height, self.color);
		let mut shown = reading.with_decimals(self.decimals).cells(lag);
		for [now, next] in &mut self.cells {
			let cell = shown.next().unwrap_or_default();
			now.update_text(|t| character(t, cell.now, -cell.rolled_out() * height, color))
				.await;
			next.update_text(|t| character(t, cell.next, (1.0 - cell.turn) * height, color))
				.await;
		}
	}

	pub(super) async fn remove(mut self) {
		self.row.remove().await;
	}
}

/// Shows `character`, or nothing, `down` from its place.
fn character(text: Properties<'_, Text>, character: Option<char>, down: f32, color: RGBA) -> Properties<'_, Text> {
	let mut buffer = [0; 4];
	let content: &str = character.map_or("", |character| character.encode_utf8(&mut buffer));
	text.content(content)
		.transform(Transform::identity().translate_y(down))
		.style([solid(color)])
}
