//! The kit's dropdown: a field for one of a few known values, which opens a list of them.

use std::future::poll_fn;
use std::pin::Pin;
use std::task::Poll;
use std::time::Duration;

use super::fields::{Field, SearchField, Typing};
use super::surfaces::{label, panel, text_style};
use super::theme::{self, CONTROL_CORNER, FIELD_HEIGHT, MARGIN, MUTED, ROW_HEIGHT, SQUIRCLE, TEXT, TextRole, solid};
use crate::editor::views::drawer;
use crate::editor::views::palette::{ENTER, EXIT, wrapped};
use crate::rendering::Pointer;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::{Events, Key, TextEdit};
use crate::ui::{
	ConcreteLayer, Container, Depth, ElementKey, LayoutExtent, Offset, Scroll, Setup, Sizing, Transform, UiPoint, Values, flow,
};
use crate::utils::r#async::{FusedFuture, FutureExt as _, select, select_biased};

/// The room between the list's panel and what it holds.
const PADDING: f32 = 4.0;
/// The room between a row's end and its text, which puts the chosen value right over the field's own.
const TEXT_PADDING: f32 = 8.0;
/// The most rows that show at once; more scroll.
const MOST_ROWS: usize = 10;
/// The fewest rows that show, however close to the window's edge the field is.
const FEWEST_ROWS: usize = 3;
/// The fewest values that get a search box. Fewer are faster to see than to search.
const SEARCHES_FROM: usize = 8;
/// The width of a list with a search box, which has room for longer names than the field.
const SEARCH_WIDTH: f32 = 260.0;
/// How far the wheel turns, in layout units, for each value it steps over: one notch of a mouse wheel.
const STEP: f32 = 40.0;
/// How long the wheel rests before the value it stopped on is picked, so the values on the way there never are.
const REST: Duration = Duration::from_millis(300);

/// The `Choice` struct is one value a [`Select`] offers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Choice {
	/// The value's name, which the field also shows once it's picked.
	pub(crate) label: String,
	/// What tells it from values with the same name, such as an asset's folder; empty for most.
	pub(crate) detail: String,
}

/// The `Asked` enum is what the user did to a [`Select`], which [`Select::choose`] turns into a pick.
pub(crate) enum Asked {
	/// They clicked it, which opens its list.
	Open,
	/// They turned the wheel this far over it with Alt held, which steps through its values in place.
	Step(f32),
}

/// The `Select` struct is a field for a setting that takes one of a few known values, such as how a mesh stores its
/// normals or the variant a material draws with.
///
/// The owner shows the value with [`Self::show`] and waits on [`Self::asked`]. Then it says what there is to pick with
/// [`Self::offer`], and gets the pick from [`Self::choose`].
pub(crate) struct Select<C: 'static> {
	field: Field<C>,
	choices: Vec<Choice>,
	chosen: Option<usize>,
}

impl<C: 'static> Select<C> {
	/// Declares a dropdown `width` wide under `parent`; `setup` names it.
	pub(crate) async fn declare(
		parent: &mut EvaluationContext<C>,
		key: impl Into<ElementKey>,
		width: f32,
		setup: impl Setup<Container>,
	) -> Self {
		let mut field = Field::declare(parent, key, width, true, TextRole::Value, None, |c| {
			setup(c.role(crate::ui::Role::ComboBox).pointer(Pointer::Hand))
		})
		.await;
		// At the left, so the value still ends in line with the ones in the fields above and below.
		const MARK: [f32; 2] = [7.0, 12.0];
		field
			.well
			.element("mark")
			.container(|c| {
				c.absolute_position(TEXT_PADDING, (FIELD_HEIGHT - MARK[1]) * 0.5)
					.width(MARK[0].into())
					.height(MARK[1].into())
			})
			.await
			.element("arrows")
			.curve(|c| {
				let [right, bottom] = MARK;
				let (middle, rise) = (right * 0.5, 3.5);
				c.width(right.into())
					.height(bottom.into())
					.style([ConcreteLayer::default().color(MUTED.into()).stroke(1.25)])
					.line((0.5, 0.5 + rise), (middle, 0.5))
					.line((middle, 0.5), (right - 0.5, 0.5 + rise))
					.line((0.5, bottom - 0.5 - rise), (middle, bottom - 0.5))
					.line((middle, bottom - 0.5), (right - 0.5, bottom - 0.5 - rise))
			})
			.await;
		Self {
			field,
			choices: Vec::new(),
			chosen: None,
		}
	}

	/// Shows `text` as the value, in `color`, such as a muted one for a value the user didn't set.
	pub(crate) async fn show(&mut self, text: &str, color: crate::utils::RGBA) {
		self.field.show(text, color).await;
		let value = text.to_owned();
		self.field.well.update_container(|c| c.value(value)).await;
	}

	/// Sets the values there are to pick, and which one the setting has.
	pub(crate) fn offer(&mut self, choices: Vec<Choice>, chosen: Option<usize>) {
		self.choices = choices;
		self.chosen = chosen;
	}

	/// Waits for the user to ask for another value, lifting the field while the pointer is over it.
	pub(crate) fn asked(&mut self) -> impl FusedFuture<Output = Asked> + '_ {
		async move {
			loop {
				select! {
					_ = self.field.well.on(Events::Actuated) => return Asked::Open,
					event = self.field.well.on(Events::Adjusted) => {
						if let Some(delta) = event.delta.filter(|delta| delta.y != 0.0) {
							return Asked::Step(delta.y);
						}
					},
					_ = self.field.well.on(Events::PointerEntered) => self.field.set_hovered(true).await,
					_ = self.field.well.on(Events::PointerExited) => self.field.set_hovered(false).await,
				}
			}
		}
		.fuse()
	}

	/// Lets the user pick one of the offered values the way they `asked` to, and returns its index, or `None` when they
	/// left it as it was. The field shows the pick at once. `typing` runs around an open list, which takes the keys.
	pub(crate) async fn choose(&mut self, asked: Asked, typing: Typing<C>) -> Option<usize> {
		if self.choices.is_empty() {
			return None;
		}
		match asked {
			Asked::Step(delta) => self.step(delta).await,
			Asked::Open => {
				self.field.well.with(move |ctx: &mut C| typing(ctx, true)).await;
				let picked = self.open().await;
				self.field.well.with(move |ctx: &mut C| typing(ctx, false)).await;
				picked
			}
		}
	}

	/// Shows the value `index` as picked, and returns it if it's another one than the setting had.
	async fn pick(&mut self, index: usize) -> Option<usize> {
		if self.chosen == Some(index) {
			return None;
		}
		self.chosen = Some(index);
		let label = self.choices[index].label.clone();
		self.show(&label, TEXT).await;
		Some(index)
	}

	/// Follows the wheel from its first turn, by `delta`, through the values until it rests.
	async fn step(&mut self, delta: f32) -> Option<usize> {
		let from = self.chosen;
		// The first turn always steps, however slow the wheel turns.
		let mut turned = delta.signum() * STEP;
		loop {
			let steps = (turned / STEP).trunc();
			turned -= steps * STEP;
			// Turning the wheel up, a positive delta, goes back up the list, as it does in an open one.
			let last = self.choices.len() - 1;
			let to = match self.chosen {
				Some(at) => (at as f32 - steps).clamp(0.0, last as f32) as usize,
				None => 0,
			};
			self.pick(to).await;
			select! {
				event = self.field.well.on(Events::Adjusted) => turned += event.delta.map_or(0.0, |delta| delta.y),
				_ = self.field.well.wait(REST) => break,
			}
		}
		self.chosen.filter(|_| self.chosen != from)
	}

	/// Opens the list over the darkened window, with the chosen value right over the field, until the user picks a value
	/// or leaves.
	async fn open(&mut self) -> Option<usize> {
		let field = self.field.well.geometry().await?.display;
		// Over the whole window, whatever the field is in. A press on it closes the list.
		let mut cover = self
			.field
			.well
			.element("list")
			.container(|c| {
				c.depth(Depth::absolute(theme::LIST_DEPTH))
					.absolute_position(-field.x(), -field.y())
					.width(Sizing::full())
					.height(Sizing::full())
					.hit_testable(true)
					.pointer(Pointer::Default)
					.opacity(0.0)
					.style([theme::dim()])
			})
			.await;
		let window = cover.extent_change(LayoutExtent::default()).await;
		let searches = self.choices.len() >= SEARCHES_FROM;
		let head = if searches { FIELD_HEIGHT + PADDING * 2.0 } else { PADDING };
		let inner = if searches {
			field.width().max(SEARCH_WIDTH)
		} else {
			field.width()
		};
		let width = inner + PADDING * 2.0;
		let middle = field.y() + field.height() * 0.5;
		let place = place(middle, window.size.y(), head, self.choices.len(), self.chosen.unwrap_or(0));
		// The rows end where the field does, so their values stand over its own, even in a drawer at the window's edge.
		let left = (field.x() + field.width() + PADDING - width)
			.min(window.size.x() - width)
			.max(0.0);
		// It grows from the end of the field, where the value is, so the value stays put.
		let origin = UiPoint::new(
			((field.x() + field.width() - left) / width).clamp(0.0, 1.0),
			((middle - place.top) / place.height).clamp(0.0, 1.0),
		);
		let look = move |shown: f32| Transform::identity().scale(0.96 + 0.04 * shown).origin(origin);
		let mut frame = panel(&mut cover, "panel", |c| {
			c.absolute_position(left, place.top)
				.width(width.into())
				.height(Sizing::fit())
				.corner_radius(CONTROL_CORNER + PADDING)
				.padding(PADDING, PADDING)
				.flow(flow::column_with_gap(PADDING as u32))
				.transform(look(0.0))
		})
		.await;
		let mut search = None;
		if searches {
			search = Some(
				SearchField::declare(
					&mut frame,
					"search",
					[inner, FIELD_HEIGHT],
					TEXT_PADDING,
					12.0,
					"Search",
					None,
				)
				.await,
			);
		}
		let (cover_id, frame_id) = (cover.id(), frame.id());
		let shown = cover
			.animation(drawer::shown(0.0), move |frame, v| {
				frame.update_container(cover_id, |c| c.opacity(v.current));
				frame.update_container(frame_id, |c| c.transform(look(v.current)));
			})
			.await;
		shown.update(|shown| drawer::head(shown, true, ENTER, EXIT)).await;

		let mut query = String::new();
		let mut rows = Rows::declare(&mut frame, &self.choices, self.chosen, &query, inner, place.rows).await;
		rows.list.scroll_to(Offset::new(0.0, place.scroll)).await;
		let mut pointer = cover.pointer().await.position;
		let picked = loop {
			let keys = match &mut search {
				Some(search) => &mut search.input,
				None => &mut frame,
			};
			keys.request_focus().await;
			// In order, so what was typed in the frame that brought Enter is searched before it picks.
			select_biased! {
				edit = keys.on_text_edit() => {
					let edit: TextEdit = edit.edit;
					edit.apply_to(&mut query);
					if let Some(search) = &mut search {
						search.show(&query).await;
						rows.list.remove().await;
						rows = Rows::declare(&mut frame, &self.choices, self.chosen, &query, inner, place.rows).await;
					}
				},
				_ = keys.on_key(Key::Up) => rows.step(-1).await,
				_ = keys.on_key(Key::Down) => rows.step(1).await,
				_ = keys.on_key(Key::Enter) => break rows.highlighted(),
				_ = keys.on_key(Key::Escape) => break None,
				_ = cover.on(Events::Actuated) => break None,
				(row, event) = rows.pointed().fuse() => {
					if event == Events::Actuated {
						break Some(rows.shown[row].0);
					}
					// Rows that scroll under a resting pointer don't take the highlight from the keys.
					let now = cover.pointer().await.position;
					if now != pointer {
						pointer = now;
						rows.highlight(row).await;
					}
				},
				scrolled = rows.list.scroll_change(rows.scrolled) => {
					rows.scrolled = scrolled;
					rows.make_way().await;
				},
				// The list was placed for the window it opened in.
				_ = cover.extent_change(window) => break None,
				// A press on the panel takes the focus, which the loop asks for again.
				_ = keys.focus_change(true) => {},
			}
		};
		let picked = match picked {
			Some(index) => self.pick(index).await,
			None => None,
		};
		shown.update(|shown| drawer::head(shown, false, ENTER, EXIT)).await;
		shown.settled().await;
		cover.remove().await;
		picked
	}
}

/// The `Rows` struct is the values an open list shows, those its search finds, with the one Enter picks highlighted.
struct Rows<C: 'static> {
	list: EvaluationContext<C>,
	/// Each value's index among the offered ones, and its row.
	shown: Vec<(usize, EvaluationContext<C>)>,
	highlight: usize,
	scrolled: Values<Offset>,
	/// How much of the rows shows at once.
	height: f32,
	width: f32,
}

impl<C: 'static> Rows<C> {
	/// Declares the rows of the `choices` that `query` finds under `frame`, `width` wide and up to `most` tall.
	async fn declare(
		frame: &mut EvaluationContext<C>,
		choices: &[Choice],
		chosen: Option<usize>,
		query: &str,
		width: f32,
		most: f32,
	) -> Self {
		let found = found(choices, query);
		// A line that says so stands in for no rows.
		let height = (found.len().max(1) as f32 * ROW_HEIGHT).min(most);
		let mut list = frame
			.element("rows")
			.container(|c| {
				c.width(width.into())
					.height(height.into())
					.clip(true)
					.scroll(Scroll::y())
					.flow(flow::column)
					.role(crate::ui::Role::ListBox)
					.label("Values")
			})
			.await;
		super::scroll_bar(&mut list, |_, _| {}).await;
		if found.is_empty() {
			let mut none = list
				.element("none")
				.container(|c| c.width(width.into()).height(ROW_HEIGHT.into()).flow(flow::center))
				.await;
			label(&mut none, "text", "Nothing found", TextRole::Detail).await;
		}
		// A search starts from its best guess, and a whole list from the value the setting has.
		let highlight = found
			.iter()
			.position(|&index| query.is_empty() && Some(index) == chosen)
			.unwrap_or(0);
		// The names keep their distance from a box that makes way for the scroll bar.
		let room = if found.len() as f32 * ROW_HEIGHT > height {
			super::scroll::ROOM
		} else {
			0.0
		};
		let mut shown = Vec::with_capacity(found.len());
		for (at, index) in found.into_iter().enumerate() {
			let row = row(
				&mut list,
				index,
				&choices[index],
				Some(index) == chosen,
				at == highlight,
				[width, room],
			)
			.await;
			shown.push((index, row));
		}
		let mut rows = Self {
			list,
			shown,
			highlight,
			scrolled: Values::default(),
			height,
			width,
		};
		rows.make_way().await;
		rows
	}

	/// Narrows the highlighted row while the scroll bar is beside it. No other row paints a box.
	async fn make_way(&mut self) {
		let overflow = self.shown.len() as f32 * ROW_HEIGHT - self.height;
		let top = self.highlight as f32 * ROW_HEIGHT;
		let way = super::scroll::way([top, top + ROW_HEIGHT], self.height, overflow, self.scrolled.current.y());
		let width = self.width - way;
		if let Some((_, row)) = self.shown.get_mut(self.highlight) {
			row.update_container(|c| c.display_width(width.into())).await;
		}
	}

	/// The index of the highlighted value, unless the search found none.
	fn highlighted(&self) -> Option<usize> {
		self.shown.get(self.highlight).map(|(index, _)| *index)
	}

	async fn highlight(&mut self, row: usize) {
		let before = std::mem::replace(&mut self.highlight, row);
		if before != row {
			self.shown[before]
				.1
				.update_container(|c| c.style(theme::row(false, false)))
				.await;
			self.shown[row].1.update_container(|c| c.style(theme::row(true, false))).await;
			self.make_way().await;
		}
	}

	/// Moves the highlight by `by` rows, around the ends, and scrolls to it.
	async fn step(&mut self, by: isize) {
		if self.shown.is_empty() {
			return;
		}
		self.highlight(wrapped(self.highlight, by, self.shown.len())).await;
		let top = self.highlight as f32 * ROW_HEIGHT;
		let from = self.scrolled.target.y();
		let to = from.min(top).max(top + ROW_HEIGHT - self.height);
		if to != from {
			self.list.scroll_to(Offset::new(0.0, to)).await;
		}
	}

	/// Waits for the pointer to click a row or enter one, and returns which row and which of the two it was.
	fn pointed(&mut self) -> impl Future<Output = (usize, Events)> + use<C> {
		let mut waits: Vec<_> = (self.shown.iter_mut().enumerate())
			.flat_map(|(at, (_, row))| [Events::Actuated, Events::PointerEntered].map(|event| (at, event, row.on(event))))
			.collect();
		poll_fn(move |cx| {
			for (at, event, wait) in &mut waits {
				if Pin::new(wait).poll(cx).is_ready() {
					return Poll::Ready((*at, *event));
				}
			}
			Poll::Pending
		})
	}
}

/// Declares the row of `choice`: its detail at the left, and its name at the right, in the accent when it's `chosen`. The
/// row is `width` wide, and the name leaves `room` more at its end.
async fn row<C: 'static>(
	list: &mut EvaluationContext<C>,
	index: usize,
	choice: &Choice,
	chosen: bool,
	highlighted: bool,
	[width, room]: [f32; 2],
) -> EvaluationContext<C> {
	let name = choice.label.clone();
	let mut row = list
		.element(("row", index))
		.container(|c| {
			c.width(width.into())
				.height(ROW_HEIGHT.into())
				.corner_radius(CONTROL_CORNER)
				.corner_exponent(SQUIRCLE)
				.clip(true)
				.padding(TEXT_PADDING, 0.0)
				.flow(flow::centered_row)
				.hit_testable(true)
				.role(crate::ui::Role::ListBoxOption)
				.label(name)
				.pointer(Pointer::Hand)
				.style(theme::row(highlighted, false))
		})
		.await;
	let mut detail = row
		.element("detail")
		.container(|c| {
			c.width(Sizing::fill())
				.height(Sizing::full())
				.clip(true)
				.flow(flow::centered_row)
		})
		.await;
	label(&mut detail, "text", &choice.detail, TextRole::Detail).await;
	let color = if chosen { theme::ACCENT } else { TEXT };
	row.element("name")
		.text(&choice.label, |t| text_style(TextRole::Value)(t).style([solid(color)]))
		.await;
	if room > 0.0 {
		row.element("room").container(|c| c.width(room.into()).height(1.into())).await;
	}
	row
}

/// The indices of the `choices` that hold every word of `query`, in their order.
fn found(choices: &[Choice], query: &str) -> Vec<usize> {
	let query = query.to_lowercase();
	let holds = |choice: &Choice| {
		let text = format!("{} {}", choice.detail, choice.label).to_lowercase();
		query.split_whitespace().all(|word| text.contains(word))
	};
	(0..choices.len()).filter(|&index| holds(&choices[index])).collect()
}

/// The `Place` struct is where an open list stands down the window, in layout units.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
	top: f32,
	height: f32,
	/// How much of the rows shows at once.
	rows: f32,
	/// How far the rows start scrolled.
	scroll: f32,
}

/// Places a list of `count` rows under a `head` tall top, in a window `window` tall, so its row `chosen` stands centered
/// at `middle`, right over the field.
///
/// The list ends at the window's edges and the rest of it scrolls, so its chosen row stays on the field. Only a field so
/// close to an edge that fewer than [`FEWEST_ROWS`] would show moves the list off it, by as little as shows them.
fn place(middle: f32, window: f32, head: f32, count: usize, chosen: usize) -> Place {
	let content = count as f32 * ROW_HEIGHT;
	let (above, below) = (chosen as f32 * ROW_HEIGHT, (count - 1 - chosen) as f32 * ROW_HEIGHT);
	let room_above = (middle - ROW_HEIGHT * 0.5 - head - MARGIN).max(0.0);
	let room_below = (window - MARGIN - PADDING - middle - ROW_HEIGHT * 0.5).max(0.0);
	// The rows around the chosen one share what the most leaves, and a side with fewer leaves its part to the other.
	let around = (MOST_ROWS - 1) as f32 * ROW_HEIGHT;
	let (above_fits, below_fits) = (above.min(room_above), below.min(room_below));
	let shown_above = above_fits.min((around * 0.5).max(around - below_fits));
	let shown_below = below_fits.min(around - shown_above);
	let fewest = content.min(FEWEST_ROWS as f32 * ROW_HEIGHT);
	let rows = (shown_above + ROW_HEIGHT + shown_below).max(fewest);
	let scroll = (above - shown_above).clamp(0.0, content - rows);
	let height = head + rows + PADDING;
	let top = (middle - ROW_HEIGHT * 0.5 - shown_above - head)
		.min(window - MARGIN - height)
		.max(MARGIN);
	Place {
		top,
		height,
		rows,
		scroll,
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size, UiVector};

	const WINDOW: [f32; 2] = [600.0, 400.0];
	/// Where the field stands in the window.
	const FIELD: [f32; 2] = [300.0, 200.0];
	const WIDTH: f32 = 120.0;

	/// The `Panel` struct is a view with one dropdown in a column that scrolls, and what was picked in it.
	struct Panel {
		engine: Engine<Vec<usize>>,
		allocator: bumpalo::Bump,
	}

	impl Panel {
		/// A dropdown that offers `count` values and has the value `chosen`.
		fn new(count: usize, chosen: usize) -> Self {
			Self::at(FIELD, count, chosen)
		}

		/// The same, with the field at `left` and `top` in the window.
		fn at([left, top]: [f32; 2], count: usize, chosen: usize) -> Self {
			let mut engine = Engine::with_context(Vec::new());
			engine.mount(async move |ctx: &mut EvaluationContext<Vec<usize>>| {
				let mut column = ctx
					.element("column")
					.container(|c| {
						c.absolute_position(left, top)
							.width(WIDTH.into())
							.height(100.0.into())
							.clip(true)
							.scroll(Scroll::y())
							.flow(flow::column)
					})
					.await;
				let mut select = Select::declare(&mut column, "well", WIDTH, |c| c.label("Setting")).await;
				column
					.element("rest")
					.container(|c| c.width(WIDTH.into()).height(300.0.into()))
					.await;
				let choice = |index| Choice {
					label: format!("value {index}"),
					detail: String::new(),
				};
				select.offer((0..count).map(choice).collect(), Some(chosen));
				loop {
					let asked = select.asked().await;
					if let Some(picked) = select.choose(asked, |_, _| {}).await {
						ctx.with(move |picks: &mut Vec<usize>| picks.push(picked)).await;
					}
				}
			});
			let mut panel = Self {
				engine,
				allocator: bumpalo::Bump::new(),
			};
			panel.settle();
			panel
		}

		/// Lets half a second pass.
		fn settle(&mut self) {
			for _ in 0..50 {
				self.engine.advance_clock(MediaTime::from_millis(10));
				self.engine.evaluate(Size::new(WINDOW[0], WINDOW[1]), &self.allocator);
			}
		}

		/// Waits until the wheel counts as resting, which follows the wall clock, as every wait of the engine's does.
		fn rest(&mut self) {
			self.settle();
			std::thread::sleep(REST + Duration::from_millis(20));
			self.settle();
		}

		fn point(&mut self, [x, y]: [f32; 2]) -> UiPoint {
			// The pointer takes normalized window coordinates, -1 to 1 with y up.
			let at = UiPoint::new(x / WINDOW[0] * 2.0 - 1.0, 1.0 - y / WINDOW[1] * 2.0);
			self.engine.pointer_moved(at);
			self.settle();
			at
		}

		fn click(&mut self, at: [f32; 2]) {
			let at = self.point(at);
			self.engine.pointer_pressed(at);
			self.engine.pointer_released(at);
			self.settle();
		}

		fn key(&mut self, key: Key) {
			self.engine.update_key_state(key, true);
			self.engine.update_key_state(key, false);
			self.settle();
		}

		fn picks(&self) -> &[usize] {
			self.engine.ctx()
		}

		/// Where the field's box is drawn down the window.
		fn field(&self) -> f32 {
			self.engine.find(["column", "well"]).unwrap().display.y()
		}
	}

	/// The middle of the field, and of the row `rows` below it in an open list.
	fn below(rows: f32) -> [f32; 2] {
		[FIELD[0] + 60.0, FIELD[1] + FIELD_HEIGHT * 0.5 + rows * ROW_HEIGHT]
	}

	#[test]
	fn a_click_opens_the_list_with_the_chosen_value_over_the_field() {
		let mut panel = Panel::new(3, 1);
		panel.click(below(0.0));
		// The chosen row covers the field, so a second click there changes nothing.
		panel.click(below(0.0));
		assert_eq!(panel.picks(), &[] as &[usize]);
		panel.click(below(0.0));
		panel.click(below(1.0));
		assert_eq!(panel.picks(), [2]);
		// The list opens on the new value next time.
		panel.click(below(0.0));
		panel.click(below(-2.0));
		assert_eq!(panel.picks(), [2, 0]);
	}

	#[test]
	fn the_keys_move_through_the_list_and_escape_or_a_click_beside_it_leaves_it() {
		let mut panel = Panel::new(3, 0);
		panel.click(below(0.0));
		panel.key(Key::Down);
		panel.key(Key::Enter);
		assert_eq!(panel.picks(), [1]);
		panel.click(below(0.0));
		panel.key(Key::Down);
		panel.key(Key::Escape);
		panel.click(below(0.0));
		panel.click([20.0, 20.0]);
		// Closed, the keys reach nothing.
		panel.key(Key::Enter);
		assert_eq!(panel.picks(), [1]);
	}

	#[test]
	fn a_long_list_opens_at_its_value_and_finds_what_is_typed() {
		let mut panel = Panel::new(40, 20);
		panel.click(below(0.0));
		panel.click(below(2.0));
		assert_eq!(panel.picks(), [22]);
		panel.click(below(0.0));
		"value 7"
			.chars()
			.for_each(|character| panel.engine.input_character(character));
		panel.key(Key::Enter);
		assert_eq!(panel.picks(), [22, 7]);
	}

	#[test]
	fn adjusting_steps_through_the_values_in_place_and_picks_where_it_rests() {
		let mut panel = Panel::new(4, 0);
		panel.point(below(0.0));
		for _ in 0..2 {
			panel.engine.adjust(UiVector::new(0.0, -STEP));
			panel.engine.advance_clock(MediaTime::from_millis(10));
			panel.engine.evaluate(Size::new(WINDOW[0], WINDOW[1]), &panel.allocator);
		}
		assert_eq!(panel.picks(), &[] as &[usize], "the wheel is still turning");
		panel.rest();
		assert_eq!(panel.picks(), [2]);
		// Past the first value it stays there.
		for _ in 0..2 {
			panel.engine.adjust(UiVector::new(0.0, STEP * 9.0));
			panel.settle();
		}
		panel.rest();
		assert_eq!((panel.picks(), panel.field()), (&[2, 0][..], FIELD[1]));
	}

	#[test]
	fn a_list_opened_from_scrolled_content_covers_its_field_and_scrolls_alone() {
		let mut panel = Panel::new(40, 20);
		panel.point(below(0.0));
		panel.engine.update_scroll_state(UiVector::new(0.0, -8.0));
		panel.settle();
		assert_eq!(panel.field(), FIELD[1] - 8.0);
		panel.click(below(0.0));
		// Far past the list's end, where the column behind it would go on.
		panel.engine.update_scroll_state(UiVector::new(0.0, -5000.0));
		panel.settle();
		panel.engine.update_scroll_state(UiVector::new(0.0, -50.0));
		panel.settle();
		assert_eq!(panel.field(), FIELD[1] - 8.0);
		panel.key(Key::Escape);
		panel.click(below(0.0));
		let [x, y] = below(1.0);
		panel.click([x, y - 8.0]);
		assert_eq!(panel.picks(), [21]);
	}

	#[test]
	fn the_chosen_value_stands_over_the_field_from_the_first_frame_wherever_the_field_is() {
		for ([left, top], count, chosen) in [
			([300.0, 200.0], 3, 1),
			([300.0, 200.0], 40, 20),
			([300.0, 200.0], 40, 39),
			([300.0, 100.0], 6, 5),
			([300.0, 100.0], 40, 20),
			([300.0, 300.0], 12, 0),
			([300.0, 300.0], 40, 20),
			// In a drawer at the window's right edge.
			([472.0, 200.0], 3, 1),
		] {
			let mut panel = Panel::at([left, top], count, chosen);
			let at = panel.point([left + 60.0, top + FIELD_HEIGHT * 0.5]);
			panel.engine.pointer_pressed(at);
			panel.engine.pointer_released(at);
			let mut frames = 0;
			for _ in 0..30 {
				panel.engine.advance_clock(MediaTime::from_millis(10));
				panel.engine.evaluate(Size::new(WINDOW[0], WINDOW[1]), &panel.allocator);
				let row = panel.engine.find([
					ElementKey::from("column"),
					"well".into(),
					"list".into(),
					"panel".into(),
					"rows".into(),
					("row", chosen).into(),
				]);
				if let Some(row) = row {
					frames += 1;
					let middle = row.display.y() + row.display.height() * 0.5;
					let off = middle - (top + FIELD_HEIGHT * 0.5);
					assert!(off.abs() < 0.5, "field at {top}, {chosen} of {count}: off by {off} in frame {frames}");
					// The values end where the field's does. What the row paints may be narrower, beside a scroll bar.
					let off = row.logical.x() + row.logical.width() - (left + WIDTH);
					assert!(off.abs() < 0.5, "field at {left}: ends {off} off in frame {frames}");
				}
			}
			assert!(frames > 20, "the list opened");
		}
	}

	#[test]
	fn a_list_ends_at_the_window_and_leaves_its_field_only_to_show_a_few_rows() {
		let inside = |place: Place| place.top >= MARGIN && place.top + place.height <= 400.0 - MARGIN;
		// Six rows of a list this near the bottom don't fit, so it's cut there and scrolls.
		let cut = place(300.0, 400.0, PADDING, 12, 0);
		assert!(inside(cut) && cut.rows < 12.0 * ROW_HEIGHT, "{cut:?}");
		assert_eq!(cut.top + PADDING + ROW_HEIGHT * 0.5, 300.0);
		let at_the_edge = place(385.0, 400.0, PADDING, 12, 0);
		assert!(inside(at_the_edge), "{at_the_edge:?}");
		assert_eq!(at_the_edge.rows, FEWEST_ROWS as f32 * ROW_HEIGHT);
	}
}
