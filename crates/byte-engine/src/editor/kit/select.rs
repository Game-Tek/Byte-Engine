//! The kit's dropdown: a field for one of a few known values, which opens a small palette of them.

use std::future::poll_fn;
use std::pin::Pin;
use std::task::Poll;
use std::time::Duration;

use super::fields::{Field, SearchField, Typing};
use super::highlight::Highlight;
use super::surfaces::{label, panel, text_style};
use super::theme::{self, CONTROL_CORNER, FIELD_HEIGHT, MARGIN, MUTED, TEXT, TextRole, VALUE_FONT, solid};
use crate::editor::views::drawer;
use crate::editor::views::palette::{ENTER, EXIT, wrapped};
use crate::rendering::Pointer;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::{Events, Key, TextEdit};
use crate::ui::{
	Animation, AnimationHandle, ConcreteLayer, Container, Depth, ElementKey, LayoutExtent, Position, Setup, Sizing,
	Smoothing, Transform, UiPoint, flow,
};
use crate::utils::r#async::{FusedFuture, FutureExt as _, select, select_biased};

/// The room between the list's panel and what it holds.
const PADDING: f32 = 3.0;
/// The height of a value's row.
const ROW: f32 = 22.0;
/// The room between a row's end and its text.
const TEXT_PADDING: f32 = 7.0;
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

	/// Opens the list over the darkened window, until the user picks a value or leaves. The value Enter picks stands right
	/// over the field and the list moves under it, so a picked one is already in its place as the list leaves.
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
		// The rows end where the field does, so the list lies over it, even in a drawer at the window's edge.
		let left = (field.x() + field.width() + PADDING - width)
			.min(window.size.x() - width)
			.max(0.0);
		// It grows from the end of the field, where the value is, so the value stays put.
		let origin = UiPoint::new(
			(field.x() + field.width()) / window.size.x().max(1.0),
			middle / window.size.y().max(1.0),
		);
		let look = move |shown: f32| Transform::identity().scale(0.96 + 0.04 * shown).origin(origin);
		// The panel moves in it, so the two motions don't share a transform.
		let mut stage = cover
			.element("stage")
			.container(|c| {
				c.absolute_position(0.0, 0.0)
					.size(Sizing::full())
					.hit_testable(false)
					.transform(look(0.0))
			})
			.await;
		let mut frame = panel(&mut stage, "panel", |c| {
			c.absolute_position(left, 0.0)
				.width(width.into())
				.height(Sizing::fit())
				.corner_radius(CONTROL_CORNER + PADDING)
				.padding(PADDING, PADDING)
				.flow(flow::column_with_gap(PADDING as u32))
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
		let (cover_id, stage_id) = (cover.id(), stage.id());
		let shown = cover
			.animation(drawer::shown(0.0), move |frame, v| {
				frame.update_container(cover_id, |c| c.opacity(v.current));
				frame.update_container(stage_id, |c| c.transform(look(v.current)));
			})
			.await;
		shown.update(|shown| drawer::head(shown, true, ENTER, EXIT)).await;

		let room = Room {
			middle,
			window: window.size.y(),
			head,
		};
		let mut query = String::new();
		let mut rows = Rows::declare(&mut frame, inner, room, self.choices.len()).await;
		rows.show(&self.choices, self.chosen, &query).await;
		let mut turned = 0.0;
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
						rows.show(&self.choices, self.chosen, &query).await;
					}
				},
				_ = keys.on_key(Key::Up) => rows.step(-1).await,
				_ = keys.on_key(Key::Down) => rows.step(1).await,
				_ = keys.on_key(Key::Enter) => break rows.highlighted(),
				_ = keys.on_key(Key::Escape) => break None,
				_ = cover.on(Events::Actuated) => break None,
				(row, event) = rows.pointed().fuse() => {
					if event == Events::Actuated {
						rows.center(row).await;
						break rows.highlighted();
					}
					// Rows that move under a resting pointer don't take the highlight from the keys.
					let now = cover.pointer().await.position;
					if now != pointer {
						pointer = now;
						rows.point(row).await;
					}
				},
				event = cover.on(Events::Scrolled) => {
					turned += event.delta.map_or(0.0, |delta| delta.y);
					let steps = (turned / STEP).trunc();
					turned -= steps * STEP;
					rows.turn(-steps as isize).await;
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
///
/// The keys and the wheel move the list and leave the highlight over the field. Only the pointer takes the highlight to a
/// row, since a list that moved under it would run away from it.
struct Rows<C: 'static> {
	/// What moves in the list, over the highlight.
	content: EvaluationContext<C>,
	marker: Highlight<C>,
	/// Each value's index among the offered ones, and its row.
	shown: Vec<(usize, EvaluationContext<C>)>,
	/// The line that stands in for the rows when there are none.
	none: Option<EvaluationContext<C>>,
	highlight: usize,
	/// The panel's top, how much of the rows shows, how far they're moved up in it, and how tall they all are. They move
	/// on the curve the highlight slides on, so the list and the highlight stay together.
	stand: AnimationHandle<C, [f32; 4], Smoothing>,
	/// Whether the list stood somewhere before, so it opens in place.
	stood: bool,
	place: Place,
	room: Room,
	width: f32,
}

impl<C: 'static> Rows<C> {
	/// Declares an empty list under `frame`, the panel, `width` wide with room for `count` rows, which [`Self::show`]
	/// fills.
	async fn declare(frame: &mut EvaluationContext<C>, width: f32, room: Room, count: usize) -> Self {
		let most = count.min(MOST_ROWS) as f32 * ROW;
		let mut list = frame
			.element("rows")
			.container(|c| {
				c.width(width.into())
					.height(most.into())
					.clip(true)
					.flow(flow::column)
					.role(crate::ui::Role::ListBox)
					.label("Values")
			})
			.await;
		// Before the rows, so they draw over it.
		let marker = Highlight::declare(&mut list, Position::absolute(0.0, 0.0), width, ROW).await;
		let content = list
			.element("content")
			.container(|c| c.width(width.into()).height(Sizing::fit()).clip(false).flow(flow::column))
			.await;
		let bar = super::scroll::bar(&mut list).await;
		let (panel, rows, inside, bar) = (frame.id(), list.id(), content.id(), bar.id());
		// Only what's drawn moves, never the layout, so the motion blurs.
		let stand = frame
			.animation(Animation::new([0.0; 4], drawer::following()), move |frame, v| {
				let [top, visible, scroll, height] = v.current;
				frame.update_container(panel, |c| {
					c.display_height((room.head + visible + PADDING).into())
						.transform(Transform::identity().translate_y(top))
				});
				frame.update_container(rows, |c| c.display_height(visible.into()));
				frame.update_container(inside, |c| c.transform(Transform::identity().translate_y(-scroll)));
				// Less than a unit past what shows is what's left of a motion.
				let overflow = Some(height - visible).filter(|overflow| *overflow >= 1.0);
				let place = overflow.and_then(|overflow| super::scroll::place(visible, overflow, scroll));
				frame.update_container(bar, |c| super::scroll::stand(c, place));
			})
			.await;
		Self {
			content,
			marker,
			shown: Vec::new(),
			none: None,
			highlight: 0,
			stand,
			stood: false,
			place: room.place(count, 0),
			room,
			width,
		}
	}

	/// Shows the `choices` that `query` finds in place of the rows before, with the best of them over the field.
	async fn show(&mut self, choices: &[Choice], chosen: Option<usize>, query: &str) {
		for (_, mut row) in self.shown.drain(..) {
			row.remove().await;
		}
		if let Some(mut none) = self.none.take() {
			none.remove().await;
		}
		let found = found(choices, query);
		let width = self.width;
		// A line that says so stands in for no rows.
		if found.is_empty() {
			let mut none = self
				.content
				.element("none")
				.container(|c| c.width(width.into()).height(ROW.into()).flow(flow::center))
				.await;
			label(&mut none, "text", "Nothing found", TextRole::Detail).await;
			self.none = Some(none);
		}
		// Where the highlight is in what shows, which the row it goes to arrives at.
		let at = self.highlight as f32 * ROW - self.place.scroll;
		// A search starts from its best guess, and a whole list from the value the setting has.
		self.highlight = found
			.iter()
			.position(|&index| query.is_empty() && Some(index) == chosen)
			.unwrap_or(0);
		self.place = self.room.place(found.len(), self.highlight);
		// The names keep their distance from a highlight that makes way for the scroll bar.
		let more = found.len() as f32 * ROW > self.place.rows;
		let room = if more { super::scroll::ROOM } else { 0.0 };
		for index in found {
			let row = row(&mut self.content, index, &choices[index], Some(index) == chosen, [width, room]).await;
			self.shown.push((index, row));
		}
		if self.stood {
			let scroll = self.highlight as f32 * ROW - at;
			self.stand
				.update(|stand| {
					let [top, rows, _, content] = stand.current();
					stand.snap([top, rows, scroll, content]);
				})
				.await;
		}
		self.move_list().await;
	}

	/// Moves the list to its place, and the highlight to its row.
	async fn move_list(&mut self) {
		let Place { top, rows, scroll } = self.place;
		let stand = [top, rows, scroll, self.shown.len().max(1) as f32 * ROW];
		if std::mem::replace(&mut self.stood, true) {
			self.stand.set_target(stand).await;
		} else {
			self.stand.snap(stand).await;
		}
		self.mark().await;
	}

	/// Sends the highlight to its row, and narrows it while the scroll bar is beside it.
	async fn mark(&mut self) {
		let Place { rows, scroll, .. } = self.place;
		let top = self.highlight as f32 * ROW;
		self.marker.follow((!self.shown.is_empty()).then_some(top - scroll)).await;
		let overflow = self.shown.len() as f32 * ROW - rows;
		let way = super::scroll::way([top, top + ROW], rows, overflow, scroll);
		self.marker.set_width(self.width - way).await;
	}

	/// The index of the highlighted value, unless the search found none.
	fn highlighted(&self) -> Option<usize> {
		self.shown.get(self.highlight).map(|(index, _)| *index)
	}

	/// Highlights `row` where it is, as the pointer does.
	async fn point(&mut self, row: usize) {
		if std::mem::replace(&mut self.highlight, row) != row {
			self.mark().await;
		}
	}

	/// Highlights `row` and moves the list so it stands over the field.
	async fn center(&mut self, row: usize) {
		self.highlight = row;
		self.place = self.room.place(self.shown.len(), row);
		self.move_list().await;
	}

	/// Moves the list by `by` rows, around the ends.
	async fn step(&mut self, by: isize) {
		if !self.shown.is_empty() {
			self.center(wrapped(self.highlight, by, self.shown.len())).await;
		}
	}

	/// Moves the list by `by` rows, up to its ends, as the wheel does.
	async fn turn(&mut self, by: isize) {
		if by != 0 && !self.shown.is_empty() {
			let to = self.highlight.saturating_add_signed(by).min(self.shown.len() - 1);
			self.center(to).await;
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

/// Declares the row of `choice` as the palette does its own: its name, in the accent when it's `chosen`, and its detail
/// after it. The row is `width` wide, and what it holds leaves `room` more at its end.
async fn row<C: 'static>(
	list: &mut EvaluationContext<C>,
	index: usize,
	choice: &Choice,
	chosen: bool,
	[width, room]: [f32; 2],
) -> EvaluationContext<C> {
	let name = choice.label.clone();
	let mut row = list
		.element(("row", index))
		.container(|c| {
			c.width(width.into())
				.height(ROW.into())
				.padding(TEXT_PADDING, 0.0)
				.flow(flow::centered_row)
				.hit_testable(true)
				.role(crate::ui::Role::ListBoxOption)
				.label(name)
				.pointer(Pointer::Hand)
		})
		.await;
	let mut copy = row
		.element("copy")
		.container(|c| {
			c.width((width - TEXT_PADDING * 2.0 - room).into())
				.height(Sizing::full())
				.clip(true)
				.flow(flow::centered_row_with_gap(8))
		})
		.await;
	let color = if chosen { theme::ACCENT } else { TEXT };
	copy.element("name")
		.text(&choice.label, |t| text_style(TextRole::Body)(t).style([solid(color)]))
		.await;
	if !choice.detail.is_empty() {
		copy.element("detail")
			.text(&choice.detail, |t| text_style(TextRole::Detail)(t).font(VALUE_FONT))
			.await;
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
	/// How much of the rows shows at once.
	rows: f32,
	/// How far the rows are moved up in it.
	scroll: f32,
}

/// The `Room` struct is the window an open list has to stand in: how tall it is, and the middle of the field in it.
#[derive(Clone, Copy, Debug)]
struct Room {
	middle: f32,
	window: f32,
	/// How tall what's over the rows in the panel is.
	head: f32,
}

impl Room {
	/// Places a list of `count` rows, or of the one line that stands in for none, so its row `chosen` stands right over the
	/// field.
	///
	/// The list ends at the window's edges and what doesn't fit is cut off, so its chosen row stays on the field. Only a
	/// field so close to an edge that fewer than [`FEWEST_ROWS`] would show moves the list off it, by as little as shows
	/// them.
	fn place(self, count: usize, chosen: usize) -> Place {
		let Self { middle, window, head } = self;
		let count = count.max(1);
		let content = count as f32 * ROW;
		let (above, below) = (chosen as f32 * ROW, (count - 1 - chosen) as f32 * ROW);
		let room_above = (middle - ROW * 0.5 - head - MARGIN).max(0.0);
		let room_below = (window - MARGIN - PADDING - middle - ROW * 0.5).max(0.0);
		// The rows around the chosen one share what the most leaves, and a side with fewer leaves its part to the other.
		let around = (MOST_ROWS - 1) as f32 * ROW;
		let (above_fits, below_fits) = (above.min(room_above), below.min(room_below));
		let shown_above = above_fits.min((around * 0.5).max(around - below_fits));
		let shown_below = below_fits.min(around - shown_above);
		let fewest = content.min(FEWEST_ROWS as f32 * ROW);
		let rows = (shown_above + ROW + shown_below).max(fewest);
		let scroll = (above - shown_above).clamp(0.0, content - rows);
		let top = (middle - ROW * 0.5 - shown_above - head)
			.min(window - MARGIN - (head + rows + PADDING))
			.max(MARGIN);
		Place { top, rows, scroll }
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Scroll, Size, UiVector};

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
		[FIELD[0] + 60.0, FIELD[1] + FIELD_HEIGHT * 0.5 + rows * ROW]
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
	fn the_list_moves_under_a_highlight_that_stays_over_the_field() {
		let mut panel = Panel::new(40, 20);
		panel.click(below(0.0));
		// How far below the field's middle the middle of an element of the list is drawn.
		let off = |panel: &Panel, path: &[ElementKey]| {
			let list = ["column", "well", "list", "stage", "panel", "rows"].map(ElementKey::from);
			let drawn = panel.engine.find(list.into_iter().chain(path.iter().cloned()))?.display;
			Some(drawn.y() + drawn.height() * 0.5 - below(0.0)[1])
		};
		let row = |index: usize| [ElementKey::from("content"), ("row", index).into()];
		// Lets frames pass while the highlight stays put, and returns where `index`'s row was in each.
		let watch = |panel: &mut Panel, index: usize| -> Vec<f32> {
			let frame = |_| {
				panel.engine.advance_clock(MediaTime::from_millis(10));
				panel.engine.evaluate(Size::new(WINDOW[0], WINDOW[1]), &panel.allocator);
				let highlight = off(panel, &["highlight".into()]).expect("the list is open");
				assert!(highlight.abs() < 0.5, "the highlight is {highlight} off the field");
				off(panel, &row(index)).expect("the row shows")
			};
			(0..60).map(frame).collect()
		};
		let arrives = |places: &[f32]| {
			let moves = places.iter().any(|at| (1.0..ROW * 4.0).contains(&at.abs()));
			moves && places.last().is_some_and(|at| at.abs() < 0.5)
		};

		panel.engine.update_key_state(Key::Down, true);
		panel.engine.update_key_state(Key::Down, false);
		let places = watch(&mut panel, 21);
		assert!(arrives(&places), "{places:?}");
		// The wheel moves it the same way.
		panel.engine.update_scroll_state(UiVector::new(0.0, -STEP * 2.0));
		let places = watch(&mut panel, 23);
		assert!(arrives(&places), "{places:?}");
		panel.key(Key::Enter);
		assert_eq!(panel.picks(), [23]);
	}

	#[test]
	fn a_clicked_row_moves_over_the_field_as_the_list_leaves() {
		let mut panel = Panel::new(5, 1);
		panel.click(below(0.0));
		let at = panel.point(below(2.0));
		let row = |panel: &Panel| {
			let path = ["column", "well", "list", "stage", "panel", "rows", "content"].map(ElementKey::from);
			let drawn = panel.engine.find(path.into_iter().chain([("row", 3).into()]))?.display;
			Some(drawn.y() + drawn.height() * 0.5 - below(0.0)[1])
		};
		assert!((row(&panel).unwrap() - ROW * 2.0).abs() < 0.5, "the pointer leaves the list where it is");
		panel.engine.pointer_pressed(at);
		panel.engine.pointer_released(at);
		let mut last = f32::MAX;
		for _ in 0..50 {
			panel.engine.advance_clock(MediaTime::from_millis(10));
			panel.engine.evaluate(Size::new(WINDOW[0], WINDOW[1]), &panel.allocator);
			last = row(&panel).unwrap_or(last);
		}
		assert!(last.abs() < 2.0, "it left {last} off the field");
		assert_eq!(panel.picks(), [3]);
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
					"stage".into(),
					"panel".into(),
					"rows".into(),
					"content".into(),
					("row", chosen).into(),
				]);
				if let Some(row) = row {
					frames += 1;
					let middle = row.display.y() + row.display.height() * 0.5;
					let off = middle - (top + FIELD_HEIGHT * 0.5);
					assert!(off.abs() < 0.5, "field at {top}, {chosen} of {count}: off by {off} in frame {frames}");
					// The rows end where the field does.
					let off = row.logical.x() + row.logical.width() - (left + WIDTH);
					assert!(off.abs() < 0.5, "field at {left}: ends {off} off in frame {frames}");
				}
			}
			assert!(frames > 20, "the list opened");
		}
	}

	#[test]
	fn a_list_ends_at_the_window_and_leaves_its_field_only_to_show_a_few_rows() {
		let room = |middle| Room {
			middle,
			window: 400.0,
			head: PADDING,
		};
		let inside = |place: Place| place.top >= MARGIN && place.top + PADDING * 2.0 + place.rows <= 400.0 - MARGIN;
		// A list this near the bottom doesn't fit, so it's cut there.
		let cut = room(300.0).place(12, 0);
		assert!(inside(cut) && cut.rows < 12.0 * ROW, "{cut:?}");
		assert_eq!(cut.top + PADDING + ROW * 0.5, 300.0);
		let at_the_edge = room(385.0).place(12, 0);
		assert!(inside(at_the_edge), "{at_the_edge:?}");
		assert_eq!(at_the_edge.rows, FEWEST_ROWS as f32 * ROW);
	}
}
