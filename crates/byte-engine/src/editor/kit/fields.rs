//! The kit's fields: sunken wells that show a value and take a typed one, or a dragged one.
//!
//! Typing takes the keyboard from the application's own shortcuts, which the kit can't know. Each field that reads
//! typed text takes a [`Typing`] hook, which it calls as the typing starts and ends, so the application can stand its
//! shortcuts down meanwhile, such as the editor keeping Escape from closing it.

use std::borrow::Cow;

use super::counter::{Counter, Reading};
use super::surfaces::{Name, icon, text_style};
use super::theme::{self, CONTROL_CORNER, FIELD_HEIGHT, SQUIRCLE, TextRole, solid};
use crate::rendering::Pointer;
use crate::ui::layout::engine::{EvaluationContext, Properties};
use crate::ui::primitive::{Events, Key};
use crate::ui::{Container, ElementKey, Geometry, Setup, Sizing, Vector, flow};
use crate::utils::RGBA;
use crate::utils::r#async::{FusedFuture, FutureExt as _, select, select_biased};

/// The height of a value's place in a [`Field`], which its selection tints: a line of text with a little room.
const SLOT_HEIGHT: f32 = 18.0;
/// The room beside the text in a value's place, and between that place and the well's edge.
const SLOT_PADDING: f32 = 4.0;
/// How far a [`TextRole::Value`] text ends from its well's right edge: the well's padding and then its slot's. Lists that
/// open over a field, such as a [`Select`](super::Select)'s, end their names here too, so a name lands on the value.
pub(super) const VALUE_INSET: f32 = SLOT_PADDING * 2.0;

/// How wide a character of a [`TextRole::Value`] text is, in its monospaced font.
const VALUE_CHARACTER: f32 = TextRole::Value.look().0 * 0.62;

/// How wide `text` is as a [`TextRole::Value`], for what shares a line with it.
pub(crate) fn value_width(text: &str) -> f32 {
	text.chars().count() as f32 * VALUE_CHARACTER
}

/// How many characters of a [`TextRole::Value`] text fit in `width`, for [`shortened`].
pub(crate) fn value_room(width: f32) -> usize {
	(width / VALUE_CHARACTER) as usize
}

/// The hook a field calls with `true` as typing into it starts and `false` as it ends; see the module's documentation.
pub(crate) type Typing<C> = fn(&mut C, bool);

/// The `Field` struct is the editor's one control for a value the user edits in place, such as an entity's name or
/// position, a material parameter, or an input of a graph's node: a well that shows the value, takes a typed one when
/// clicked, and reports drags across it.
///
/// The owner tells it what to show with [`Self::show`], and waits on [`Self::clicked`] or, for a value a drag also
/// changes, on [`Self::scrub`]. On a click it reads a typed value with [`Self::type_text`]. A number that changes during a
/// drag rolls like a tally counter's.
///
/// A framed field is a rounded well of its own; an unframed one is a part of a [`group`]'s well, such as one axis
/// of a vector.
pub(crate) struct Field<C: 'static> {
	pub(super) well: EvaluationContext<C>,
	caption: Option<Name<C>>,
	/// The value's place in the well, which the typed text takes while there is one.
	slot: EvaluationContext<C>,
	value: EvaluationContext<C>,
	/// The digits that roll in the value's place, from the first change of a drag until they settle after it.
	counter: Option<Counter<C>>,
	/// What the field shows, which typing starts from.
	shown: String,
	/// How many characters of a value fit in the well. A longer one loses its middle; see [`shortened`].
	room: usize,
	role: TextRole,
	framed: bool,
	hovered: bool,
	/// Whether a drag changes the value, which the pointer's double arrow says.
	scrubbing: bool,
	/// Whether the pointer dragged since it pressed and still holds, which tells a scrub's release from a click.
	dragged: bool,
	/// Whether a press on the field follows its caption's link.
	linking: bool,
	/// Whether the pointer pressed the field as a link, so a drag leaves the value alone.
	link: bool,
}

impl<C: 'static> Field<C> {
	/// Declares a field `width` wide under `parent`, whose text draws in `role`. A [`TextRole::Value`] stands at the
	/// well's right end, so the values of stacked fields line up, and any other text starts at its left. `caption`, a
	/// short name in a color, stands at the left when the field shows its own. `setup` names the field, and can change
	/// its well.
	pub(crate) async fn declare(
		parent: &mut EvaluationContext<C>,
		key: impl Into<ElementKey>,
		width: f32,
		framed: bool,
		role: TextRole,
		caption: Option<(&str, RGBA)>,
		setup: impl Setup<Container>,
	) -> Self {
		let mut well = parent
			.element(key)
			.container(move |c| {
				let c = c
					.width(width.into())
					.height(FIELD_HEIGHT.into())
					.corner_radius(if framed { CONTROL_CORNER } else { 0.0 })
					.corner_exponent(SQUIRCLE)
					.clip(true)
					.padding(SLOT_PADDING, 0.0)
					.flow(flow::centered_row)
					.hit_testable(true)
					// A press scrubs the value sideways, so it must turn into a drag.
					.draggable(true)
					// The caller names the value in `setup`.
					.role(crate::ui::Role::TextInput)
					.pointer(Pointer::Text)
					.style(theme::field(framed, false));
				setup(c)
			})
			.await;
		let caption = match caption {
			// The value's place has room of its own beside the caption.
			Some((caption, color)) => {
				Some(Name::declare(&mut well, caption, TextRole::Detail, color, |c| c.padding(SLOT_PADDING * 0.5, 0.0)).await)
			}
			None => None,
		};
		// What the caption leaves of the well.
		let mut rest = well
			.element("rest")
			.container(|c| {
				let c = c.width(Sizing::fill()).height(Sizing::full());
				if role == TextRole::Value {
					c.flow(flow::centered_end_row)
				} else {
					c.flow(flow::centered_row)
				}
			})
			.await;
		let mut slot = rest
			.element("slot")
			.container(|c| {
				c.width(Sizing::fit())
					.height(SLOT_HEIGHT.into())
					.padding(SLOT_PADDING, 0.0)
					.corner_radius(6.0)
					.corner_exponent(SQUIRCLE)
					.flow(flow::centered_row)
			})
			.await;
		let value = slot.element("value").text("", text_style(role)).await;
		Self {
			well,
			caption,
			slot,
			value,
			counter: None,
			shown: String::new(),
			room: if role == TextRole::Value {
				((width - VALUE_INSET * 2.0) / VALUE_CHARACTER) as usize
			} else {
				usize::MAX
			},
			role,
			framed,
			hovered: false,
			scrubbing: false,
			dragged: false,
			linking: false,
			link: false,
		}
	}

	/// Shows `text` as the value, in `color`, such as a muted one for a value the user didn't set. During a drag, a number
	/// rolls to the next one.
	pub(crate) async fn show(&mut self, text: &str, color: RGBA) {
		// The digits a drag left rolling take its last value too.
		let rolls = self.dragged || self.counter.is_some();
		let readings = Reading::parse(&self.shown).zip(Reading::parse(text)).filter(|_| rolls);
		if let Some((shown, next)) = readings {
			let counter = match &mut self.counter {
				Some(counter) => counter,
				None => self
					.counter
					.insert(Counter::declare(&mut self.slot, SLOT_HEIGHT, self.role).await),
			};
			counter.roll(shown, next, color).await;
			counter.draw(next).await;
			self.value.update_text(|t| t.content("").style([solid(color)])).await;
		} else {
			self.stop_counter().await;
			self.value
				.update_text(|t| t.content(shortened(text, self.room)).style([solid(color)]))
				.await;
		}
		self.shown.replace_range(.., text);
	}

	/// Draws the digits that roll, or puts the value back in their place once they settled after a drag.
	async fn draw_counter(&mut self) {
		let Some(counter) = &mut self.counter else {
			return;
		};
		if !self.dragged && counter.is_still().await {
			self.stop_counter().await;
			let shown = &self.shown;
			self.value.update_text(|t| t.content(shown)).await;
		} else if let Some(reading) = Reading::parse(&self.shown) {
			counter.draw(reading).await;
		}
	}

	async fn stop_counter(&mut self) {
		if let Some(counter) = self.counter.take() {
			counter.remove().await;
		}
	}

	/// Where the well is in the window, such as for a list or a palette to open from.
	pub(crate) async fn place(&self) -> Option<Geometry> {
		Some(self.well.geometry().await?.display)
	}

	/// Waits for the next click, lifting the well while the pointer is over it.
	pub(crate) fn clicked(&mut self) -> impl FusedFuture<Output = ()> + '_ {
		async move {
			loop {
				match super::press(&mut self.well).await {
					super::Press::Clicked => return,
					super::Press::Hovered(hovered) => self.set_hovered(hovered).await,
				}
			}
		}
		.fuse()
	}

	/// Waits for the pointer to press, drag, or let go of the field, lifting it while the pointer is over it. A press
	/// while its caption is a link, as [`Self::set_linking`] says, only follows the link.
	pub(crate) fn scrub(&mut self) -> impl FusedFuture<Output = Scrub> + '_ {
		async move {
			loop {
				// Each frame that turns the digits ends the wait under this, as does all else that can change them.
				self.draw_counter().await;
				let well = &mut self.well;
				let scrub = select! {
					_ = well.on(Events::Grabbed) => {
						self.dragged = false;
						self.link = self.linking;
						Scrub::Pressed
					},
					event = well.on(Events::Dragged) => {
						self.dragged = true;
						Scrub::Dragged(event.delta.map_or(0.0, |delta| delta.x))
					},
					_ = well.on(Events::DragEnded) => {
						match (std::mem::take(&mut self.dragged), self.link) {
							(true, _) => Scrub::Released,
							(false, true) => return Scrub::Linked,
							(false, false) => Scrub::Clicked,
						}
					},
					hovered = hovered(well) => {
						self.set_hovered(hovered).await;
						self.show_link().await;
						continue;
					},
					_ = turned(&self.counter) => continue,
				};
				if !self.link {
					return scrub;
				}
			}
		}
		.fuse()
	}

	/// Makes the caption a link while `linking`, which a click follows: [`Self::scrub`] then returns [`Scrub::Linked`]. The
	/// whole field takes the click, since a caption can be a single letter.
	pub(crate) async fn set_linking(&mut self, linking: bool) {
		self.linking = linking;
		self.show_link().await;
	}

	/// Says whether a drag changes the value, which the pointer shows with a double arrow. Until this is called, the
	/// pointer shows that the field takes text.
	pub(crate) async fn set_scrubbing(&mut self, scrubbing: bool) {
		self.scrubbing = scrubbing;
		self.show_pointer().await;
	}

	async fn show_link(&mut self) {
		let linked = self.linked();
		if let Some(caption) = &mut self.caption {
			caption.set_linked(linked).await;
		}
		self.show_pointer().await;
	}

	/// Whether the caption shows as a link.
	fn linked(&self) -> bool {
		self.linking && self.hovered && self.caption.is_some()
	}

	async fn show_pointer(&mut self) {
		let pointer = if self.linked() {
			Pointer::Hand
		} else if self.scrubbing {
			Pointer::ResizeColumn
		} else {
			Pointer::Text
		};
		self.well.update_container(|c| c.pointer(pointer)).await;
	}

	/// Lifts the well while `hovered`.
	pub(super) async fn set_hovered(&mut self, hovered: bool) {
		if self.hovered != hovered {
			self.hovered = hovered;
			let framed = self.framed;
			self.well.update_container(|c| c.style(theme::field(framed, hovered))).await;
		}
	}

	/// Reads text typed over the value, which takes the keyboard's focus until Enter or a press outside the well
	/// returns the text. Escape, or leaving the value as it was, returns `None`. The well is ringed in the accent
	/// meanwhile.
	///
	/// The value starts selected: the first character replaces it, and erasing first clears it, as in the palette's
	/// settings.
	pub(crate) async fn type_text(&mut self, typing: Typing<C>) -> Option<String> {
		let framed = self.framed;
		self.well.with(move |ctx: &mut C| typing(ctx, true)).await;
		// A drag selects nothing and changes nothing until the typing ends.
		self.well
			.update_container(|c| c.style(theme::typing(framed)).pointer(Pointer::Text))
			.await;
		self.stop_counter().await;
		// The typed text takes the value's place.
		self.value.update_text(|t| t.content("")).await;
		self.slot.update_container(|c| c.style([theme::selected_text()])).await;
		let mut input = self.slot.element("input").text_field(&self.shown, text_style(self.role)).await;
		input.request_focus().await;
		// `None` until the first keystroke, while the value stands selected.
		let mut typed: Option<String> = None;
		let applied = loop {
			// In order, so the characters of a frame that also brought Enter are typed before it ends the typing.
			select_biased! {
				edit = input.on_text_edit() => {
					if let Some(typed) = &mut typed {
						edit.edit.apply_to(typed);
					} else {
						let mut text = String::new();
						edit.edit.apply_to(&mut text);
						typed = Some(text);
						self.slot.update_container(|c| c.style([])).await;
					}
					let text = typed.as_deref().unwrap_or_default();
					input.update_text(|t| t.content(text)).await;
				},
				_ = input.on_key(Key::Enter) => break true,
				_ = input.on_key(Key::Escape) => break false,
				// A press outside the well takes the focus, which ends the typing and keeps what was typed.
				_ = input.focus_change(true) => break true,
			}
		};
		// Removing the field takes its focus with it.
		input.remove().await;
		self.well.with(move |ctx: &mut C| typing(ctx, false)).await;
		self.slot.update_container(|c| c.style([])).await;
		// The old value stands until the owner shows the new one.
		let shown = shortened(&self.shown, self.room);
		self.value.update_text(|t| t.content(shown)).await;
		let hovered = self.hovered;
		self.well.update_container(|c| c.style(theme::field(framed, hovered))).await;
		self.show_pointer().await;
		typed.filter(|_| applied)
	}
}

/// `text` with an ellipsis for its middle when it's longer than `room` characters. Both ends stay, since a file's name
/// starts with what it belongs to and ends with what it is, such as `Ground_4…BaseColor`.
pub(crate) fn shortened(text: &str, room: usize) -> Cow<'_, str> {
	let length = text.chars().count();
	if length <= room {
		return text.into();
	}
	let kept = room.saturating_sub(1);
	let start = text.chars().take(kept / 2);
	let end = text.chars().skip(length - kept.div_ceil(2));
	start.chain(['…']).chain(end).collect::<String>().into()
}

/// Waits for the next frame that turns the digits of `counter`, which never comes without one.
fn turned<C: 'static>(counter: &Option<Counter<C>>) -> impl FusedFuture<Output = ()> + '_ {
	async move {
		match counter {
			Some(counter) => counter.turned().await,
			None => std::future::pending().await,
		}
	}
	.fuse()
}

/// Waits for the pointer to enter `element` or leave it, and returns whether it's over it.
fn hovered<C: 'static>(element: &mut EvaluationContext<C>) -> impl FusedFuture<Output = bool> + '_ {
	async move {
		select! {
			_ = element.on(Events::PointerEntered) => true,
			_ = element.on(Events::PointerExited) => false,
		}
	}
	.fuse()
}

/// The `Scrub` enum is what the pointer did to a [`Field`] it scrubs, which its owner turns into a change of the value.
pub(crate) enum Scrub {
	/// The pointer pressed the field: a drag measures from the value now.
	Pressed,
	/// The pointer dragged this far across the field since it pressed, in layout units.
	Dragged(f32),
	/// The pointer let go after dragging.
	Released,
	/// The pointer let go without dragging: a click, which types a value.
	Clicked,
	/// The pointer clicked the field while its caption was a link.
	Linked,
}

/// Declares a well `width` wide that its parts share, from left to right, as one control: the axes of a vector, or a
/// field after the key that acts on it, which [`group_key`] lays out. Next, declare each [`Field`] in it unframed.
pub(crate) async fn group<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	width: f32,
) -> EvaluationContext<C> {
	parent
		.element(key)
		.container(|c| {
			c.width(width.into())
				.height(FIELD_HEIGHT.into())
				.corner_radius(CONTROL_CORNER)
				.corner_exponent(SQUIRCLE)
				// The parts' fills stop at the well's rounded corners.
				.clip(true)
				.flow(flow::centered_row)
				.style(theme::well())
		})
		.await
}

/// Lays out a [`Button`](super::Button) as a key `width` wide in a [`group`], whose corners round the key's.
pub(crate) fn group_key(c: Properties<'_, Container>, width: f32) -> Properties<'_, Container> {
	c.width(width.into()).height(FIELD_HEIGHT.into()).corner_radius(0.0)
}

/// The `SearchField` struct is a well that shows what a search holds, with a hint in its place while it's empty, such
/// as the scene's search or the command palette's.
///
/// What the field holds belongs to its owner, which edits it with what [`Self::input`] reports and shows the result
/// with [`Self::show`], since a text field shows only what it's given.
pub(crate) struct SearchField<C: 'static> {
	pub(crate) well: EvaluationContext<C>,
	/// The text field, which takes the focus and reports edits.
	pub(crate) input: EvaluationContext<C>,
	hint: EvaluationContext<C>,
	/// What the hint says while the field is empty.
	hint_text: String,
}

impl<C: 'static> SearchField<C> {
	/// Declares a search field `width` wide and `height` tall under `parent`, whose copy is `font_size` large and whose
	/// hint says `hint` while it's empty; `padding` keeps what it holds off the well's sides. A `mark` goes before the
	/// copy, as wide as its size.
	pub(crate) async fn declare(
		parent: &mut EvaluationContext<C>,
		key: impl Into<ElementKey>,
		[width, height]: [f32; 2],
		padding: f32,
		font_size: f32,
		hint: &str,
		mark: Option<(&Vector, f32)>,
	) -> Self {
		let mut well = parent
			.element(key)
			.container(|c| {
				c.width(width.into())
					.height(height.into())
					.corner_radius(CONTROL_CORNER)
					.corner_exponent(SQUIRCLE)
					.padding(padding, 0.0)
					.flow(flow::centered_row)
					.hit_testable(true)
					// A screen reader names the field by its hint, which says what it searches.
					.role(crate::ui::Role::SearchInput)
					.label(hint.to_owned())
					.pointer(Pointer::Text)
					.style(theme::well())
			})
			.await;
		if let Some((mark, size)) = mark {
			let mut lead = well
				.element("lead")
				.container(|c| c.width((size + padding).into()).height(size.into()).flow(flow::row))
				.await;
			icon(&mut lead, mark, size, theme::MUTED).await;
		}
		let input = well
			.element("input")
			.text_field("", |t| t.font_size(font_size).style([theme::solid(theme::TEXT)]))
			.await;
		let hint_element = well
			.element("hint")
			.text(hint, |t| t.font_size(font_size).style([theme::solid(theme::MUTED)]))
			.await;
		Self {
			well,
			input,
			hint: hint_element,
			hint_text: hint.to_owned(),
		}
	}

	/// Shows `text` in the field, and the hint while it's empty.
	pub(crate) async fn show(&mut self, text: &str) {
		self.input.update_text(|t| t.content(text)).await;
		let hint = if text.is_empty() { self.hint_text.as_str() } else { "" };
		self.hint.update_text(|t| t.content(hint)).await;
	}

	/// Changes what the hint says while the field is empty, and shows `text`.
	pub(crate) async fn set_hint(&mut self, hint: &str, text: &str) {
		hint.clone_into(&mut self.hint_text);
		let label = hint.to_owned();
		self.well.update_container(|c| c.label(label)).await;
		self.show(text).await;
	}

	/// Rings the well in the accent while `typing`.
	pub(crate) async fn set_typing(&mut self, typing: bool) {
		let style = if typing { theme::typing(true) } else { theme::well() };
		self.well.update_container(|c| c.style(style)).await;
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size, UiPoint};

	/// Clicks a field that shows `0.5`, does `keys` to it, and returns what each of its typings gave.
	fn typed(keys: impl FnOnce(&mut Engine<Vec<Option<String>>>, &mut dyn FnMut(&mut Engine<Vec<Option<String>>>))) -> Vec<Option<String>> {
		let size = Size::new(400, 200);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(Vec::new());
		engine.mount(async |ctx: &mut EvaluationContext<Vec<Option<String>>>| {
			let mut field = Field::declare(ctx, "well", 100.0, true, TextRole::Value, None, |c| c.label("Roughness")).await;
			field.show("0.5", theme::TEXT).await;
			loop {
				field.clicked().await;
				let typed = field.type_text(|_, _| {}).await;
				ctx.with(move |results: &mut Vec<Option<String>>| results.push(typed)).await;
			}
		});
		let mut settle = |engine: &mut Engine<Vec<Option<String>>>| {
			for _ in 0..4 {
				engine.advance_clock(MediaTime::from_seconds_f32(0.1));
				engine.evaluate(size, &allocator);
			}
		};
		settle(&mut engine);
		press(&mut engine, INSIDE);
		settle(&mut engine);
		keys(&mut engine, &mut settle);
		settle(&mut engine);
		engine.ctx().clone()
	}

	/// Points in the test's view, in and out of the field.
	const INSIDE: [f32; 2] = [50.0, 13.0];
	const OUTSIDE: [f32; 2] = [300.0, 150.0];

	fn press(engine: &mut Engine<Vec<Option<String>>>, [x, y]: [f32; 2]) {
		// The pointer takes normalized window coordinates, -1 to 1 with y up.
		let point = UiPoint::new(x / 400.0 * 2.0 - 1.0, 1.0 - y / 200.0 * 2.0);
		engine.pointer_moved(point);
		engine.pointer_pressed(point);
		engine.pointer_released(point);
	}

	#[test]
	fn a_drag_rolls_the_digits_to_the_new_value_under_a_double_arrow() {
		let size = Size::new(400, 200);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::with_context(9.0f32);
		engine.mount(async |ctx: &mut EvaluationContext<f32>| {
			let mut field = Field::declare(ctx, "well", 100.0, true, TextRole::Value, None, |c| c.label("Width")).await;
			field.set_scrubbing(true).await;
			field.show("9 m", theme::TEXT).await;
			loop {
				if let Scrub::Dragged(along) = field.scrub().await {
					let value = ctx
						.with(move |value: &mut f32| {
							*value += along;
							*value
						})
						.await;
					field.show(&format!("{value:.0} m"), theme::TEXT).await;
				}
			}
		});
		let frames = |engine: &mut Engine<f32>, count: usize| {
			for _ in 0..count {
				engine.advance_clock(MediaTime::from_millis(8));
				engine.evaluate(size, &allocator);
			}
		};
		// The digits that show, left to right, those passing each other in one place from the top.
		let shown = |engine: &mut Engine<f32>| -> String {
			let render = engine.render();
			let mut texts: Vec<_> = (render.texts())
				.filter(|text| text.placement.opacity > 0.0 && !text.content.trim().is_empty())
				.map(|text| text.content.to_string())
				.collect();
			texts.sort();
			texts.concat()
		};
		let at = |x: f32| UiPoint::new(x / 400.0 * 2.0 - 1.0, 1.0 - 13.0 / 200.0 * 2.0);
		frames(&mut engine, 4);
		engine.pointer_moved(at(50.0));
		frames(&mut engine, 2);
		assert_eq!(engine.take_pointer_change(), Some(Pointer::ResizeColumn));

		engine.pointer_pressed(at(50.0));
		frames(&mut engine, 2);
		engine.pointer_moved(at(61.0));
		frames(&mut engine, 4);
		let value = format!("{:.0}", engine.ctx());
		assert_ne!(value, "9", "the drag changes the value");
		let rolling = shown(&mut engine);
		assert!(
			rolling.len() > value.len() + 1,
			"digits on their way to {value} pass each other: {rolling}"
		);

		engine.pointer_released(at(61.0));
		frames(&mut engine, 200);
		let mut rest: Vec<char> = format!("{value}m").chars().collect();
		rest.sort();
		let settled: String = shown(&mut engine).chars().filter(|character| *character != ' ').collect();
		assert_eq!(settled.chars().count(), rest.len(), "only the value is left: {settled}");
		assert!(value.chars().all(|digit| settled.contains(digit)), "{settled} isn't {value}");
	}

	#[test]
	fn a_value_too_long_for_its_field_keeps_both_ends() {
		assert_eq!(shortened("Ground_4K_BaseColor", 18), "Ground_4…BaseColor");
		assert_eq!(shortened("Ground_4K_AO", 12), "Ground_4K_AO");
	}

	#[test]
	fn typing_replaces_the_value_and_enter_returns_it() {
		let typed = typed(|engine, _| {
			"12".chars().for_each(|character| engine.input_character(character));
			engine.update_key_state(Key::Enter, true);
		});
		assert_eq!(typed, [Some("12".to_owned())]);
	}

	#[test]
	fn a_press_outside_keeps_what_was_typed_and_escape_drops_it() {
		let kept = typed(|engine, settle| {
			engine.input_character('3');
			settle(engine);
			press(engine, OUTSIDE);
		});
		assert_eq!(kept, [Some("3".to_owned())]);
		let dropped = typed(|engine, settle| {
			engine.input_character('3');
			settle(engine);
			engine.update_key_state(Key::Escape, true);
		});
		assert_eq!(dropped, [None]);
	}

	#[test]
	fn leaving_the_value_untouched_changes_nothing_and_erasing_it_returns_empty_text() {
		let untouched = typed(|engine, _| engine.update_key_state(Key::Enter, true));
		assert_eq!(untouched, [None]);
		let erased = typed(|engine, settle| {
			engine.delete_text_backward();
			settle(engine);
			engine.update_key_state(Key::Enter, true);
		});
		assert_eq!(erased, [Some(String::new())]);
	}
}
