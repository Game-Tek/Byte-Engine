//! The kit's fields: sunken wells that show a value and take a typed one, or a dragged one.
//!
//! Typing takes the keyboard from the application's own shortcuts, which the kit can't know. Each field that reads
//! typed text takes a [`Typing`] hook, which it calls as the typing starts and ends, so the application can stand its
//! shortcuts down meanwhile, such as the editor keeping Escape from closing it.

use super::surfaces::{icon, text_style};
use super::theme::{self, CONTROL_CORNER, FIELD_HEIGHT, SQUIRCLE, TextRole};
use crate::rendering::Pointer;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::{Events, Key};
use crate::ui::{Container, ElementKey, Setup, Vector, flow};
use crate::utils::r#async::{FusedFuture, FutureExt as _, select};

/// The hook a field calls with `true` as typing into it starts and `false` as it ends; see the module's documentation.
pub(crate) type Typing<C> = fn(&mut C, bool);

/// The `Field` struct is a well that shows a value and takes a typed one when clicked, such as an entity's name or a
/// texture's coverage cutoff, or a number a drag across it changes, such as an entity's position. The caller declares
/// what the well shows inside [`Self::well`], and waits on [`Self::clicked`] or, to scrub, on [`Self::scrub`].
///
/// A framed field is a rounded well of its own; an unframed one is a part of a well its parent draws, such as one axis
/// of a vector.
pub(crate) struct Field<C: 'static> {
	pub(crate) well: EvaluationContext<C>,
	framed: bool,
	hovered: bool,
	/// Whether the pointer dragged since it last pressed, which tells a scrub's release from a click.
	dragged: bool,
}

impl<C: 'static> Field<C> {
	/// Declares a field `width` wide under `parent`, laying out what it holds in a centered row; `setup` can change
	/// any of that, such as a field sized to a grid.
	pub(crate) async fn declare(
		parent: &mut EvaluationContext<C>,
		key: impl Into<ElementKey>,
		width: f32,
		framed: bool,
		setup: impl Setup<Container>,
	) -> Self {
		let well = parent
			.element(key)
			.container(move |c| {
				let c = c
					.width(width.into())
					.height(FIELD_HEIGHT.into())
					.corner_radius(if framed { CONTROL_CORNER } else { 0.0 })
					.corner_exponent(SQUIRCLE)
					.clip(true)
					.padding(8.0, 0.0)
					.flow(flow::centered_row_with_gap(6))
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
		Self {
			well,
			framed,
			hovered: false,
			dragged: false,
		}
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

	/// Waits for the pointer to press, drag, or let go of the field, lifting it while the pointer is over it.
	pub(crate) fn scrub(&mut self) -> impl FusedFuture<Output = Scrub> + '_ {
		async move {
			loop {
				let well = &mut self.well;
				select! {
					_ = well.on(Events::Grabbed) => {
						self.dragged = false;
						return Scrub::Pressed;
					},
					event = well.on(Events::Dragged) => {
						self.dragged = true;
						if let Some(delta) = event.delta {
							return Scrub::Dragged(delta.x);
						}
					},
					_ = well.on(Events::DragEnded) => {
						return if self.dragged { Scrub::Released } else { Scrub::Clicked };
					},
					_ = well.on(Events::PointerEntered) => self.set_hovered(true).await,
					_ = well.on(Events::PointerExited) => self.set_hovered(false).await,
				}
			}
		}
		.fuse()
	}

	/// Lifts the well while `hovered`.
	async fn set_hovered(&mut self, hovered: bool) {
		if self.hovered != hovered {
			self.hovered = hovered;
			let framed = self.framed;
			self.well.update_container(|c| c.style(theme::field(framed, hovered))).await;
		}
	}

	/// Reads text typed into the well, starting from `initial`, which takes the keyboard's focus until Enter returns
	/// the text, or Escape or a press outside the well returns `None`. The well is ringed in the accent meanwhile.
	///
	/// The caller hides what the well shows first, since the typed text takes its place.
	pub(crate) async fn type_text(&mut self, initial: &str, typing: Typing<C>) -> Option<String> {
		let framed = self.framed;
		self.well.with(move |ctx: &mut C| typing(ctx, true)).await;
		self.well.update_container(|c| c.style(theme::typing(framed))).await;
		let mut input = self
			.well
			.element("input")
			.text_field(initial, text_style(TextRole::Body))
			.await;
		input.request_focus().await;
		let mut typed = initial.to_owned();
		let apply = loop {
			select! {
				edit = input.on_text_edit() => {
					edit.edit.apply_to(&mut typed);
					input.update_text(|t| t.content(&typed)).await;
				},
				_ = input.on_key(Key::Enter) => break true,
				_ = input.on_key(Key::Escape) => break false,
				// A press outside the well takes the focus, which cancels the typing.
				_ = input.focus_change(true) => break false,
			}
		};
		// Removing the field takes its focus with it.
		input.remove().await;
		self.well.with(move |ctx: &mut C| typing(ctx, false)).await;
		let hovered = self.hovered;
		self.well.update_container(|c| c.style(theme::field(framed, hovered))).await;
		apply.then_some(typed)
	}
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
