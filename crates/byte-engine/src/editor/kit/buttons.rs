//! The kit's button: a surface a click acts through, which keeps its own look under the pointer.
//!
//! A button is declared under its parent and returned as a handle. The parent's loop waits on the handle's
//! [`Button::clicked`], which lights the button while the pointer is over it and resolves on a click, beside whatever
//! else the loop waits on, and tells the handle what it shows, such as whether its tool is chosen.

use super::surfaces::{icon, text_style};
use super::theme::{self, CONTROL_CORNER, GLASS_MUTED, MUTED, ON_ACCENT, SQUIRCLE, TEXT, TextRole, solid};
use super::{Press, press};
use crate::rendering::Pointer;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{ConcreteLayer, Container, ElementKey, Setup, Vector, VectorView, flow};
use crate::utils::RGBA;
use crate::utils::r#async::{FusedFuture, FutureExt as _};

/// The `Look` enum is how a [`Button`] stands among the controls beside it, which sets how it shows each state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Look {
	/// A key raised from the panel, as most buttons are.
	Raised,
	/// A key in the accent, for the one action a panel exists for, such as placing what was picked. It sinks into the
	/// panel while it's off.
	Accent,
	/// One of a set of keys that pick one of several modes, such as the toolbar's snapping: pressed into the panel
	/// while chosen.
	Toggle,
	/// One of a set of tabs, one of which is chosen, over a surface its parent draws behind the chosen one, such as the
	/// toolbar's gizmo tools: clear, with a faint lift under the pointer while it isn't the chosen one.
	Tab,
	/// Clear at rest and lifted faintly under the pointer, for a list's row or a small icon button. Its icon turns this
	/// color under the pointer, such as red for a button that destroys. It stays clear while chosen, for a row the list
	/// marks itself, such as with a [`super::Highlight`].
	Quiet(RGBA),
	/// Clear at rest and red under the pointer, for a small icon button that destroys.
	Danger,
	/// A selectable list row: clear at rest, faintly lifted under the pointer, and tinted with the accent while chosen.
	Row,
}

/// The `Face` enum is what a [`Button`] shows, which its look colors.
pub(crate) enum Face<'a> {
	/// A label in the title's size.
	Label(&'a str),
	/// An icon this wide.
	Icon(&'a Vector, f32),
	/// Nothing: the caller declares what the button holds in [`Button::element`], such as a row's name and type.
	Empty,
}

/// The face a button declared, which a restyle recolors.
enum Shown<C: 'static> {
	Label(EvaluationContext<C>),
	Icon(VectorView<C>),
	Empty,
}

/// The `Button` struct is a surface a panel declares for an action, such as an application panel's command, a toolbar
/// tool, a list's row, or a toast's close button, and whose loop waits on [`Self::clicked`].
pub(crate) struct Button<C: 'static> {
	/// The button's surface, which holds its face.
	pub(crate) element: EvaluationContext<C>,
	face: Shown<C>,
	look: Look,
	on: bool,
	chosen: bool,
	hovered: bool,
}

impl<C: 'static> Button<C> {
	/// Declares a button under `parent` in `look` that shows `face`, on and not chosen. It centers its face; `setup`
	/// sizes and places it, and can change any of that, such as a row that lays out what it holds.
	pub(crate) async fn declare(
		parent: &mut EvaluationContext<C>,
		key: impl Into<ElementKey>,
		look: Look,
		face: Face<'_>,
		setup: impl Setup<Container>,
	) -> Self {
		let (layers, color) = style(look, true, false, false);
		let mut element = parent
			.element(key)
			.container(move |c| {
				setup(
					c.corner_radius(CONTROL_CORNER)
						.corner_exponent(SQUIRCLE)
						.flow(flow::center)
						.hit_testable(true)
						// A labelled button takes its name from its text; the caller labels an icon's in `setup`.
						.role(crate::ui::Role::Button)
						// A toggle reads as on or off, which `restyle` keeps current.
						.toggled(matches!(look, Look::Toggle | Look::Tab).then_some(false))
						.pointer(Pointer::Hand)
						.style(layers),
				)
			})
			.await;
		let face = match face {
			Face::Label(label) => Shown::Label(
				element
					.element("label")
					.text(label, |t| text_style(TextRole::Action)(t).style([solid(color)]))
					.await,
			),
			Face::Icon(vector, size) => Shown::Icon(icon(&mut element, vector, size, color).await),
			Face::Empty => Shown::Empty,
		};
		Self {
			element,
			face,
			look,
			on: true,
			chosen: false,
			hovered: false,
		}
	}

	/// Waits for the next click while the button is on, lighting it while the pointer is over it. An off button takes
	/// clicks, so they don't reach what's behind it, but doesn't resolve.
	pub(crate) fn clicked(&mut self) -> impl FusedFuture<Output = ()> + '_ {
		async move {
			loop {
				match press(&mut self.element).await {
					Press::Clicked if self.on => return,
					Press::Clicked => {}
					Press::Hovered(hovered) => {
						self.hovered = hovered;
						self.restyle().await;
					}
				}
			}
		}
		.fuse()
	}

	/// Shows `label` on a labelled button. The tree ignores an edit that keeps every value, so setting the same label
	/// changes nothing.
	pub(crate) async fn set_label(&mut self, label: &str) {
		if let Shown::Label(text) = &mut self.face {
			text.update_text(|t| t.content(label)).await;
		}
	}

	/// Turns the button on or off, which [`Self::clicked`] follows.
	pub(crate) async fn set_on(&mut self, on: bool) {
		if self.on != on {
			self.on = on;
			self.restyle().await;
		}
	}

	/// Presses a [`Look::Toggle`] in while `chosen`, and keeps a [`Look::Tab`] and a [`Look::Quiet`] clear.
	pub(crate) async fn set_chosen(&mut self, chosen: bool) {
		if self.chosen != chosen {
			self.chosen = chosen;
			self.restyle().await;
		}
	}

	async fn restyle(&mut self) {
		let (layers, color) = style(self.look, self.on, self.chosen, self.hovered);
		let toggled = matches!(self.look, Look::Toggle | Look::Tab).then_some(self.chosen);
		self.element.update_container(|c| c.style(layers).toggled(toggled)).await;
		match &mut self.face {
			Shown::Label(text) => text.update_text(|t| t.style([solid(color)])).await,
			Shown::Icon(icon) => icon.tint(color).await,
			Shown::Empty => {}
		}
	}
}

/// The surface's layers and the face's color for a button in `look` in a state. Only a button that's on lights under
/// the pointer.
fn style(look: Look, on: bool, chosen: bool, hovered: bool) -> ([ConcreteLayer; 3], RGBA) {
	let lit = hovered && on;
	// A clear button's face, which turns `lit_color` under the pointer and fades while the button is off.
	let quiet = |lit_color| match (on, lit) {
		(false, _) => RGBA { a: 0.35, ..MUTED },
		(true, true) => lit_color,
		(true, false) => MUTED,
	};
	match look {
		Look::Raised => (theme::raised(lit), if on { TEXT } else { MUTED }),
		Look::Accent => (theme::accent_key(on, hovered), if on { ON_ACCENT } else { MUTED }),
		Look::Toggle => (theme::toggle(chosen, hovered), if chosen || hovered { TEXT } else { GLASS_MUTED }),
		Look::Tab => (
			theme::row(false, lit && !chosen),
			if chosen || hovered { TEXT } else { GLASS_MUTED },
		),
		Look::Quiet(lit_color) => (theme::row(false, lit && !chosen), quiet(lit_color)),
		Look::Danger => (theme::danger_key(lit), quiet(TEXT)),
		Look::Row => (theme::row(chosen, lit), if on { TEXT } else { MUTED }),
	}
}
