//! The kit's button: a surface a click acts through, which keeps its own look under the pointer.
//!
//! A button is declared under its parent and returned as a handle. The parent's loop waits on the handle's
//! [`Button::clicked`], which lights the button while the pointer is over it and resolves on a click, beside whatever
//! else the loop waits on, and tells the handle what it shows, such as whether its tool is chosen.

use super::surfaces::{icon, text_style};
use super::theme::{self, ACCENT, CONTROL_CORNER, GLASS_MUTED, MUTED, ON_ACCENT, SQUIRCLE, TEXT, TextRole, solid};
use super::{Press, press};
use crate::rendering::Pointer;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{ConcreteLayer, Container, ElementKey, Setup, Transform, Vector, VectorView, flow};
use crate::utils::RGBA;
use crate::utils::r#async::{FusedFuture, FutureExt as _, select};

/// The `Look` enum is how a [`Button`] stands among the controls beside it, which sets how it shows each state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Look {
	/// A key raised from the panel, as most buttons are.
	Raised,
	/// A key in the accent, for the one action a panel exists for, such as placing what was picked. It sinks into the
	/// panel while it's off.
	Accent,
	/// A raised key that latches down while it's chosen, with its face lit in the accent, such as the toolbar's
	/// snapping.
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

impl Look {
	/// Whether the button is a key that stands on its panel, at least under the pointer, and goes down as it's pressed.
	fn is_key(self) -> bool {
		matches!(self, Look::Raised | Look::Accent | Look::Toggle | Look::Danger)
	}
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
	/// Whether the pointer holds it down.
	held: bool,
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
		let (layers, color) = style(look, true, false, false, false);
		let mut element = parent
			.element(key)
			.container(move |c| {
				setup(
					c.corner_radius(CONTROL_CORNER)
						.corner_exponent(SQUIRCLE)
						.flow(flow::center)
						.hit_testable(true)
						// A key's shadow reaches past its box.
						.clip(!look.is_key())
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
			held: false,
		}
	}

	/// Waits for the next click while the button is on, lighting it while the pointer is over it and sinking it while
	/// it's held. An off button takes
	/// clicks, so they don't reach what's behind it, but doesn't resolve.
	pub(crate) fn clicked(&mut self) -> impl FusedFuture<Output = ()> + '_ {
		async move {
			loop {
				let mut held = self.element.press_change(self.held).fuse();
				let clicked = select! {
					press = press(&mut self.element) => match press {
						Press::Clicked => {
							self.held = false;
							true
						}
						Press::Hovered(hovered) => {
							self.hovered = hovered;
							false
						}
					},
					now = held => {
						self.held = now;
						false
					}
				};
				self.restyle().await;
				if clicked && self.on {
					return;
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
		let (layers, color) = style(self.look, self.on, self.chosen, self.hovered, self.held);
		let toggled = matches!(self.look, Look::Toggle | Look::Tab).then_some(self.chosen);
		let down = self.on && (self.held || self.chosen);
		self.element
			.update_container(|c| {
				let c = c.style(layers).toggled(toggled);
				// A key goes down as it sinks. A row stays, since its list moves it.
				if self.look.is_key() {
					c.transform(Transform::identity().translate_y(if down { 1.0 } else { 0.0 }))
				} else {
					c
				}
			})
			.await;
		match &mut self.face {
			Shown::Label(text) => text.update_text(|t| t.style([solid(color)])).await,
			Shown::Icon(icon) => icon.tint(color).await,
			Shown::Empty => {}
		}
	}
}

/// The surface's layers and the face's color for a button in `look` in a state. Only a button that's on lights under
/// the pointer.
fn style(look: Look, on: bool, chosen: bool, hovered: bool, held: bool) -> ([ConcreteLayer; 4], RGBA) {
	let (lit, held) = (hovered && on, held && on);
	// A clear button's face, which turns `lit_color` under the pointer and fades while the button is off.
	let quiet = |lit_color| match (on, lit) {
		(false, _) => RGBA { a: 0.35, ..MUTED },
		(true, true) => lit_color,
		(true, false) => MUTED,
	};
	match look {
		Look::Raised => (theme::raised(lit, held), if on { TEXT } else { MUTED }),
		Look::Accent => (theme::accent_key(on, hovered, held), if on { ON_ACCENT } else { MUTED }),
		Look::Toggle => (theme::raised(lit, chosen || held), if chosen { ACCENT } else { TEXT }),
		Look::Tab => (
			theme::flat(theme::row(false, lit && !chosen)),
			if chosen || hovered { TEXT } else { GLASS_MUTED },
		),
		Look::Quiet(lit_color) => (theme::flat(theme::row(false, lit && !chosen)), quiet(lit_color)),
		Look::Danger => (theme::danger_key(lit, held), quiet(TEXT)),
		Look::Row => (theme::flat(theme::row(chosen, lit)), if on { TEXT } else { MUTED }),
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size, UiPoint};

	#[test]
	fn a_key_goes_down_while_its_held_and_a_toggle_stays_down_while_its_chosen() {
		for (look, rests) in [(Look::Raised, 0.0), (Look::Toggle, 1.0)] {
			let size = Size::new(400, 200);
			let mut engine = Engine::with_context(0);
			engine.mount(async move |ctx: &mut EvaluationContext<u32>| {
				let mut button = Button::declare(ctx, "key", look, Face::Label("Key"), |c| {
					c.absolute_position(0.0, 0.0).width(100.into()).height(40.into())
				})
				.await;
				loop {
					button.clicked().await;
					button.set_chosen(look == Look::Toggle).await;
					ctx.with(|clicks: &mut u32| *clicks += 1).await;
				}
			});
			let top = |engine: &mut Engine<u32>| {
				for _ in 0..4 {
					engine.advance_clock(MediaTime::from_millis(16));
					engine.evaluate(size, &bumpalo::Bump::new());
				}
				engine.render().texts().next().unwrap().placement.position.y()
			};
			let up = top(&mut engine);
			let at = UiPoint::new(-0.8, 0.8);
			engine.pointer_moved(at);
			engine.pointer_pressed(at);
			assert_eq!(top(&mut engine) - up, 1.0, "{look:?} goes down");
			engine.pointer_released(at);
			assert_eq!(top(&mut engine) - up, rests, "{look:?} is let go");
			assert_eq!(*engine.ctx(), 1);
		}
	}
}
