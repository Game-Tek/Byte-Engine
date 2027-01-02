//! Interactions with elements chosen by their key path, for whatever can't see the window, such as an agent.
//!
//! Tests choose an element with [`Engine::find`]. A tool outside the process sends the same path in a [`UiInteraction`],
//! which the inspector posts, and the window's interface plays it as input. See
//! [Interactions](/docs/reference/gui/interactions) for the rules, and
//! [Let an agent use your interface](/docs/use/gui/input#let-an-agent-use-your-interface) to take them in your own host.

use std::{
	collections::VecDeque,
	fmt,
	time::{Duration, Instant},
};

use facet::Facet;
use smallvec::{SmallVec, smallvec};

use super::{Engine, Id, Key, UiPoint, UiVector, layout::PathKey};
use crate::core::{
	handle::Handle,
	messaging::{message::Message, targeted_message::TargetedMessage},
};

/// The `UiInteraction` struct asks the interface of one window for an [`Interaction`], so a tool can use it without
/// knowing where anything is.
///
/// Send it on the `crate::application::graphics::GraphicsApplication::messages` channel, or post it through the
/// inspector as `UiInteraction`. A UI host gives the ones for its window to [`Interactions::push`].
#[derive(Clone, Debug, PartialEq)]
pub struct UiInteraction {
	window: Handle,
	interaction: Interaction,
}

impl UiInteraction {
	/// The handle the window was created with.
	pub fn window(&self) -> Handle {
		self.window
	}

	/// What to do in the window.
	pub fn into_interaction(self) -> Interaction {
		self.interaction
	}
}

impl Message for UiInteraction {}

impl TargetedMessage for UiInteraction {
	type Payload = Interaction;

	fn from_handle_and_payload(window: Handle, interaction: Interaction) -> Self {
		Self { window, interaction }
	}
}

/// The `Interaction` enum names what a user would do with an interface, by element instead of by place.
#[derive(Clone, Debug, PartialEq, Facet)]
#[facet(deny_unknown_fields)]
#[repr(u8)]
pub enum Interaction {
	/// Moves the pointer to the element, presses, and releases.
	Click { element: ElementPath },
	/// Moves the pointer to the element, where it stays until the pointer moves again.
	Hover { element: ElementPath },
	/// Moves the pointer to the element and asks for its menu, as a right click does.
	Menu { element: ElementPath },
	/// Presses the element, moves the pointer to `to`, and releases there.
	Drag { element: ElementPath, to: ElementPath },
	/// Makes a focusable container the one keys reach.
	Focus { element: ElementPath },
	/// Scrolls the containers around the element until it shows.
	Reveal { element: ElementPath },
	/// Scrolls the container by a distance to the right and down, in layout units.
	Scroll { element: ElementPath, by: [f32; 2] },
	/// Types into the element that has focus.
	Type { text: String },
	/// Presses and releases a key.
	Press { key: Key },
}

/// The `ElementPath` struct names an element by the keys on the way to it from the root, as [`Engine::find`] takes them.
#[derive(Clone, Debug, PartialEq, Facet)]
#[facet(transparent)]
pub struct ElementPath(pub Vec<PathStep>);

/// The `PathStep` enum is one key of an [`ElementPath`], as JSON writes it.
#[derive(Clone, Debug, PartialEq, Facet)]
#[facet(untagged)]
#[repr(u8)]
pub enum PathStep {
	/// A name, such as `"title"`.
	Name(String),
	/// A name with an index, such as `["row", 3]`.
	Indexed(String, usize),
	/// The item at a place in a list made with [`each`](crate::ui::EvaluationContext::each), such as `{ "item": 3 }`.
	Item { item: usize },
}

impl From<&PathStep> for PathKey {
	fn from(step: &PathStep) -> Self {
		match step {
			PathStep::Name(name) => name.as_str().into(),
			PathStep::Indexed(name, index) => (name.as_str(), *index).into(),
			PathStep::Item { item } => Self::Item(*item),
		}
	}
}

/// Writes the steps as JSON does, so a path in a warning can be corrected and posted again.
fn write_steps(steps: &[PathStep], f: &mut fmt::Formatter<'_>) -> fmt::Result {
	f.write_str("[")?;
	for (index, step) in steps.iter().enumerate() {
		if index > 0 {
			f.write_str(", ")?;
		}
		match step {
			PathStep::Name(name) => write!(f, "{name:?}")?,
			PathStep::Indexed(name, index) => write!(f, "[{name:?}, {index}]")?,
			PathStep::Item { item } => write!(f, "{{ \"item\": {item} }}")?,
		}
	}
	f.write_str("]")
}

impl fmt::Display for ElementPath {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write_steps(&self.0, f)
	}
}

/// The `InteractionStep` enum is one input an [`Interaction`] comes down to.
///
/// A host without input handling of its own passes each to [`Engine::play`]. One that handles some input before the
/// engine, such as a press beside a menu, sends the pointer and the keys the same way as the user's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InteractionStep {
	/// The pointer moves with no button held.
	Move(UiPoint),
	/// The pointer presses where it is.
	Press(UiPoint),
	/// The pointer moves with the press held.
	Drag(UiPoint),
	/// The pointer lets go of the press.
	Release(UiPoint),
	/// The pointer asks for the menu of what's under it.
	Menu(UiPoint),
	/// The press ends without a click or a drop.
	Cancel,
	/// A key goes down and up.
	Key(Key),
	/// A character is typed.
	Character(char),
	/// The element takes the focus.
	Focus(Id),
	/// The element is scrolled into view.
	Reveal(Id),
	/// The container scrolls by a distance.
	Scroll(Id, UiVector),
}

/// How long an interaction waits for an interface that keeps moving, such as one with a spinner.
const LONGEST_WAIT: Duration = Duration::from_millis(500);

/// What's left of a drag that pressed its element.
enum Dragging {
	/// The pointer still has to go to the element.
	To(ElementPath),
	/// The pointer still has to let go.
	Release(UiPoint),
}

/// The `Interactions` struct holds the interactions a window's interface hasn't played yet, so each one finds its element
/// in what the one before led to, such as a row of a menu that a click opened.
///
/// Give it each interaction with [`Self::push`], then play what [`Self::steps`] returns once per tick, before
/// [`Engine::evaluate`].
#[derive(Default)]
pub struct Interactions {
	waiting: VecDeque<Interaction>,
	dragging: Option<Dragging>,
	/// The engine's frame and the time when the next steps began to wait for it to rest.
	since: Option<(u64, Instant)>,
}

impl Interactions {
	/// Adds an interaction after the ones that wait.
	pub fn push(&mut self, interaction: Interaction) {
		self.waiting.push_back(interaction);
	}

	/// Whether steps are left to play, so a host that sleeps between inputs knows to tick again.
	pub fn waiting(&self) -> bool {
		self.dragging.is_some() || !self.waiting.is_empty()
	}

	/// Returns the next steps to play on `engine`: none until what the last ones led to has come to rest, or moved for
	/// half a second. An interaction that can't be played is logged and skipped.
	pub fn steps<C: 'static>(&mut self, engine: &Engine<C>) -> SmallVec<[InteractionStep; 3]> {
		if !self.waiting() {
			self.since = None;
			return SmallVec::new();
		}
		// Read before the clock, as an engine that's due now says so with the time it was asked.
		let tick = engine.next_tick();
		let (frame, now) = (engine.frame(), Instant::now());
		// Input is delivered after layout, so what it changed is laid out an evaluation later.
		let (first, since) = *self.since.get_or_insert((frame, now));
		let settled = tick.is_none_or(|tick| tick > now) || frame >= first + 2 && now - since >= LONGEST_WAIT;
		if frame == 0 || !settled {
			return SmallVec::new();
		}
		self.since = Some((frame, now));
		match self.dragging.take() {
			Some(Dragging::To(to)) => {
				// The held element may cover the place by now, so only where that is matters.
				let Some(at) = engine.locate(&to.0).and_then(|id| engine.visible_center(id)) else {
					log::warn!(
						"The interface drag was cancelled. The most likely cause is that {to} left the interface once the drag began. Drag to an element that stays."
					);
					return smallvec![InteractionStep::Cancel];
				};
				self.dragging = Some(Dragging::Release(at));
				return smallvec![InteractionStep::Drag(at)];
			}
			Some(Dragging::Release(at)) => return smallvec![InteractionStep::Release(at)],
			None => {}
		}
		while let Some(interaction) = self.waiting.pop_front() {
			match self.resolve(engine, interaction) {
				Ok(steps) => return steps,
				Err(error) => log::warn!("{error}"),
			}
		}
		SmallVec::new()
	}

	/// Turns `interaction` into its first steps, or says why it can't be played.
	fn resolve<C: 'static>(
		&mut self,
		engine: &Engine<C>,
		interaction: Interaction,
	) -> Result<SmallVec<[InteractionStep; 3]>, String> {
		use InteractionStep as Step;
		Ok(match interaction {
			Interaction::Click { element } => {
				let at = aim(engine, &element)?;
				smallvec![Step::Move(at), Step::Press(at), Step::Release(at)]
			}
			Interaction::Hover { element } => smallvec![Step::Move(aim(engine, &element)?)],
			Interaction::Menu { element } => {
				let at = aim(engine, &element)?;
				smallvec![Step::Move(at), Step::Menu(at)]
			}
			Interaction::Drag { element, to } => {
				let at = aim(engine, &element)?;
				// A drag that can't end never begins.
				aim(engine, &to)?;
				self.dragging = Some(Dragging::To(to));
				smallvec![Step::Move(at), Step::Press(at)]
			}
			Interaction::Focus { element } => {
				let id = locate(engine, &element)?;
				if !engine.focusable(id) {
					return Err(format!(
						"The interface focus was not moved. The most likely cause is that {element} isn't a focusable container. Name one that is, or send a `Click` to reach a text field."
					));
				}
				smallvec![Step::Focus(id)]
			}
			Interaction::Reveal { element } => smallvec![Step::Reveal(locate(engine, &element)?)],
			Interaction::Scroll { element, by } => {
				let id = locate(engine, &element)?;
				if !engine.scrolls(id) {
					return Err(format!(
						"The interface was not scrolled. The most likely cause is that {element} isn't a container that scrolls. Name the list instead of its rows, or send a `Reveal` for the row."
					));
				}
				smallvec![Step::Scroll(id, UiVector::new(by[0], by[1]))]
			}
			Interaction::Type { text } => {
				if engine.focused().is_none() {
					return Err(
						"The interface text was not typed. The most likely cause is that no element has focus. Send a `Click` on the text field first.".to_owned(),
					);
				}
				text.chars().map(Step::Character).collect()
			}
			Interaction::Press { key } => smallvec![Step::Key(key)],
		})
	}
}

/// Finds the element at `path`, or names the last part of the path that exists.
fn locate<C: 'static>(engine: &Engine<C>, path: &ElementPath) -> Result<Id, String> {
	engine.locate(&path.0).ok_or_else(|| {
		let known = (1..path.0.len()).rev().find(|&length| engine.declares(&path.0[..length]));
		let known = std::fmt::from_fn(|f| match known {
			Some(length) => {
				f.write_str("The interface has ")?;
				write_steps(&path.0[..length], f)?;
				f.write_str(", so correct the keys after it")
			}
			None => f.write_str("The interface has nothing under its first key, so correct that one"),
		});
		format!(
			"The interface element {path} was not found. The most likely cause is a key that differs from the one the component declares, or an element that isn't shown yet. {known}."
		)
	})
}

/// Returns the middle of what shows of the element at `path`, or why the pointer can't reach it.
fn aim<C: 'static>(engine: &Engine<C>, path: &ElementPath) -> Result<UiPoint, String> {
	let id = locate(engine, path)?;
	let at = engine.visible_center(id).ok_or_else(|| {
		format!(
			"The interface element {path} can't be reached. The most likely cause is that it's scrolled out of view or outside the window. Send a `Reveal` for it first."
		)
	})?;
	// An element that takes no hits is used through what holds it, such as the text of a button.
	if !engine.hit(at).is_some_and(|hit| engine.related(id, hit)) {
		return Err(format!(
			"The interface element {path} can't be reached. The most likely cause is that something covers it, or that neither it nor what holds it takes the pointer. Close what covers it, or name the element that takes the click."
		));
	}
	Ok(at)
}
