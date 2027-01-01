//! The toasts the editor shows for the game's warnings and errors, stacked as Sonner stacks them.
//!
//! This module holds what each toast says, how long it has shown, and where its stack places it. The editor posts
//! the log's warnings and errors here, and the shell draws each toast as a card that eases toward its placement.
//!
//! A toast appears in the window's bottom-right corner, or in the top-right one when the pointer is where its card
//! would land, so each corner keeps its own stack.

use crate::editor::shell::ShellAction;

/// How long a toast shows before it leaves on its own, in seconds, as Sonner's default.
pub(crate) const LIFETIME: f32 = 4.0;
/// How many toasts the stack shows; posting another sends the oldest away.
pub(crate) const VISIBLE: usize = 3;
/// How long a leaving toast takes to fade before it's dropped, in seconds.
pub(crate) const EXIT: f32 = 0.2;
/// How long the stack stays spread out after the pointer leaves it, so crossing the gap between two cards doesn't
/// collapse it.
const LINGER: f32 = 0.15;

/// A toast card's size, in pixels: Sonner's width, and room for a title and a detail line.
pub(crate) const WIDTH: f32 = 356.0;
pub(crate) const HEIGHT: f32 = 58.0;
/// How far each toast behind the front one peeks out above it while the stack is collapsed.
const PEEK: f32 = 14.0;
/// How much smaller each toast behind the front one is while the stack is collapsed.
const SHRINK: f32 = 0.05;
/// The gap between toasts while the stack is spread out.
const GAP: f32 = 14.0;

/// The `Corner` enum names the window corner a toast's card is in, which sets the stack it joins and the way that
/// stack runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Corner {
	/// The bottom-right corner, where the stack runs upward.
	Bottom,
	/// The top-right corner, where the stack runs downward.
	Top,
}

impl Corner {
	/// Which way the corner's stack runs from its front card: -1 is up, 1 is down.
	pub(crate) fn direction(self) -> f32 {
		match self {
			Corner::Bottom => -1.0,
			Corner::Top => 1.0,
		}
	}
}

/// The `Tone` enum is what kind of news a toast brings, which picks its color and badge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tone {
	/// What the user asked for is done, such as a saved level.
	Done,
	/// Something to know, such as that there's nothing to undo.
	Note,
	Warning,
	Error,
}

impl From<log::Level> for Tone {
	fn from(level: log::Level) -> Self {
		match level {
			log::Level::Error => Self::Error,
			log::Level::Warn => Self::Warning,
			_ => Self::Note,
		}
	}
}

/// The `Action` struct is what a toast offers to do next, such as opening the level it says was created, as the button of
/// Sonner's `action`.
#[derive(Clone)]
pub(crate) struct Action {
	/// What the button says.
	pub(crate) label: &'static str,
	/// What a click queues, which also sends the toast away.
	pub(crate) does: ShellAction,
}

/// The `Toast` struct is one message the stack shows.
#[derive(Clone)]
pub(crate) struct Toast {
	/// Names the toast's card, which stays the same while it moves through the stack.
	pub(crate) id: u64,
	pub(crate) tone: Tone,
	/// The message's first sentence: what happened.
	pub(crate) title: String,
	/// The rest of the message's first line, such as the likely cause.
	pub(crate) detail: String,
	/// What the toast offers to do, until it's done.
	pub(crate) action: Option<Action>,
	/// How many times the message was posted while the toast showed.
	pub(crate) count: u32,
	/// The corner the toast's card landed in, which the card reports once it's laid out. Until then the toast holds
	/// no place in a stack.
	pub(crate) corner: Option<Corner>,
	/// Whether the pointer is over the toast's card.
	pub(crate) hovered: bool,
	/// The card's height, which grows with its wrapped lines and which the card reports, so the spread-out stack
	/// leaves room for it.
	pub(crate) height: f32,
	/// How long the toast has shown since it was last posted, not counting time the stack was spread out.
	shown: f32,
	/// How long the toast has been leaving, once it is.
	leaving: Option<f32>,
}

/// The `Placement` struct is where a stack puts a toast's card, relative to the resting place of its corner's front
/// card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Placement {
	/// How far down the card sits, in pixels; negative is up.
	pub(crate) y: f32,
	/// The card's scale about its top edge.
	pub(crate) scale: f32,
	pub(crate) opacity: f32,
	/// Orders the cards, so newer ones draw over older ones.
	pub(crate) depth: i32,
}

/// The `Toasts` struct is both corners' stacks: every toast showing or leaving, oldest first.
#[derive(Default)]
pub(crate) struct Toasts {
	list: Vec<Toast>,
	next_id: u64,
	/// How much longer each corner's stack stays spread out after the pointer left it, indexed by [`Corner`].
	linger: [f32; 2],
}

impl Toasts {
	/// Shows `message` in `tone`, which a log's level stands for too, or, when a showing toast already says it, counts it
	/// again and brings that toast back to the front with its full time. To offer what the user may want to do
	/// about it, use [`Self::offer`].
	pub(crate) fn post(&mut self, tone: impl Into<Tone>, message: &str) {
		self.show(tone.into(), message, None);
	}

	/// Shows `message` as [`Self::post`] does, with a button that does `action`.
	pub(crate) fn offer(&mut self, tone: impl Into<Tone>, message: &str, action: Action) {
		self.show(tone.into(), message, Some(action));
	}

	fn show(&mut self, tone: Tone, message: &str, action: Option<Action>) {
		let (title, detail) = split(message);
		let repeated = self.list.iter().position(|toast| {
			toast.leaving.is_none() && toast.tone == tone && toast.title == title && toast.detail == detail
		});
		let toast = match repeated {
			Some(index) => {
				let mut toast = self.list.remove(index);
				toast.count += 1;
				toast.shown = 0.0;
				toast
			}
			None => {
				self.next_id += 1;
				Toast {
					id: self.next_id,
					tone,
					title: title.to_string(),
					detail: detail.to_string(),
					action,
					count: 1,
					corner: None,
					hovered: false,
					height: HEIGHT,
					shown: 0.0,
					leaving: None,
				}
			}
		};
		self.list.push(toast);
		// Past the visible count, the oldest showing toast leaves.
		if self.showing().count() > VISIBLE
			&& let Some(oldest) = self.list.iter_mut().find(|toast| toast.leaving.is_none())
		{
			oldest.leaving = Some(0.0);
		}
	}

	/// Sends the toast `id` away and returns what it offered, to do, or `None` when that's done already.
	pub(crate) fn act(&mut self, id: u64) -> Option<ShellAction> {
		let action = self.get_mut(id)?.action.take()?;
		self.dismiss(id);
		Some(action.does)
	}

	/// Sends the toast `id` away.
	pub(crate) fn dismiss(&mut self, id: u64) {
		if let Some(toast) = self.list.iter_mut().find(|toast| toast.id == id) {
			toast.leaving.get_or_insert(0.0);
		}
	}

	/// Ages the toasts by `dt` seconds: those past their lifetime start leaving, and those done leaving are dropped.
	/// While a stack is spread out, its showing toasts don't age, so one being read doesn't leave.
	pub(crate) fn advance(&mut self, dt: f32) {
		for corner in [Corner::Bottom, Corner::Top] {
			let hovered = self.list.iter().any(|toast| toast.hovered && toast.corner == Some(corner));
			let linger = &mut self.linger[corner as usize];
			*linger = if hovered { LINGER } else { (*linger - dt).max(0.0) };
		}
		let linger = self.linger;
		for toast in &mut self.list {
			let expanded = toast.corner.is_some_and(|corner| linger[corner as usize] > 0.0);
			match &mut toast.leaving {
				Some(leaving) => *leaving += dt,
				None if !expanded => {
					toast.shown += dt;
					if toast.shown >= LIFETIME {
						toast.leaving = Some(0.0);
					}
				}
				None => {}
			}
		}
		self.list.retain(|toast| toast.leaving.is_none_or(|leaving| leaving < EXIT));
	}

	/// Whether `corner`'s stack is spread out, which it is while the pointer is over it and shortly after.
	fn expanded(&self, corner: Corner) -> bool {
		self.linger[corner as usize] > 0.0
	}

	/// Every toast showing or leaving, oldest first.
	pub(crate) fn list(&self) -> &[Toast] {
		&self.list
	}

	/// Returns the toast `id`, while it's showing or leaving.
	pub(crate) fn get_mut(&mut self, id: u64) -> Option<&mut Toast> {
		self.list.iter_mut().find(|toast| toast.id == id)
	}

	/// Returns where its corner's stack puts the toast `id`'s card, or `None` once it's dropped.
	///
	/// The newest showing toast of a corner is at the front. Collapsed, each older one peeks out a little further
	/// along the stack and smaller behind it; spread out, each sits past the next by that card's height and a gap. The
	/// bottom corner's stack runs upward and the top corner's downward. A leaving toast keeps its place and fades out,
	/// and a toast whose card hasn't reported its corner waits unseen.
	pub(crate) fn placement(&self, id: u64) -> Option<Placement> {
		let at = self.list.iter().position(|toast| toast.id == id)?;
		let toast = &self.list[at];
		let Some(corner) = toast.corner else {
			return Some(Placement {
				y: 0.0,
				scale: 1.0,
				opacity: 0.0,
				depth: 0,
			});
		};
		// The showing toasts in front of this one in its corner; a leaving one no longer holds a place.
		let newer = || {
			self.list[at + 1..]
				.iter()
				.filter(move |newer| newer.leaving.is_none() && newer.corner == Some(corner))
		};
		let behind = newer().count();
		let (reach, scale) = if self.expanded(corner) {
			(newer().map(|newer| newer.height + GAP).sum::<f32>(), 1.0)
		} else {
			(behind as f32 * PEEK, 1.0 - behind as f32 * SHRINK)
		};
		let y = reach * corner.direction();
		let opacity = if toast.leaving.is_some() || behind >= VISIBLE {
			0.0
		} else {
			1.0
		};
		Some(Placement {
			y,
			scale,
			opacity,
			// Sibling cards draw in rising depth, so the front one, with none in front of it, draws last.
			depth: -(behind as i32),
		})
	}

	/// The toasts that aren't leaving.
	fn showing(&self) -> impl Iterator<Item = &Toast> {
		self.list.iter().filter(|toast| toast.leaving.is_none())
	}
}

/// Splits a log message into a toast's title, its first sentence, and its detail, the rest of its first line.
///
/// Engine messages say what happened, then the likely cause, then the fix, so the title is what happened.
fn split(message: &str) -> (&str, &str) {
	let line = message.lines().next().unwrap_or_default().trim();
	match line.find(". ") {
		Some(end) => (&line[..=end], line[end + 1..].trim()),
		None => (line, ""),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	const FAILURE: &str = "The level could not be spawned. The most likely cause is a typo. Check the ID.\nmore";

	/// Posts `message` as a warning whose card landed in `corner`, and returns the toast's id.
	fn post_in(toasts: &mut Toasts, corner: Corner, message: &str) -> u64 {
		toasts.post(log::Level::Warn, message);
		let toast = toasts.list.last_mut().unwrap();
		toast.corner = Some(corner);
		toast.id
	}

	#[test]
	fn a_message_shows_what_happened_over_its_cause() {
		let mut toasts = Toasts::default();
		toasts.post(log::Level::Warn, FAILURE);
		let toast = &toasts.list()[0];
		assert_eq!(toast.title, "The level could not be spawned.");
		assert_eq!(toast.detail, "The most likely cause is a typo. Check the ID.");
	}

	#[test]
	fn a_repeated_message_counts_on_one_toast_brought_to_the_front() {
		let mut toasts = Toasts::default();
		post_in(&mut toasts, Corner::Bottom, FAILURE);
		post_in(&mut toasts, Corner::Bottom, "Another thing.");
		toasts.post(log::Level::Warn, FAILURE);

		let list = toasts.list();
		assert_eq!(list.len(), 2);
		assert_eq!(list[1].title, "The level could not be spawned.");
		assert_eq!(list[1].count, 2);
		assert_eq!(
			toasts.placement(list[1].id).unwrap().y,
			0.0,
			"the repeated toast is at the front"
		);
	}

	#[test]
	fn the_stack_shows_three_and_older_ones_leave() {
		let mut toasts = Toasts::default();
		for message in ["One.", "Two.", "Three.", "Four."] {
			post_in(&mut toasts, Corner::Bottom, message);
		}
		let first = toasts.list()[0].id;
		assert_eq!(toasts.placement(first).unwrap().opacity, 0.0, "the oldest fades out");

		toasts.advance(EXIT);
		assert_eq!(toasts.list().len(), VISIBLE);
		assert!(toasts.placement(first).is_none());
	}

	#[test]
	fn a_toast_leaves_after_its_lifetime_unless_the_stack_is_spread_out() {
		let mut toasts = Toasts::default();
		let id = post_in(&mut toasts, Corner::Bottom, "Once.");

		toasts.get_mut(id).unwrap().hovered = true;
		toasts.advance(LIFETIME * 2.0);
		assert_eq!(toasts.placement(id).unwrap().opacity, 1.0, "a hovered stack keeps its toasts");

		toasts.get_mut(id).unwrap().hovered = false;
		toasts.advance(LIFETIME + LINGER);
		toasts.advance(EXIT);
		assert!(toasts.list().is_empty());
	}

	#[test]
	fn collapsed_toasts_peek_above_the_front_and_spread_out_under_the_pointer() {
		let mut toasts = Toasts::default();
		let old = post_in(&mut toasts, Corner::Bottom, "Old.");
		let new = post_in(&mut toasts, Corner::Bottom, "New.");

		let (behind, front) = (toasts.placement(old).unwrap(), toasts.placement(new).unwrap());
		assert!(behind.y < front.y && behind.scale < front.scale && behind.depth < front.depth);

		toasts.get_mut(new).unwrap().hovered = true;
		toasts.advance(0.0);
		assert_eq!(toasts.placement(old).unwrap().y, -(HEIGHT + GAP));
		assert_eq!(toasts.placement(old).unwrap().scale, 1.0);
	}

	#[test]
	fn a_toast_waits_unseen_until_its_card_reports_a_corner() {
		let mut toasts = Toasts::default();
		let old = post_in(&mut toasts, Corner::Bottom, "Old.");
		toasts.post(log::Level::Warn, "New.");
		let new = toasts.list()[1].id;

		assert_eq!(toasts.placement(new).unwrap().opacity, 0.0);
		assert_eq!(toasts.placement(old).unwrap().y, 0.0, "a toast without a corner moved the stack");
	}

	#[test]
	fn each_corner_keeps_its_own_stack() {
		let mut toasts = Toasts::default();
		let bottom = post_in(&mut toasts, Corner::Bottom, "Bottom.");
		let top_old = post_in(&mut toasts, Corner::Top, "Top, old.");
		let top_new = post_in(&mut toasts, Corner::Top, "Top, new.");

		assert_eq!(toasts.placement(bottom).unwrap().y, 0.0, "the other corner's toasts moved the stack");
		assert_eq!(toasts.placement(top_old).unwrap().y, PEEK, "the top corner's stack runs downward");

		toasts.get_mut(top_new).unwrap().hovered = true;
		toasts.advance(LIFETIME);
		assert_eq!(toasts.placement(top_old).unwrap().y, HEIGHT + GAP);
		assert_eq!(
			toasts.placement(bottom).unwrap().opacity,
			0.0,
			"a hovered corner kept the other corner's toast from leaving"
		);
	}
}
