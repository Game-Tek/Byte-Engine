//! The pointer drag gesture owned by the UI engine.
//!
//! [`super::Engine::press`] hit-tests the pointer and holds the surface it finds.
//! Keep forwarding the captured pointer's motion and release even outside that
//! source. The application decides whether a [`DragDrop`] belongs to a valid
//! target and what its source means.

use super::{Id, UiPoint};

/// The `Drag` struct supports one captured pointer gesture.
///
/// Positions and the movement threshold share the same layout units. No
/// operation allocates.
pub(super) struct Drag {
	threshold_squared: f32,
	/// The held gesture; `None` while no source is held.
	held: Option<Held>,
}

/// The `Held` struct keeps one held gesture: the capture the source and the application read, and the motion the
/// source already heard about.
#[derive(Clone, Copy)]
struct Held {
	/// The capture, whose `dragging` [`Drag::capture`] fills from `phase`.
	capture: DragCapture,
	phase: Phase,
	/// The captured position the source was last told about through [`super::Events::Dragged`].
	reported: Option<UiPoint>,
}

/// What a held gesture has become.
#[derive(Clone, Copy, PartialEq)]
enum Phase {
	/// A press that a release would click. Only a `draggable` source's press can become a drag.
	Press { draggable: bool },
	/// The pointer crossed the threshold on a draggable source; returning to the press point keeps it a drag.
	Dragging,
	/// The gesture scrolls a container, so it never actuates, drags, or drops. See
	/// [Scrolling](/docs/reference/gui/layout#scrolling).
	Scrolling,
}

impl Held {
	fn capture(&self) -> DragCapture {
		DragCapture {
			dragging: self.phase == Phase::Dragging,
			..self.capture
		}
	}

	/// Whether the pointer is at least the threshold away from the press point.
	fn past(&self, threshold_squared: f32) -> bool {
		let (x, y) = self.moved();
		x * x + y * y >= threshold_squared
	}

	/// How far the pointer moved from the press point.
	fn moved(&self) -> (f32, f32) {
		let capture = &self.capture;
		(capture.position.x - capture.origin.x, capture.position.y - capture.origin.y)
	}
}

/// The `DragCapture` struct supports rendering feedback for the captured source.
///
/// Read it through [`super::Engine::drag`] or a component's context to draw a
/// preview or reserve the source's place. Keep the source available until the
/// application accepts a [`DragDrop`]; clearing capture then restores it after
/// cancellation or an invalid drop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DragCapture {
	/// The retained UI source identity.
	pub source: Id,
	/// The press position in layout units.
	pub origin: UiPoint,
	/// The latest captured pointer position in layout units.
	pub position: UiPoint,
	/// Whether the pointer has crossed the movement threshold during this gesture.
	pub dragging: bool,
	/// The surface under the captured pointer other than the source, from the
	/// last evaluated frame. Read it to preview where a release would drop.
	pub over: Option<Id>,
}

/// The `DragDrop` struct supports applying a released source to a drop target.
///
/// Receive it from [`super::Engine::pointer_released`], validate `position` against the
/// target, and apply the source's meaning only when accepted. Keep or restore the
/// source when the target rejects it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DragDrop {
	/// The retained UI source identity.
	pub source: Id,
	/// The release position in layout units, including positions outside the UI.
	pub position: UiPoint,
}

impl Drag {
	/// Creates an idle gesture that becomes a drag once the pointer moves `threshold` layout units.
	pub(super) fn new(threshold: f32) -> Self {
		Self {
			threshold_squared: threshold * threshold,
			held: None,
		}
	}

	/// Captures a source until release or cancellation; a held gesture refuses another. Only a `draggable` source's
	/// gesture can activate.
	pub(super) fn press(&mut self, source: Id, position: UiPoint, draggable: bool) -> bool {
		if self.held.is_some() {
			return false;
		}
		self.held = Some(Held {
			capture: DragCapture {
				source,
				origin: position,
				position,
				dragging: false,
				over: None,
			},
			phase: Phase::Press { draggable },
			reported: None,
		});
		true
	}

	pub(super) fn capture(&self) -> Option<DragCapture> {
		self.held.map(|held| held.capture())
	}

	/// Returns how far the pointer has moved from the press point, once that's past the threshold, while the held
	/// gesture is a press on a source that isn't draggable, which only a scroll can take over.
	pub(super) fn may_scroll(&self) -> Option<(f32, f32)> {
		let held = self.held.as_ref().filter(|held| held.phase == Phase::Press { draggable: false })?;
		held.past(self.threshold_squared).then(|| held.moved())
	}

	/// Turns the held gesture into a scroll, so its release neither actuates nor drops.
	pub(super) fn start_scrolling(&mut self) {
		if let Some(held) = self.held.as_mut() {
			held.phase = Phase::Scrolling;
		}
	}

	/// Whether the held gesture scrolls a container.
	pub(super) fn scrolling(&self) -> bool {
		self.held.is_some_and(|held| held.phase == Phase::Scrolling)
	}

	/// Records the surface under the captured pointer for the frame just evaluated.
	pub(super) fn set_over(&mut self, over: Option<Id>) {
		if let Some(held) = self.held.as_mut() {
			held.capture.over = over;
		}
	}

	/// Returns the active drag when its source has not heard about its latest position yet, and marks that position
	/// as heard.
	pub(super) fn report_motion(&mut self) -> Option<DragCapture> {
		let held = self.held.as_mut().filter(|held| held.phase == Phase::Dragging)?;
		if held.reported == Some(held.capture.position) {
			return None;
		}
		held.reported = Some(held.capture.position);
		Some(held.capture())
	}

	/// Updates the captured pointer and reports whether a gesture is held.
	///
	/// Once activated, a drag stays active even if it returns to its press position.
	pub(super) fn move_to(&mut self, position: UiPoint) -> bool {
		let Some(held) = self.held.as_mut() else {
			return false;
		};
		held.capture.position = position;
		// The phase latches, so returning over the source does not turn a drag into a click.
		if held.phase == (Phase::Press { draggable: true }) && held.past(self.threshold_squared) {
			held.phase = Phase::Dragging;
		}
		true
	}

	/// Releases the captured pointer and returns a drop only after drag activation.
	///
	/// The release position participates in threshold detection, including when no
	/// separate motion event arrived. A click clears capture without yielding a drop.
	pub(super) fn release(&mut self, position: UiPoint) -> Option<DragDrop> {
		if !self.move_to(position) {
			return None;
		}
		let capture = self.held.take()?.capture();
		capture.dragging.then_some(DragDrop {
			source: capture.source,
			position: capture.position,
		})
	}

	/// Clears capture and returns its source without producing a drop.
	pub(super) fn cancel(&mut self) -> Option<Id> {
		self.held.take().map(|held| held.capture.source)
	}
}
