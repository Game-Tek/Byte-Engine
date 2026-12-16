//! Bindings resolved to dense control indices, with the button each one waits on decided up front.
//!
//! The registry resolves an action's bindings into `TriggerMapping`s once; the gesture rules and value resolution
//! then read them for every record.

pub mod action;
pub(super) mod axis;
pub(super) mod bindings;
pub(super) mod gesture;
pub mod repeat;
pub(super) mod resolve;
pub mod trigger;
use super::ValueMapping;

/// The `TriggerMapping` struct preserves a binding resolved to dense control indices, with its gate decided up front.
#[derive(Copy, Clone, Debug)]
pub(super) struct TriggerMapping {
	/// The control whose value the binding contributes.
	pub(super) source: u32,
	pub(super) gate: Gate,
	pub(super) mapping: ValueMapping,
	/// The source's device class, whose dead zone applies when the mapping sets none.
	pub(super) class: u32,
}

/// The `Gate` enum is the button a binding waits on, classified once so the record loop only compares handles.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Gate {
	/// The binding follows its own control.
	None,
	/// The binding samples its source when the button is pressed.
	Press(u32),
	/// The binding samples its source when the button is released.
	Release(u32),
	/// The binding follows its source from press through movement to release.
	Drag(u32),
	/// Each press of the button switches the action between its default value and the source's.
	Toggle(u32),
}

impl TriggerMapping {
	/// Reports whether a button, not the source itself, drives this binding.
	pub(super) fn gated(&self) -> bool {
		self.gate != Gate::None
	}

	/// Returns the controls whose records can drive this binding.
	pub(super) fn controls(&self) -> impl Iterator<Item = u32> {
		let (source, button) = match self.gate {
			Gate::None => (Some(self.source), None),
			Gate::Press(button) | Gate::Release(button) | Gate::Toggle(button) => (None, Some(button)),
			Gate::Drag(button) => (Some(self.source), Some(button)),
		};
		source.into_iter().chain(button)
	}
}
