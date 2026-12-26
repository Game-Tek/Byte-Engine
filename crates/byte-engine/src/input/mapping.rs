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
use super::{Value, ValueMapping};

/// The `TriggerMapping` struct preserves a binding resolved to dense control indices, with its gate decided up front.
#[derive(Copy, Clone, Debug)]
pub(super) struct TriggerMapping {
	/// The control whose value the binding contributes.
	pub(super) source: u32,
	pub(super) gate: Gate,
	pub(super) mapping: ValueMapping,
	/// The source's device class, whose dead zone applies when the mapping sets none.
	pub(super) class: u32,
	/// The controls that must be held when the binding's key goes down.
	pub(super) modifiers: Modifiers,
}

/// The most modifiers one binding can have.
pub(super) const MAX_MODIFIERS: usize = 4;

/// The `Modifiers` struct is a binding's set of modifiers, kept sorted so equal sets compare equal.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Modifiers([u32; MAX_MODIFIERS]);

impl Modifiers {
	/// Fills the unused places; trigger indices stop at 31 bits, so it names no trigger and sorts last.
	const VACANT: u32 = u32::MAX;
	/// The set of a plain binding.
	pub(super) const NONE: Self = Self([Self::VACANT; MAX_MODIFIERS]);

	/// Adds a trigger, or returns `None` when the set already has it or is full.
	pub(super) fn insert(mut self, trigger: u32) -> Option<Self> {
		if self.0.contains(&trigger) || self.0[MAX_MODIFIERS - 1] != Self::VACANT {
			return None;
		}
		self.0[MAX_MODIFIERS - 1] = trigger;
		self.0.sort_unstable();
		Some(self)
	}

	pub(super) fn is_empty(&self) -> bool {
		self.0[0] == Self::VACANT
	}

	pub(super) fn iter(&self) -> impl Iterator<Item = u32> + '_ {
		self.0.iter().copied().take_while(|&trigger| trigger != Self::VACANT)
	}
}

/// The `Combination` struct is one key and modifier set a sink's bindings use, for choosing what a press starts.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Combination {
	pub(super) key: u32,
	pub(super) modifiers: Modifiers,
}

/// The `Claim` struct remembers which combination a held key's press chose, until the key is released.
#[derive(Copy, Clone, Debug)]
pub(super) struct Claim {
	pub(super) seat: u32,
	pub(super) device: u32,
	pub(super) combination: Combination,
}

/// The `Claims` struct answers, for one seat and device, which bindings the held keys drive.
#[derive(Copy, Clone)]
pub(super) struct Claims<'a> {
	pub(super) held: &'a [Claim],
	pub(super) seat: u32,
	pub(super) device: u32,
}

impl Claims<'_> {
	/// Reports whether `mapping`'s key drives it: a claimed key only drives the bindings with the winning modifiers,
	/// and an unclaimed one only plain bindings.
	#[inline]
	pub(super) fn drives(&self, mapping: &TriggerMapping) -> bool {
		// Most keys aren't claimed, and most bindings are plain.
		if self.held.is_empty() {
			return mapping.modifiers.is_empty();
		}
		let key = mapping.key();
		let modifiers = self
			.held
			.iter()
			.find(|claim| claim.combination.key == key && claim.seat == self.seat && claim.device == self.device)
			.map_or(Modifiers::NONE, |claim| claim.combination.modifiers);
		modifiers == mapping.modifiers
	}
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

	/// Reports whether the binding follows its source at `value`: one mapped to a character follows only that character.
	pub(super) fn follows(&self, value: Value) -> bool {
		match (self.mapping.value, value) {
			(Value::Unicode(wanted), Value::Unicode(typed)) => wanted == typed,
			_ => true,
		}
	}

	/// Returns the control whose press starts this binding: its button, or its own source.
	pub(super) fn key(&self) -> u32 {
		match self.gate {
			Gate::None => self.source,
			Gate::Press(button) | Gate::Release(button) | Gate::Toggle(button) | Gate::Drag(button) => button,
		}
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
